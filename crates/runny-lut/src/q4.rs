//! RUNNY Q4_0 (`block_size = 32`, symmetric 4-bit `q in [-8, +7]` + per-block `f32` scale)
//! AVX2 `VPMADDUBSW` (`_mm256_maddubs_epi16`) kernels for lossless standard LLM execution.
//!
//! Layout per 32-element block (`16` packed bytes):
//! - `byte[j] = u[j] | (u[j + 16] << 4)` for `j in 0..16`, where `u[k] = (q[k] + 8) in 0..=15`.
//! - Scales stored separately in `scales[row * n_blocks + b]` (`f32`) for contiguous alignment.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const Q4_BLOCK: usize = 32;
pub const Q4_BYTES_PER_BLOCK: usize = 16;

#[derive(Clone, Debug)]
pub struct PackedQ4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub padded_cols: usize,
    pub n_blocks: usize,
    /// Packed nibble bytes: `[rows * n_blocks * 16]`.
    pub data: Vec<u8>,
    /// Per-block `f32` scales: `[rows * n_blocks]`.
    pub scales: Vec<f32>,
}

impl PackedQ4Matrix {
    pub fn from_f32(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        let padded_cols = cols.div_ceil(Q4_BLOCK) * Q4_BLOCK;
        let n_blocks = padded_cols / Q4_BLOCK;
        let mut data = vec![0u8; rows * n_blocks * Q4_BYTES_PER_BLOCK];
        let mut scales = vec![0.0f32; rows * n_blocks];

        for r in 0..rows {
            for b in 0..n_blocks {
                let c_base = b * Q4_BLOCK;
                let mut max_abs = 0.0f32;
                for i in 0..Q4_BLOCK {
                    let c = c_base + i;
                    if c < cols {
                        let a = w[r * cols + c].abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                }
                let scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 0.0 };
                let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                scales[r * n_blocks + b] = scale;

                let dst = &mut data[(r * n_blocks + b) * Q4_BYTES_PER_BLOCK
                    ..(r * n_blocks + b + 1) * Q4_BYTES_PER_BLOCK];
                for j in 0..16 {
                    let c0 = c_base + j;
                    let c1 = c_base + j + 16;
                    let q0 = if c0 < cols {
                        (w[r * cols + c0] * inv_scale).round().clamp(-8.0, 7.0) as i32
                    } else {
                        0
                    };
                    let q1 = if c1 < cols {
                        (w[r * cols + c1] * inv_scale).round().clamp(-8.0, 7.0) as i32
                    } else {
                        0
                    };
                    let u0 = (q0 + 8) as u8;
                    let u1 = (q1 + 8) as u8;
                    dst[j] = u0 | (u1 << 4);
                }
            }
        }

        Self {
            rows,
            cols,
            padded_cols,
            n_blocks,
            data,
            scales,
        }
    }

    pub fn from_packed_parts(rows: usize, cols: usize, data: Vec<u8>, scales: Vec<f32>) -> Self {
        let padded_cols = cols.div_ceil(Q4_BLOCK) * Q4_BLOCK;
        let n_blocks = padded_cols / Q4_BLOCK;
        assert_eq!(data.len(), rows * n_blocks * Q4_BYTES_PER_BLOCK);
        assert_eq!(scales.len(), rows * n_blocks);
        Self {
            rows,
            cols,
            padded_cols,
            n_blocks,
            data,
            scales,
        }
    }

    pub fn byte_len(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }
}

/// Group-quantized `i8` activation blocks (`block_size = 32`), storing per-block `scale` and `sum(x_q)`.
#[repr(align(32))]
#[derive(Clone, Copy, Debug)]
pub struct Q8Block {
    pub q: [i8; 32],
}

#[derive(Clone, Debug)]
pub struct QuantizedQ8Activations {
    pub n_blocks: usize,
    pub blocks: Vec<Q8Block>,
    pub scales: Vec<f32>,
    pub sums: Vec<i32>,
    /// Precomputed `(-8 * sums[b]) as f32 * scales[b]` to keep Q4 inner loops FMA-only.
    pub neg8_sums_scaled: Vec<f32>,
}

impl QuantizedQ8Activations {
    pub fn with_capacity_blocks(n_blocks: usize) -> Self {
        Self {
            n_blocks,
            blocks: vec![Q8Block { q: [0i8; 32] }; n_blocks],
            scales: vec![0.0f32; n_blocks],
            sums: vec![0i32; n_blocks],
            neg8_sums_scaled: vec![0.0f32; n_blocks],
        }
    }

    pub fn from_f32(input: &[f32], padded_cols: usize) -> Self {
        assert!(padded_cols % Q4_BLOCK == 0);
        let n_blocks = padded_cols / Q4_BLOCK;
        let mut out = Self::with_capacity_blocks(n_blocks);
        out.quantize_into(input, padded_cols);
        out
    }

    /// Zero-allocation re-quantization into existing buffers (AVX2 accelerated on x86_64).
    pub fn quantize_into(&mut self, input: &[f32], padded_cols: usize) {
        assert!(padded_cols % Q4_BLOCK == 0);
        let n_blocks = padded_cols / Q4_BLOCK;
        if self.blocks.len() < n_blocks {
            self.blocks.resize(n_blocks, Q8Block { q: [0i8; 32] });
            self.scales.resize(n_blocks, 0.0);
            self.sums.resize(n_blocks, 0);
            self.neg8_sums_scaled.resize(n_blocks, 0.0);
        }
        self.n_blocks = n_blocks;

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && input.len() >= padded_cols {
                unsafe {
                    quantize_blocks_avx2(
                        input.as_ptr(),
                        n_blocks,
                        &mut self.blocks,
                        &mut self.scales,
                        &mut self.sums,
                        &mut self.neg8_sums_scaled,
                    );
                }
                return;
            }
        }

        for b in 0..n_blocks {
            let c_base = b * Q4_BLOCK;
            let end = (c_base + Q4_BLOCK).min(input.len());
            let mut max_abs = 0.0f32;
            if c_base < end {
                for &v in &input[c_base..end] {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
            if max_abs < 1e-12 {
                self.blocks[b].q = [0i8; 32];
                self.scales[b] = 0.0;
                self.sums[b] = 0;
                self.neg8_sums_scaled[b] = 0.0;
                continue;
            }
            let scale = max_abs / 127.0;
            let inv_scale = 127.0 / max_abs;
            self.scales[b] = scale;
            let mut s = 0i32;
            let avail = end.saturating_sub(c_base);
            for i in 0..avail {
                let q = (input[c_base + i] * inv_scale)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
                self.blocks[b].q[i] = q;
                s += q as i32;
            }
            for i in avail..Q4_BLOCK {
                self.blocks[b].q[i] = 0;
            }
            self.sums[b] = s;
            self.neg8_sums_scaled[b] = ((-8 * s) as f32) * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_blocks_avx2(
    input_ptr: *const f32,
    n_blocks: usize,
    blocks: &mut [Q8Block],
    scales: &mut [f32],
    sums: &mut [i32],
    neg8_sums_scaled: &mut [f32],
) {
    let abs_mask = _mm256_set1_ps(-0.0);
    let inv127 = 1.0f32 / 127.0f32;
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for b in 0..n_blocks {
        let p = input_ptr.add(b * 32);
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));

        let a0 = _mm256_andnot_ps(abs_mask, v0);
        let a1 = _mm256_andnot_ps(abs_mask, v1);
        let a2 = _mm256_andnot_ps(abs_mask, v2);
        let a3 = _mm256_andnot_ps(abs_mask, v3);
        let m01 = _mm256_max_ps(a0, a1);
        let m23 = _mm256_max_ps(a2, a3);
        let m = _mm256_max_ps(m01, m23);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
        let max_abs = _mm_cvtss_f32(m32);

        if max_abs < 1e-12 {
            blocks[b].q = [0i8; 32];
            scales[b] = 0.0;
            sums[b] = 0;
            neg8_sums_scaled[b] = 0.0;
            continue;
        }

        let scale = max_abs * inv127;
        let vinv = _mm256_set1_ps(127.0 / max_abs);
        *scales.get_unchecked_mut(b) = scale;

        let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
        let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
        let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
        let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));

        // Pack 4x8 i32 -> 2x16 i16 -> 1x32 i8, fixing cross-lane order via perm_idx
        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let packed_scrambled = _mm256_packs_epi16(p01, p23);
        // After packs_epi32 then packs_epi16 inside 128-bit lanes:
        // lane0 holds bytes: [0..3 (from i0 lo), 4..7 (from i1 lo), 8..11 (from i2 lo), 12..15 (from i3 lo)]?
        // Actually: p01_lo=[i0_lo, i1_lo], p01_hi=[i0_hi, i1_hi]; p23_lo=[i2_lo, i3_lo], p23_hi=[i2_hi, i3_hi]
        // packs_epi16(p01, p23) produces 32-bit words in order: [i0_lo, i1_lo, i2_lo, i3_lo, i0_hi, i1_hi, i2_hi, i3_hi]
        // permutevar8x32 with [0,4,1,5,2,6,3,7] restores [i0_lo, i0_hi, i1_lo, i1_hi, i2_lo, i2_hi, i3_lo, i3_hi]!
        let q_vec = _mm256_permutevar8x32_epi32(packed_scrambled, perm_idx);
        _mm256_storeu_si256(blocks.get_unchecked_mut(b).q.as_mut_ptr() as *mut __m256i, q_vec);

        let sum_i32_vec = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        let s = hsum_i32_8(sum_i32_vec);
        *sums.get_unchecked_mut(b) = s;
        *neg8_sums_scaled.get_unchecked_mut(b) = ((-8 * s) as f32) * scale;
    }
}

pub fn q4_gemv_scalar(w: &PackedQ4Matrix, x: &QuantizedQ8Activations, out: &mut [f32]) {
    assert!(out.len() >= w.rows);
    for r in 0..w.rows {
        let mut acc = 0.0f32;
        for b in 0..w.n_blocks {
            let w_scale = w.scales[r * w.n_blocks + b];
            let x_scale = x.scales[b];
            if w_scale == 0.0 || x_scale == 0.0 {
                continue;
            }
            let bytes = &w.data[(r * w.n_blocks + b) * 16..(r * w.n_blocks + b + 1) * 16];
            let xq = &x.blocks[b].q;
            let mut dot_u = 0i32;
            for j in 0..16 {
                let u0 = (bytes[j] & 0x0F) as i32;
                let u1 = ((bytes[j] >> 4) & 0x0F) as i32;
                dot_u += u0 * (xq[j] as i32) + u1 * (xq[j + 16] as i32);
            }
            let dot_q = dot_u - 8 * x.sums[b];
            acc += (dot_q as f32) * w_scale * x_scale;
        }
        out[r] = acc;
    }
}

unsafe fn q4_gemm_scalar_range_ptr(
    w: &PackedQ4Matrix,
    xs: &[QuantizedQ8Activations],
    row_start: usize,
    row_end: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    let n_blocks = w.n_blocks;
    for r in row_start..row_end {
        for (m, x) in xs.iter().enumerate() {
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let w_scale = w.scales[r * n_blocks + b];
                let x_scale = x.scales[b];
                if w_scale == 0.0 || x_scale == 0.0 {
                    continue;
                }
                let bytes = &w.data[(r * n_blocks + b) * 16..(r * n_blocks + b + 1) * 16];
                let xq = &x.blocks[b].q;
                let mut dot_u = 0i32;
                for j in 0..16 {
                    let u0 = (bytes[j] & 0x0F) as i32;
                    let u1 = ((bytes[j] >> 4) & 0x0F) as i32;
                    dot_u += u0 * (xq[j] as i32) + u1 * (xq[j + 16] as i32);
                }
                let dot_q = dot_u - 8 * x.sums[b];
                acc += (dot_q as f32) * w_scale * x_scale;
            }
            *out_ptr.add(m * out_stride + r) = acc;
        }
    }
}

/// # Safety
/// Caller must ensure `row_start..row_end <= w.rows` and `out_ptr` is disjoint across concurrent writers.
pub unsafe fn q4_gemm_range_ptr(
    w: &PackedQ4Matrix,
    xs: &[QuantizedQ8Activations],
    row_start: usize,
    row_end: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            q4_gemm_avx2_fma_range(w, xs, row_start, row_end, out_ptr, out_stride);
            return;
        }
        if is_x86_feature_detected!("avx2") {
            q4_gemm_avx2_range(w, xs, row_start, row_end, out_ptr, out_stride);
            return;
        }
    }
    q4_gemm_scalar_range_ptr(w, xs, row_start, row_end, out_ptr, out_stride);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_8(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let sum64 = _mm_add_epi32(sum128, _mm_unpackhi_epi64(sum128, sum128));
    let sum32 = _mm_add_epi32(sum64, _mm_shuffle_epi32(sum64, 1));
    _mm_cvtsi128_si32(sum32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_f32_8(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let hi64 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, hi64))
}

/// High-throughput 4-row blocked AVX2 + FMA Q4_0 kernel:
/// - Eliminates `hsum_i32_8` from inner block loop (single `hsum_f32_8` per row!).
/// - Reuses `x_vec` and `x_scale` across 4 rows in registers (4x fewer L1 activation loads).
/// - Runs 4 independent FMA accumulator chains + software prefetch to saturate DDR5 bandwidth.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_gemm_avx2_fma_range(
    w: &PackedQ4Matrix,
    xs: &[QuantizedQ8Activations],
    row_start: usize,
    row_end: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    let m_total = xs.len();
    if m_total == 0 {
        return;
    }
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let n_blocks = w.n_blocks;
    let row_bytes = n_blocks * Q4_BYTES_PER_BLOCK;

    if m_total == 1 {
        let x = &xs[0];
        let x_ptr = x.blocks.as_ptr();
        let xs_ptr = x.scales.as_ptr();
        let xneg_ptr = x.neg8_sums_scaled.as_ptr();

        let mut r = row_start;
        while r + 4 <= row_end {
            let p0 = w.data.as_ptr().add(r * row_bytes);
            let p1 = p0.add(row_bytes);
            let p2 = p1.add(row_bytes);
            let p3 = p2.add(row_bytes);

            let s0 = w.scales.as_ptr().add(r * n_blocks);
            let s1 = s0.add(n_blocks);
            let s2 = s1.add(n_blocks);
            let s3 = s2.add(n_blocks);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut bias0 = 0.0f32;
            let mut bias1 = 0.0f32;
            let mut bias2 = 0.0f32;
            let mut bias3 = 0.0f32;

            for b in 0..n_blocks {
                let x_scale = *xs_ptr.add(b);
                if x_scale == 0.0 {
                    continue;
                }
                if b + 4 < n_blocks {
                    let off = (b + 4) * 16;
                    _mm_prefetch(p0.add(off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p1.add(off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p2.add(off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p3.add(off) as *const i8, _MM_HINT_T0);
                }

                let x_vec = _mm256_loadu_si256((*x_ptr.add(b)).q.as_ptr() as *const __m256i);
                let x_neg = *xneg_ptr.add(b);

                let q0 = _mm_loadu_si128(p0.add(b * 16) as *const __m128i);
                let q1 = _mm_loadu_si128(p1.add(b * 16) as *const __m128i);
                let q2 = _mm_loadu_si128(p2.add(b * 16) as *const __m128i);
                let q3 = _mm_loadu_si128(p3.add(b * 16) as *const __m128i);

                let u0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q0, 4), mask_0f),
                    _mm_and_si128(q0, mask_0f),
                );
                let u1 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q1, 4), mask_0f),
                    _mm_and_si128(q1, mask_0f),
                );
                let u2 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q2, 4), mask_0f),
                    _mm_and_si128(q2, mask_0f),
                );
                let u3 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q3, 4), mask_0f),
                    _mm_and_si128(q3, mask_0f),
                );

                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x_vec), ones16);
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x_vec), ones16);
                let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, x_vec), ones16);
                let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, x_vec), ones16);

                let ws0 = *s0.add(b);
                let ws1 = *s1.add(b);
                let ws2 = *s2.add(b);
                let ws3 = *s3.add(b);

                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws0 * x_scale), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws1 * x_scale), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(ws2 * x_scale), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(ws3 * x_scale), acc3);

                bias0 += ws0 * x_neg;
                bias1 += ws1 * x_neg;
                bias2 += ws2 * x_neg;
                bias3 += ws3 * x_neg;
            }

            *out_ptr.add(r) = hsum_f32_8(acc0) + bias0;
            *out_ptr.add(r + 1) = hsum_f32_8(acc1) + bias1;
            *out_ptr.add(r + 2) = hsum_f32_8(acc2) + bias2;
            *out_ptr.add(r + 3) = hsum_f32_8(acc3) + bias3;
            r += 4;
        }

        while r < row_end {
            let p0 = w.data.as_ptr().add(r * row_bytes);
            let s0 = w.scales.as_ptr().add(r * n_blocks);
            let mut acc = _mm256_setzero_ps();
            let mut bias = 0.0f32;
            for b in 0..n_blocks {
                let x_scale = *xs_ptr.add(b);
                if x_scale == 0.0 {
                    continue;
                }
                let q0 = _mm_loadu_si128(p0.add(b * 16) as *const __m128i);
                let u0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q0, 4), mask_0f),
                    _mm_and_si128(q0, mask_0f),
                );
                let x_vec = _mm256_loadu_si256((*x_ptr.add(b)).q.as_ptr() as *const __m256i);
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x_vec), ones16);
                let ws = *s0.add(b);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws * x_scale), acc);
                bias += ws * (*xneg_ptr.add(b));
            }
            *out_ptr.add(r) = hsum_f32_8(acc) + bias;
            r += 1;
        }
        return;
    }

    // Multi-token FMA path (reads each weight block once across M tokens without inner hsum!).
    let mut accs = [_mm256_setzero_ps(); 16];
    let mut biases = [0.0f32; 16];
    debug_assert!(m_total <= 16);
    for r in row_start..row_end {
        let w_row_ptr = w.data.as_ptr().add(r * row_bytes);
        let w_scale_ptr = w.scales.as_ptr().add(r * n_blocks);
        for m in 0..m_total {
            accs[m] = _mm256_setzero_ps();
            biases[m] = 0.0;
        }
        for b in 0..n_blocks {
            let w_scale = *w_scale_ptr.add(b);
            if w_scale == 0.0 {
                continue;
            }
            let packed16 = _mm_loadu_si128(w_row_ptr.add(b * 16) as *const __m128i);
            let lo16 = _mm_and_si128(packed16, mask_0f);
            let hi16 = _mm_and_si128(_mm_srli_epi16(packed16, 4), mask_0f);
            let u_vec = _mm256_set_m128i(hi16, lo16);
            for m in 0..m_total {
                let x = &xs[m];
                let x_scale = x.scales[b];
                if x_scale == 0.0 {
                    continue;
                }
                let x_vec = _mm256_loadu_si256(x.blocks[b].q.as_ptr() as *const __m256i);
                let sum32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u_vec, x_vec), ones16);
                let sc = _mm256_set1_ps(w_scale * x_scale);
                accs[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum32), sc, accs[m]);
                biases[m] += w_scale * x.neg8_sums_scaled[b];
            }
        }
        for m in 0..m_total {
            *out_ptr.add(m * out_stride + r) = hsum_f32_8(accs[m]) + biases[m];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_gemm_avx2_range(
    w: &PackedQ4Matrix,
    xs: &[QuantizedQ8Activations],
    row_start: usize,
    row_end: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    let m_total = xs.len();
    if m_total == 0 {
        return;
    }
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let n_blocks = w.n_blocks;

    for r in row_start..row_end {
        let w_row_ptr = w.data.as_ptr().add(r * n_blocks * Q4_BYTES_PER_BLOCK);
        let w_scale_ptr = w.scales.as_ptr().add(r * n_blocks);

        // Fast path M=1
        if m_total == 1 {
            let x = &xs[0];
            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let packed16 = _mm_loadu_si128(w_row_ptr.add(b * 16) as *const __m128i);
                let lo16 = _mm_and_si128(packed16, mask_0f);
                let hi16 = _mm_and_si128(_mm_srli_epi16(packed16, 4), mask_0f);
                let u_vec = _mm256_set_m128i(hi16, lo16);
                let x_vec = _mm256_loadu_si256(x.blocks[b].q.as_ptr() as *const __m256i);

                let prod16 = _mm256_maddubs_epi16(u_vec, x_vec);
                let sum32 = _mm256_madd_epi16(prod16, ones16);
                let dot_u = hsum_i32_8(sum32);
                let dot_q = dot_u - 8 * x.sums[b];
                acc += (dot_q as f32) * (*w_scale_ptr.add(b)) * x.scales[b];
            }
            *out_ptr.add(r) = acc;
        } else {
            // Multi-token: read each weight block once across all `M` tokens.
            let mut accs = [0.0f32; 16];
            debug_assert!(m_total <= 16);
            for b in 0..n_blocks {
                let w_scale = *w_scale_ptr.add(b);
                let packed16 = _mm_loadu_si128(w_row_ptr.add(b * 16) as *const __m128i);
                let lo16 = _mm_and_si128(packed16, mask_0f);
                let hi16 = _mm_and_si128(_mm_srli_epi16(packed16, 4), mask_0f);
                let u_vec = _mm256_set_m128i(hi16, lo16);

                for m in 0..m_total {
                    let x = &xs[m];
                    let x_vec = _mm256_loadu_si256(x.blocks[b].q.as_ptr() as *const __m256i);
                    let prod16 = _mm256_maddubs_epi16(u_vec, x_vec);
                    let sum32 = _mm256_madd_epi16(prod16, ones16);
                    let dot_u = hsum_i32_8(sum32);
                    let dot_q = dot_u - 8 * x.sums[b];
                    accs[m] += (dot_q as f32) * w_scale * x.scales[b];
                }
            }
            for m in 0..m_total {
                *out_ptr.add(m * out_stride + r) = accs[m];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4_avx2_matches_scalar_m1_and_m8() {
        let rows = 67;
        let cols = 300;
        let mut w_raw = vec![0.0f32; rows * cols];
        let mut s = 12345u64;
        for v in w_raw.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((s >> 48) as i16) as f32) / 32768.0;
        }
        let w = PackedQ4Matrix::from_f32(&w_raw, rows, cols);

        let mut xs = Vec::new();
        for m in 0..8 {
            let mut x_raw = vec![0.0f32; cols];
            for (i, v) in x_raw.iter_mut().enumerate() {
                *v = ((i as f32 * 0.13 + m as f32).sin()) * 2.0;
            }
            xs.push(QuantizedQ8Activations::from_f32(&x_raw, w.padded_cols));
        }

        let mut expected = vec![0.0f32; rows];
        let mut actual_m1 = vec![0.0f32; rows];
        q4_gemv_scalar(&w, &xs[0], &mut expected);
        unsafe {
            q4_gemm_range_ptr(&w, &xs[..1], 0, rows, actual_m1.as_mut_ptr(), rows);
        }
        for i in 0..rows {
            assert!((actual_m1[i] - expected[i]).abs() < 1e-3);
        }

        let mut actual_m8 = vec![0.0f32; 8 * rows];
        unsafe {
            q4_gemm_range_ptr(&w, &xs, 0, rows, actual_m8.as_mut_ptr(), rows);
        }
        for m in 0..8 {
            q4_gemv_scalar(&w, &xs[m], &mut expected);
            for i in 0..rows {
                assert!((actual_m8[m * rows + i] - expected[i]).abs() < 1e-3);
            }
        }
    }
}
