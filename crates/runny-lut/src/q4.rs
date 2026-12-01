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

    pub fn dequantize_row(&self, row: usize, output: &mut [f32]) {
        assert!(row < self.rows);
        assert_eq!(output.len(), self.cols);
        let first_block = row * self.n_blocks;
        for (column, value) in output.iter_mut().enumerate() {
            let block = first_block + column / Q4_BLOCK;
            let nibble = column % Q4_BLOCK;
            let byte = self.data[block * Q4_BYTES_PER_BLOCK + nibble % Q4_BYTES_PER_BLOCK];
            let shift = 4 * (nibble / Q4_BYTES_PER_BLOCK);
            let quantized = ((byte >> shift) & 0x0f) as f32 - 8.0;
            *value = quantized * self.scales[block];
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

pub struct QuantizedQ8Activations {
    pub n_blocks: usize,
    pub blocks: Vec<Q8Block>,
    pub scales: Vec<f32>,
    pub sums: Vec<i32>,
}

impl QuantizedQ8Activations {
    pub fn from_f32(input: &[f32], padded_cols: usize) -> Self {
        assert!(padded_cols % Q4_BLOCK == 0);
        let n_blocks = padded_cols / Q4_BLOCK;
        let mut blocks = vec![Q8Block { q: [0i8; 32] }; n_blocks];
        let mut scales = vec![0.0f32; n_blocks];
        let mut sums = vec![0i32; n_blocks];

        for b in 0..n_blocks {
            let c_base = b * Q4_BLOCK;
            let mut max_abs = 0.0f32;
            for i in 0..Q4_BLOCK {
                let c = c_base + i;
                if c < input.len() {
                    let a = input[c].abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
            if max_abs < 1e-12 {
                continue;
            }
            let scale = max_abs / 127.0;
            let inv_scale = 127.0 / max_abs;
            scales[b] = scale;
            let mut s = 0i32;
            for i in 0..Q4_BLOCK {
                let c = c_base + i;
                let q = if c < input.len() {
                    (input[c] * inv_scale).round().clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                blocks[b].q[i] = q;
                s += q as i32;
            }
            sums[b] = s;
        }

        Self {
            n_blocks,
            blocks,
            scales,
            sums,
        }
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
        if is_x86_feature_detected!("avx2") {
            q4_gemm_avx2_range(w, xs, row_start, row_end, out_ptr, out_stride);
            return;
        }
    }
    let _ = (w, xs, row_start, row_end, out_ptr, out_stride);
    panic!("AVX2 is required");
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
    fn dequantizes_embedding_row_with_signed_scales() {
        let matrix = PackedQ4Matrix::from_packed_parts(
            2,
            34,
            vec![0xA7; 64],
            vec![-0.5, 2.0, 4.0, 1.0],
        );
        let mut row = [0.0; 34];
        matrix.dequantize_row(0, &mut row);
        assert_eq!(&row[..16], &[0.5; 16]);
        assert_eq!(&row[16..32], &[-1.0; 16]);
        assert_eq!(&row[32..], &[-2.0; 2]);
        matrix.dequantize_row(1, &mut row);
        assert_eq!(&row[..16], &[-4.0; 16]);
        assert_eq!(&row[16..32], &[8.0; 16]);
        assert_eq!(&row[32..], &[-1.0; 2]);
    }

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
