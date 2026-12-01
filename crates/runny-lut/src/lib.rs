//! RUNNY 1.58-bit (`{-1, 0, +1}`) multiplication-free AVX2 `VPSHUFB` LUT kernels.
//!
//! Layout:
//! - Weights are packed 4 weights per byte (2 bits/weight via pair-base-3 encoding:
//!   each pair `(w0, w1) in {-1, 0, +1}^2` maps to `idx = (w0 + 1) * 3 + (w1 + 1) in 0..=8`).
//! - Activations are quantized to 7-bit signed integers `[-63, +63]` (or 6-bit `[-31, +31]`
//!   in fast `i6` mode), guaranteeing zero `i8` LUT overflow.
//! - Matrix `W[N, K]` is tiled into `N_TILE = 16` rows x `K_TILE = 8` cols (32 bytes per tile):
//!   - bytes `0..15`:  rows `0..15`, low nibble = `(k0, k1)`, high nibble = `(k2, k3)`
//!   - bytes `16..31`: rows `0..15`, low nibble = `(k4, k5)`, high nibble = `(k6, k7)`

pub mod q4;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const N_TILE: usize = 16;
pub const K_TILE: usize = 8;
pub const BYTES_PER_TILE: usize = 32;
/// Flush `i16` accumulators to `i32` every `FLUSH_KTILES` (64 * 8 = 512 weights).
/// Max partial sum per tile = 4 pairs * 126 = 504; 64 * 504 = 32,256 <= 32,767 (`i16::MAX`).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const FLUSH_KTILES: usize = 64;

#[inline(always)]
pub fn encode_pair(w0: i8, w1: i8) -> u8 {
    debug_assert!((-1..=1).contains(&w0) && (-1..=1).contains(&w1));
    ((w0 + 1) * 3 + (w1 + 1)) as u8
}

#[inline(always)]
pub fn decode_pair(idx: u8) -> (i8, i8) {
    debug_assert!(idx < 9);
    let w0 = (idx / 3) as i8 - 1;
    let w1 = (idx % 3) as i8 - 1;
    (w0, w1)
}

/// 64-byte aligned buffer for cache-line and AVX2-aligned tensor storage.
#[repr(align(64))]
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct Align64([u8; 64]);

#[derive(Clone, Debug)]
pub struct PackedTernaryMatrix {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub padded_cols: usize,
    pub k_tiles: usize,
    pub n_tiles: usize,
    blocks: Vec<Align64>,
    pub byte_len: usize,
}

impl PackedTernaryMatrix {
    /// Packs row-major ternary weights `w[row * cols + col] in {-1, 0, +1}`.
    pub fn from_ternary(w: &[i8], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        let padded_rows = rows.div_ceil(N_TILE) * N_TILE;
        let padded_cols = cols.div_ceil(K_TILE) * K_TILE;
        let n_tiles = padded_rows / N_TILE;
        let k_tiles = padded_cols / K_TILE;
        let byte_len = n_tiles * k_tiles * BYTES_PER_TILE;
        let num_align64 = byte_len.div_ceil(64);
        let mut blocks = vec![Align64([0u8; 64]); num_align64];
        let raw = Self::blocks_as_mut_bytes(&mut blocks);

        for nt in 0..n_tiles {
            for kt in 0..k_tiles {
                let tile_base = (nt * k_tiles + kt) * BYTES_PER_TILE;
                let k_base = kt * K_TILE;
                for r in 0..N_TILE {
                    let row = nt * N_TILE + r;
                    let get_w = |c: usize| -> i8 {
                        if row < rows && c < cols {
                            w[row * cols + c]
                        } else {
                            0
                        }
                    };
                    let p0 = encode_pair(get_w(k_base), get_w(k_base + 1));
                    let p1 = encode_pair(get_w(k_base + 2), get_w(k_base + 3));
                    let p2 = encode_pair(get_w(k_base + 4), get_w(k_base + 5));
                    let p3 = encode_pair(get_w(k_base + 6), get_w(k_base + 7));
                    raw[tile_base + r] = p0 | (p1 << 4);
                    raw[tile_base + 16 + r] = p2 | (p3 << 4);
                }
            }
        }

        Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            k_tiles,
            n_tiles,
            blocks,
            byte_len,
        }
    }

    /// Directly generates a deterministic packed ternary matrix without an intermediate `i8` buffer.
    pub fn from_seed(rows: usize, cols: usize, seed: u64) -> Self {
        let padded_rows = rows.div_ceil(N_TILE) * N_TILE;
        let padded_cols = cols.div_ceil(K_TILE) * K_TILE;
        let n_tiles = padded_rows / N_TILE;
        let k_tiles = padded_cols / K_TILE;
        let byte_len = n_tiles * k_tiles * BYTES_PER_TILE;
        let num_align64 = byte_len.div_ceil(64);
        let mut blocks = vec![Align64([0u8; 64]); num_align64];
        let raw = Self::blocks_as_mut_bytes(&mut blocks);

        let mut valid_bytes = [0u8; 81];
        for a in 0..9u8 {
            for b in 0..9u8 {
                valid_bytes[(a * 9 + b) as usize] = a | (b << 4);
            }
        }

        let mut s = seed ^ ((rows as u64) << 32) ^ (cols as u64);
        for chunk in raw[..byte_len].chunks_exact_mut(8) {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut x = s;
            for byte in chunk.iter_mut() {
                *byte = valid_bytes[(x as usize) % 81];
                x = x.rotate_right(7) ^ 0x9E3779B97F4A7C15;
            }
        }
        let rem = byte_len % 8;
        if rem != 0 {
            let start = byte_len - rem;
            for byte in raw[start..byte_len].iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = valid_bytes[((s >> 32) as usize) % 81];
            }
        }

        Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            k_tiles,
            n_tiles,
            blocks,
            byte_len,
        }
    }

    #[inline(always)]
    fn blocks_as_mut_bytes(blocks: &mut [Align64]) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, blocks.len() * 64) }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr() as *const u8, self.byte_len) }
    }

    #[inline(always)]
    pub fn tile_ptr(&self, n_tile: usize, k_tile: usize) -> *const u8 {
        let offset = (n_tile * self.k_tiles + k_tile) * BYTES_PER_TILE;
        unsafe { (self.blocks.as_ptr() as *const u8).add(offset) }
    }

    /// Wraps pre-packed `N_TILE=16 x K_TILE=8` ternary bytes loaded directly from an `.rny` file.
    pub fn from_packed_bytes(rows: usize, cols: usize, bytes: &[u8]) -> Self {
        let padded_rows = rows.div_ceil(N_TILE) * N_TILE;
        let padded_cols = cols.div_ceil(K_TILE) * K_TILE;
        let n_tiles = padded_rows / N_TILE;
        let k_tiles = padded_cols / K_TILE;
        let byte_len = n_tiles * k_tiles * BYTES_PER_TILE;
        assert_eq!(
            bytes.len(),
            byte_len,
            "packed byte length mismatch for {}x{} (expected {}, got {})",
            rows,
            cols,
            byte_len,
            bytes.len()
        );
        let num_align64 = byte_len.div_ceil(64);
        let mut blocks = vec![Align64([0u8; 64]); num_align64];
        let raw = Self::blocks_as_mut_bytes(&mut blocks);
        raw[..byte_len].copy_from_slice(bytes);
        Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            k_tiles,
            n_tiles,
            blocks,
            byte_len,
        }
    }
}

/// Quantizes `f32` activations into 7-bit signed `[-63, +63]` and returns the dequantization scale.
pub fn quantize_activations_7bit(input: &[f32], output: &mut [i8]) -> f32 {
    assert_eq!(input.len(), output.len());
    let mut max_abs = 0.0f32;
    for &v in input {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        output.fill(0);
        return 0.0;
    }
    let scale = max_abs / 63.0;
    let inv_scale = 63.0 / max_abs;
    for (dst, &src) in output.iter_mut().zip(input.iter()) {
        *dst = (src * inv_scale).round().clamp(-63.0, 63.0) as i8;
    }
    scale
}

/// Quantizes `f32` activations into 6-bit signed `[-31, +31]` so `v_lo + v_hi in [-124, +124]`
/// accumulates directly in `i8` before widening to `i16` (50% fewer widening instructions).
pub fn quantize_activations_6bit(input: &[f32], output: &mut [i8]) -> f32 {
    assert_eq!(input.len(), output.len());
    let mut max_abs = 0.0f32;
    for &v in input {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        output.fill(0);
        return 0.0;
    }
    let scale = max_abs / 31.0;
    let inv_scale = 31.0 / max_abs;
    for (dst, &src) in output.iter_mut().zip(input.iter()) {
        *dst = (src * inv_scale).round().clamp(-31.0, 31.0) as i8;
    }
    scale
}

#[repr(align(32))]
#[derive(Clone, Copy, Debug)]
pub struct Align32([i8; 32]);

pub struct ActivationLut {
    pub k_tiles: usize,
    pub lut_lo: Vec<Align32>,
    pub lut_hi: Vec<Align32>,
}

#[inline(always)]
fn build_pair_lut_16(x0: i8, x1: i8) -> [i8; 16] {
    let a = x0 as i16;
    let b = x1 as i16;
    debug_assert!(a.abs() <= 63 && b.abs() <= 63);
    [
        (-a - b) as i8,
        (-a) as i8,
        (-a + b) as i8,
        (-b) as i8,
        0,
        b as i8,
        (a - b) as i8,
        a as i8,
        (a + b) as i8,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
}

impl ActivationLut {
    pub fn from_i7(x: &[i8], padded_cols: usize) -> Self {
        assert!(padded_cols % K_TILE == 0);
        let k_tiles = padded_cols / K_TILE;
        let mut lut_lo = vec![Align32([0i8; 32]); k_tiles];
        let mut lut_hi = vec![Align32([0i8; 32]); k_tiles];

        for kt in 0..k_tiles {
            let base = kt * K_TILE;
            let get_x = |idx: usize| -> i8 {
                if idx < x.len() {
                    x[idx].clamp(-63, 63)
                } else {
                    0
                }
            };
            let p0 = build_pair_lut_16(get_x(base), get_x(base + 1));
            let p1 = build_pair_lut_16(get_x(base + 2), get_x(base + 3));
            let p2 = build_pair_lut_16(get_x(base + 4), get_x(base + 5));
            let p3 = build_pair_lut_16(get_x(base + 6), get_x(base + 7));

            lut_lo[kt].0[..16].copy_from_slice(&p0);
            lut_lo[kt].0[16..32].copy_from_slice(&p2);
            lut_hi[kt].0[..16].copy_from_slice(&p1);
            lut_hi[kt].0[16..32].copy_from_slice(&p3);
        }

        Self {
            k_tiles,
            lut_lo,
            lut_hi,
        }
    }
}

/// Exact scalar reference GEMV (`y = W * x`).
pub fn gemv_m1_scalar(w: &PackedTernaryMatrix, x: &[i8], out: &mut [i32]) {
    assert!(out.len() >= w.rows);
    out[..w.rows].fill(0);
    let raw = w.as_bytes();
    for nt in 0..w.n_tiles {
        for kt in 0..w.k_tiles {
            let tile_base = (nt * w.k_tiles + kt) * BYTES_PER_TILE;
            let k_base = kt * K_TILE;
            for r in 0..N_TILE {
                let row = nt * N_TILE + r;
                if row >= w.rows {
                    continue;
                }
                let b0 = raw[tile_base + r];
                let b1 = raw[tile_base + 16 + r];
                let (w0, w1) = decode_pair(b0 & 0x0F);
                let (w2, w3) = decode_pair((b0 >> 4) & 0x0F);
                let (w4, w5) = decode_pair(b1 & 0x0F);
                let (w6, w7) = decode_pair((b1 >> 4) & 0x0F);

                let get_x = |c: usize| -> i32 {
                    if c < x.len() {
                        x[c] as i32
                    } else {
                        0
                    }
                };
                let acc = w0 as i32 * get_x(k_base)
                    + w1 as i32 * get_x(k_base + 1)
                    + w2 as i32 * get_x(k_base + 2)
                    + w3 as i32 * get_x(k_base + 3)
                    + w4 as i32 * get_x(k_base + 4)
                    + w5 as i32 * get_x(k_base + 5)
                    + w6 as i32 * get_x(k_base + 6)
                    + w7 as i32 * get_x(k_base + 7);
                out[row] += acc;
            }
        }
    }
}

pub fn gemv_m1_range(
    w: &PackedTernaryMatrix,
    lut: &ActivationLut,
    nt_start: usize,
    nt_end: usize,
    out: &mut [i32],
    non_temporal_prefetch: bool,
) {
    assert!(out.len() >= w.rows);
    unsafe {
        gemv_m1_range_ptr(w, lut, nt_start, nt_end, out.as_mut_ptr(), non_temporal_prefetch);
    }
}

/// Exact scalar LUT fallback for ARM64 and non-AVX2 x86_64 Linux/macOS targets.
unsafe fn gemv_m1_lut_scalar_range_ptr(
    w: &PackedTernaryMatrix,
    lut: &ActivationLut,
    nt_start: usize,
    nt_end: usize,
    out_ptr: *mut i32,
) {
    let l_lo = &lut.lut_lo;
    let l_hi = &lut.lut_hi;
    for nt in nt_start..nt_end {
        let row_base = nt * N_TILE;
        let rem_rows = w.rows.saturating_sub(row_base).min(N_TILE);
        let mut acc = [0i32; N_TILE];
        for kt in 0..w.k_tiles {
            let wp = w.tile_ptr(nt, kt);
            let lo = &l_lo[kt].0;
            let hi = &l_hi[kt].0;
            for r in 0..rem_rows {
                let b0 = *wp.add(r);
                let b1 = *wp.add(16 + r);
                acc[r] += lo[(b0 & 0x0F) as usize] as i32
                    + hi[((b0 >> 4) & 0x0F) as usize] as i32
                    + lo[16 + (b1 & 0x0F) as usize] as i32
                    + hi[16 + ((b1 >> 4) & 0x0F) as usize] as i32;
            }
        }
        for r in 0..rem_rows {
            *out_ptr.add(row_base + r) = acc[r];
        }
    }
}

/// Exact scalar multi-token LUT fallback for ARM64 and non-AVX2 targets.
unsafe fn gemm_multi_token_lut_scalar_range_ptr(
    w: &PackedTernaryMatrix,
    luts: &[ActivationLut],
    nt_start: usize,
    nt_end: usize,
    out_ptr: *mut i32,
    out_stride: usize,
) {
    for (m, lut) in luts.iter().enumerate() {
        gemv_m1_lut_scalar_range_ptr(w, lut, nt_start, nt_end, out_ptr.add(m * out_stride));
    }
}

/// # Safety
/// Caller must guarantee `[nt_start * N_TILE .. min(nt_end * N_TILE, w.rows)]` in `out_ptr`
/// is valid and disjoint from concurrent writers.
pub unsafe fn gemv_m1_range_ptr(
    w: &PackedTernaryMatrix,
    lut: &ActivationLut,
    nt_start: usize,
    nt_end: usize,
    out_ptr: *mut i32,
    non_temporal_prefetch: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            gemv_m1_avx2_range(w, lut, nt_start, nt_end, out_ptr, non_temporal_prefetch);
            return;
        }
    }
    let _ = non_temporal_prefetch;
    gemv_m1_lut_scalar_range_ptr(w, lut, nt_start, nt_end, out_ptr);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemv_m1_avx2_range(
    w: &PackedTernaryMatrix,
    lut: &ActivationLut,
    nt_start: usize,
    nt_end: usize,
    out_ptr: *mut i32,
    non_temporal_prefetch: bool,
) {
    assert_eq!(w.k_tiles, lut.k_tiles);
    let mask_0f = _mm256_set1_epi8(0x0F);

    for nt in nt_start..nt_end {
        let mut acc32_lo = _mm256_setzero_si256();
        let mut acc32_hi = _mm256_setzero_si256();

        let mut kt = 0usize;
        while kt < w.k_tiles {
            let block_end = (kt + FLUSH_KTILES).min(w.k_tiles);
            let mut acc16 = _mm256_setzero_si256();

            while kt < block_end {
                let w_ptr = w.tile_ptr(nt, kt);
                if non_temporal_prefetch && kt + 4 < block_end {
                    _mm_prefetch::<_MM_HINT_NTA>(w.tile_ptr(nt, kt + 4) as *const i8);
                }

                let w_vec = _mm256_loadu_si256(w_ptr as *const __m256i);
                let lo_idx = _mm256_and_si256(w_vec, mask_0f);
                let hi_idx = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);

                let l_lo = _mm256_loadu_si256(lut.lut_lo.as_ptr().add(kt) as *const __m256i);
                let l_hi = _mm256_loadu_si256(lut.lut_hi.as_ptr().add(kt) as *const __m256i);

                let v_lo = _mm256_shuffle_epi8(l_lo, lo_idx);
                let v_hi = _mm256_shuffle_epi8(l_hi, hi_idx);

                let lo_0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v_lo));
                let lo_1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(v_lo));
                let hi_0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v_hi));
                let hi_1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(v_hi));

                let sum_lo = _mm256_add_epi16(lo_0, lo_1);
                let sum_hi = _mm256_add_epi16(hi_0, hi_1);
                acc16 = _mm256_add_epi16(acc16, _mm256_add_epi16(sum_lo, sum_hi));

                kt += 1;
            }

            let ext_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16));
            let ext_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16));
            acc32_lo = _mm256_add_epi32(acc32_lo, ext_lo);
            acc32_hi = _mm256_add_epi32(acc32_hi, ext_hi);
        }

        let row_base = nt * N_TILE;
        if row_base + N_TILE <= w.rows {
            let dst = out_ptr.add(row_base);
            _mm256_storeu_si256(dst as *mut __m256i, acc32_lo);
            _mm256_storeu_si256(dst.add(8) as *mut __m256i, acc32_hi);
        } else {
            let mut tmp = [0i32; 16];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc32_lo);
            _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, acc32_hi);
            let rem = w.rows.saturating_sub(row_base);
            for i in 0..rem {
                *out_ptr.add(row_base + i) = tmp[i];
            }
        }
    }
}

pub fn gemm_multi_token_range(
    w: &PackedTernaryMatrix,
    luts: &[ActivationLut],
    nt_start: usize,
    nt_end: usize,
    out: &mut [i32],
    out_stride: usize,
    non_temporal_prefetch: bool,
) {
    assert!(out.len() >= luts.len() * out_stride);
    unsafe {
        gemm_multi_token_range_ptr(
            w,
            luts,
            nt_start,
            nt_end,
            out.as_mut_ptr(),
            out_stride,
            non_temporal_prefetch,
        );
    }
}

/// # Safety
/// Caller must guarantee disjoint row-range writes for `[nt_start * N_TILE .. min(nt_end * N_TILE, w.rows)]`.
pub unsafe fn gemm_multi_token_range_ptr(
    w: &PackedTernaryMatrix,
    luts: &[ActivationLut],
    nt_start: usize,
    nt_end: usize,
    out_ptr: *mut i32,
    out_stride: usize,
    non_temporal_prefetch: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            gemm_multi_token_avx2_range(
                w,
                luts,
                nt_start,
                nt_end,
                out_ptr,
                out_stride,
                non_temporal_prefetch,
            );
            return;
        }
    }
    let _ = non_temporal_prefetch;
    gemm_multi_token_lut_scalar_range_ptr(w, luts, nt_start, nt_end, out_ptr, out_stride);
}

/// Fast 6-bit (`x in [-31, +31]`) multi-token kernel: adds `v_lo + v_hi` in `i8` before widening to `i16`.
///
/// # Safety
/// All values in `luts` must be built from `i8` inputs in `[-31, +31]`, and `out_ptr` must be valid
/// and disjoint across concurrent threads for `[nt_start * N_TILE .. min(nt_end * N_TILE, w.rows)]`.
pub unsafe fn gemm_multi_token_i6_range_ptr(
    w: &PackedTernaryMatrix,
    luts: &[ActivationLut],
    nt_start: usize,
    nt_end: usize,
    out_ptr: *mut i32,
    out_stride: usize,
    non_temporal_prefetch: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            gemm_multi_token_i6_avx2_range(
                w,
                luts,
                nt_start,
                nt_end,
                out_ptr,
                out_stride,
                non_temporal_prefetch,
            );
            return;
        }
    }
    let _ = non_temporal_prefetch;
    gemm_multi_token_lut_scalar_range_ptr(w, luts, nt_start, nt_end, out_ptr, out_stride);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_multi_token_avx2_range(
    w: &PackedTernaryMatrix,
    luts: &[ActivationLut],
    nt_start: usize,
    nt_end: usize,
    out_ptr: *mut i32,
    out_stride: usize,
    non_temporal_prefetch: bool,
) {
    let m_total = luts.len();
    if m_total == 0 {
        return;
    }
    let mask_0f = _mm256_set1_epi8(0x0F);

    let row_start = nt_start * N_TILE;
    let row_end = (nt_end * N_TILE).min(w.rows);
    for m in 0..m_total {
        std::ptr::write_bytes(out_ptr.add(m * out_stride + row_start), 0, row_end - row_start);
    }

    for nt in nt_start..nt_end {
        let mut kt_block = 0usize;
        while kt_block < w.k_tiles {
            let block_end = (kt_block + FLUSH_KTILES).min(w.k_tiles);

            let mut m = 0usize;
            while m + 4 <= m_total {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut acc2 = _mm256_setzero_si256();
                let mut acc3 = _mm256_setzero_si256();

                let lut0_lo = luts[m].lut_lo.as_ptr();
                let lut0_hi = luts[m].lut_hi.as_ptr();
                let lut1_lo = luts[m + 1].lut_lo.as_ptr();
                let lut1_hi = luts[m + 1].lut_hi.as_ptr();
                let lut2_lo = luts[m + 2].lut_lo.as_ptr();
                let lut2_hi = luts[m + 2].lut_hi.as_ptr();
                let lut3_lo = luts[m + 3].lut_lo.as_ptr();
                let lut3_hi = luts[m + 3].lut_hi.as_ptr();

                for kt in kt_block..block_end {
                    let w_ptr = w.tile_ptr(nt, kt);
                    if m == 0 && non_temporal_prefetch && kt + 4 < block_end {
                        _mm_prefetch::<_MM_HINT_NTA>(w.tile_ptr(nt, kt + 4) as *const i8);
                    }
                    let w_vec = _mm256_loadu_si256(w_ptr as *const __m256i);
                    let lo_idx = _mm256_and_si256(w_vec, mask_0f);
                    let hi_idx = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);

                    macro_rules! accum_tok {
                        ($acc:expr, $llo:expr, $lhi:expr) => {{
                            let l0 = _mm256_loadu_si256($llo.add(kt) as *const __m256i);
                            let l1 = _mm256_loadu_si256($lhi.add(kt) as *const __m256i);
                            let v0 = _mm256_shuffle_epi8(l0, lo_idx);
                            let v1 = _mm256_shuffle_epi8(l1, hi_idx);
                            let a0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0));
                            let a1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(v0));
                            let b0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1));
                            let b1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(v1));
                            $acc = _mm256_add_epi16(
                                $acc,
                                _mm256_add_epi16(_mm256_add_epi16(a0, a1), _mm256_add_epi16(b0, b1)),
                            );
                        }};
                    }

                    accum_tok!(acc0, lut0_lo, lut0_hi);
                    accum_tok!(acc1, lut1_lo, lut1_hi);
                    accum_tok!(acc2, lut2_lo, lut2_hi);
                    accum_tok!(acc3, lut3_lo, lut3_hi);
                }

                flush_i16_add_to_i32(acc0, nt, w.rows, out_ptr.add(m * out_stride));
                flush_i16_add_to_i32(acc1, nt, w.rows, out_ptr.add((m + 1) * out_stride));
                flush_i16_add_to_i32(acc2, nt, w.rows, out_ptr.add((m + 2) * out_stride));
                flush_i16_add_to_i32(acc3, nt, w.rows, out_ptr.add((m + 3) * out_stride));
                m += 4;
            }

            while m < m_total {
                let mut acc = _mm256_setzero_si256();
                let l_lo_ptr = luts[m].lut_lo.as_ptr();
                let l_hi_ptr = luts[m].lut_hi.as_ptr();
                for kt in kt_block..block_end {
                    let w_vec = _mm256_loadu_si256(w.tile_ptr(nt, kt) as *const __m256i);
                    let lo_idx = _mm256_and_si256(w_vec, mask_0f);
                    let hi_idx = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);
                    let l0 = _mm256_loadu_si256(l_lo_ptr.add(kt) as *const __m256i);
                    let l1 = _mm256_loadu_si256(l_hi_ptr.add(kt) as *const __m256i);
                    let v0 = _mm256_shuffle_epi8(l0, lo_idx);
                    let v1 = _mm256_shuffle_epi8(l1, hi_idx);
                    let a0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0));
                    let a1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(v0));
                    let b0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1));
                    let b1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(v1));
                    acc = _mm256_add_epi16(
                        acc,
                        _mm256_add_epi16(_mm256_add_epi16(a0, a1), _mm256_add_epi16(b0, b1)),
                    );
                }
                flush_i16_add_to_i32(acc, nt, w.rows, out_ptr.add(m * out_stride));
                m += 1;
            }

            kt_block = block_end;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_multi_token_i6_avx2_range(
    w: &PackedTernaryMatrix,
    luts: &[ActivationLut],
    nt_start: usize,
    nt_end: usize,
    out_ptr: *mut i32,
    out_stride: usize,
    non_temporal_prefetch: bool,
) {
    let m_total = luts.len();
    if m_total == 0 {
        return;
    }
    let mask_0f = _mm256_set1_epi8(0x0F);

    let row_start = nt_start * N_TILE;
    let row_end = (nt_end * N_TILE).min(w.rows);
    for m in 0..m_total {
        std::ptr::write_bytes(out_ptr.add(m * out_stride + row_start), 0, row_end - row_start);
    }

    for nt in nt_start..nt_end {
        let mut kt_block = 0usize;
        while kt_block < w.k_tiles {
            let block_end = (kt_block + FLUSH_KTILES).min(w.k_tiles);

            let mut m = 0usize;
            while m + 4 <= m_total {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut acc2 = _mm256_setzero_si256();
                let mut acc3 = _mm256_setzero_si256();

                let lut0_lo = luts[m].lut_lo.as_ptr();
                let lut0_hi = luts[m].lut_hi.as_ptr();
                let lut1_lo = luts[m + 1].lut_lo.as_ptr();
                let lut1_hi = luts[m + 1].lut_hi.as_ptr();
                let lut2_lo = luts[m + 2].lut_lo.as_ptr();
                let lut2_hi = luts[m + 2].lut_hi.as_ptr();
                let lut3_lo = luts[m + 3].lut_lo.as_ptr();
                let lut3_hi = luts[m + 3].lut_hi.as_ptr();

                for kt in kt_block..block_end {
                    let w_ptr = w.tile_ptr(nt, kt);
                    if m == 0 && non_temporal_prefetch && kt + 4 < block_end {
                        _mm_prefetch::<_MM_HINT_NTA>(w.tile_ptr(nt, kt + 4) as *const i8);
                    }
                    let w_vec = _mm256_loadu_si256(w_ptr as *const __m256i);
                    let lo_idx = _mm256_and_si256(w_vec, mask_0f);
                    let hi_idx = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);

                    macro_rules! accum_tok_i6 {
                        ($acc:expr, $llo:expr, $lhi:expr) => {{
                            let l0 = _mm256_loadu_si256($llo.add(kt) as *const __m256i);
                            let l1 = _mm256_loadu_si256($lhi.add(kt) as *const __m256i);
                            let v0 = _mm256_shuffle_epi8(l0, lo_idx);
                            let v1 = _mm256_shuffle_epi8(l1, hi_idx);
                            let s8 = _mm256_add_epi8(v0, v1);
                            let a0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s8));
                            let a1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(s8));
                            $acc = _mm256_add_epi16($acc, _mm256_add_epi16(a0, a1));
                        }};
                    }

                    accum_tok_i6!(acc0, lut0_lo, lut0_hi);
                    accum_tok_i6!(acc1, lut1_lo, lut1_hi);
                    accum_tok_i6!(acc2, lut2_lo, lut2_hi);
                    accum_tok_i6!(acc3, lut3_lo, lut3_hi);
                }

                flush_i16_add_to_i32(acc0, nt, w.rows, out_ptr.add(m * out_stride));
                flush_i16_add_to_i32(acc1, nt, w.rows, out_ptr.add((m + 1) * out_stride));
                flush_i16_add_to_i32(acc2, nt, w.rows, out_ptr.add((m + 2) * out_stride));
                flush_i16_add_to_i32(acc3, nt, w.rows, out_ptr.add((m + 3) * out_stride));
                m += 4;
            }

            while m < m_total {
                let mut acc = _mm256_setzero_si256();
                let l_lo_ptr = luts[m].lut_lo.as_ptr();
                let l_hi_ptr = luts[m].lut_hi.as_ptr();
                for kt in kt_block..block_end {
                    let w_vec = _mm256_loadu_si256(w.tile_ptr(nt, kt) as *const __m256i);
                    let lo_idx = _mm256_and_si256(w_vec, mask_0f);
                    let hi_idx = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);
                    let l0 = _mm256_loadu_si256(l_lo_ptr.add(kt) as *const __m256i);
                    let l1 = _mm256_loadu_si256(l_hi_ptr.add(kt) as *const __m256i);
                    let v0 = _mm256_shuffle_epi8(l0, lo_idx);
                    let v1 = _mm256_shuffle_epi8(l1, hi_idx);
                    let s8 = _mm256_add_epi8(v0, v1);
                    let a0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s8));
                    let a1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(s8));
                    acc = _mm256_add_epi16(acc, _mm256_add_epi16(a0, a1));
                }
                flush_i16_add_to_i32(acc, nt, w.rows, out_ptr.add(m * out_stride));
                m += 1;
            }

            kt_block = block_end;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn flush_i16_add_to_i32(acc16: __m256i, nt: usize, rows: usize, out_ptr: *mut i32) {
    let ext_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16));
    let ext_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16));
    let row_base = nt * N_TILE;
    if row_base + N_TILE <= rows {
        let dst = out_ptr.add(row_base);
        let cur_lo = _mm256_loadu_si256(dst as *const __m256i);
        let cur_hi = _mm256_loadu_si256(dst.add(8) as *const __m256i);
        _mm256_storeu_si256(dst as *mut __m256i, _mm256_add_epi32(cur_lo, ext_lo));
        _mm256_storeu_si256(dst.add(8) as *mut __m256i, _mm256_add_epi32(cur_hi, ext_hi));
    } else {
        let mut tmp = [0i32; 16];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, ext_lo);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, ext_hi);
        let rem = rows.saturating_sub(row_base);
        for i in 0..rem {
            *out_ptr.add(row_base + i) += tmp[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_rand_ternary(len: usize, seed: u64) -> Vec<i8> {
        let mut s = seed;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = ((s >> 32) % 3) as i8 - 1;
            v.push(r);
        }
        v
    }

    fn pseudo_rand_i_range(len: usize, seed: u64, bound: i32) -> Vec<i8> {
        let mut s = seed;
        let mut v = Vec::with_capacity(len);
        let span = (bound * 2 + 1) as u64;
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r = (((s >> 32) % span) as i32 - bound) as i8;
            v.push(r);
        }
        v
    }

    #[test]
    fn test_avx2_m1_exact_match_across_flush() {
        let rows = 133;
        let cols = 1234;
        let w_raw = pseudo_rand_ternary(rows * cols, 42);
        let x_raw = pseudo_rand_i_range(cols, 99, 63);

        let w = PackedTernaryMatrix::from_ternary(&w_raw, rows, cols);
        let lut = ActivationLut::from_i7(&x_raw, w.padded_cols);

        let mut expected = vec![0i32; rows];
        gemv_m1_scalar(&w, &x_raw, &mut expected);

        let mut actual = vec![0i32; rows];
        gemv_m1_range(&w, &lut, 0, w.n_tiles, &mut actual, false);

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_avx2_multi_token_m16_exact_match() {
        let rows = 259;
        let cols = 1536;
        let m_tokens = 13;
        let w_raw = pseudo_rand_ternary(rows * cols, 777);
        let w = PackedTernaryMatrix::from_ternary(&w_raw, rows, cols);

        let mut xs = Vec::new();
        let mut luts = Vec::new();
        for m in 0..m_tokens {
            let x = pseudo_rand_i_range(cols, 1000 + m as u64, 63);
            luts.push(ActivationLut::from_i7(&x, w.padded_cols));
            xs.push(x);
        }

        let mut actual = vec![0i32; m_tokens * rows];
        gemm_multi_token_range(&w, &luts, 0, w.n_tiles, &mut actual, rows, true);

        let mut expected = vec![0i32; rows];
        for m in 0..m_tokens {
            gemv_m1_scalar(&w, &xs[m], &mut expected);
            assert_eq!(&actual[m * rows..(m + 1) * rows], &expected[..]);
        }
    }

    #[test]
    fn test_avx2_multi_token_i6_exact_match() {
        let rows = 259;
        let cols = 1536;
        let m_tokens = 16;
        let w_raw = pseudo_rand_ternary(rows * cols, 888);
        let w = PackedTernaryMatrix::from_ternary(&w_raw, rows, cols);

        let mut xs = Vec::new();
        let mut luts = Vec::new();
        for m in 0..m_tokens {
            let x = pseudo_rand_i_range(cols, 2000 + m as u64, 31);
            luts.push(ActivationLut::from_i7(&x, w.padded_cols));
            xs.push(x);
        }

        let mut actual = vec![0i32; m_tokens * rows];
        unsafe {
            gemm_multi_token_i6_range_ptr(
                &w,
                &luts,
                0,
                w.n_tiles,
                actual.as_mut_ptr(),
                rows,
                true,
            );
        }

        let mut expected = vec![0i32; rows];
        for m in 0..m_tokens {
            gemv_m1_scalar(&w, &xs[m], &mut expected);
            assert_eq!(&actual[m * rows..(m + 1) * rows], &expected[..]);
        }
    }
}
