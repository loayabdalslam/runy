//! Vectorized neural operators, Racore Padé minimax rational activations, and parallel
//! `runny-lut` (`1.58-bit` + 4-row `Q4_0` AVX2+FMA) linear dispatch.

use crate::pool::PCorePool;
use runny_format::ActivationKind;
use runny_lut::q4::{q4_gemm_range_ptr, PackedQ4Matrix, QuantizedQ8Activations};
use runny_lut::{
    gemm_multi_token_i6_range_ptr, gemm_multi_token_range_ptr, gemv_m1_range_ptr,
    quantize_activations_6bit, quantize_activations_7bit, ActivationLut, PackedTernaryMatrix,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub enum WeightMatrix {
    Ternary158 { mat: PackedTernaryMatrix, scale: f32 },
    Q4(PackedQ4Matrix),
}

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match self {
            WeightMatrix::Ternary158 { mat, .. } => mat.rows,
            WeightMatrix::Q4(q) => q.rows,
        }
    }

    pub fn padded_cols(&self) -> usize {
        match self {
            WeightMatrix::Ternary158 { mat, .. } => mat.padded_cols,
            WeightMatrix::Q4(q) => q.padded_cols,
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            WeightMatrix::Ternary158 { mat, .. } => mat.byte_len,
            WeightMatrix::Q4(q) => q.byte_len(),
        }
    }

    pub fn is_q4(&self) -> bool {
        matches!(self, WeightMatrix::Q4(_))
    }
}

pub enum PreparedBatch<'a> {
    Ternary {
        luts: Vec<ActivationLut>,
        scales: Vec<f32>,
    },
    Q8(&'a [QuantizedQ8Activations]),
    Q8Owned(Vec<QuantizedQ8Activations>),
}

impl<'a> PreparedBatch<'a> {
    #[inline]
    fn as_q8_slice(&self) -> Option<&[QuantizedQ8Activations]> {
        match self {
            PreparedBatch::Q8(s) => Some(s),
            PreparedBatch::Q8Owned(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Racore Padé [7/6] rational approximation for `tanh(x)` (~1e-6 accuracy, zero `libm` calls).
#[inline(always)]
pub fn pade_tanh(x: f32) -> f32 {
    if x >= 4.97 {
        return 1.0;
    }
    if x <= -4.97 {
        return -1.0;
    }
    let x2 = x * x;
    let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    num / den
}

/// Fast range-reduced rational `exp(x)` (max rel err ~2e-6, zero `libm::expf`).
#[inline(always)]
pub fn pade_exp(x: f32) -> f32 {
    let clamped = x.clamp(-87.0, 88.0);
    const LOG2_E: f32 = 1.442695041;
    const LN2_HI: f32 = 0.693359375;
    const LN2_LO: f32 = -2.1219444e-4;
    let k_f = (clamped * LOG2_E).round();
    let k = k_f as i32;
    let r = clamped - k_f * LN2_HI - k_f * LN2_LO;
    // Degree-5 minimax polynomial on [-ln(2)/2, ln(2)/2]
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let bits = ((k + 127) as u32) << 23;
    p * f32::from_bits(bits)
}

#[inline(always)]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps::<1>(acc);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s128);
    let s64 = _mm_add_ps(s128, sh);
    let hi64 = _mm_movehl_ps(s64, s64);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s64, hi64));
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[inline(always)]
fn fmadd_scaled_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { fmadd_scaled_avx2_fma(dst, src, scale) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fmadd_scaled_avx2_fma(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len().min(src.len());
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
        let vx = _mm256_loadu_ps(src.as_ptr().add(i));
        let res = _mm256_fmadd_ps(vx, vs, vd);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += scale * *src.get_unchecked(i);
        i += 1;
    }
}

#[inline]
pub fn rmsnorm(x: &[f32], weight: &[f32], out: &mut [f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let sum_sq = dot_f32_fast(x, x);
    let inv_rms = 1.0 / ((sum_sq / x.len() as f32) + eps).sqrt();
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { rmsnorm_scale_avx2(x, weight, out, inv_rms) };
            return;
        }
    }
    for ((dst, &src), &w) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *dst = src * inv_rms * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm_scale_avx2(x: &[f32], weight: &[f32], out: &mut [f32], inv_rms: f32) {
    let n = x.len();
    let vinv = _mm256_set1_ps(inv_rms);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
        let vw = _mm256_loadu_ps(weight.as_ptr().add(i));
        let res = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        *out.get_unchecked_mut(i) = *x.get_unchecked(i) * inv_rms * *weight.get_unchecked(i);
        i += 1;
    }
}

pub struct RopeTable {
    pub head_dim: usize,
    pub max_seq: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl RopeTable {
    pub fn new(head_dim: usize, max_seq: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            for i in 0..half {
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
                let angle = (pos as f32) * freq;
                cos[pos * half + i] = angle.cos();
                sin[pos * half + i] = angle.sin();
            }
        }
        Self {
            head_dim,
            max_seq,
            cos,
            sin,
        }
    }

    #[inline]
    pub fn apply(&self, vec: &mut [f32], n_heads: usize, pos: usize) {
        let half = self.head_dim / 2;
        let row = (pos % self.max_seq) * half;
        let cos_row = &self.cos[row..row + half];
        let sin_row = &self.sin[row..row + half];
        for h in 0..n_heads {
            let head = &mut vec[h * self.head_dim..(h + 1) * self.head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                let c = cos_row[i];
                let s = sin_row[i];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

#[inline]
pub fn apply_gated_activation(kind: ActivationKind, gate: &[f32], up: &[f32], out: &mut [f32]) -> usize {
    let mut nnz = 0usize;
    match kind {
        ActivationKind::ReLU2 => {
            for ((dst, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
                if g > 0.0 {
                    *dst = (g * g) * u;
                    nnz += 1;
                } else {
                    *dst = 0.0;
                }
            }
        }
        ActivationKind::SiLU => {
            for ((dst, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
                let silu = g / (1.0 + pade_exp(-g));
                *dst = silu * u;
                if *dst != 0.0 {
                    nnz += 1;
                }
            }
        }
        ActivationKind::GeLU => {
            const SQRT_2_OVER_PI: f32 = 0.7978845608;
            for ((dst, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
                let inner = SQRT_2_OVER_PI * (g + 0.044715 * g * g * g);
                let gelu = 0.5 * g * (1.0 + pade_tanh(inner));
                *dst = gelu * u;
                if *dst != 0.0 {
                    nnz += 1;
                }
            }
        }
    }
    nnz
}

pub fn prepare_batch_activations_reused<'a>(
    pool: &PCorePool,
    weight: &WeightMatrix,
    inputs: &[f32],
    m_tokens: usize,
    cols: usize,
    scratch_i7: &mut [i8],
    q8_scratch: &'a mut Vec<QuantizedQ8Activations>,
    fast_i6: bool,
) -> PreparedBatch<'a> {
    let padded_cols = weight.padded_cols();
    if weight.is_q4() {
        let blocks_needed = padded_cols / 32;
        if q8_scratch.len() < m_tokens {
            q8_scratch.resize_with(m_tokens, || {
                QuantizedQ8Activations::with_capacity_blocks(blocks_needed)
            });
        }
        if m_tokens == 1 {
            q8_scratch[0].quantize_into(&inputs[..cols], padded_cols);
            return PreparedBatch::Q8(&q8_scratch[..1]);
        }
        let q_ptr = q8_scratch.as_mut_ptr() as usize;
        pool.parallel_for(|tid, n_threads| {
            let mut m = tid;
            while m < m_tokens {
                unsafe {
                    let slot = &mut *(q_ptr as *mut QuantizedQ8Activations).add(m);
                    slot.quantize_into(&inputs[m * cols..(m + 1) * cols], padded_cols);
                }
                m += n_threads;
            }
        });
        return PreparedBatch::Q8(&q8_scratch[..m_tokens]);
    }

    if m_tokens == 1 {
        let q = &mut scratch_i7[..cols];
        let s = if fast_i6 {
            quantize_activations_6bit(&inputs[..cols], q)
        } else {
            quantize_activations_7bit(&inputs[..cols], q)
        };
        return PreparedBatch::Ternary {
            luts: vec![ActivationLut::from_i7(q, padded_cols)],
            scales: vec![s],
        };
    }

    let mut luts: Vec<Option<ActivationLut>> = (0..m_tokens).map(|_| None).collect();
    let mut scales = vec![0.0f32; m_tokens];
    let luts_ptr = luts.as_mut_ptr() as usize;
    let scales_ptr = scales.as_mut_ptr() as usize;

    pool.parallel_for(|tid, n_threads| {
        let mut local_q = vec![0i8; cols];
        let mut m = tid;
        while m < m_tokens {
            let inp = &inputs[m * cols..(m + 1) * cols];
            let s = if fast_i6 {
                quantize_activations_6bit(inp, &mut local_q)
            } else {
                quantize_activations_7bit(inp, &mut local_q)
            };
            let lut = ActivationLut::from_i7(&local_q, padded_cols);
            unsafe {
                *(scales_ptr as *mut f32).add(m) = s;
                std::ptr::write((luts_ptr as *mut Option<ActivationLut>).add(m), Some(lut));
            }
            m += n_threads;
        }
    });

    PreparedBatch::Ternary {
        luts: luts.into_iter().map(|x| x.unwrap()).collect(),
        scales,
    }
}

pub fn prepare_batch_activations(
    pool: &PCorePool,
    weight: &WeightMatrix,
    inputs: &[f32],
    m_tokens: usize,
    cols: usize,
    scratch_i7: &mut [i8],
    fast_i6: bool,
) -> PreparedBatch<'static> {
    let mut tmp = Vec::new();
    let prepared = prepare_batch_activations_reused(
        pool,
        weight,
        inputs,
        m_tokens,
        cols,
        scratch_i7,
        &mut tmp,
        fast_i6,
    );
    match prepared {
        PreparedBatch::Q8(_) => PreparedBatch::Q8Owned(tmp),
        PreparedBatch::Q8Owned(v) => PreparedBatch::Q8Owned(v),
        PreparedBatch::Ternary { luts, scales } => PreparedBatch::Ternary { luts, scales },
    }
}

pub fn linear_weight_batch(
    pool: &PCorePool,
    weight: &WeightMatrix,
    prepared: &PreparedBatch,
    out_i32: &mut [i32],
    out_f32: &mut [f32],
    non_temporal: bool,
    fast_i6: bool,
    fallback_scale: f32,
) {
    if let (WeightMatrix::Q4(q4), Some(xs)) = (weight, prepared.as_q8_slice()) {
        let rows = q4.rows;
        let out_ptr = out_f32.as_mut_ptr() as usize;
        pool.parallel_for_dynamic_all(rows, 32, |r_start, r_end| {
            unsafe {
                q4_gemm_range_ptr(q4, xs, r_start, r_end, out_ptr as *mut f32, rows);
            }
        });
        return;
    }

    match (weight, prepared) {
        (WeightMatrix::Ternary158 { mat, scale }, PreparedBatch::Ternary { luts, scales }) => {
            let w_scale = if *scale == 1.0 { fallback_scale } else { *scale };
            let m_tokens = luts.len();
            let rows = mat.rows;
            let tiles_per_thread = mat.n_tiles.div_ceil(pool.n_threads);
            let out_ptr_addr = out_i32.as_mut_ptr() as usize;
            pool.parallel_for(|tid, _nt| {
                let nt_start = tid * tiles_per_thread;
                let nt_end = ((tid + 1) * tiles_per_thread).min(mat.n_tiles);
                if nt_start >= nt_end {
                    return;
                }
                unsafe {
                    let ptr = out_ptr_addr as *mut i32;
                    if m_tokens == 1 {
                        gemv_m1_range_ptr(mat, &luts[0], nt_start, nt_end, ptr, non_temporal);
                    } else if fast_i6 {
                        gemm_multi_token_i6_range_ptr(
                            mat,
                            luts,
                            nt_start,
                            nt_end,
                            ptr,
                            rows,
                            non_temporal,
                        );
                    } else {
                        gemm_multi_token_range_ptr(
                            mat,
                            luts,
                            nt_start,
                            nt_end,
                            ptr,
                            rows,
                            non_temporal,
                        );
                    }
                }
            });

            for m in 0..m_tokens {
                let s = scales[m] * w_scale;
                let src = &out_i32[m * rows..(m + 1) * rows];
                let dst = &mut out_f32[m * rows..(m + 1) * rows];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = (v as f32) * s;
                }
            }
        }
        _ => panic!("WeightMatrix and PreparedBatch quantization mismatch"),
    }
}

/// Fused single-barrier Q4 Q/K/V projection: splits `[0 .. q_dim + 2*kv_dim)` across P+E cores.
pub fn linear_qkv_q4_fused(
    pool: &PCorePool,
    wq: &PackedQ4Matrix,
    wk: &PackedQ4Matrix,
    wv: &PackedQ4Matrix,
    xs: &[QuantizedQ8Activations],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
) {
    let rq = wq.rows;
    let rk = wk.rows;
    let rv = wv.rows;
    let total = rq + rk + rv;
    let q_ptr = q_out.as_mut_ptr() as usize;
    let k_ptr = k_out.as_mut_ptr() as usize;
    let v_ptr = v_out.as_mut_ptr() as usize;

    pool.parallel_for_dynamic_all(total, 32, |start, end| {
        if start < rq {
            let e = end.min(rq);
            unsafe {
                q4_gemm_range_ptr(wq, xs, start, e, q_ptr as *mut f32, rq);
            }
        }
        let k_off_s = rq;
        let k_off_e = rq + rk;
        if end > k_off_s && start < k_off_e {
            let ks = start.max(k_off_s) - k_off_s;
            let ke = end.min(k_off_e) - k_off_s;
            unsafe {
                q4_gemm_range_ptr(wk, xs, ks, ke, k_ptr as *mut f32, rk);
            }
        }
        if end > k_off_e {
            let vs = start.max(k_off_e) - k_off_e;
            let ve = end - k_off_e;
            unsafe {
                q4_gemm_range_ptr(wv, xs, vs, ve, v_ptr as *mut f32, rv);
            }
        }
    });
}

/// Fused single-barrier Q4 Gate + Up + Gated-Activation directly into `mid_out`.
/// Cuts a thread barrier + keeps gate/up intermediates inside L1 cache!
/// Optional `racore_prune_eps > 0.0` zeros tiny intermediate activations so `shared_down` can skip zero blocks.
pub fn linear_ffn_gate_up_q4_fused(
    pool: &PCorePool,
    w_gate: &PackedQ4Matrix,
    w_up: &PackedQ4Matrix,
    xs: &[QuantizedQ8Activations],
    kind: ActivationKind,
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    mid_out: &mut [f32],
    racore_prune_eps: f32,
) {
    let sdim = w_gate.rows;
    let m_tokens = xs.len();
    let g_ptr = gate_buf.as_mut_ptr() as usize;
    let u_ptr = up_buf.as_mut_ptr() as usize;
    let mid_ptr = mid_out.as_mut_ptr() as usize;

    pool.parallel_for_dynamic_all(sdim, 32, |r_start, r_end| unsafe {
        let gp = g_ptr as *mut f32;
        let up = u_ptr as *mut f32;
        let mp = mid_ptr as *mut f32;
        q4_gemm_range_ptr(w_gate, xs, r_start, r_end, gp, sdim);
        q4_gemm_range_ptr(w_up, xs, r_start, r_end, up, sdim);
        for m in 0..m_tokens {
            let off = m * sdim;
            let g_slice = std::slice::from_raw_parts(gp.add(off + r_start), r_end - r_start);
            let u_slice = std::slice::from_raw_parts(up.add(off + r_start), r_end - r_start);
            let m_slice = std::slice::from_raw_parts_mut(mp.add(off + r_start), r_end - r_start);
            apply_gated_activation(kind, g_slice, u_slice, m_slice);
            if racore_prune_eps > 0.0 {
                let mut local_max = 0.0f32;
                for &v in m_slice.iter() {
                    let a = v.abs();
                    if a > local_max {
                        local_max = a;
                    }
                }
                let thr = local_max * racore_prune_eps;
                for blk in m_slice.chunks_exact_mut(32) {
                    let mut bmax = 0.0f32;
                    for &v in blk.iter() {
                        let a = v.abs();
                        if a > bmax {
                            bmax = a;
                        }
                    }
                    if bmax < thr {
                        blk.fill(0.0);
                    }
                }
            }
        }
    });
}

/// Parallel `argmax` across P-cores for large vocabularies when `m_tokens == 1`.
pub fn argmax_parallel(pool: &PCorePool, logits: &[f32]) -> u32 {
    let n = logits.len();
    if n < 8192 || pool.n_threads <= 1 {
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        return best_id as u32;
    }

    let nt = pool.n_threads;
    let mut best_ids = vec![0usize; nt];
    let mut best_vals = vec![f32::NEG_INFINITY; nt];
    let ids_ptr = best_ids.as_mut_ptr() as usize;
    let vals_ptr = best_vals.as_mut_ptr() as usize;
    let chunk = n.div_ceil(nt);

    pool.parallel_for(|tid, _| {
        let s = tid * chunk;
        let e = ((tid + 1) * chunk).min(n);
        if s >= e {
            return;
        }
        let mut bid = s;
        let mut bval = f32::NEG_INFINITY;
        for (i, &v) in logits[s..e].iter().enumerate() {
            if v > bval {
                bval = v;
                bid = s + i;
            }
        }
        unsafe {
            *(ids_ptr as *mut usize).add(tid) = bid;
            *(vals_ptr as *mut f32).add(tid) = bval;
        }
    });

    let mut global_id = 0usize;
    let mut global_val = f32::NEG_INFINITY;
    for t in 0..nt {
        if best_vals[t] > global_val {
            global_val = best_vals[t];
            global_id = best_ids[t];
        }
    }
    global_id as u32
}

/// Parallel Causal Grouped-Query Attention (GQA) across `PCorePool`.
pub fn gqa_attention_batch_parallel(
    pool: &PCorePool,
    q_batch: &[f32],
    k_new: &[f32],
    v_new: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    out_batch: &mut [f32],
    m_tokens: usize,
    start_pos: usize,
    max_seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) {
    let kv_dim = n_kv_heads * head_dim;
    let q_dim = n_heads * head_dim;
    let group_size = n_heads / n_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    for m in 0..m_tokens {
        let pos = (start_pos + m) % max_seq;
        k_cache[pos * kv_dim..(pos + 1) * kv_dim]
            .copy_from_slice(&k_new[m * kv_dim..(m + 1) * kv_dim]);
        v_cache[pos * kv_dim..(pos + 1) * kv_dim]
            .copy_from_slice(&v_new[m * kv_dim..(m + 1) * kv_dim]);
    }

    let total_tasks = m_tokens * n_heads;
    let out_addr = out_batch.as_mut_ptr() as usize;
    let kc: &[f32] = k_cache;
    let vc: &[f32] = v_cache;

    if total_tasks == 0 {
        return;
    }

    pool.parallel_for(|tid, n_threads| {
        // Stack buffer for common sequence lengths <= 512 (zero heap allocation in hot decode loop!).
        let mut stack_scores = [0.0f32; 512];
        let mut heap_scores = if max_seq > 512 {
            vec![0.0f32; max_seq]
        } else {
            Vec::new()
        };
        let scores: &mut [f32] = if max_seq <= 512 {
            &mut stack_scores[..max_seq]
        } else {
            &mut heap_scores[..max_seq]
        };

        let mut task = tid;
        while task < total_tasks {
            let m = task / n_heads;
            let h = task % n_heads;
            let seq_len = (start_pos + m + 1).min(max_seq);
            let kv_h = h / group_size;
            let q_head = &q_batch[m * q_dim + h * head_dim..m * q_dim + (h + 1) * head_dim];

            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let k_head = &kc[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                let s = dot_f32_fast(q_head, k_head) * inv_sqrt_d;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for s in scores[..seq_len].iter_mut() {
                let e = pade_exp(*s - max_s);
                *s = e;
                sum_exp += e;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            let o_head = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_addr as *mut f32).add(m * q_dim + h * head_dim),
                    head_dim,
                )
            };
            o_head.fill(0.0);
            for (t, &w) in scores[..seq_len].iter().enumerate() {
                let prob = w * inv_sum;
                let v_head = &vc[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                fmadd_scaled_f32(o_head, v_head, prob);
            }
            task += n_threads;
        }
    });
}
