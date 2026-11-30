//! Vectorized neural operators and parallel `runny-lut` (`1.58-bit` + `Q4_0`) linear dispatch.

use crate::pool::PCorePool;
use runny_format::ActivationKind;
use runny_lut::q4::{q4_gemm_range_ptr, PackedQ4Matrix, QuantizedQ8Activations};
use runny_lut::{
    gemm_multi_token_i6_range_ptr, gemm_multi_token_range_ptr, gemv_m1_range_ptr,
    quantize_activations_6bit, quantize_activations_7bit, ActivationLut, PackedTernaryMatrix,
};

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

pub enum PreparedBatch {
    Ternary {
        luts: Vec<ActivationLut>,
        scales: Vec<f32>,
    },
    Q8(Vec<QuantizedQ8Activations>),
}

#[inline]
pub fn rmsnorm(x: &[f32], weight: &[f32], out: &mut [f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / ((sum_sq / x.len() as f32) + eps).sqrt();
    for ((dst, &src), &w) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *dst = src * inv_rms * w;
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
                let silu = g / (1.0 + (-g).exp());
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
                let gelu = 0.5 * g * (1.0 + inner.tanh());
                *dst = gelu * u;
                if *dst != 0.0 {
                    nnz += 1;
                }
            }
        }
    }
    nnz
}

pub fn prepare_batch_activations(
    pool: &PCorePool,
    weight: &WeightMatrix,
    inputs: &[f32],
    m_tokens: usize,
    cols: usize,
    scratch_i7: &mut [i8],
    fast_i6: bool,
) -> PreparedBatch {
    let padded_cols = weight.padded_cols();
    if weight.is_q4() {
        if m_tokens == 1 {
            return PreparedBatch::Q8(vec![QuantizedQ8Activations::from_f32(
                &inputs[..cols],
                padded_cols,
            )]);
        }
        let mut out: Vec<Option<QuantizedQ8Activations>> = (0..m_tokens).map(|_| None).collect();
        let out_ptr = out.as_mut_ptr() as usize;
        pool.parallel_for(|tid, n_threads| {
            let mut m = tid;
            while m < m_tokens {
                let q = QuantizedQ8Activations::from_f32(
                    &inputs[m * cols..(m + 1) * cols],
                    padded_cols,
                );
                unsafe {
                    std::ptr::write((out_ptr as *mut Option<QuantizedQ8Activations>).add(m), Some(q));
                }
                m += n_threads;
            }
        });
        return PreparedBatch::Q8(out.into_iter().map(|x| x.unwrap()).collect());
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
    match (weight, prepared) {
        (WeightMatrix::Q4(q4), PreparedBatch::Q8(xs)) => {
            let m_tokens = xs.len();
            let rows = q4.rows;
            let rows_per_thread = rows.div_ceil(pool.n_threads);
            let out_ptr = out_f32.as_mut_ptr() as usize;
            pool.parallel_for(|tid, _nt| {
                let r_start = tid * rows_per_thread;
                let r_end = ((tid + 1) * rows_per_thread).min(rows);
                if r_start < r_end {
                    unsafe {
                        q4_gemm_range_ptr(q4, xs, r_start, r_end, out_ptr as *mut f32, rows);
                    }
                }
            });
            let _ = m_tokens;
        }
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

    pool.parallel_for(|tid, n_threads| {
        let mut scores = vec![0.0f32; max_seq];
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
                let mut dot = 0.0f32;
                for i in 0..head_dim {
                    dot += q_head[i] * k_head[i];
                }
                let s = dot * inv_sqrt_d;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for s in scores[..seq_len].iter_mut() {
                let e = (*s - max_s).exp();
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
                for i in 0..head_dim {
                    o_head[i] += prob * v_head[i];
                }
            }
            task += n_threads;
        }
    });
}
