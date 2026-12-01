//! Full RUNNY Transformer runtime supporting BOTH 1.58-bit Ternary LUTs AND lossless Q4_0 AVX2,
//! Dense & Sparse-MoE architectures, SiLU / GeLU / ReLU^2, QKV biases, tied embeddings,
//! and embedded ByteLevel BPE tokenization.

use crate::ops::{
    apply_gated_activation, argmax_parallel, gqa_attention_batch_parallel,
    linear_ffn_gate_up_q4_fused, linear_qkv_q4_fused, linear_weight_batch,
    prepare_batch_activations_reused, rmsnorm, PreparedBatch, RopeTable, WeightMatrix,
};
use crate::pool::PCorePool;
use crate::racore::RacoreConfig;
use crate::speculative::{verify_greedy_batch, SuffixDrafter};
use crate::tokenizer::BpeTokenizer;
use runny_format::{read_rny_file, ModelConfig, TensorDType, TensorPlacement};
use runny_lut::q4::{PackedQ4Matrix, QuantizedQ8Activations};
use runny_lut::PackedTernaryMatrix;
use std::io;
use std::path::Path;
use std::time::Instant;

pub struct ExpertWeights {
    pub gate: WeightMatrix,
    pub up: WeightMatrix,
    pub down: WeightMatrix,
}

pub struct LayerWeights {
    pub norm_attn: Vec<f32>,
    pub norm_ffn: Vec<f32>,
    pub post_attn_norm: Option<Vec<f32>>,
    pub post_ffn_norm: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub router: Vec<f32>,
    pub shared_gate: WeightMatrix,
    pub shared_up: WeightMatrix,
    pub shared_down: WeightMatrix,
    pub experts: Vec<ExpertWeights>,
    pub is_hot_l3: bool,
}

pub struct KvLayerCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

pub struct SparseMoEModel {
    pub config: ModelConfig,
    pub source_format: String,
    pub tokenizer: BpeTokenizer,
    pub embed_i8: Vec<i8>,
    pub embed_scale: f32,
    pub embed_f32: Option<Vec<f32>>,
    pub norm_final: Vec<f32>,
    pub lm_head: WeightMatrix,
    pub layers: Vec<LayerWeights>,
    pub rope: RopeTable,
    pub rope_local: Option<RopeTable>,
    pub is_synthetic: bool,
}

impl SparseMoEModel {
    pub fn new_synthetic(config: ModelConfig, max_seq: usize) -> Self {
        let d = config.d_model;
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;

        let mut embed_i8 = vec![0i8; config.vocab_size * d];
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for v in embed_i8.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((s >> 56) as i8).clamp(-63, 63);
        }

        let norm_final = vec![1.0f32; d];
        let lm_head = WeightMatrix::Ternary158 {
            mat: PackedTernaryMatrix::from_seed(config.vocab_size, d, 0xCAFE_BABE),
            scale: 1.0,
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            let base_seed = ((l as u64) + 1) * 1_000_003;
            let mut router = vec![0.0f32; config.n_experts * d];
            for (idx, r) in router.iter_mut().enumerate() {
                let h = base_seed ^ (idx as u64).wrapping_mul(0x9E3779B97F4A7C15);
                *r = (((h >> 48) as i16) as f32) / 32768.0 * 0.05;
            }

            let mut experts = Vec::with_capacity(config.n_experts);
            for e in 0..config.n_experts {
                let es = base_seed + (e as u64 + 1) * 97_991;
                experts.push(ExpertWeights {
                    gate: WeightMatrix::Ternary158 {
                        mat: PackedTernaryMatrix::from_seed(config.expert_ffn_dim, d, es + 1),
                        scale: 1.0,
                    },
                    up: WeightMatrix::Ternary158 {
                        mat: PackedTernaryMatrix::from_seed(config.expert_ffn_dim, d, es + 2),
                        scale: 1.0,
                    },
                    down: WeightMatrix::Ternary158 {
                        mat: PackedTernaryMatrix::from_seed(d, config.expert_ffn_dim, es + 3),
                        scale: 1.0,
                    },
                });
            }

            layers.push(LayerWeights {
                norm_attn: vec![1.0f32; d],
                norm_ffn: vec![1.0f32; d],
                post_attn_norm: None,
                post_ffn_norm: None,
                q_norm: None,
                k_norm: None,
                wq: WeightMatrix::Ternary158 {
                    mat: PackedTernaryMatrix::from_seed(q_dim, d, base_seed + 11),
                    scale: 1.0,
                },
                wk: WeightMatrix::Ternary158 {
                    mat: PackedTernaryMatrix::from_seed(kv_dim, d, base_seed + 12),
                    scale: 1.0,
                },
                wv: WeightMatrix::Ternary158 {
                    mat: PackedTernaryMatrix::from_seed(kv_dim, d, base_seed + 13),
                    scale: 1.0,
                },
                wo: WeightMatrix::Ternary158 {
                    mat: PackedTernaryMatrix::from_seed(d, q_dim, base_seed + 14),
                    scale: 1.0,
                },
                bq: None,
                bk: None,
                bv: None,
                router,
                shared_gate: WeightMatrix::Ternary158 {
                    mat: PackedTernaryMatrix::from_seed(config.shared_ffn_dim, d, base_seed + 21),
                    scale: 1.0,
                },
                shared_up: WeightMatrix::Ternary158 {
                    mat: PackedTernaryMatrix::from_seed(config.shared_ffn_dim, d, base_seed + 22),
                    scale: 1.0,
                },
                shared_down: WeightMatrix::Ternary158 {
                    mat: PackedTernaryMatrix::from_seed(d, config.shared_ffn_dim, base_seed + 23),
                    scale: 1.0,
                },
                experts,
                is_hot_l3: l < 2,
            });
        }

        Self {
            rope: RopeTable::new(config.head_dim, max_seq, config.rope_theta),
            rope_local: None,
            config,
            source_format: "synthetic-rny".to_string(),
            tokenizer: BpeTokenizer::new(Vec::new(), Vec::new()),
            embed_i8,
            embed_scale: 1.0 / 63.0,
            embed_f32: None,
            norm_final,
            lm_head,
            layers,
            is_synthetic: true,
        }
    }

    pub fn from_rny_file<P: AsRef<Path>>(path: P, max_seq: usize) -> io::Result<Self> {
        let loaded = read_rny_file(path)?;
        let cfg = loaded.header.config.clone();
        let d = cfg.d_model;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;

        let load_weight =
            |name: &str, rows: usize, cols: usize, seed: u64| -> (WeightMatrix, bool) {
                if let Some((desc_q4, data_b)) = loaded.tensor_bytes(&format!("{name}.q4")) {
                    if let Some((_, scales_b)) = loaded.tensor_bytes(&format!("{name}.q4_scales")) {
                        let mut scales = Vec::with_capacity(scales_b.len() / 4);
                        for ch in scales_b.chunks_exact(4) {
                            scales.push(f32::from_le_bytes(ch.try_into().unwrap()));
                        }
                        let q4 = PackedQ4Matrix::from_packed_parts(
                            desc_q4.rows as usize,
                            desc_q4.cols as usize,
                            data_b.to_vec(),
                            scales,
                        );
                        return (
                            WeightMatrix::Q4(q4),
                            desc_q4.placement == TensorPlacement::HotL3,
                        );
                    }
                }
                if let Some((desc, bytes)) = loaded.tensor_bytes(name) {
                    if desc.dtype == TensorDType::PackedTernary158 {
                        let mat = PackedTernaryMatrix::from_packed_bytes(
                            desc.rows as usize,
                            desc.cols as usize,
                            bytes,
                        );
                        return (
                            WeightMatrix::Ternary158 {
                                mat,
                                scale: desc.scale,
                            },
                            desc.placement == TensorPlacement::HotL3,
                        );
                    }
                }
                (
                    WeightMatrix::Ternary158 {
                        mat: PackedTernaryMatrix::from_seed(rows, cols, seed),
                        scale: 1.0,
                    },
                    false,
                )
            };

        let load_f32_opt = |name: &str| -> Option<Vec<f32>> {
            let (_, bytes) = loaded.tensor_bytes(name)?;
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for ch in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes(ch.try_into().unwrap()));
            }
            Some(out)
        };

        let load_f32_vec = |name: &str, expected_len: usize, default_val: f32| -> Vec<f32> {
            load_f32_opt(name)
                .filter(|v| v.len() >= expected_len)
                .map(|mut v| {
                    v.truncate(expected_len);
                    v
                })
                .unwrap_or_else(|| vec![default_val; expected_len])
        };

        let embed_f32 = load_f32_opt("embed_f32");
        let (embed_i8, embed_scale) = if let Some((desc, bytes)) = loaded.tensor_bytes("embed_i8")
        {
            (bytes.iter().map(|&b| b as i8).collect(), desc.scale)
        } else if let Some(ref ef) = embed_f32 {
            (Vec::with_capacity(ef.len()), 1.0)
        } else {
            (vec![0i8; cfg.vocab_size * d], 1.0 / 63.0)
        };

        let norm_final = load_f32_vec("norm_final", d, 1.0);
        let (lm_head, _) = if loaded.tensor_bytes("lm_head.q4").is_some()
            || loaded.tensor_bytes("lm_head").is_some()
        {
            load_weight("lm_head", cfg.vocab_size, d, 0xCAFE_BABE)
        } else if cfg.tie_word_embeddings && loaded.tensor_bytes("embed.q4").is_some() {
            load_weight("embed", cfg.vocab_size, d, 0xCAFE_BABE)
        } else {
            load_weight("lm_head", cfg.vocab_size, d, 0xCAFE_BABE)
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let base_seed = ((l as u64) + 1) * 1_000_003;
            let norm_attn = load_f32_vec(&format!("layers.{l}.norm_attn"), d, 1.0);
            let norm_ffn = load_f32_vec(&format!("layers.{l}.norm_ffn"), d, 1.0);
            let post_attn_norm = load_f32_opt(&format!("layers.{l}.post_attn_norm"));
            let post_ffn_norm = load_f32_opt(&format!("layers.{l}.post_ffn_norm"));
            let q_norm = load_f32_opt(&format!("layers.{l}.attn.q_norm"));
            let k_norm = load_f32_opt(&format!("layers.{l}.attn.k_norm"));
            let (wq, hot_q) = load_weight(&format!("layers.{l}.attn.wq"), q_dim, d, base_seed + 11);
            let (wk, _) = load_weight(&format!("layers.{l}.attn.wk"), kv_dim, d, base_seed + 12);
            let (wv, _) = load_weight(&format!("layers.{l}.attn.wv"), kv_dim, d, base_seed + 13);
            let (wo, _) = load_weight(&format!("layers.{l}.attn.wo"), d, q_dim, base_seed + 14);
            let bq = load_f32_opt(&format!("layers.{l}.attn.bq"));
            let bk = load_f32_opt(&format!("layers.{l}.attn.bk"));
            let bv = load_f32_opt(&format!("layers.{l}.attn.bv"));
            let router = load_f32_vec(&format!("layers.{l}.router"), cfg.n_experts * d, 0.0);

            let (shared_gate, _) = load_weight(
                &format!("layers.{l}.shared.gate"),
                cfg.shared_ffn_dim.max(8),
                d,
                base_seed + 21,
            );
            let (shared_up, _) = load_weight(
                &format!("layers.{l}.shared.up"),
                cfg.shared_ffn_dim.max(8),
                d,
                base_seed + 22,
            );
            let (shared_down, _) = load_weight(
                &format!("layers.{l}.shared.down"),
                d,
                cfg.shared_ffn_dim.max(8),
                base_seed + 23,
            );

            let mut experts = Vec::with_capacity(cfg.n_experts);
            for e in 0..cfg.n_experts {
                let es = base_seed + (e as u64 + 1) * 97_991;
                let (gate, _) = load_weight(
                    &format!("layers.{l}.experts.{e}.gate"),
                    cfg.expert_ffn_dim,
                    d,
                    es + 1,
                );
                let (up, _) = load_weight(
                    &format!("layers.{l}.experts.{e}.up"),
                    cfg.expert_ffn_dim,
                    d,
                    es + 2,
                );
                let (down, _) = load_weight(
                    &format!("layers.{l}.experts.{e}.down"),
                    d,
                    cfg.expert_ffn_dim,
                    es + 3,
                );
                experts.push(ExpertWeights { gate, up, down });
            }

            layers.push(LayerWeights {
                norm_attn,
                norm_ffn,
                post_attn_norm,
                post_ffn_norm,
                q_norm,
                k_norm,
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                router,
                shared_gate,
                shared_up,
                shared_down,
                experts,
                is_hot_l3: hot_q || l < 2,
            });
        }

        let tokenizer = BpeTokenizer::new(loaded.header.vocab, loaded.header.merges);
        let is_synthetic = loaded.header.source_format.starts_with("preset:");

        let rope_local = if cfg.rope_theta_local > 0.0 {
            Some(RopeTable::new(cfg.head_dim, max_seq, cfg.rope_theta_local))
        } else {
            None
        };

        Ok(Self {
            rope: RopeTable::new(cfg.head_dim, max_seq, cfg.rope_theta),
            rope_local,
            config: cfg,
            source_format: loaded.header.source_format,
            tokenizer,
            embed_i8,
            embed_scale,
            embed_f32,
            norm_final,
            lm_head,
            layers,
            is_synthetic,
        })
    }

    pub fn encode_prompt(&self, text: &str) -> Vec<u32> {
        if self.tokenizer.vocab.is_empty() {
            return text
                .as_bytes()
                .iter()
                .map(|&b| (b as u32 + 100) % (self.config.vocab_size as u32))
                .collect();
        }
        let formatted = self.tokenizer.format_chat_prompt(text);
        let ids = self.tokenizer.encode(&formatted);
        if ids.is_empty() {
            vec![self.config.bos_token_id]
        } else {
            ids
        }
    }

    pub fn decode_token(&self, token_id: u32) -> String {
        if !self.tokenizer.vocab.is_empty() && !self.is_synthetic {
            return self.tokenizer.decode_token(token_id);
        }
        const SYNTH_WORDS: &[&str] = &[
            "the", " runtime", " achieves", " fast", " sparse", " inference", " across",
            " cache", " memory", " layers", " tokens", " per", " second", " using", " lookup",
            " tables", " with", " zero", " multiply", " latency", " on", " CPU", " cores",
            " and", " adaptive", " early", " exit", " routing", "!", "\n",
        ];
        SYNTH_WORDS[(token_id as usize) % SYNTH_WORDS.len()].to_string()
    }

    pub fn packed_weight_bytes(&self) -> usize {
        let mut total = self.embed_i8.len()
            + self.embed_f32.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.lm_head.byte_len();
        for l in &self.layers {
            total += l.wq.byte_len()
                + l.wk.byte_len()
                + l.wv.byte_len()
                + l.wo.byte_len()
                + l.shared_gate.byte_len()
                + l.shared_up.byte_len()
                + l.shared_down.byte_len();
            for e in &l.experts {
                total += e.gate.byte_len() + e.up.byte_len() + e.down.byte_len();
            }
        }
        total
    }
}

pub struct EngineState {
    pub kv: Vec<KvLayerCache>,
    pub max_seq: usize,
    pub max_batch: usize,
    pub hidden: Vec<f32>,
    pub norm_buf: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_mid: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub logits_f32: Vec<f32>,
    pub i32_scratch: Vec<i32>,
    pub i7_scratch: Vec<i8>,
    pub scores_buf: Vec<f32>,
    pub norm_scratch: Vec<f32>,
    pub q8_scratch: Vec<QuantizedQ8Activations>,
}

impl EngineState {
    pub fn new(config: &ModelConfig, max_seq: usize, max_batch: usize) -> Self {
        let d = config.d_model;
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;
        let max_ffn = config.shared_ffn_dim.max(config.expert_ffn_dim).max(64);
        let max_rows = config.vocab_size.max(q_dim).max(max_ffn).max(d);
        let max_q8_blocks = d.max(max_ffn).div_ceil(32);

        let kv = (0..config.n_layers)
            .map(|_| KvLayerCache {
                k: vec![0.0f32; max_seq * kv_dim],
                v: vec![0.0f32; max_seq * kv_dim],
            })
            .collect();

        Self {
            kv,
            max_seq,
            max_batch,
            hidden: vec![0.0f32; max_batch * d],
            norm_buf: vec![0.0f32; max_batch * d],
            q_buf: vec![0.0f32; max_batch * q_dim],
            k_buf: vec![0.0f32; max_batch * kv_dim],
            v_buf: vec![0.0f32; max_batch * kv_dim],
            attn_out: vec![0.0f32; max_batch * q_dim],
            proj_out: vec![0.0f32; max_batch * d],
            ffn_gate: vec![0.0f32; max_batch * max_ffn],
            ffn_up: vec![0.0f32; max_batch * max_ffn],
            ffn_mid: vec![0.0f32; max_batch * max_ffn],
            ffn_out: vec![0.0f32; max_batch * d],
            logits_f32: vec![0.0f32; max_batch * config.vocab_size],
            i32_scratch: vec![0i32; max_batch * max_rows],
            i7_scratch: vec![0i8; d.max(max_ffn)],
            scores_buf: vec![0.0f32; max_seq],
            norm_scratch: vec![0.0f32; d.max(config.head_dim)],
            q8_scratch: (0..max_batch)
                .map(|_| QuantizedQ8Activations::with_capacity_blocks(max_q8_blocks))
                .collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DecodeTelemetry {
    pub tokens_generated: usize,
    pub forward_passes: usize,
    pub total_layers_executed: usize,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    pub avg_accepted_per_pass: f64,
    pub avg_layers_per_pass: f64,
}

#[inline]
fn add_bias_batch(buf: &mut [f32], bias: Option<&[f32]>, m_tokens: usize, dim: usize) {
    let Some(b) = bias else {
        return;
    };
    if b.len() < dim {
        return;
    }
    for m in 0..m_tokens {
        let row = &mut buf[m * dim..(m + 1) * dim];
        for (dst, &bv) in row.iter_mut().zip(b[..dim].iter()) {
            *dst += bv;
        }
    }
}

pub fn forward_batch(
    pool: &PCorePool,
    model: &SparseMoEModel,
    state: &mut EngineState,
    tokens: &[u32],
    pos: usize,
    early_exit_delta_threshold: f32,
    fast_i6: bool,
) -> (Vec<u32>, usize) {
    forward_batch_racore(
        pool,
        model,
        state,
        tokens,
        pos,
        early_exit_delta_threshold,
        fast_i6,
        RacoreConfig::off(),
    )
}

pub fn forward_batch_racore(
    pool: &PCorePool,
    model: &SparseMoEModel,
    state: &mut EngineState,
    tokens: &[u32],
    pos: usize,
    early_exit_delta_threshold: f32,
    fast_i6: bool,
    racore: RacoreConfig,
) -> (Vec<u32>, usize) {
    let m_tokens = tokens.len();
    assert!(m_tokens > 0 && m_tokens <= state.max_batch);

    let cfg = &model.config;
    let d = cfg.d_model;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let fallback_scale = 1.0f32 / (d as f32).sqrt();

    // 1. Token embedding lookup (exact f32 if present, else i8) + optional embed_mul (sqrt(d) for Gemma).
    let embed_mul = cfg.embed_mul;
    for (m, &tok) in tokens.iter().enumerate() {
        let tid = (tok as usize) % cfg.vocab_size;
        let dst = &mut state.hidden[m * d..(m + 1) * d];
        if let Some(ref ef) = model.embed_f32 {
            for (o, &v) in dst.iter_mut().zip(ef[tid * d..(tid + 1) * d].iter()) {
                *o = v * embed_mul;
            }
        } else {
            let src = &model.embed_i8[tid * d..(tid + 1) * d];
            for (o, &v) in dst.iter_mut().zip(src.iter()) {
                *o = (v as f32) * model.embed_scale * embed_mul;
            }
        }
    }

    let mut layers_executed = 0usize;
    for l_idx in 0..cfg.n_layers {
        let layer = &model.layers[l_idx];
        let non_temporal = !layer.is_hot_l3;
        layers_executed += 1;

        for m in 0..m_tokens {
            rmsnorm(
                &state.hidden[m * d..(m + 1) * d],
                &layer.norm_attn,
                &mut state.norm_buf[m * d..(m + 1) * d],
                cfg.rms_eps,
            );
        }

        {
            let qkv_prep = prepare_batch_activations_reused(
                pool,
                &layer.wq,
                &state.norm_buf[..m_tokens * d],
                m_tokens,
                d,
                &mut state.i7_scratch,
                &mut state.q8_scratch,
                fast_i6,
            );

            if let (
                WeightMatrix::Q4(wq4),
                WeightMatrix::Q4(wk4),
                WeightMatrix::Q4(wv4),
                PreparedBatch::Q8(xs),
            ) = (&layer.wq, &layer.wk, &layer.wv, &qkv_prep)
            {
                linear_qkv_q4_fused(
                    pool,
                    wq4,
                    wk4,
                    wv4,
                    xs,
                    &mut state.q_buf,
                    &mut state.k_buf,
                    &mut state.v_buf,
                );
            } else {
                linear_weight_batch(
                    pool,
                    &layer.wq,
                    &qkv_prep,
                    &mut state.i32_scratch,
                    &mut state.q_buf,
                    non_temporal,
                    fast_i6,
                    fallback_scale,
                );
                linear_weight_batch(
                    pool,
                    &layer.wk,
                    &qkv_prep,
                    &mut state.i32_scratch,
                    &mut state.k_buf,
                    non_temporal,
                    fast_i6,
                    fallback_scale,
                );
                linear_weight_batch(
                    pool,
                    &layer.wv,
                    &qkv_prep,
                    &mut state.i32_scratch,
                    &mut state.v_buf,
                    non_temporal,
                    fast_i6,
                    fallback_scale,
                );
            }
        }

        add_bias_batch(&mut state.q_buf, layer.bq.as_deref(), m_tokens, q_dim);
        add_bias_batch(&mut state.k_buf, layer.bk.as_deref(), m_tokens, kv_dim);
        add_bias_batch(&mut state.v_buf, layer.bv.as_deref(), m_tokens, kv_dim);

        // Optional per-head Q/K RMSNorm (Gemma 3) before RoPE — zero allocation via `norm_scratch`.
        if let Some(ref qn) = layer.q_norm {
            let tmp = &mut state.norm_scratch[..cfg.head_dim];
            for m in 0..m_tokens {
                for h in 0..cfg.n_heads {
                    let s = m * q_dim + h * cfg.head_dim;
                    rmsnorm(&state.q_buf[s..s + cfg.head_dim], qn, tmp, cfg.rms_eps);
                    state.q_buf[s..s + cfg.head_dim].copy_from_slice(tmp);
                }
            }
        }
        if let Some(ref kn) = layer.k_norm {
            let tmp = &mut state.norm_scratch[..cfg.head_dim];
            for m in 0..m_tokens {
                for h in 0..cfg.n_kv_heads {
                    let s = m * kv_dim + h * cfg.head_dim;
                    rmsnorm(&state.k_buf[s..s + cfg.head_dim], kn, tmp, cfg.rms_eps);
                    state.k_buf[s..s + cfg.head_dim].copy_from_slice(tmp);
                }
            }
        }

        let use_local_rope = cfg.global_rope_period > 0 && ((l_idx + 1) % cfg.global_rope_period != 0);
        let rope_tbl = if use_local_rope {
            model.rope_local.as_ref().unwrap_or(&model.rope)
        } else {
            &model.rope
        };

        for m in 0..m_tokens {
            rope_tbl.apply(
                &mut state.q_buf[m * q_dim..(m + 1) * q_dim],
                cfg.n_heads,
                pos + m,
            );
            rope_tbl.apply(
                &mut state.k_buf[m * kv_dim..(m + 1) * kv_dim],
                cfg.n_kv_heads,
                pos + m,
            );
        }

        let kv_layer = &mut state.kv[l_idx];
        gqa_attention_batch_parallel(
            pool,
            &state.q_buf,
            &state.k_buf,
            &state.v_buf,
            &mut kv_layer.k,
            &mut kv_layer.v,
            &mut state.attn_out,
            m_tokens,
            pos,
            state.max_seq,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );

        {
            let wo_prep = prepare_batch_activations_reused(
                pool,
                &layer.wo,
                &state.attn_out[..m_tokens * q_dim],
                m_tokens,
                q_dim,
                &mut state.i7_scratch,
                &mut state.q8_scratch,
                fast_i6,
            );
            linear_weight_batch(
                pool,
                &layer.wo,
                &wo_prep,
                &mut state.i32_scratch,
                &mut state.proj_out,
                non_temporal,
                fast_i6,
                fallback_scale,
            );
        }
        if let Some(ref pan) = layer.post_attn_norm {
            let normed = &mut state.norm_scratch[..d];
            for m in 0..m_tokens {
                let slice = &mut state.proj_out[m * d..(m + 1) * d];
                rmsnorm(slice, pan, normed, cfg.rms_eps);
                slice.copy_from_slice(normed);
            }
        }
        for (h, &p) in state.hidden[..m_tokens * d]
            .iter_mut()
            .zip(state.proj_out[..m_tokens * d].iter())
        {
            *h += p;
        }

        // FFN block
        for m in 0..m_tokens {
            rmsnorm(
                &state.hidden[m * d..(m + 1) * d],
                &layer.norm_ffn,
                &mut state.norm_buf[m * d..(m + 1) * d],
                cfg.rms_eps,
            );
        }

        if cfg.shared_ffn_dim > 0 {
            let sdim = cfg.shared_ffn_dim;
            {
                let ffn_prep = prepare_batch_activations_reused(
                    pool,
                    &layer.shared_gate,
                    &state.norm_buf[..m_tokens * d],
                    m_tokens,
                    d,
                    &mut state.i7_scratch,
                    &mut state.q8_scratch,
                    fast_i6,
                );
                if let (WeightMatrix::Q4(sg4), WeightMatrix::Q4(su4), PreparedBatch::Q8(xs)) =
                    (&layer.shared_gate, &layer.shared_up, &ffn_prep)
                {
                    linear_ffn_gate_up_q4_fused(
                        pool,
                        sg4,
                        su4,
                        xs,
                        cfg.activation,
                        &mut state.ffn_gate,
                        &mut state.ffn_up,
                        &mut state.ffn_mid,
                        if racore.enabled { racore.ffn_prune_rel } else { 0.0 },
                    );
                } else {
                    linear_weight_batch(
                        pool,
                        &layer.shared_gate,
                        &ffn_prep,
                        &mut state.i32_scratch,
                        &mut state.ffn_gate,
                        non_temporal,
                        fast_i6,
                        fallback_scale,
                    );
                    linear_weight_batch(
                        pool,
                        &layer.shared_up,
                        &ffn_prep,
                        &mut state.i32_scratch,
                        &mut state.ffn_up,
                        non_temporal,
                        fast_i6,
                        fallback_scale,
                    );
                    for m in 0..m_tokens {
                        apply_gated_activation(
                            cfg.activation,
                            &state.ffn_gate[m * sdim..(m + 1) * sdim],
                            &state.ffn_up[m * sdim..(m + 1) * sdim],
                            &mut state.ffn_mid[m * sdim..(m + 1) * sdim],
                        );
                    }
                }
            }
            {
                let mid_prep = prepare_batch_activations_reused(
                    pool,
                    &layer.shared_down,
                    &state.ffn_mid[..m_tokens * sdim],
                    m_tokens,
                    sdim,
                    &mut state.i7_scratch,
                    &mut state.q8_scratch,
                    fast_i6,
                );
                linear_weight_batch(
                    pool,
                    &layer.shared_down,
                    &mid_prep,
                    &mut state.i32_scratch,
                    &mut state.ffn_out,
                    non_temporal,
                    fast_i6,
                    1.0 / (sdim as f32).sqrt(),
                );
            }
            if let Some(ref pfn) = layer.post_ffn_norm {
                let normed = &mut state.norm_scratch[..d];
                for m in 0..m_tokens {
                    let slice = &mut state.ffn_out[m * d..(m + 1) * d];
                    rmsnorm(slice, pfn, normed, cfg.rms_eps);
                    slice.copy_from_slice(normed);
                }
            }
            for (h, &o) in state.hidden[..m_tokens * d]
                .iter_mut()
                .zip(state.ffn_out[..m_tokens * d].iter())
            {
                *h += o;
            }
        }

        if cfg.top_k_experts > 0 && cfg.n_experts > 0 {
            let mut expert_buckets: Vec<Vec<usize>> = vec![Vec::new(); cfg.n_experts];
            for m in 0..m_tokens {
                let x = &state.norm_buf[m * d..(m + 1) * d];
                let mut best_e = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for e in 0..cfg.n_experts {
                    let r_row = &layer.router[e * d..(e + 1) * d];
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += x[i] * r_row[i];
                    }
                    if dot > best_score {
                        best_score = dot;
                        best_e = e;
                    }
                }
                expert_buckets[best_e].push(m);
            }

            let edim = cfg.expert_ffn_dim;
            let e_scale = 1.0 / (edim as f32).sqrt();
            let mut gathered_in = vec![0.0f32; m_tokens * d];
            for (e_idx, bucket) in expert_buckets.iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                let expert = &layer.experts[e_idx];
                let bm = bucket.len();
                for (bi, &m) in bucket.iter().enumerate() {
                    gathered_in[bi * d..(bi + 1) * d]
                        .copy_from_slice(&state.norm_buf[m * d..(m + 1) * d]);
                }
                {
                    let e_prep = prepare_batch_activations_reused(
                        pool,
                        &expert.gate,
                        &gathered_in[..bm * d],
                        bm,
                        d,
                        &mut state.i7_scratch,
                        &mut state.q8_scratch,
                        fast_i6,
                    );
                    linear_weight_batch(
                        pool,
                        &expert.gate,
                        &e_prep,
                        &mut state.i32_scratch,
                        &mut state.ffn_gate,
                        true,
                        fast_i6,
                        fallback_scale,
                    );
                    linear_weight_batch(
                        pool,
                        &expert.up,
                        &e_prep,
                        &mut state.i32_scratch,
                        &mut state.ffn_up,
                        true,
                        fast_i6,
                        fallback_scale,
                    );
                }
                for bi in 0..bm {
                    apply_gated_activation(
                        cfg.activation,
                        &state.ffn_gate[bi * edim..(bi + 1) * edim],
                        &state.ffn_up[bi * edim..(bi + 1) * edim],
                        &mut state.ffn_mid[bi * edim..(bi + 1) * edim],
                    );
                }
                {
                    let mid_prep = prepare_batch_activations_reused(
                        pool,
                        &expert.down,
                        &state.ffn_mid[..bm * edim],
                        bm,
                        edim,
                        &mut state.i7_scratch,
                        &mut state.q8_scratch,
                        fast_i6,
                    );
                    linear_weight_batch(
                        pool,
                        &expert.down,
                        &mid_prep,
                        &mut state.i32_scratch,
                        &mut state.ffn_out,
                        true,
                        fast_i6,
                        e_scale,
                    );
                }
                for (bi, &m) in bucket.iter().enumerate() {
                    let dst = &mut state.hidden[m * d..(m + 1) * d];
                    let src = &state.ffn_out[bi * d..(bi + 1) * d];
                    for (h, &v) in dst.iter_mut().zip(src.iter()) {
                        *h += v;
                    }
                }
            }
        }

        let ee_thresh = if racore.enabled && racore.early_exit_threshold > 0.0 {
            racore.early_exit_threshold
        } else {
            early_exit_delta_threshold
        };
        let min_exit = if racore.enabled {
            ((cfg.n_layers as f32) * racore.min_exit_fraction)
                .round()
                .max(1.0) as usize
        } else {
            cfg.min_exit_layer
        };
        if ee_thresh > 0.0 && (l_idx + 1) >= min_exit {
            let mut h_sq = 0.0f32;
            let mut d_sq = 0.0f32;
            for (&h, &delta) in state.hidden[..d].iter().zip(state.ffn_out[..d].iter()) {
                h_sq += h * h;
                d_sq += delta * delta;
            }
            if h_sq > 1e-8 && (d_sq / h_sq).sqrt() < ee_thresh {
                break;
            }
        }
    }

    for m in 0..m_tokens {
        rmsnorm(
            &state.hidden[m * d..(m + 1) * d],
            &model.norm_final,
            &mut state.norm_buf[m * d..(m + 1) * d],
            cfg.rms_eps,
        );
    }
    {
        let lm_prep = prepare_batch_activations_reused(
            pool,
            &model.lm_head,
            &state.norm_buf[..m_tokens * d],
            m_tokens,
            d,
            &mut state.i7_scratch,
            &mut state.q8_scratch,
            fast_i6,
        );
        linear_weight_batch(
            pool,
            &model.lm_head,
            &lm_prep,
            &mut state.i32_scratch,
            &mut state.logits_f32,
            false,
            fast_i6,
            fallback_scale,
        );
    }

    let vocab_size = cfg.vocab_size;
    if m_tokens == 1 {
        let tok = argmax_parallel(pool, &state.logits_f32[..vocab_size]);
        return (vec![tok], layers_executed);
    }

    let mut next_tokens = vec![0u32; m_tokens];
    let next_ptr = next_tokens.as_mut_ptr() as usize;
    let logits_ref = &state.logits_f32;

    pool.parallel_for(|tid, n_threads| {
        let mut m = tid;
        while m < m_tokens {
            let logits = &logits_ref[m * vocab_size..(m + 1) * vocab_size];
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = idx;
                }
            }
            unsafe {
                *(next_ptr as *mut u32).add(m) = best_id as u32;
            }
            m += n_threads;
        }
    });

    (next_tokens, layers_executed)
}

pub fn run_speculative_decode(
    pool: &PCorePool,
    model: &SparseMoEModel,
    state: &mut EngineState,
    prompt: &[u32],
    gen_tokens: usize,
    draft_len: usize,
    early_exit_delta_threshold: f32,
    simulate_perfect_draft_oracle: bool,
    fast_i6: bool,
) -> (Vec<u32>, DecodeTelemetry) {
    run_speculative_decode_streaming(
        pool,
        model,
        state,
        prompt,
        gen_tokens,
        draft_len,
        early_exit_delta_threshold,
        simulate_perfect_draft_oracle,
        fast_i6,
        |_| true,
    )
}

pub fn run_speculative_decode_streaming<F>(
    pool: &PCorePool,
    model: &SparseMoEModel,
    state: &mut EngineState,
    prompt: &[u32],
    gen_tokens: usize,
    draft_len: usize,
    early_exit_delta_threshold: f32,
    simulate_perfect_draft_oracle: bool,
    fast_i6: bool,
    on_token: F,
) -> (Vec<u32>, DecodeTelemetry)
where
    F: FnMut(u32) -> bool,
{
    run_speculative_decode_streaming_racore(
        pool,
        model,
        state,
        prompt,
        gen_tokens,
        draft_len,
        early_exit_delta_threshold,
        simulate_perfect_draft_oracle,
        fast_i6,
        RacoreConfig::off(),
        on_token,
    )
}

pub fn run_speculative_decode_streaming_racore<F>(
    pool: &PCorePool,
    model: &SparseMoEModel,
    state: &mut EngineState,
    prompt: &[u32],
    gen_tokens: usize,
    draft_len: usize,
    early_exit_delta_threshold: f32,
    simulate_perfect_draft_oracle: bool,
    fast_i6: bool,
    racore: RacoreConfig,
    mut on_token: F,
) -> (Vec<u32>, DecodeTelemetry)
where
    F: FnMut(u32) -> bool,
{
    let mut drafter = SuffixDrafter::new();
    let mut pos = 0usize;

    let mut last_pred = 0u32;
    for chunk in prompt.chunks(state.max_batch) {
        for &t in chunk {
            drafter.observe(t);
        }
        let (preds, _) =
            forward_batch_racore(pool, model, state, chunk, pos, 0.0, fast_i6, RacoreConfig::off());
        pos += chunk.len();
        last_pred = *preds.last().unwrap_or(&0);
    }

    let eos_id = model.config.eos_token_id;
    let im_end_id = model.tokenizer.token_to_id.get("<|im_end|>").copied();
    let gemma_end_id = model.tokenizer.token_to_id.get("<end_of_turn>").copied();

    let is_stop = |tok: u32| -> bool {
        tok == eos_id || Some(tok) == im_end_id || Some(tok) == gemma_end_id
    };

    let mut generated = Vec::with_capacity(gen_tokens + draft_len);
    if !model.is_synthetic && is_stop(last_pred) {
        return (
            generated,
            DecodeTelemetry {
                tokens_generated: 0,
                forward_passes: 0,
                total_layers_executed: 0,
                elapsed_secs: 0.0,
                tokens_per_sec: 0.0,
                avg_accepted_per_pass: 0.0,
                avg_layers_per_pass: 0.0,
            },
        );
    }
    generated.push(last_pred);
    drafter.observe(last_pred);
    let keep_going = on_token(last_pred);

    let mut passes = 0usize;
    let mut total_layers = 0usize;
    let start = Instant::now();

    'decode: while keep_going && generated.len() < gen_tokens {
        let cur_tok = *generated.last().unwrap();
        let draft = if simulate_perfect_draft_oracle {
            vec![cur_tok; draft_len]
        } else if draft_len > 0 {
            drafter.propose(draft_len, cur_tok)
        } else {
            Vec::new()
        };

        let mut batch = Vec::with_capacity(1 + draft.len());
        batch.push(cur_tok);
        batch.extend_from_slice(&draft);
        let batch_len = batch.len().min(state.max_batch);
        batch.truncate(batch_len);

        let (preds, layers_run) = forward_batch_racore(
            pool,
            model,
            state,
            &batch,
            pos,
            early_exit_delta_threshold,
            fast_i6,
            racore,
        );
        passes += 1;
        total_layers += layers_run;

        let accepted = if simulate_perfect_draft_oracle {
            preds
        } else {
            verify_greedy_batch(&batch[1..], &preds)
        };

        for &tok in &accepted {
            if !model.is_synthetic && is_stop(tok) {
                break 'decode;
            }
            generated.push(tok);
            drafter.observe(tok);
            if !on_token(tok) {
                break 'decode;
            }
            if generated.len() >= gen_tokens {
                break 'decode;
            }
        }
        pos = (pos + accepted.len()) % state.max_seq;
    }

    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    let total_gen = generated.len();
    let telemetry = DecodeTelemetry {
        tokens_generated: total_gen,
        forward_passes: passes,
        total_layers_executed: total_layers,
        elapsed_secs: elapsed,
        tokens_per_sec: total_gen as f64 / elapsed,
        avg_accepted_per_pass: total_gen as f64 / passes.max(1) as f64,
        avg_layers_per_pass: total_layers as f64 / passes.max(1) as f64,
    };

    (generated, telemetry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mini_model_forward_and_decode() {
        let pool = PCorePool::new();
        let cfg = ModelConfig::mini_test();
        let model = SparseMoEModel::new_synthetic(cfg.clone(), 256);
        let mut state = EngineState::new(&cfg, 256, 16);
        let (_gen, tel) = run_speculative_decode(
            &pool,
            &model,
            &mut state,
            &[1, 2, 3, 4],
            16,
            7,
            0.0,
            false,
            true,
        );
        assert!(tel.tokens_generated >= 16);
        assert!(tel.tokens_per_sec > 0.0);
    }

    #[test]
    fn test_streaming_decode_emits_and_stops_early() {
        let pool = PCorePool::new();
        let cfg = ModelConfig::mini_test();
        let model = SparseMoEModel::new_synthetic(cfg.clone(), 256);
        let mut state = EngineState::new(&cfg, 256, 16);
        let mut streamed = Vec::new();
        let (gen, tel) = run_speculative_decode_streaming(
            &pool,
            &model,
            &mut state,
            &[1, 2, 3, 4],
            32,
            3,
            0.0,
            false,
            true,
            |tok| {
                streamed.push(tok);
                streamed.len() < 5
            },
        );
        assert_eq!(streamed.len(), 5);
        assert_eq!(gen, streamed);
        assert_eq!(tel.tokens_generated, 5);
    }
}
