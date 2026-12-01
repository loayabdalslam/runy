#!/usr/bin/env python3
"""
RUNNY Universal Streaming Model-to-RNY (RNY4) Converter Framework
Converts HuggingFace Hub repos (--hf), Safetensors, PyTorch (.pt/.pth/.bin), GGUF (.gguf),
Ollama local models (ollama:<tag>), ONNX (.onnx), or RUNNY presets into 64-byte aligned RNY4 containers.

Uses tensor-by-tensor streaming + chunked Q4/i8 packing so even 4B-7B+ models convert cleanly on 16 GB RAM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

MAGIC_V4 = b"RNY4"
VERSION_4 = 4
N_TILE = 16
K_TILE = 8
Q4_BLOCK = 32

DTYPE_TERNARY_158 = 0
DTYPE_F32 = 1
DTYPE_I8 = 2
DTYPE_Q4_DATA = 3
DTYPE_Q4_SCALES = 4

PLACE_HOT_L3 = 0
PLACE_COLD_DRAM = 1

ACT_RELU2 = 0
ACT_SILU = 1
ACT_GELU = 2


def absmean_ternary_quantize(w: np.ndarray) -> Tuple[np.ndarray, float]:
    wf = np.asarray(w, dtype=np.float32)
    gamma = float(np.mean(np.abs(wf)))
    if gamma < 1e-12:
        return np.zeros(wf.shape, dtype=np.int8), 1.0
    q = np.clip(np.round(wf / gamma), -1.0, 1.0).astype(np.int8)
    return q, gamma


def pack_ternary_matrix(w_ternary: np.ndarray) -> bytes:
    if w_ternary.ndim != 2:
        w_ternary = w_ternary.reshape(w_ternary.shape[0], -1)
    rows, cols = w_ternary.shape
    padded_rows = ((rows + N_TILE - 1) // N_TILE) * N_TILE
    padded_cols = ((cols + K_TILE - 1) // K_TILE) * K_TILE

    if padded_rows != rows or padded_cols != cols:
        padded = np.zeros((padded_rows, padded_cols), dtype=np.int8)
        padded[:rows, :cols] = w_ternary
    else:
        padded = np.ascontiguousarray(w_ternary, dtype=np.int8)

    n_tiles = padded_rows // N_TILE
    k_tiles = padded_cols // K_TILE

    tiled = padded.reshape(n_tiles, N_TILE, k_tiles, K_TILE).transpose(0, 2, 1, 3)
    p0 = ((tiled[..., 0] + 1) * 3 + (tiled[..., 1] + 1)).astype(np.uint8)
    p1 = ((tiled[..., 2] + 1) * 3 + (tiled[..., 3] + 1)).astype(np.uint8)
    p2 = ((tiled[..., 4] + 1) * 3 + (tiled[..., 5] + 1)).astype(np.uint8)
    p3 = ((tiled[..., 6] + 1) * 3 + (tiled[..., 7] + 1)).astype(np.uint8)

    b_lo = p0 | (p1 << 4)
    b_hi = p2 | (p3 << 4)
    return np.concatenate([b_lo, b_hi], axis=-1).tobytes()


def pack_q4_matrix(w: np.ndarray) -> Tuple[bytes, bytes]:
    """Chunked vectorized NumPy Q4_0 packer matching `PackedQ4Matrix::from_f32` with tiny peak RAM."""
    if w.ndim != 2:
        w = w.reshape(w.shape[0], -1)
    rows, cols = w.shape
    padded_cols = ((cols + Q4_BLOCK - 1) // Q4_BLOCK) * Q4_BLOCK
    n_blocks = padded_cols // Q4_BLOCK

    packed_chunks: List[bytes] = []
    scale_chunks: List[bytes] = []
    chunk_rows = 4096

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        sub = np.asarray(w[r0:r1], dtype=np.float32)
        if padded_cols != cols:
            padded = np.zeros((r1 - r0, padded_cols), dtype=np.float32)
            padded[:, :cols] = sub
        else:
            padded = np.ascontiguousarray(sub, dtype=np.float32)

        w_blk = padded.reshape(r1 - r0, n_blocks, Q4_BLOCK)
        max_abs = np.max(np.abs(w_blk), axis=-1, keepdims=True)
        scales = np.where(max_abs > 1e-12, max_abs / 7.0, 0.0).astype(np.float32)
        inv_scale = np.where(scales > 0.0, 1.0 / scales, 0.0)
        q = np.clip(np.round(w_blk * inv_scale), -8.0, 7.0).astype(np.int32)
        u = (q + 8).astype(np.uint8)
        packed = (u[..., :16] | (u[..., 16:] << 4)).astype(np.uint8)
        packed_chunks.append(packed.tobytes())
        scale_chunks.append(scales.reshape(-1).astype("<f4").tobytes())

    return b"".join(packed_chunks), b"".join(scale_chunks)


def quantize_embed_i8(w: np.ndarray) -> Tuple[bytes, float]:
    """Chunked i8 quantization so 262k x 2560 embeddings never spike RAM."""
    rows = w.shape[0]
    chunk_rows = 8192
    max_abs = 0.0
    for r0 in range(0, rows, chunk_rows):
        sub = w[r0:min(rows, r0 + chunk_rows)]
        cur = float(np.max(np.abs(sub))) if sub.size else 0.0
        if cur > max_abs:
            max_abs = cur
    if max_abs < 1e-12:
        return np.zeros(w.shape, dtype=np.int8).tobytes(), 1.0 / 63.0
    scale = max_abs / 63.0
    inv_scale = 63.0 / max_abs
    chunks: List[bytes] = []
    for r0 in range(0, rows, chunk_rows):
        sub = np.asarray(w[r0:min(rows, r0 + chunk_rows)], dtype=np.float32)
        q = np.clip(np.round(sub * inv_scale), -63.0, 63.0).astype(np.int8)
        chunks.append(q.tobytes())
    return b"".join(chunks), scale


def map_hf_tensor_name(name: str) -> str:
    if name in ("model.embed_tokens.weight", "tok_embeddings.weight", "transformer.wte.weight", "token_embd.weight", "language_model.model.embed_tokens.weight"):
        return "embed"
    if name in ("model.norm.weight", "norm.weight", "transformer.ln_f.weight", "output_norm.weight", "language_model.model.norm.weight"):
        return "norm_final"
    if name in ("lm_head.weight", "output.weight", "language_model.lm_head.weight"):
        return "lm_head"

    if name.startswith(("v.blk.", "mm.", "vision_tower.", "multi_modal_projector.")):
        return ""

    mg = re.match(r"blk\.(\d+)\.(.+)", name)
    if mg:
        l, rest = mg.group(1), mg.group(2)
        gmap = {
            "attn_norm.weight": f"layers.{l}.norm_attn",
            "ffn_norm.weight": f"layers.{l}.norm_ffn",
            "post_attention_norm.weight": f"layers.{l}.post_attn_norm",
            "post_ffw_norm.weight": f"layers.{l}.post_ffn_norm",
            "attn_q_norm.weight": f"layers.{l}.attn.q_norm",
            "attn_k_norm.weight": f"layers.{l}.attn.k_norm",
            "attn_q.weight": f"layers.{l}.attn.wq",
            "attn_k.weight": f"layers.{l}.attn.wk",
            "attn_v.weight": f"layers.{l}.attn.wv",
            "attn_output.weight": f"layers.{l}.attn.wo",
            "attn_q.bias": f"layers.{l}.attn.bq",
            "attn_k.bias": f"layers.{l}.attn.bk",
            "attn_v.bias": f"layers.{l}.attn.bv",
            "ffn_gate.weight": f"layers.{l}.shared.gate",
            "ffn_up.weight": f"layers.{l}.shared.up",
            "ffn_down.weight": f"layers.{l}.shared.down",
        }
        if rest in gmap:
            return gmap[rest]

    m = re.match(r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.(.+)", name)
    if not m:
        return name
    l, rest = m.group(1), m.group(2)
    mapping = {
        "input_layernorm.weight": f"layers.{l}.norm_attn",
        "post_attention_layernorm.weight": f"layers.{l}.norm_ffn",
        "pre_feedforward_layernorm.weight": f"layers.{l}.norm_ffn",
        "post_feedforward_layernorm.weight": f"layers.{l}.post_ffn_norm",
        "self_attn.q_norm.weight": f"layers.{l}.attn.q_norm",
        "self_attn.k_norm.weight": f"layers.{l}.attn.k_norm",
        "self_attn.q_proj.weight": f"layers.{l}.attn.wq",
        "self_attn.k_proj.weight": f"layers.{l}.attn.wk",
        "self_attn.v_proj.weight": f"layers.{l}.attn.wv",
        "self_attn.o_proj.weight": f"layers.{l}.attn.wo",
        "self_attn.q_proj.bias": f"layers.{l}.attn.bq",
        "self_attn.k_proj.bias": f"layers.{l}.attn.bk",
        "self_attn.v_proj.bias": f"layers.{l}.attn.bv",
        "mlp.gate_proj.weight": f"layers.{l}.shared.gate",
        "mlp.up_proj.weight": f"layers.{l}.shared.up",
        "mlp.down_proj.weight": f"layers.{l}.shared.down",
        "mlp.shared_expert.gate_proj.weight": f"layers.{l}.shared.gate",
        "mlp.shared_expert.up_proj.weight": f"layers.{l}.shared.up",
        "mlp.shared_expert.down_proj.weight": f"layers.{l}.shared.down",
        "block_sparse_moe.gate.weight": f"layers.{l}.router",
        "mlp.gate.weight": f"layers.{l}.router",
    }
    if rest in mapping:
        return mapping[rest]

    em = re.match(r"(?:block_sparse_moe|mlp)\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight", rest)
    if em:
        e, proj = em.group(1), em.group(2)
        proj_map = {"w1": "gate", "gate_proj": "gate", "w3": "up", "up_proj": "up", "w2": "down", "down_proj": "down"}
        return f"layers.{l}.experts.{e}.{proj_map[proj]}"

    return name


def load_hf_tokenizer(model_dir: Path) -> Tuple[List[str], List[str]]:
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.exists():
        return [], []
    try:
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        vocab_dict = data.get("model", {}).get("vocab", {})
        max_id = max(vocab_dict.values()) if vocab_dict else -1
        for added in data.get("added_tokens", []):
            idx = added.get("id")
            if isinstance(idx, int) and idx > max_id:
                max_id = idx
        vocab = [""] * (max_id + 1) if max_id >= 0 else []
        for tok, idx in vocab_dict.items():
            vocab[idx] = tok
        for added in data.get("added_tokens", []):
            idx = added.get("id")
            if isinstance(idx, int) and 0 <= idx < len(vocab):
                vocab[idx] = added.get("content", vocab[idx])
        raw_merges = data.get("model", {}).get("merges", [])
        merges: List[str] = []
        for m in raw_merges:
            if isinstance(m, list) and len(m) == 2:
                merges.append(f"{m[0]} {m[1]}")
            elif isinstance(m, str):
                merges.append(m)
        return vocab, merges
    except Exception:
        return [], []


def infer_config_from_hf(model_dir: Path, tensor_names: List[str], embed_shape: Optional[Tuple[int, int]]) -> Dict[str, int | float | bool]:
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        c = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = c.get("text_config", c)
        model_type = str(tc.get("model_type", c.get("model_type", ""))).lower()
        is_gemma = "gemma" in model_type
        d_model = int(tc.get("hidden_size", 2048))
        n_heads = int(tc.get("num_attention_heads", 16))
        n_kv_heads = int(tc.get("num_key_value_heads", n_heads))
        head_dim = int(tc.get("head_dim", d_model // max(1, n_heads)))
        n_layers = int(tc.get("num_hidden_layers", 28))
        n_experts = int(tc.get("num_local_experts", tc.get("n_routed_experts", 0)))
        top_k = int(tc.get("num_experts_per_tok", 1 if n_experts > 0 else 0))
        inter = int(tc.get("intermediate_size", d_model * 2))
        shared_ffn = int(tc.get("shared_expert_intermediate_size", inter if n_experts == 0 else inter))
        expert_ffn = int(tc.get("moe_intermediate_size", inter)) if n_experts > 0 else 0
        hidden_act = str(tc.get("hidden_act", tc.get("hidden_activation", "gelu" if is_gemma else "silu"))).lower()
        act = ACT_GELU if "gelu" in hidden_act else (ACT_RELU2 if "relu" in hidden_act else ACT_SILU)
        eos = tc.get("eos_token_id", c.get("eos_token_id", 2))
        if isinstance(eos, list):
            eos = eos[0]
        bos = tc.get("bos_token_id", c.get("bos_token_id", 1))
        if isinstance(bos, list):
            bos = bos[0]
        if bos is None:
            bos = eos
        return {
            "vocab_size": int(tc.get("vocab_size", 32000)),
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "shared_ffn_dim": shared_ffn,
            "expert_ffn_dim": expert_ffn,
            "n_experts": n_experts,
            "top_k_experts": top_k,
            "min_exit_layer": max(2, n_layers // 4),
            "early_exit_confidence": 0.0,
            "activation": act,
            "tie_word_embeddings": bool(tc.get("tie_word_embeddings", is_gemma)),
            "rope_theta": float(tc.get("rope_theta", 1000000.0 if "gemma3" in model_type else 10000.0)),
            "rms_eps": float(tc.get("rms_norm_eps", 1e-6 if is_gemma else 1e-5)),
            "bos_token_id": int(bos or 1),
            "eos_token_id": int(eos or 2),
            "embed_mul": math.sqrt(d_model) if is_gemma else 1.0,
            "rope_theta_local": float(tc.get("rope_local_base_freq", 10000.0)) if "gemma3" in model_type else 0.0,
            "global_rope_period": 6 if "gemma3" in model_type else 0,
        }

    vocab_size, d_model = embed_shape if embed_shape is not None else (32000, 128)
    layer_ids = [int(m.group(1)) for k in tensor_names for m in [re.search(r"layers\.(\d+)\.", k)] if m]
    n_layers = (max(layer_ids) + 1) if layer_ids else 1
    return {
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "n_heads": max(1, int(d_model) // 64),
        "n_kv_heads": max(1, int(d_model) // 128),
        "head_dim": min(64, int(d_model)),
        "shared_ffn_dim": int(d_model) * 2,
        "expert_ffn_dim": 0,
        "n_experts": 0,
        "top_k_experts": 0,
        "min_exit_layer": max(2, int(n_layers) // 4),
        "early_exit_confidence": 0.0,
        "activation": ACT_SILU,
        "tie_word_embeddings": "lm_head" not in tensor_names,
        "rope_theta": 10000.0,
        "rms_eps": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "embed_mul": 1.0,
        "rope_theta_local": 0.0,
        "global_rope_period": 0,
    }


def infer_config_from_gguf(reader, has_lm_head: bool, embed_shape: Optional[Tuple[int, int]]) -> Dict[str, int | float | bool]:
    def get_val(key: str, default=None):
        if key in reader.fields:
            try:
                return reader.fields[key].contents()
            except Exception:
                return default
        return default

    arch = str(get_val("general.architecture", "llama")).lower()
    is_gemma = "gemma" in arch
    is_gemma3 = "gemma3" in arch

    vocab_size, d_model = embed_shape if embed_shape is not None else (
        int(get_val(f"{arch}.vocab_size", 32000)),
        int(get_val(f"{arch}.embedding_length", 2048)),
    )
    n_layers = int(get_val(f"{arch}.block_count", 1))
    n_heads = int(get_val(f"{arch}.attention.head_count", 8))
    n_kv_heads = int(get_val(f"{arch}.attention.head_count_kv", n_heads))
    head_dim = int(get_val(f"{arch}.attention.key_length", d_model // max(1, n_heads)))
    shared_ffn = int(get_val(f"{arch}.feed_forward_length", d_model * 4))
    rope_theta = float(get_val(f"{arch}.rope.freq_base", 1000000.0 if is_gemma3 else 10000.0))
    rope_local = float(get_val(f"{arch}.rope.freq_base_swa", 10000.0 if is_gemma3 else 0.0))
    rms_eps = float(get_val(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6 if is_gemma else 1e-5))
    bos = int(get_val("tokenizer.ggml.bos_token_id", 2 if is_gemma else 1))
    eos = int(get_val("tokenizer.ggml.eos_token_id", 1 if is_gemma else 2))

    return {
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "n_kv_heads": int(n_kv_heads),
        "head_dim": int(head_dim),
        "shared_ffn_dim": int(shared_ffn),
        "expert_ffn_dim": 0,
        "n_experts": 0,
        "top_k_experts": 0,
        "min_exit_layer": max(2, n_layers // 4),
        "early_exit_confidence": 0.0,
        "activation": ACT_GELU if is_gemma else ACT_SILU,
        "tie_word_embeddings": not has_lm_head,
        "rope_theta": rope_theta,
        "rms_eps": rms_eps,
        "bos_token_id": bos,
        "eos_token_id": eos,
        "embed_mul": math.sqrt(d_model) if is_gemma else 1.0,
        "rope_theta_local": rope_local,
        "global_rope_period": 6 if is_gemma3 else 0,
    }


def ollama_roots() -> List[Path]:
    roots: List[Path] = []
    env_dir = os.environ.get("OLLAMA_MODELS")
    if env_dir:
        roots.append(Path(env_dir))
    roots.append(Path.home() / ".ollama" / "models")
    roots.append(Path("/usr/share/ollama/.ollama/models"))
    return roots


def resolve_ollama_blob(model_tag: str) -> Optional[Path]:
    tag = model_tag[len("ollama:"):] if model_tag.startswith("ollama:") else model_tag
    if ":" in tag:
        repo, ver = tag.rsplit(":", 1)
    else:
        repo, ver = tag, "latest"
    if "/" not in repo:
        repo = f"library/{repo}"
    for ollama_root in ollama_roots():
        manifest = ollama_root / "manifests" / "registry.ollama.ai" / repo / ver
        if not manifest.exists():
            continue
        try:
            m = json.loads(manifest.read_text(encoding="utf-8"))
            for layer in m.get("layers", []):
                if layer.get("mediaType") == "application/vnd.ollama.image.model":
                    digest = layer["digest"].replace(":", "-")
                    blob = ollama_root / "blobs" / digest
                    if blob.exists():
                        return blob
        except Exception:
            pass
    return None


def match_local_ollama_for_hf(path_or_repo: str) -> Optional[Path]:
    low = path_or_repo.lower()
    if "gemma-3-1b" in low or "gemma3-1b" in low:
        return resolve_ollama_blob("gemma3:1b")
    if "gemma-3-4b" in low or "gemma3-4b" in low:
        return resolve_ollama_blob("gemma3:4b")
    return None


def tensor_to_f32_numpy(tensor) -> np.ndarray:
    import torch
    return tensor.detach().to(torch.float32).cpu().numpy()


def open_streaming_source(
    input_str: str,
) -> Tuple[str, Dict[str, int | float | bool], List[str], List[str], Iterator[Tuple[str, np.ndarray]]]:
    if input_str.startswith("ollama:"):
        blob = resolve_ollama_blob(input_str)
        if not blob:
            raise FileNotFoundError(f"Ollama model not found locally: {input_str}")
        input_path = blob
        src_tag = f"ollama-gguf({input_str})"
    else:
        input_path = Path(input_str)
        src_tag = None

    if input_path.is_dir():
        st_files = sorted(input_path.glob("*.safetensors"))
        if st_files:
            from safetensors import safe_open
            is_hf_gemma = False
            cfg_p = input_path / "config.json"
            if cfg_p.exists() and "gemma" in cfg_p.read_text(encoding="utf-8", errors="ignore").lower():
                is_hf_gemma = True
            names: List[str] = []
            embed_shape = None
            for sf in st_files:
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        mk = map_hf_tensor_name(k)
                        if mk:
                            names.append(mk)
                            if mk == "embed":
                                sh = f.get_slice(k).get_shape()
                                embed_shape = (int(sh[0]), int(sh[1]))
            vocab, merges = load_hf_tokenizer(input_path)
            cfg = infer_config_from_hf(input_path, names, embed_shape)

            def iter_st() -> Iterator[Tuple[str, np.ndarray]]:
                for sf in st_files:
                    with safe_open(str(sf), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            mk = map_hf_tensor_name(k)
                            if not mk:
                                continue
                            arr = tensor_to_f32_numpy(f.get_tensor(k))
                            if is_hf_gemma and ("norm" in mk) and arr.ndim == 1:
                                arr = arr + 1.0
                            yield mk, arr

            return "safetensors-hf", cfg, vocab, merges, iter_st()

        gguf_files = sorted(input_path.glob("*.gguf"))
        if gguf_files:
            input_path = gguf_files[0]
        else:
            pt_files = sorted(list(input_path.glob("*.pt")) + list(input_path.glob("*.bin")) + list(input_path.glob("*.pth")))
            if pt_files:
                input_path = pt_files[0]
            else:
                ol_blob = match_local_ollama_for_hf(str(input_path))
                if ol_blob:
                    input_path = ol_blob
                    src_tag = "ollama-gguf-fallback"
                else:
                    raise FileNotFoundError(f"No model weight files found in: {input_path}")

    ext = input_path.suffix.lower()
    if ext == ".safetensors":
        from safetensors import safe_open
        names = []
        embed_shape = None
        with safe_open(str(input_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                mk = map_hf_tensor_name(k)
                if mk:
                    names.append(mk)
                    if mk == "embed":
                        sh = f.get_slice(k).get_shape()
                        embed_shape = (int(sh[0]), int(sh[1]))
        vocab, merges = load_hf_tokenizer(input_path.parent)
        cfg = infer_config_from_hf(input_path.parent, names, embed_shape)

        def iter_single_st() -> Iterator[Tuple[str, np.ndarray]]:
            with safe_open(str(input_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    mk = map_hf_tensor_name(k)
                    if mk:
                        yield mk, tensor_to_f32_numpy(f.get_tensor(k))

        return "safetensors", cfg, vocab, merges, iter_single_st()

    if ext in (".pt", ".pth", ".bin"):
        import torch
        state = torch.load(str(input_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        names = [map_hf_tensor_name(k) for k in state.keys()]
        embed_shape = None
        for k, v in state.items():
            if map_hf_tensor_name(k) == "embed" and hasattr(v, "shape"):
                embed_shape = (int(v.shape[0]), int(v.shape[1]))
                break
        vocab, merges = load_hf_tokenizer(input_path.parent)
        cfg = infer_config_from_hf(input_path.parent, names, embed_shape)

        def iter_pt() -> Iterator[Tuple[str, np.ndarray]]:
            for k in list(state.keys()):
                v = state.pop(k)
                mk = map_hf_tensor_name(k)
                if mk and hasattr(v, "detach"):
                    yield mk, tensor_to_f32_numpy(v)

        return f"pytorch({ext})", cfg, vocab, merges, iter_pt()

    is_gguf_magic = False
    if input_path.is_file():
        try:
            with open(input_path, "rb") as mf:
                is_gguf_magic = (mf.read(4) == b"GGUF")
        except OSError:
            pass

    if ext == ".gguf" or src_tag is not None or is_gguf_magic:
        import gguf
        reader = gguf.GGUFReader(str(input_path))
        vocab: List[str] = []
        merges: List[str] = []
        if "tokenizer.ggml.tokens" in reader.fields:
            f = reader.fields["tokenizer.ggml.tokens"]
            vocab = [bytes(f.parts[p]).decode("utf-8", errors="replace") for p in f.data]
        if "tokenizer.ggml.merges" in reader.fields:
            f = reader.fields["tokenizer.ggml.merges"]
            merges = [bytes(f.parts[p]).decode("utf-8", errors="replace") for p in f.data]

        has_lm_head = False
        embed_shape = None
        for t in reader.tensors:
            mk = map_hf_tensor_name(t.name)
            if mk == "lm_head":
                has_lm_head = True
            elif mk == "embed":
                # GGUF shape is [cols, rows]
                embed_shape = (int(t.shape[1]), int(t.shape[0]))
        cfg = infer_config_from_gguf(reader, has_lm_head, embed_shape)

        def iter_gguf() -> Iterator[Tuple[str, np.ndarray]]:
            for t in reader.tensors:
                mk = map_hf_tensor_name(t.name)
                if not mk:
                    continue
                try:
                    arr = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
                except Exception:
                    arr = np.array(t.data, dtype=np.float32)
                yield mk, arr

        return src_tag or "gguf", cfg, vocab, merges, iter_gguf()

    if ext == ".onnx":
        import onnx
        from onnx import numpy_helper
        model = onnx.load(str(input_path))
        names = [map_hf_tensor_name(init.name) for init in model.graph.initializer]
        cfg = infer_config_from_hf(input_path.parent, names, None)

        def iter_onnx() -> Iterator[Tuple[str, np.ndarray]]:
            for init in model.graph.initializer:
                mk = map_hf_tensor_name(init.name)
                if mk:
                    yield mk, numpy_helper.to_array(init).astype(np.float32)

        return "onnx", cfg, [], [], iter_onnx()

    raise ValueError(f"Unsupported model format: {input_path}")


def stream_convert_to_rny(
    tensor_iter: Iterator[Tuple[str, np.ndarray]],
    cfg: Dict[str, int | float | bool],
    source_format: str,
    vocab: List[str],
    merges: List[str],
    out_path: Path,
    hot_layers: int,
    quant_mode: str,
) -> Dict[str, float | int | str]:
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_payload = out_path.with_suffix(".rny.part")

    descriptors: List[Tuple[str, int, int, int, int, float, int, int]] = []
    running_offset = 0
    hot_bytes = 0
    cold_bytes = 0
    use_q4 = (quant_mode == "q4")
    has_explicit_lm_head = False

    def write_aligned(fp, name: str, rows: int, cols: int, dtype: int, placement: int, scale: float, data: bytes) -> None:
        nonlocal running_offset, hot_bytes, cold_bytes
        fp.write(data)
        rem = len(data) % 64
        if rem:
            fp.write(b"\x00" * (64 - rem))
        descriptors.append((name, rows, cols, dtype, placement, scale, running_offset, len(data)))
        running_offset += ((len(data) + 63) // 64) * 64
        if placement == PLACE_HOT_L3:
            hot_bytes += len(data)
        else:
            cold_bytes += len(data)

    with open(tmp_payload, "wb") as pf:
        for name, arr in tensor_iter:
            if name == "lm_head":
                has_explicit_lm_head = True
            if name == "embed":
                rows, cols = arr.shape[0], arr.shape[1]
                if rows * cols > 150_000_000:
                    eb_bytes, escale = quantize_embed_i8(arr)
                    write_aligned(pf, "embed_i8", rows, cols, DTYPE_I8, PLACE_COLD_DRAM, escale, eb_bytes)
                    del eb_bytes
                else:
                    ef_bytes = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                    write_aligned(pf, "embed_f32", rows, cols, DTYPE_F32, PLACE_COLD_DRAM, 1.0, ef_bytes)
                    del ef_bytes

                if cfg.get("tie_word_embeddings", False) and not has_explicit_lm_head:
                    q_bytes, s_bytes = pack_q4_matrix(arr)
                    write_aligned(pf, "embed.q4", rows, cols, DTYPE_Q4_DATA, PLACE_COLD_DRAM, 1.0, q_bytes)
                    write_aligned(pf, "embed.q4_scales", rows, (cols + Q4_BLOCK - 1) // Q4_BLOCK, DTYPE_Q4_SCALES, PLACE_COLD_DRAM, 1.0, s_bytes)
                    del q_bytes, s_bytes
                del arr
                continue

            if arr.ndim == 1 or "norm" in name or "router" in name or name.endswith((".bq", ".bk", ".bv")):
                wf = np.ascontiguousarray(arr, dtype=np.float32)
                rows = wf.shape[0]
                cols = wf.shape[1] if wf.ndim > 1 else 1
                data = wf.tobytes()
                write_aligned(pf, name, rows, cols, DTYPE_F32, PLACE_HOT_L3, 1.0, data)
                del arr, wf, data
                continue

            if arr.ndim >= 2:
                mat = arr.reshape(arr.shape[0], -1)
                rows, cols = mat.shape
                m = re.match(r"layers\.(\d+)\.", name)
                is_hot = bool(m and int(m.group(1)) < hot_layers and ".experts." not in name)
                placement = PLACE_HOT_L3 if is_hot else PLACE_COLD_DRAM

                if use_q4 or name == "lm_head":
                    q_bytes, s_bytes = pack_q4_matrix(mat)
                    n_blk = (cols + Q4_BLOCK - 1) // Q4_BLOCK
                    write_aligned(pf, f"{name}.q4", rows, cols, DTYPE_Q4_DATA, placement, 1.0, q_bytes)
                    write_aligned(pf, f"{name}.q4_scales", rows, n_blk, DTYPE_Q4_SCALES, placement, 1.0, s_bytes)
                    del q_bytes, s_bytes
                else:
                    q_tern, gamma = absmean_ternary_quantize(mat)
                    data = pack_ternary_matrix(q_tern)
                    write_aligned(pf, name, rows, cols, DTYPE_TERNARY_158, placement, gamma, data)
                    del q_tern, data
                del arr, mat

    # Write final RNY4 header + stream copy payload
    with open(out_path, "wb") as f:
        f.write(MAGIC_V4)
        f.write(struct.pack("<I", VERSION_4))
        fields = [
            int(cfg["vocab_size"]),
            int(cfg["d_model"]),
            int(cfg["n_layers"]),
            int(cfg["n_heads"]),
            int(cfg["n_kv_heads"]),
            int(cfg["head_dim"]),
            int(cfg["shared_ffn_dim"]),
            int(cfg["expert_ffn_dim"]),
            int(cfg["n_experts"]),
            int(cfg["top_k_experts"]),
            int(cfg["min_exit_layer"]),
        ]
        f.write(struct.pack("<11I", *fields))
        f.write(struct.pack("<f", float(cfg["early_exit_confidence"])))
        f.write(struct.pack("<BB", int(cfg.get("activation", ACT_RELU2)), 1 if cfg.get("tie_word_embeddings", False) else 0))
        f.write(struct.pack("<ffII", float(cfg.get("rope_theta", 10000.0)), float(cfg.get("rms_eps", 1e-5)), int(cfg.get("bos_token_id", 1)), int(cfg.get("eos_token_id", 2))))
        f.write(struct.pack("<ffI", float(cfg.get("embed_mul", 1.0)), float(cfg.get("rope_theta_local", 0.0)), int(cfg.get("global_rope_period", 0))))

        src_b = source_format.encode("utf-8")
        f.write(struct.pack("<H", len(src_b)))
        f.write(src_b)

        f.write(struct.pack("<I", len(vocab)))
        for tok in vocab:
            tb = tok.encode("utf-8", errors="replace")[:65535]
            f.write(struct.pack("<H", len(tb)))
            f.write(tb)

        f.write(struct.pack("<I", len(merges)))
        for m in merges:
            mb = m.encode("utf-8", errors="replace")[:65535]
            f.write(struct.pack("<H", len(mb)))
            f.write(mb)

        f.write(struct.pack("<I", len(descriptors)))
        for name, rows, cols, dtype, placement, scale, offset, blen in descriptors:
            nb = name.encode("utf-8")
            f.write(struct.pack("<H", len(nb)))
            f.write(nb)
            f.write(struct.pack("<IIBBfQQ", rows, cols, dtype, placement, scale, offset, blen))

        cur_pos = f.tell()
        align_pad = (64 - (cur_pos % 64)) % 64
        if align_pad:
            f.write(b"\x00" * align_pad)

        with open(tmp_payload, "rb") as pf:
            shutil.copyfileobj(pf, f, length=8 * 1024 * 1024)

    tmp_payload.unlink(missing_ok=True)
    elapsed = time.perf_counter() - t0
    return {
        "output": str(out_path),
        "source_format": source_format,
        "quant_mode": "q4" if use_q4 else "1.58b",
        "tensors": len(descriptors),
        "vocab_len": len(vocab),
        "merges_len": len(merges),
        "hot_l3_mb": round(hot_bytes / (1024 * 1024), 2),
        "cold_dram_mb": round(cold_bytes / (1024 * 1024), 2),
        "file_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(elapsed, 3),
    }


def export_preset(preset: str, out_path: Path, hot_layers: int) -> Dict[str, float | int | str]:
    if preset != "mini_test":
        raise ValueError(f"Unsupported preset: {preset}")
    cfg = {
        "vocab_size": 512,
        "d_model": 256,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 64,
        "shared_ffn_dim": 256,
        "expert_ffn_dim": 256,
        "n_experts": 4,
        "top_k_experts": 1,
        "min_exit_layer": 2,
        "early_exit_confidence": 0.92,
        "activation": ACT_RELU2,
        "tie_word_embeddings": False,
        "rope_theta": 10000.0,
        "rms_eps": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "embed_mul": 1.0,
        "rope_theta_local": 0.0,
        "global_rope_period": 0,
    }
    rng = np.random.default_rng(42)
    d = int(cfg["d_model"])
    q_dim = int(cfg["n_heads"]) * int(cfg["head_dim"])
    kv_dim = int(cfg["n_kv_heads"]) * int(cfg["head_dim"])

    def iter_preset() -> Iterator[Tuple[str, np.ndarray]]:
        yield "embed", rng.normal(0, 0.5, size=(int(cfg["vocab_size"]), d)).astype(np.float32)
        yield "norm_final", np.ones((d,), dtype=np.float32)
        yield "lm_head", rng.normal(0, 0.2, size=(int(cfg["vocab_size"]), d)).astype(np.float32)
        for l in range(int(cfg["n_layers"])):
            yield f"layers.{l}.norm_attn", np.ones((d,), dtype=np.float32)
            yield f"layers.{l}.norm_ffn", np.ones((d,), dtype=np.float32)
            yield f"layers.{l}.attn.wq", rng.normal(0, 0.2, size=(q_dim, d)).astype(np.float32)
            yield f"layers.{l}.attn.wk", rng.normal(0, 0.2, size=(kv_dim, d)).astype(np.float32)
            yield f"layers.{l}.attn.wv", rng.normal(0, 0.2, size=(kv_dim, d)).astype(np.float32)
            yield f"layers.{l}.attn.wo", rng.normal(0, 0.2, size=(d, q_dim)).astype(np.float32)
            yield f"layers.{l}.router", rng.normal(0, 0.05, size=(int(cfg["n_experts"]), d)).astype(np.float32)
            yield f"layers.{l}.shared.gate", rng.normal(0, 0.2, size=(int(cfg["shared_ffn_dim"]), d)).astype(np.float32)
            yield f"layers.{l}.shared.up", rng.normal(0, 0.2, size=(int(cfg["shared_ffn_dim"]), d)).astype(np.float32)
            yield f"layers.{l}.shared.down", rng.normal(0, 0.2, size=(d, int(cfg["shared_ffn_dim"]))).astype(np.float32)
            for e in range(int(cfg["n_experts"])):
                yield f"layers.{l}.experts.{e}.gate", rng.normal(0, 0.2, size=(int(cfg["expert_ffn_dim"]), d)).astype(np.float32)
                yield f"layers.{l}.experts.{e}.up", rng.normal(0, 0.2, size=(int(cfg["expert_ffn_dim"]), d)).astype(np.float32)
                yield f"layers.{l}.experts.{e}.down", rng.normal(0, 0.2, size=(d, int(cfg["expert_ffn_dim"]))).astype(np.float32)

    vocab = [f"<tok_{i}>" for i in range(int(cfg["vocab_size"]))]
    return stream_convert_to_rny(iter_preset(), cfg, f"preset:{preset}", vocab, [], out_path, hot_layers, "1.58b")


def download_hf_repo(repo_id: str) -> str:
    ol = match_local_ollama_for_hf(repo_id)
    if ol:
        return str(ol)
    from huggingface_hub import snapshot_download
    local_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.gguf"],
    )
    return str(local_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="RUNNY Universal Streaming Model-to-RNY4 Converter")
    parser.add_argument("input", nargs="?", help="Input path (.safetensors, HF dir, .pt, .gguf, .onnx, or ollama:<tag>)")
    parser.add_argument("--hf", help="Download and convert a HuggingFace repo ID")
    parser.add_argument("-o", "--output", required=True, help="Output .rny file path")
    parser.add_argument("--preset", choices=["mini_test"], help="Export a runnable synthetic preset .rny")
    parser.add_argument("--quant", choices=["auto", "q4", "1.58b"], default="auto", help="Quantization mode")
    parser.add_argument("--hot-layers", type=int, default=2, help="Number of early layers pinned to HotL3")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.preset:
        stats = export_preset(args.preset, out_path, args.hot_layers)
    else:
        src_str = download_hf_repo(args.hf) if args.hf else str(args.input)
        fmt, cfg, vocab, merges, tensor_iter = open_streaming_source(src_str)
        if args.quant == "auto":
            is_bitnet = "bitnet" in src_str.lower() or (args.hf and "bitnet" in args.hf.lower())
            qmode = "1.58b" if is_bitnet else "q4"
        else:
            qmode = args.quant
        stats = stream_convert_to_rny(tensor_iter, cfg, fmt, vocab, merges, out_path, args.hot_layers, qmode)

    if args.json:
        print(json.dumps(stats))
    else:
        print(f"Converted [{stats['source_format']} | {stats['quant_mode']}] -> {stats['output']}")
        print(f"  Tensors: {stats['tensors']} | Vocab: {stats['vocab_len']} | Merges: {stats['merges_len']} | File: {stats['file_mb']} MB | Time: {stats['elapsed_s']}s")


if __name__ == "__main__":
    main()
