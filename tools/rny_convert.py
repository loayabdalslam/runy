#!/usr/bin/env python3
"""
RUNNY Universal Model-to-RNY (RNY3) Converter Framework
Converts HuggingFace Hub repos (--hf), Safetensors, PyTorch (.pt/.pth/.bin), GGUF (.gguf),
ONNX (.onnx), or RUNNY presets into 64-byte aligned RNY3 containers.

Supports:
  - Lossless Q4_0 (`--quant q4`): for standard trained models (Qwen2.5, Llama, SmolLM2, Gemma, Mixtral)
  - 1.58-bit Ternary (`--quant 1.58b`): for BitNet b1.58 / RUNNY Ultra-Sparse models
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np

MAGIC_V3 = b"RNY3"
VERSION_3 = 3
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
    """Vectorized NumPy packer matching `runny_lut::q4::PackedQ4Matrix::from_f32` bit-for-bit."""
    wf = np.asarray(w, dtype=np.float32)
    if wf.ndim != 2:
        wf = wf.reshape(wf.shape[0], -1)
    rows, cols = wf.shape
    padded_cols = ((cols + Q4_BLOCK - 1) // Q4_BLOCK) * Q4_BLOCK
    if padded_cols != cols:
        padded = np.zeros((rows, padded_cols), dtype=np.float32)
        padded[:, :cols] = wf
    else:
        padded = np.ascontiguousarray(wf, dtype=np.float32)

    n_blocks = padded_cols // Q4_BLOCK
    w_blk = padded.reshape(rows, n_blocks, Q4_BLOCK)
    max_abs = np.max(np.abs(w_blk), axis=-1, keepdims=True)
    scales = np.where(max_abs > 1e-12, max_abs / 7.0, 0.0).astype(np.float32)
    inv_scale = np.where(scales > 0.0, 1.0 / scales, 0.0)
    q = np.clip(np.round(w_blk * inv_scale), -8.0, 7.0).astype(np.int32)
    u = (q + 8).astype(np.uint8)
    packed = (u[..., :16] | (u[..., 16:] << 4)).astype(np.uint8)
    return packed.tobytes(), scales.reshape(-1).astype("<f4").tobytes()


def quantize_embed_i8(w: np.ndarray) -> Tuple[bytes, float]:
    wf = np.asarray(w, dtype=np.float32)
    max_abs = float(np.max(np.abs(wf))) if wf.size else 0.0
    if max_abs < 1e-12:
        return np.zeros(wf.shape, dtype=np.int8).tobytes(), 1.0 / 63.0
    scale = max_abs / 63.0
    q = np.clip(np.round(wf / scale), -63.0, 63.0).astype(np.int8)
    return q.tobytes(), scale


@dataclass(frozen=True)
class LazyTensorPayload:
    byte_length: int
    chunks: Callable[[], Iterable[bytes]]

    def __len__(self) -> int:
        return self.byte_length


def write_rny_v3(
    out_path: Path,
    cfg: Dict[str, int | float | bool],
    source_format: str,
    vocab: List[str],
    merges: List[str],
    tensors: List[Tuple[str, int, int, int, int, float, bytes | LazyTensorPayload]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC_V3)
        f.write(struct.pack("<I", VERSION_3))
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

        f.write(struct.pack("<I", len(tensors)))
        running_offset = 0
        for name, rows, cols, dtype, placement, scale, data in tensors:
            nb = name.encode("utf-8")
            f.write(struct.pack("<H", len(nb)))
            f.write(nb)
            f.write(struct.pack("<IIBBfQQ", rows, cols, dtype, placement, scale, running_offset, len(data)))
            running_offset += ((len(data) + 63) // 64) * 64

        cur_pos = f.tell()
        align_pad = (64 - (cur_pos % 64)) % 64
        if align_pad:
            f.write(b"\x00" * align_pad)

        for _, _, _, _, _, _, data in tensors:
            if isinstance(data, LazyTensorPayload):
                written = sum(f.write(chunk) for chunk in data.chunks())
                if written != len(data):
                    raise ValueError(f"Expected {len(data)} tensor bytes, received {written}")
            else:
                f.write(data)
            rem = len(data) % 64
            if rem:
                f.write(b"\x00" * (64 - rem))


def map_hf_tensor_name(name: str) -> str:
    if name in ("model.embed_tokens.weight", "tok_embeddings.weight", "transformer.wte.weight", "token_embd.weight"):
        return "embed"
    if name in ("model.norm.weight", "norm.weight", "transformer.ln_f.weight", "output_norm.weight"):
        return "norm_final"
    if name in ("lm_head.weight", "output.weight"):
        return "lm_head"

    # GGUF blk.{l}.* normalization
    mg = re.match(r"blk\.(\d+)\.(.+)", name)
    if mg:
        l, rest = mg.group(1), mg.group(2)
        gmap = {
            "attn_norm.weight": f"layers.{l}.norm_attn",
            "ffn_norm.weight": f"layers.{l}.norm_ffn",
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

    m = re.match(r"(?:model\.)?layers\.(\d+)\.(.+)", name)
    if not m:
        return name
    l, rest = m.group(1), m.group(2)
    mapping = {
        "input_layernorm.weight": f"layers.{l}.norm_attn",
        "post_attention_layernorm.weight": f"layers.{l}.norm_ffn",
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
        proj_map = {
            "w1": "gate",
            "gate_proj": "gate",
            "w3": "up",
            "up_proj": "up",
            "w2": "down",
            "down_proj": "down",
        }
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


def infer_config_from_hf(model_dir: Path, raw_tensors: Dict[str, np.ndarray]) -> Dict[str, int | float | bool]:
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        c = json.loads(cfg_path.read_text(encoding="utf-8"))
        d_model = int(c.get("hidden_size", 2048))
        n_heads = int(c.get("num_attention_heads", 16))
        n_kv_heads = int(c.get("num_key_value_heads", n_heads))
        head_dim = int(c.get("head_dim", d_model // max(1, n_heads)))
        n_layers = int(c.get("num_hidden_layers", 28))
        n_experts = int(c.get("num_local_experts", c.get("n_routed_experts", 0)))
        top_k = int(c.get("num_experts_per_tok", 1 if n_experts > 0 else 0))
        inter = int(c.get("intermediate_size", d_model * 2))
        shared_ffn = int(c.get("shared_expert_intermediate_size", inter if n_experts == 0 else inter))
        expert_ffn = int(c.get("moe_intermediate_size", inter)) if n_experts > 0 else 0
        hidden_act = str(c.get("hidden_act", "silu")).lower()
        act = ACT_GELU if "gelu" in hidden_act else (ACT_RELU2 if "relu" in hidden_act else ACT_SILU)
        eos = c.get("eos_token_id", 2)
        if isinstance(eos, list):
            eos = eos[0]
        bos = c.get("bos_token_id", 1)
        if isinstance(bos, list):
            bos = bos[0]
        if bos is None:
            bos = eos
        return {
            "vocab_size": int(c.get("vocab_size", 32000)),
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
            "tie_word_embeddings": bool(c.get("tie_word_embeddings", False)),
            "rope_theta": float(c.get("rope_theta", 10000.0)),
            "rms_eps": float(c.get("rms_norm_eps", 1e-5)),
            "bos_token_id": int(bos or 1),
            "eos_token_id": int(eos or 2),
        }

    emb = raw_tensors.get("embed")
    vocab_size, d_model = emb.shape if emb is not None else (32000, 2048)
    layer_ids = [int(m.group(1)) for k in raw_tensors for m in [re.search(r"layers\.(\d+)\.", k)] if m]
    n_layers = (max(layer_ids) + 1) if layer_ids else 1
    wq = raw_tensors.get("layers.0.attn.wq")
    wk = raw_tensors.get("layers.0.attn.wk")
    q_dim = wq.shape[0] if wq is not None else d_model
    kv_dim = wk.shape[0] if wk is not None else d_model
    head_dim = min(128, d_model)
    n_heads = max(1, q_dim // head_dim)
    n_kv_heads = max(1, kv_dim // head_dim)
    shared_gate = raw_tensors.get("layers.0.shared.gate")
    shared_ffn = shared_gate.shape[0] if shared_gate is not None and shared_gate.ndim == 2 else d_model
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
        "min_exit_layer": max(2, int(n_layers) // 4),
        "early_exit_confidence": 0.0,
        "activation": ACT_SILU,
        "tie_word_embeddings": "lm_head" not in raw_tensors,
        "rope_theta": 10000.0,
        "rms_eps": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }


def tensor_to_f32_numpy(tensor) -> np.ndarray:
    """Handles torch bfloat16/float16/float32 cleanly without numpy bfloat16 errors."""
    import torch
    return tensor.detach().to(torch.float32).cpu().numpy()


def detect_and_load_tensors(input_path: Path) -> Tuple[str, Dict[str, np.ndarray], List[str], List[str], Dict[str, int | float | bool]]:
    if input_path.is_dir():
        st_files = sorted(input_path.glob("*.safetensors"))
        if st_files:
            from safetensors import safe_open
            tensors: Dict[str, np.ndarray] = {}
            for sf in st_files:
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        tensors[map_hf_tensor_name(k)] = tensor_to_f32_numpy(f.get_tensor(k))
            vocab, merges = load_hf_tokenizer(input_path)
            cfg = infer_config_from_hf(input_path, tensors)
            return "safetensors-hf", tensors, vocab, merges, cfg

        pt_files = sorted(list(input_path.glob("*.pt")) + list(input_path.glob("*.bin")) + list(input_path.glob("*.pth")))
        if pt_files:
            input_path = pt_files[0]
        else:
            raise FileNotFoundError(f"No supported model weights found in directory: {input_path}")

    ext = input_path.suffix.lower()
    if ext == ".safetensors":
        from safetensors import safe_open
        tensors = {}
        with safe_open(str(input_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[map_hf_tensor_name(k)] = tensor_to_f32_numpy(f.get_tensor(k))
        vocab, merges = load_hf_tokenizer(input_path.parent)
        cfg = infer_config_from_hf(input_path.parent, tensors)
        return "safetensors", tensors, vocab, merges, cfg

    if ext in (".pt", ".pth", ".bin"):
        import torch
        state = torch.load(str(input_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        tensors = {}
        for k, v in state.items():
            if hasattr(v, "detach"):
                tensors[map_hf_tensor_name(k)] = tensor_to_f32_numpy(v)
        vocab, merges = load_hf_tokenizer(input_path.parent)
        cfg = infer_config_from_hf(input_path.parent, tensors)
        return f"pytorch({ext})", tensors, vocab, merges, cfg

    if ext == ".gguf":
        import gguf
        reader = gguf.GGUFReader(str(input_path))
        tensors = {}
        vocab: List[str] = []
        merges: List[str] = []
        for field in reader.fields.values():
            if field.name == "tokenizer.ggml.tokens":
                vocab = [bytes(part).decode("utf-8", errors="replace") for part in field.parts[field.data]]
            elif field.name == "tokenizer.ggml.merges":
                merges = [bytes(part).decode("utf-8", errors="replace") for part in field.parts[field.data]]
        for t in reader.tensors:
            name = map_hf_tensor_name(t.name)
            try:
                arr = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
            except Exception:
                arr = np.array(t.data, dtype=np.float32)
            tensors[name] = arr
        cfg = infer_config_from_hf(input_path.parent, tensors)
        return "gguf", tensors, vocab, merges, cfg

    if ext == ".onnx":
        import onnx
        from onnx import numpy_helper
        model = onnx.load(str(input_path))
        tensors = {}
        for init in model.graph.initializer:
            tensors[map_hf_tensor_name(init.name)] = numpy_helper.to_array(init).astype(np.float32)
        cfg = infer_config_from_hf(input_path.parent, tensors)
        return "onnx", tensors, [], [], cfg

    raise ValueError(f"Unsupported model format: {input_path}")


def convert_tensors_to_rny(
    tensors: Dict[str, np.ndarray],
    cfg: Dict[str, int | float | bool],
    source_format: str,
    vocab: List[str],
    merges: List[str],
    out_path: Path,
    hot_layers: int,
    quant_mode: str,
) -> Dict[str, float | int | str]:
    t0 = time.perf_counter()
    packed_list: List[Tuple[str, int, int, int, int, float, bytes]] = []
    hot_bytes = 0
    cold_bytes = 0

    use_q4 = (quant_mode == "q4")

    for name, arr in tensors.items():
        if name == "embed":
            rows, cols = arr.shape[0], arr.shape[1]
            # Keep exact f32 embedding lookup for real models (<= 1.5B) and Q4 copy if tied to lm_head.
            ef_bytes = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            packed_list.append(("embed_f32", rows, cols, DTYPE_F32, PLACE_COLD_DRAM, 1.0, ef_bytes))
            cold_bytes += len(ef_bytes)
            if cfg.get("tie_word_embeddings", False) and "lm_head" not in tensors:
                q_bytes, s_bytes = pack_q4_matrix(arr)
                packed_list.append(("embed.q4", rows, cols, DTYPE_Q4_DATA, PLACE_COLD_DRAM, 1.0, q_bytes))
                packed_list.append(("embed.q4_scales", rows, (cols + Q4_BLOCK - 1) // Q4_BLOCK, DTYPE_Q4_SCALES, PLACE_COLD_DRAM, 1.0, s_bytes))
                cold_bytes += len(q_bytes) + len(s_bytes)
            continue

        if arr.ndim == 1 or "norm" in name or "router" in name or name.endswith((".bq", ".bk", ".bv")):
            wf = np.ascontiguousarray(arr, dtype=np.float32)
            rows = wf.shape[0]
            cols = wf.shape[1] if wf.ndim > 1 else 1
            data = wf.tobytes()
            hot_bytes += len(data)
            packed_list.append((name, rows, cols, DTYPE_F32, PLACE_HOT_L3, 1.0, data))
            continue

        if arr.ndim >= 2:
            mat = arr.reshape(arr.shape[0], -1)
            rows, cols = mat.shape
            m = re.match(r"layers\.(\d+)\.", name)
            is_hot = bool(m and int(m.group(1)) < hot_layers and ".experts." not in name)
            placement = PLACE_HOT_L3 if is_hot else PLACE_COLD_DRAM

            # Use lossless Q4 for lm_head or when quant_mode == 'q4'
            if use_q4 or name == "lm_head":
                q_bytes, s_bytes = pack_q4_matrix(mat)
                n_blk = (cols + Q4_BLOCK - 1) // Q4_BLOCK
                packed_list.append((f"{name}.q4", rows, cols, DTYPE_Q4_DATA, placement, 1.0, q_bytes))
                packed_list.append((f"{name}.q4_scales", rows, n_blk, DTYPE_Q4_SCALES, placement, 1.0, s_bytes))
                sz = len(q_bytes) + len(s_bytes)
            else:
                q_tern, gamma = absmean_ternary_quantize(mat)
                data = pack_ternary_matrix(q_tern)
                packed_list.append((name, rows, cols, DTYPE_TERNARY_158, placement, gamma, data))
                sz = len(data)

            if is_hot:
                hot_bytes += sz
            else:
                cold_bytes += sz

    write_rny_v3(out_path, cfg, source_format, vocab, merges, packed_list)
    elapsed = time.perf_counter() - t0
    return {
        "output": str(out_path),
        "source_format": source_format,
        "quant_mode": "q4" if use_q4 else "1.58b",
        "tensors": len(packed_list),
        "vocab_len": len(vocab),
        "merges_len": len(merges),
        "hot_l3_mb": round(hot_bytes / (1024 * 1024), 2),
        "cold_dram_mb": round(cold_bytes / (1024 * 1024), 2),
        "file_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(elapsed, 3),
    }


def export_preset(preset: str, out_path: Path, hot_layers: int) -> Dict[str, float | int | str]:
    if preset == "mini_test":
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
        }
    else:
        raise ValueError(f"Unsupported preset: {preset}")

    rng = np.random.default_rng(42)
    d = int(cfg["d_model"])
    q_dim = int(cfg["n_heads"]) * int(cfg["head_dim"])
    kv_dim = int(cfg["n_kv_heads"]) * int(cfg["head_dim"])
    tensors: Dict[str, np.ndarray] = {
        "embed": rng.normal(0, 0.5, size=(int(cfg["vocab_size"]), d)).astype(np.float32),
        "norm_final": np.ones((d,), dtype=np.float32),
        "lm_head": rng.normal(0, 0.2, size=(int(cfg["vocab_size"]), d)).astype(np.float32),
    }
    for l in range(int(cfg["n_layers"])):
        tensors[f"layers.{l}.norm_attn"] = np.ones((d,), dtype=np.float32)
        tensors[f"layers.{l}.norm_ffn"] = np.ones((d,), dtype=np.float32)
        tensors[f"layers.{l}.attn.wq"] = rng.normal(0, 0.2, size=(q_dim, d)).astype(np.float32)
        tensors[f"layers.{l}.attn.wk"] = rng.normal(0, 0.2, size=(kv_dim, d)).astype(np.float32)
        tensors[f"layers.{l}.attn.wv"] = rng.normal(0, 0.2, size=(kv_dim, d)).astype(np.float32)
        tensors[f"layers.{l}.attn.wo"] = rng.normal(0, 0.2, size=(d, q_dim)).astype(np.float32)
        tensors[f"layers.{l}.router"] = rng.normal(0, 0.05, size=(int(cfg["n_experts"]), d)).astype(np.float32)
        tensors[f"layers.{l}.shared.gate"] = rng.normal(0, 0.2, size=(int(cfg["shared_ffn_dim"]), d)).astype(np.float32)
        tensors[f"layers.{l}.shared.up"] = rng.normal(0, 0.2, size=(int(cfg["shared_ffn_dim"]), d)).astype(np.float32)
        tensors[f"layers.{l}.shared.down"] = rng.normal(0, 0.2, size=(d, int(cfg["shared_ffn_dim"]))).astype(np.float32)
        for e in range(int(cfg["n_experts"])):
            tensors[f"layers.{l}.experts.{e}.gate"] = rng.normal(0, 0.2, size=(int(cfg["expert_ffn_dim"]), d)).astype(np.float32)
            tensors[f"layers.{l}.experts.{e}.up"] = rng.normal(0, 0.2, size=(int(cfg["expert_ffn_dim"]), d)).astype(np.float32)
            tensors[f"layers.{l}.experts.{e}.down"] = rng.normal(0, 0.2, size=(d, int(cfg["expert_ffn_dim"]))).astype(np.float32)

    vocab = [f"<tok_{i}>" for i in range(int(cfg["vocab_size"]))]
    return convert_tensors_to_rny(tensors, cfg, f"preset:{preset}", vocab, [], out_path, hot_layers, "1.58b")


def download_hf_repo(repo_id: str) -> Path:
    from huggingface_hub import snapshot_download
    local_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
    )
    return Path(local_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="RUNNY Universal Model-to-RNY3 Converter")
    parser.add_argument("input", nargs="?", help="Input model path (.safetensors, HF dir, .pt/.bin, .gguf, .onnx)")
    parser.add_argument("--hf", help="Download and convert a HuggingFace repo ID (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    parser.add_argument("-o", "--output", required=True, help="Output .rny file path")
    parser.add_argument("--preset", choices=["mini_test"], help="Export a runnable synthetic preset .rny")
    parser.add_argument("--quant", choices=["auto", "q4", "1.58b"], default="auto", help="Quantization mode (auto=q4 for real LLMs)")
    parser.add_argument("--hot-layers", type=int, default=2, help="Number of early layers pinned to HotL3")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.preset:
        stats = export_preset(args.preset, out_path, args.hot_layers)
    else:
        src_path = download_hf_repo(args.hf) if args.hf else Path(args.input)
        fmt, tensors, vocab, merges, cfg = detect_and_load_tensors(src_path)
        if args.quant == "auto":
            is_bitnet = "bitnet" in str(src_path).lower() or (args.hf and "bitnet" in args.hf.lower())
            qmode = "1.58b" if is_bitnet else "q4"
        else:
            qmode = args.quant
        stats = convert_tensors_to_rny(tensors, cfg, fmt, vocab, merges, out_path, args.hot_layers, qmode)

    if args.json:
        print(json.dumps(stats))
    else:
        print(f"Converted [{stats['source_format']} | {stats['quant_mode']}] -> {stats['output']}")
        print(f"  Tensors: {stats['tensors']} | Vocab: {stats['vocab_len']} | Merges: {stats['merges_len']} | File: {stats['file_mb']} MB | Time: {stats['elapsed_s']}s")


if __name__ == "__main__":
    main()
