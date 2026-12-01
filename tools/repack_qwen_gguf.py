#!/usr/bin/env python3
"""Repack a Qwen2.5 Instruct Q4_0 GGUF (including shards) for the CPU benchmark."""
import argparse
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import gguf

from rny_convert import (
    DTYPE_F32, DTYPE_Q4_DATA, DTYPE_Q4_SCALES, PLACE_COLD_DRAM, PLACE_HOT_L3,
    LazyTensorPayload, infer_config_from_hf, map_hf_tensor_name, pack_q4_matrix, write_rny_v3,
)


def repack(shards, output, packed_embedding):
    readers = [gguf.GGUFReader(shard) for shard in shards]
    fields = readers[0].fields
    if fields["general.architecture"].contents() != "qwen2":
        raise ValueError("Expected a Qwen2 GGUF")
    config = infer_config_from_hf(shards[0].parent, {})
    if config["n_experts"] or not (shards[0].parent / "config.json").is_file():
        raise ValueError("Place the matching dense Qwen2.5 config.json next to the GGUF shards")
    vocab = fields["tokenizer.ggml.tokens"].contents()
    merges = fields["tokenizer.ggml.merges"].contents()
    tensors = {}
    for reader in readers:
        for tensor in reader.tensors:
            name = map_hf_tensor_name(tensor.name)
            if name in tensors:
                raise ValueError(f"Duplicate tensor {tensor.name}")
            tensors[name] = tensor

    packed = []

    def q4_chunks(tensor, part):
        rows = int(tensor.shape[1])
        for start in range(0, rows, 1024):
            data = tensor.data[start:start + 1024]
            if tensor.tensor_type == gguf.GGMLQuantizationType.Q4_0:
                blocks = data.reshape(-1, 18)
                if part == 0:
                    yield blocks[:, 2:].tobytes()
                else:
                    yield blocks[:, :2].copy().view("<f2").astype("<f4").tobytes()
            else:
                weights = gguf.dequantize(data, tensor.tensor_type)
                yield pack_q4_matrix(weights)[part]

    def add_q4(name, tensor, placement):
        rows, cols = map(int, reversed(tensor.shape))
        if cols % 32:
            raise ValueError(f"{name} has a width that is not divisible by 32")
        if tensor.tensor_type != gguf.GGMLQuantizationType.Q4_0:
            print(f"{name}: {tensor.tensor_type.name} -> RNY Q4", flush=True)
        blocks = rows * (cols // 32)
        data = LazyTensorPayload(blocks * 16, partial(q4_chunks, tensor, 0))
        scales = LazyTensorPayload(blocks * 4, partial(q4_chunks, tensor, 1))
        packed.append((f"{name}.q4", rows, cols, DTYPE_Q4_DATA, placement, 1.0, data))
        packed.append((f"{name}.q4_scales", rows, cols // 32, DTYPE_Q4_SCALES, placement, 1.0, scales))

    embed = tensors["embed"]
    rows, cols = map(int, reversed(embed.shape))
    if (rows, cols) != (config["vocab_size"], config["d_model"]):
        raise ValueError("GGUF embedding dimensions disagree with config.json")
    def embedding_chunks():
        for start in range(0, rows, 1024):
            data = gguf.dequantize(embed.data[start:start + 1024], embed.tensor_type)
            yield data.astype("<f4", copy=False).tobytes()

    if packed_embedding:
        add_q4("embed_lookup", embed, PLACE_COLD_DRAM)
    else:
        embedding = LazyTensorPayload(rows * cols * 4, embedding_chunks)
        packed.append(("embed_f32", rows, cols, DTYPE_F32, PLACE_COLD_DRAM, 1.0, embedding))
    add_q4("lm_head", tensors.get("lm_head", embed), PLACE_COLD_DRAM)

    def add_vector(name):
        data = gguf.dequantize(tensors[name].data, tensors[name].tensor_type)
        packed.append((name, data.size, 1, DTYPE_F32, PLACE_HOT_L3, 1.0, data.astype("<f4").tobytes()))

    add_vector("norm_final")
    for layer in range(config["n_layers"]):
        layer_name = f"layers.{layer}"
        placement = PLACE_HOT_L3 if layer < 2 else PLACE_COLD_DRAM
        for suffix in ("norm_attn", "norm_ffn", "attn.bq", "attn.bk", "attn.bv"):
            add_vector(f"{layer_name}.{suffix}")
        for suffix in ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "shared.gate", "shared.up", "shared.down"):
            name = f"{layer_name}.{suffix}"
            add_q4(name, tensors[name], placement)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".rny.part", delete=False) as file:
        temporary = Path(file.name)
    try:
        write_rny_v3(temporary, config, "gguf:qwen2.5-q4_0", vocab, merges, packed)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output}: {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--packed-embedding", action="store_true",
                        help="Store embedding lookups as Q4 blocks to save memory")
    args = parser.parse_args()
    repack(args.shards, args.output, args.packed_embedding)
