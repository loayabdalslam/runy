#!/usr/bin/env python3
"""Compress an external FP32 Qwen embedding to block-32 INT4 for ONNX Runtime CPU."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper


def external_tensor(name, dtype, shape, file, offset, size):
    tensor = TensorProto(name=name, data_type=dtype, dims=shape, data_location=TensorProto.EXTERNAL)
    for key, value in (("location", file), ("offset", str(offset)), ("length", str(size))):
        tensor.external_data.add(key=key, value=value)
    return tensor


def repack(source, output):
    if source.parent.resolve() != output.parent.resolve() or source.resolve() == output.resolve():
        raise ValueError("Choose a distinct ONNX output in the same directory as the source.")
    model = onnx.load_model(source, load_external_data=False)
    graph = model.graph
    name = "model.embed_tokens.weight"
    embedding = next(tensor for tensor in graph.initializer if tensor.name == name)
    consumers = [node for node in graph.node if name in node.input]
    if len(consumers) != 1 or consumers[0].op_type != "Gather" or embedding.data_type != TensorProto.FLOAT:
        raise ValueError("Expected an external FP32 embedding used by one Gather node.")
    gather = consumers[0]
    rows, cols = embedding.dims
    if cols % 32:
        raise ValueError("Embedding width must be a multiple of 32.")
    external = {entry.key: entry.value for entry in embedding.external_data}
    weights = np.memmap(source.parent / external["location"], dtype="<f4", mode="r",
                        offset=int(external.get("offset", 0)), shape=(rows, cols))
    q4_file = output.with_suffix(".embed-int4")
    scales_file = output.with_suffix(".embed-scales")
    with q4_file.open("wb") as q4, scales_file.open("wb") as scales:
        for start in range(0, rows, 1024):
            blocks = weights[start:start + 1024].reshape(-1, 32)
            high = blocks.max(axis=1, keepdims=True)
            low = blocks.min(axis=1, keepdims=True)
            block_scales = np.where(np.abs(high) > np.abs(low), high, low) / -8.0
            quantized = np.divide(blocks, block_scales, out=np.zeros_like(blocks), where=block_scales != 0)
            nibbles = np.rint(quantized).clip(-8, 7).astype(np.int8).view(np.uint8)
            packed = (nibbles[:, ::2] & 15) | ((nibbles[:, 1::2] & 15) << 4)
            q4.write(packed.tobytes())
            scales.write(block_scales.astype("<f4", copy=False).tobytes())
    q4_name, scales_name = name + "_Q4", name + "_scales"
    graph.initializer.remove(embedding)
    graph.initializer.extend([
        external_tensor(q4_name, TensorProto.INT4, [rows, cols], q4_file.name, 0, rows * cols // 2),
        external_tensor(scales_name, TensorProto.FLOAT, [rows, cols // 32], scales_file.name,
                        0, rows * (cols // 32) * 4),
    ])
    gather.CopyFrom(helper.make_node(
        "GatherBlockQuantized", [q4_name, gather.input[1], scales_name], list(gather.output),
        name=gather.name, domain="com.microsoft", gather_axis=0, quantize_axis=1, block_size=32,
    ))
    onnx.save_model(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repack(args.source, args.output)
