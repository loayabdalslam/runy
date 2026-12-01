#!/usr/bin/env python3
"""Measure steady-state single-request CPU decode across supported runtimes."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.request import Request, urlopen


SYSTEM = "You are a helpful AI assistant."
PROMPT = "Write a detailed beginner's guide to growing vegetables in containers. Include many practical examples and explain each step."
SMOKE = "What is the capital of Egypt? Answer in one short sentence."


def chatml(prompt):
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    )


def result(tokens, seconds, output, prompt_tokens=None, steps=None):
    measured = tokens - 1 if steps is None else steps
    return {
        "tokens": tokens, "prompt_tokens": prompt_tokens, "decode_seconds": seconds,
        "tokens_per_second": measured / seconds if seconds > 0 else None,
        "output": output,
    }


def post(url, path, payload):
    req = Request(url.rstrip("/") + path, json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as response:
        return json.load(response)


def runny(args):
    def generate(prompt, count):
        output = subprocess.check_output(
            [args.binary, "run", args.model, "-p", prompt, "-n", str(count), "--no-spec"],
            text=True, timeout=300,
        )
        text, tail = output.split("Output: ", 1)[1].rsplit("\nStats :", 1)
        match = re.search(r"(\d+) tokens \| ([\d.]+) tok/s", tail)
        tokens, rate = int(match[1]), float(match[2])
        return result(tokens, tokens / rate if rate else 0, text)
    return generate


def llama_cpp(args):
    def generate(prompt, count):
        data = post(args.url, "/completion", {
            "prompt": chatml(prompt), "temperature": 0, "n_predict": count,
            "cache_prompt": False, "add_special": False,
        })
        timing = data["timings"]
        return result(timing["predicted_n"], timing["predicted_ms"] / 1000,
                      data["content"], timing["prompt_n"])
    return generate


def ollama(args):
    def generate(prompt, count):
        data = post(args.url, "/api/generate", {
            "model": args.model, "prompt": chatml(prompt), "raw": True, "stream": False,
            "options": {"temperature": 0, "num_ctx": 512, "num_gpu": 0,
                        "num_thread": args.threads, "num_predict": count},
        })
        return result(data["eval_count"], data["eval_duration"] / 1e9,
                      data["response"], data.get("prompt_eval_count"))
    return generate


def onnx(args):
    import onnxruntime_genai as og

    config = og.Config(args.model)
    config.clear_providers()
    config.overlay(json.dumps({"model": {"decoder": {"session_options": {
        "intra_op_num_threads": args.threads, "inter_op_num_threads": 1,
    }}}}))
    model = og.Model(config)
    tokenizer = og.Tokenizer(model)

    def generate(prompt, count):
        ids = tokenizer.encode(chatml(prompt))
        params = og.GeneratorParams(model)
        params.set_search_options(do_sample=False, max_length=len(ids) + count, repetition_penalty=1.0)
        generator = og.Generator(model, params)
        generator.append_tokens(ids)
        generator.generate_next_token()
        start = time.perf_counter()
        while not generator.is_done():
            generator.generate_next_token()
        elapsed = time.perf_counter() - start
        generated = generator.get_sequence(0)[len(ids):]
        return result(len(generated), elapsed, tokenizer.decode(generated), len(ids))
    return generate


def pytorch(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model_config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    options = {"device_map": {"": "cpu"}} if getattr(model_config, "quantization_config", None) else {}
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=model_config, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", **options,
    ).eval()
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])

    @torch.inference_mode()
    def generate(prompt, count):
        ids = tokenizer(chatml(prompt), add_special_tokens=False, return_tensors="pt").input_ids
        output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        token = output.logits.argmax(dim=-1)
        generated = [token.item()]
        start = time.perf_counter()
        while len(generated) < count and generated[-1] not in eos:
            output = model(input_ids=token, past_key_values=output.past_key_values,
                           use_cache=True, logits_to_keep=1)
            token = output.logits.argmax(dim=-1)
            generated.append(token.item())
        elapsed = time.perf_counter() - start
        return result(len(generated), elapsed, tokenizer.decode(generated, skip_special_tokens=True),
                      ids.shape[1])
    return generate


def openvino(args):
    import openvino_genai as ov

    pipeline = ov.LLMPipeline(args.model, "CPU", INFERENCE_NUM_THREADS=args.threads,
                              PERFORMANCE_HINT="LATENCY")

    def generate(prompt, count):
        out = pipeline.generate([chatml(prompt)], max_new_tokens=count, do_sample=False,
                                apply_chat_template=False)
        stats = out.perf_metrics
        tokens = stats.get_num_generated_tokens()
        measured = tokens - 1
        return result(tokens, stats.get_tpot().mean * measured / 1000,
                      out.texts[0], stats.get_num_input_tokens())
    return generate


def main():
    backends = {"runny": runny, "llama.cpp": llama_cpp, "ollama": ollama,
                "onnx": onnx, "pytorch": pytorch, "openvino": openvino}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=backends)
    parser.add_argument("--size", choices=("0.5B", "3B", "7B"), required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--model")
    parser.add_argument("--binary", default="target/release/runny")
    parser.add_argument("--url")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.backend in ("llama.cpp", "ollama") and not args.url:
        parser.error(f"{args.backend} requires --url")
    if args.backend != "llama.cpp" and not args.model:
        parser.error(f"{args.backend} requires --model")
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) != args.threads:
        parser.error("Use taskset to restrict the client and any server to the specified CPU count")
    generate = backends[args.backend](args)
    smoke = generate(SMOKE, 24)
    warmup = generate(PROMPT, 64)
    samples = [generate(PROMPT, 64) for _ in range(3)]
    record = {"backend": args.backend, "size": args.size, "version": args.version,
              "threads": args.threads, "prompt": PROMPT, "smoke": smoke,
              "warmup": warmup, "samples": samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    if "cairo" not in smoke["output"].lower() or any(x["tokens"] != 64 for x in samples):
        raise SystemExit("Benchmark did not pass the Cairo/64-token checks. Inspect the saved output.")


if __name__ == "__main__":
    main()
