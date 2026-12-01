#!/usr/bin/env python3
"""
RUNNY Multi-Runtime x Multi-Model x Multi-Prompt Comparison Suite
Runs a list of custom prompts across any selected runtimes & models and returns
per-prompt outputs, latencies, tok/s, and aggregate summary statistics.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


def find_runny_binary(repo_root: Path) -> Path:
    bin_name = "runny.exe" if os.name == "nt" else "runny"
    candidates = [
        repo_root / "target" / "release" / bin_name,
        repo_root / "target" / "x86_64-unknown-linux-musl" / "release" / bin_name,
        repo_root / "target" / "aarch64-unknown-linux-musl" / "release" / bin_name,
    ]
    for c in candidates:
        if c.exists():
            return c
    which = shutil.which("runny")
    if which:
        return Path(which)
    return candidates[0]


def run_runny_prompt(repo_root: Path, target: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
    exe = find_runny_binary(repo_root)
    if target == "preset:ultra_sparse_7b" or target == "preset:7b":
        # Run dedicated benchmark mode for 6.86B preset and also a run pass
        proc = subprocess.run(
            [str(exe), "run", target, "-p", prompt, "--max-tokens", str(max_tokens)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    else:
        proc = subprocess.run(
            [str(exe), "run", target, "-p", prompt, "--max-tokens", str(max_tokens)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    stdout = proc.stdout
    out_text = ""
    tok_s = 0.0
    ms_pass = 0.0
    tokens = 0
    for line in stdout.splitlines():
        if line.startswith("Output: "):
            out_text = line[len("Output: "):].strip()
        elif line.startswith("Stats : "):
            # Stats : 84 tokens | 74.5 tok/s | 13.42 ms/pass | 24.0 avg layers | 1.00 tok/pass
            m_tok = re.search(r"(\d+)\s+tokens", line)
            m_tps = re.search(r"([\d.]+)\s+tok/s", line)
            m_ms = re.search(r"([\d.]+)\s+ms/pass", line)
            if m_tok:
                tokens = int(m_tok.group(1))
            if m_tps:
                tok_s = float(m_tps.group(1))
            if m_ms:
                ms_pass = float(m_ms.group(1))
    return {
        "runtime": "RUNNY v0.6",
        "model": target,
        "prompt": prompt,
        "tokens": tokens,
        "tok_per_sec": round(tok_s, 2),
        "ms_per_tok": round(ms_pass, 2),
        "output": out_text,
    }


def run_ollama_prompt(model_tag: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
    ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    if not ollama_host.startswith(("http://", "https://")):
        ollama_host = f"http://{ollama_host}"
    payload = json.dumps({
        "model": model_tag,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.0},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{ollama_host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90.0) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    eval_count = int(out.get("eval_count", 0))
    eval_ns = int(out.get("eval_duration", 1))
    tok_s = eval_count / (eval_ns / 1e9) if eval_count > 0 and eval_ns > 0 else 0.0
    ms_tok = (eval_ns / 1e6) / max(1, eval_count)
    return {
        "runtime": "Ollama (llama.cpp)",
        "model": model_tag,
        "prompt": prompt,
        "tokens": eval_count,
        "tok_per_sec": round(tok_s, 2),
        "ms_per_tok": round(ms_tok, 2),
        "output": str(out.get("response", "")).strip(),
    }


def run_pytorch_hf_suite(repo_id: str, prompts: List[str], max_tokens: int) -> List[Dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=torch.float32, local_files_only=True)
    model.eval()

    rows = []
    for prompt in prompts:
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            text = tok.apply_chat_template(
                [{"role": "system", "content": "You are a helpful AI assistant."}, {"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = prompt
        inputs = tok(text, return_tensors="pt")
        in_len = inputs["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        elapsed = max(1e-6, time.perf_counter() - t0)
        new_ids = gen[0][in_len:]
        n_tok = int(new_ids.shape[0])
        out_text = tok.decode(new_ids, skip_special_tokens=True).strip()
        tok_s = n_tok / elapsed
        ms_tok = (elapsed * 1000.0) / max(1, n_tok)
        rows.append({
            "runtime": f"PyTorch {torch.__version__.split('+')[0]} (Transformers CPU)",
            "model": repo_id,
            "prompt": prompt,
            "tokens": n_tok,
            "tok_per_sec": round(tok_s, 2),
            "ms_per_tok": round(ms_tok, 2),
            "output": out_text,
        })
    return rows


def main() -> None:
    raw = sys.stdin.read()
    cfg = json.loads(raw) if raw.strip() else {}
    prompts: List[str] = cfg.get("prompts") or [
        "What is the capital of Egypt? Answer in one short sentence.",
        "Explain how CPU L3 cache speeds up LLM inference in 2 short sentences.",
    ]
    targets: List[Dict[str, str]] = cfg.get("targets") or [
        {"kind": "runny", "target": "models/qwen2.5-0.5b-instruct.rny"},
    ]
    max_tokens = int(cfg.get("max_tokens", 48))

    repo_root = Path(__file__).resolve().parent.parent
    per_prompt: List[Dict[str, Any]] = []

    for item in targets:
        kind = item.get("kind", "runny")
        target = item.get("target", "")
        try:
            if kind == "runny":
                for p in prompts:
                    per_prompt.append(run_runny_prompt(repo_root, target, p, max_tokens))
            elif kind == "ollama":
                for p in prompts:
                    per_prompt.append(run_ollama_prompt(target, p, max_tokens))
            elif kind == "pytorch_hf":
                per_prompt.extend(run_pytorch_hf_suite(target, prompts, max_tokens))
        except Exception as exc:
            per_prompt.append({
                "runtime": kind,
                "model": target,
                "prompt": "(suite error)",
                "tokens": 0,
                "tok_per_sec": 0.0,
                "ms_per_tok": 0.0,
                "output": f"Error: {exc}",
            })

    # Aggregate summary by (runtime, model)
    agg_map: Dict[str, Dict[str, Any]] = {}
    for r in per_prompt:
        key = f"{r['runtime']}::{r['model']}"
        if key not in agg_map:
            agg_map[key] = {
                "runtime": r["runtime"],
                "model": r["model"],
                "prompts_run": 0,
                "total_tokens": 0,
                "sum_tps": 0.0,
                "sum_ms": 0.0,
            }
        a = agg_map[key]
        a["prompts_run"] += 1
        a["total_tokens"] += r["tokens"]
        a["sum_tps"] += r["tok_per_sec"]
        a["sum_ms"] += r["ms_per_tok"]

    summary = []
    for a in agg_map.values():
        n = max(1, a["prompts_run"])
        summary.append({
            "runtime": a["runtime"],
            "model": a["model"],
            "prompts_run": a["prompts_run"],
            "total_tokens": a["total_tokens"],
            "avg_tok_per_sec": round(a["sum_tps"] / n, 2),
            "avg_ms_per_tok": round(a["sum_ms"] / n, 2),
        })

    print(json.dumps({"summary": summary, "per_prompt": per_prompt}))


if __name__ == "__main__":
    main()
