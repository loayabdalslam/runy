#!/usr/bin/env python3
"""
RUNNY Hugging Face Local Scanner & Live Streaming Downloader + RNY3 Converter.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rny_convert


def hf_cache_dir() -> Path:
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub)
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def scan_local_models(repo_root: Path) -> Dict[str, Any]:
    hf_models: List[Dict[str, Any]] = []
    cache_root = hf_cache_dir()
    models_dir = repo_root / "models"
    existing_rny = {p.name.lower(): str(p.relative_to(repo_root)).replace("\\", "/") for p in models_dir.glob("*.rny")} if models_dir.exists() else {}

    if cache_root.exists():
        for d in sorted(cache_root.glob("models--*")):
            if not d.is_dir():
                continue
            repo_id = d.name[len("models--"):].replace("--", "/", 1)
            snaps = d / "snapshots"
            snap_dir = None
            if snaps.exists():
                dirs = [s for s in snaps.iterdir() if s.is_dir()]
                if dirs:
                    snap_dir = max(dirs, key=lambda p: p.stat().st_mtime)
            if snap_dir is None:
                continue

            cfg_file = snap_dir / "config.json"
            arch = "unknown"
            hidden = 0
            layers = 0
            if cfg_file.exists():
                try:
                    c = json.loads(cfg_file.read_text(encoding="utf-8"))
                    arch = c.get("model_type") or (c.get("architectures") or ["unknown"])[0]
                    hidden = int(c.get("hidden_size", 0))
                    layers = int(c.get("num_hidden_layers", 0))
                except Exception:
                    pass

            size_mb = round(dir_size_bytes(d) / (1024 * 1024), 1)
            slug = repo_id.split("/")[-1].lower() + ".rny"
            rny_match = existing_rny.get(slug)
            if not rny_match:
                for name, rel in existing_rny.items():
                    if repo_id.split("/")[-1].lower() in name:
                        rny_match = rel
                        break

            hf_models.append({
                "repo_id": repo_id,
                "snapshot_path": str(snap_dir),
                "arch": arch,
                "hidden_size": hidden,
                "n_layers": layers,
                "size_mb": size_mb,
                "rny_path": rny_match,
            })

    rny_files: List[Dict[str, Any]] = []
    if models_dir.exists():
        for p in sorted(models_dir.glob("*.rny")):
            rny_files.append({
                "path": str(p.relative_to(repo_root)).replace("\\", "/"),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            })

    ollama_models: List[str] = []
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.0) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
            ollama_models = [m["name"] for m in tags.get("models", [])]
    except Exception:
        pass

    return {
        "hf_cache_dir": str(cache_root),
        "hf_models": hf_models,
        "rny_files": rny_files,
        "ollama_models": ollama_models,
    }


def emit(obj: Dict[str, Any]) -> None:
    print(json.dumps(obj), flush=True)


def download_and_convert(repo_id: str, out_path: Path, quant: str, hot_layers: int) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    emit({"phase": "inspecting", "repo_id": repo_id, "detail": f"Querying Hugging Face Hub metadata for {repo_id}..."})
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    wanted_exts = (".json", ".safetensors", ".model", ".txt")
    files = [
        s for s in (info.siblings or [])
        if any(s.rfilename.endswith(ext) for ext in wanted_exts)
    ]
    total_bytes = sum((s.size or 0) for s in files)
    emit({
        "phase": "metadata",
        "repo_id": repo_id,
        "file_count": len(files),
        "bytes_total": total_bytes,
        "detail": f"Found {len(files)} model files ({total_bytes / (1024*1024):.1f} MB total).",
    })

    cache_dir = hf_cache_dir()
    repo_cache = cache_dir / f"models--{repo_id.replace('/', '--')}"
    initial_bytes = dir_size_bytes(repo_cache) if repo_cache.exists() else 0

    stop_event = threading.Event()
    current_file = {"name": ""}
    t_start = time.perf_counter()

    def progress_watcher() -> None:
        while not stop_event.is_set():
            cur_bytes = dir_size_bytes(repo_cache) if repo_cache.exists() else 0
            # Include incomplete blobs accurately
            dl_bytes = min(cur_bytes, total_bytes) if total_bytes > 0 else cur_bytes
            elapsed = max(0.05, time.perf_counter() - t_start)
            delta = max(0, cur_bytes - initial_bytes)
            mb_s = (delta / (1024 * 1024)) / elapsed
            pct = (dl_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0
            emit({
                "phase": "downloading",
                "file": current_file["name"],
                "bytes_done": dl_bytes,
                "bytes_total": total_bytes,
                "percent": round(min(100.0, pct), 1),
                "mb_s": round(mb_s, 2),
            })
            time.sleep(0.25)

    watcher = threading.Thread(target=progress_watcher, daemon=True)
    watcher.start()

    snap_dir = None
    try:
        for s in files:
            current_file["name"] = s.rfilename
            local_file = hf_hub_download(repo_id=repo_id, filename=s.rfilename)
            if snap_dir is None:
                snap_dir = Path(local_file).parent
    finally:
        stop_event.set()
        watcher.join(timeout=1.0)

    emit({
        "phase": "downloading",
        "file": "complete",
        "bytes_done": total_bytes,
        "bytes_total": total_bytes,
        "percent": 100.0,
        "mb_s": 0.0,
    })

    if snap_dir is None:
        raise RuntimeError(f"No files downloaded for {repo_id}")

    emit({"phase": "converting", "detail": f"Packing {repo_id} tensors into aligned RNY3 ({quant})..."})
    fmt, tensors, vocab, merges, cfg = rny_convert.detect_and_load_tensors(snap_dir)
    if quant == "auto":
        qmode = "1.58b" if "bitnet" in repo_id.lower() else "q4"
    else:
        qmode = quant
    stats = rny_convert.convert_tensors_to_rny(tensors, cfg, fmt, vocab, merges, out_path, hot_layers, qmode)
    emit({"phase": "done", "stats": stats, "detail": f"Saved {stats['output']} ({stats['file_mb']} MB)"})


def main() -> None:
    parser = argparse.ArgumentParser(description="RUNNY Hugging Face Scanner & Live Downloader")
    parser.add_argument("--scan", action="store_true", help="Scan local HF cache, models/, and Ollama")
    parser.add_argument("--download", help="HF repo ID to download & convert with live JSON progress")
    parser.add_argument("-o", "--output", help="Output .rny path")
    parser.add_argument("--quant", choices=["auto", "q4", "1.58b"], default="auto")
    parser.add_argument("--hot-layers", type=int, default=2)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if args.scan:
        print(json.dumps(scan_local_models(repo_root)))
        return

    if args.download:
        out_path = Path(args.output) if args.output else (repo_root / "models" / f"{args.download.split('/')[-1].lower()}.rny")
        if not out_path.is_absolute():
            out_path = repo_root / out_path
        download_and_convert(args.download, out_path, args.quant, args.hot_layers)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
