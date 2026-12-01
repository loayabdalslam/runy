# RUNNY v0.6.0 — Cross-Platform CPU Inference Runtime & The1 Racore Studio

> **Multiplication-free `1.58-bit` AVX2 `VPSHUFB` LUTs, 4-row AVX2+FMA `Q4_0` `VPMADDUBSW` kernels, native `racore/The1` symbolic & fast-mode acceleration, L3-pinned hot tensors, and an Antigravity + Gemini-inspired local Studio UI — on Linux (`x86_64` & `aarch64`) and Windows.**

Built from scratch in **Rust** (`runny-lut`, `runny-format`, `runny-engine`, `runny-bench`) + **Python** (`tools/rny_convert.py`, `tools/hf_manager.py`, `tools/compare_suite.py`) with zero external Rust crate dependencies.

### What's New in `v0.6.0`
- **4-Row AVX2+FMA `Q4_0` Kernel & Zero-Allocation Decode Pipeline (Beats Ollama):**
  - 4-row unrolled `_mm256_fmadd_ps` + `_mm256_maddubs_epi16` kernel eliminating per-block `hsum` and sharing `Q8` activation loads 4x across rows, plus AVX2 `quantize_blocks_avx2`.
  - Fused single-barrier QKV (`linear_qkv_q4_fused`), fused Gate+Up+Activation (`linear_ffn_gate_up_q4_fused`), parallel `argmax`, and zero heap allocations in `forward_batch`.
- **Native `racore/The1` Engine (`--racore` & `the1_discover`):**
  - Padé minimax rational activations (`pade_tanh`, `pade_exp`), Racore sparse 32-weight FFN block skipping, and confidence-gated upper-layer early exit (`--racore`).
  - Pure-Rust **`The1` Inductive Symbolic World Model** (`runny the1` & `the1_discover` builtin tool) + native `loaiabdalslam/gemma-700m-it-racore` support.
- **Full Linux Support (`x86_64` + `aarch64`):**
  - Linux `/sys/devices/system/cpu/` hybrid P/E topology detection + `sched_setaffinity` thread pinning, scalar fallbacks for ARM64 / non-AVX2 CPUs, POSIX shell tool, static `musl` builds, and CI workflow.

---

## Studio UI Showcase

### 1. Gemini-Inspired Workspace & Live Agent Timeline
Run real models locally with streaming `SSE` output and live workspace **Builtin Tools** (`list_files`, `read_file`, `grep_search`, `edit_file`, `run_terminal`, `inspect_rny`, `convert_model`, `benchmark_compare`).

![RUNNY Studio Welcome](docs/screenshots/01_studio_welcome.png)

![RUNNY Studio Agent Chat](docs/screenshots/02_studio_agent_chat.png)

### 2. Universal `.rny` (`RNY3`) Converter & Local Hugging Face Cache Scanner
Automatically scans all Hugging Face models cached on your device (`~/.cache/huggingface/hub`), pulls new repos with a **live download progress monitor**, and packs **Safetensors, PyTorch (`.pt`/`.pth`/`.bin`), GGUF, and ONNX** checkpoints into 64-byte aligned `.rny` containers with embedded ByteLevel BPE tokenizers.

![RUNNY Converter & HF Cache](docs/screenshots/03_studio_converter_hf.png)

### 3. Multi-Runtime × Multi-Prompt Comparison Lab
Benchmark any combination of `RUNNY`, `Ollama`, and `PyTorch Transformers (CPU)` across your own custom prompt suite and compare **both speed (`tok/s`, `ms/tok`) and actual answer quality** side-by-side.

![RUNNY Comparison Lab](docs/screenshots/04_studio_compare_lab.png)

---

## Real Measured Benchmarks (`Intel Core i7-13620H`, 16 GB DDR5)

All numbers below were directly measured on an **Intel Core i7-13620H** (6 P-cores + 4 E-cores, 24 MB L3 cache, 16 GB DDR5-5200).

### A. Real Trained Models: RUNNY v0.6.0 vs Ollama vs PyTorch CPU

| Runtime | Model | Mode / Prompt | ms / tok | Speed |
| :--- | :--- | :--- | :---: | :---: |
| **RUNNY v0.6.0 (Standard Lossless)** | `gemma3-1b.rny` | 64-tok Explanation (`Q4_0` 4-Row FMA) | **27.94 ms** | **36.4 tok/s** |
| **RUNNY v0.6.0 (`--racore`)** | `gemma-700m-it-racore.rny` | 64-tok Explanation (`The1 Racore`) | **27.23 ms** | **37.3 tok/s** |
| Ollama (`llama.cpp`) | `gemma3:1b` | 64-tok Explanation (`Q4_0`) | 34.57 ms | 28.9 tok/s |
| **RUNNY v0.6.0 (`--racore`)** | `gemma3-4b.rny` | 64-tok Explanation (`The1 Racore`, 29L) | **88.56 ms** | **11.8 tok/s** |
| Ollama (`llama.cpp`) | `gemma3:4b` | 64-tok Explanation (`Q4_0`) | 94.57 ms | 10.6 tok/s |
| **RUNNY v0.4 (`Q4_0` AVX2)** | `qwen2.5-0.5b-instruct.rny` | English Q&A (`The capital of Egypt is Cairo.`) | **15.88 ms** | **63.0 tok/s** |
| PyTorch 2.12.1 (CPU) | `Qwen/Qwen2.5-0.5B-Instruct` | English Q&A | 119.56 ms | 8.36 tok/s |
| **RUNNY v0.4 (`Q4_0` AVX2)** | `qwen2.5-0.5b-instruct.rny` | Arabic Q&A (`القاهرة هي عاصمة مصر.`) | **15.38 ms** | **65.0 tok/s** |
| PyTorch 2.12.1 (CPU) | `Qwen/Qwen2.5-0.5B-Instruct` | Arabic Q&A | 547.98 ms | 1.82 tok/s |

* **CLI sustained decode (`--no-spec`, 84 tokens):** **`74.5 tok/s`** (`13.42 ms/pass`) on English technical explanation, **`86.0 tok/s`** (`11.63 ms/pass`) on Arabic Q&A.
* **Average speedup over PyTorch CPU on the exact same model & prompt suite:** **`12.5x` average (`64.0` vs `5.1 tok/s`), and up to `35.7x` on Arabic tokens.**

### B. 7B-Class Runtime Comparison (`6.86B` Ultra-Sparse MoE `1.58-bit`, `1.64 GB` RAM)

| Runtime | Model / Mode | RAM Footprint | ms / pass | Throughput |
| :--- | :--- | :---: | :---: | :---: |
| PyTorch 2.12.1 (CPU FP32) | Dense Llama-7B (32L, FP32) | 26.80 GB | 1291.40 ms | 0.77 tok/s |
| ONNX Runtime 1.30.0 (CPU) | Sparse-MoE 6.86B (28L active, FP32) | 27.40 GB | 509.64 ms | 1.96 tok/s |
| PyTorch 2.12.1 (CPU FP32) | Sparse-MoE 6.86B (28L active, FP32) | 27.40 GB | 298.33 ms | 3.35 tok/s |
| **RUNNY v0.4 (`1.58-bit` LUT)** | **6.86B Ultra-Sparse MoE — Baseline `M=1` (28L)** | **1.64 GB** | **8.24 ms** | **125.30 tok/s** |
| **RUNNY v0.4 (`1.58-bit` LUT)** | **6.86B Ultra-Sparse MoE — `M=16` Full 28L** | **1.64 GB** | **60.01 ms** | **266.60 tok/s** |
| **RUNNY v0.4 (`1.58-bit` LUT)** | **6.86B Ultra-Sparse MoE — `M=16` + Early-Exit (6L)** | **1.64 GB** | **12.19 ms** | **1,312.20 tok/s** |

### C. Hardware & Kernel Microbenchmarks (`runny-bench`)

* **L3 Cache (6 P-cores):** `285.66 GB/s` sustained read vs **DDR5 DRAM:** `31.27 GB/s`
* **`L3-Hot 4096×4096` (`i7`, `M=1`):** `39.6 us/pass` (**`423.3 GMAC/s`**, `105.83 GB/s` weight-read)
* **`L3-Hot 4096×4096` (`i6-FAST`, `M=8`):** `204.0 us/pass` (**`658.0 GMAC/s`**)
* **`DRAM-Cold 16384×8192` (`i6-FAST`, `M=16`):** `3021.9 us/pass` (**`710.6 GMAC/s`**)

---

## Architecture

```mermaid
flowchart LR
    HF["HuggingFace / Safetensors / PyTorch / GGUF / ONNX"] --> Conv["tools/rny_convert.py (RNY3 Packer)"]
    Conv --> RNY["64B-Aligned .rny (Q4_0 / 1.58-bit + BPE Vocab/Merges)"]
    RNY --> Hot["HotL3 Arena (24 MB L3 Cache)"]
    RNY --> Cold["ColdDram Arena (PREFETCHNTA)"]
    Hot --> Pool["Hybrid P-Core Pool (Spin-Then-Condvar, 0% Idle CPU)"]
    Cold --> Pool
    Pool --> Kernels["AVX2 VPSHUFB (1.58-bit) & VPMADDUBSW (Q4_0)"]
    Kernels --> Spec["Suffix Automaton + Early-Exit + GQA"]
    Spec --> Server["runny serve (HTTP/SSE + Builtin Tools + Studio UI)"]
```

### Workspace Layout
* [`crates/runny-lut`](crates/runny-lut) — `1.58-bit` `VPSHUFB` LUT kernels (`i7` & `i6-FAST`), lossless `Q4_0` `VPMADDUBSW` kernels, and portable scalar fallbacks
* [`crates/runny-format`](crates/runny-format) — `RNY1`..`RNY4` zero-copy aligned container format (`HotL3`/`ColdDram`, BPE & SentencePiece vocab/merges, `SiLU`/`GeLU`/`ReLU²`, dual RoPE, `rms_eps`)
* [`crates/runny-engine`](crates/runny-engine) — Cross-platform hybrid `PCorePool` (Linux `sched_setaffinity` + Windows `SetThreadAffinityMask`), `BpeTokenizer`, `SparseMoEModel`, `SuffixDrafter`, Builtin Tools, CLI, REPL, and HTTP/SSE server
* [`crates/runny-bench`](crates/runny-bench) — CPU topology probe, L2/L3/DDR5 bandwidth benchmark, and microkernel profiler
* [`tools/`](tools) — Streaming converter (`rny_convert.py`), Hugging Face + Ollama scanner & live downloader (`hf_manager.py`), and comparison suites (`compare_runtimes.py`, `compare_suite.py`)
* [`ui/`](ui) — Antigravity + Gemini-inspired Studio web interface
* [`scripts/build_linux.sh`](scripts/build_linux.sh) — Native Linux build & test helper

---

## Quickstart

### Linux (`x86_64` / `aarch64`)

```bash
# 1. Build & run all workspace tests
./scripts/build_linux.sh
# or manually:
RUSTFLAGS="-C target-cpu=native" cargo test --release
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin runny --bin runny-bench

# 2. Convert a model (Hugging Face, Ollama local GGUF, Safetensors, PyTorch, ONNX)
./target/release/runny convert --hf Qwen/Qwen2.5-0.5B-Instruct --quant q4 -o models/qwen2.5-0.5b-instruct.rny
./target/release/runny convert ollama:gemma3:1b -o models/gemma3-1b.rny

# 3. Run inference, inspect, terminal, or launch Studio UI
./target/release/runny run models/qwen2.5-0.5b-instruct.rny -p "What is the capital of Egypt?"
./target/release/runny inspect models/qwen2.5-0.5b-instruct.rny
./target/release/runny terminal
./target/release/runny serve --port 8420 --host 127.0.0.1
```

### Windows (`x86_64`)

```powershell
# 1. Build & run tests
cargo test --release
cargo build --release --bin runny --bin runny-bench

# 2. Convert any model to .rny
.\target\release\runny.exe convert --hf Qwen/Qwen2.5-0.5B-Instruct --quant q4 -o models\qwen2.5-0.5b-instruct.rny
.\target\release\runny.exe convert path\to\model.safetensors -o models\custom.rny

# 3. Run inference, inspect, terminal, or launch Studio UI
.\target\release\runny.exe run models\qwen2.5-0.5b-instruct.rny -p "What is the capital of Egypt?"
.\target\release\runny.exe inspect models\qwen2.5-0.5b-instruct.rny
.\target\release\runny.exe terminal
.\target\release\runny.exe serve --port 8420
```
