# RUNNY — High-Throughput CPU Inference Runtime & Studio

> **Multiplication-free `1.58-bit` AVX2 `VPSHUFB` LUTs, lossless `Q4_0` `VPMADDUBSW` kernels, L3-pinned hot tensors, and an Antigravity + Gemini-inspired local Studio UI.**

Built from scratch in **Rust** (`runny-lut`, `runny-format`, `runny-engine`, `runny-bench`) + **Python** (`tools/rny_convert.py`, `tools/hf_manager.py`, `tools/compare_suite.py`) for consumer hybrid x86-64 CPUs.

---

<!-- cpu-benchmark:start -->
## CPU benchmark

Measured on an **AMD EPYC 9V74** Linux VM with **6 threads**, 9.7 GiB RAM, and CPU-only inference. The table uses the median decode throughput from three runs of each pretrained Qwen2.5 Instruct model.

![Qwen2.5 Instruct CPU decode throughput for Runny, llama.cpp, Ollama, ONNX Runtime GenAI, OpenVINO GenAI and PyTorch](docs/benchmarks/cpu-qwen2.5.svg)

| Runtime | 500M | 3B | 7B |
| --- | ---: | ---: | ---: |
| Runny | **114.3** | **19.5** | **11.0** |
| llama.cpp | 134.0 | 31.1 | 19.5 |
| Ollama | 129.8 | 31.4 | 18.5 |
| ONNX Runtime GenAI | 136.8 | 30.1 | 14.1 |
| OpenVINO GenAI | 82.0 | 22.3 | 14.4 |
| PyTorch + Transformers | 28.7 | 8.1 | 10.8 |

Values are generated tokens per second after prefill. Each run used one request, greedy decoding, and 64 output tokens. Runny, llama.cpp and Ollama use the same source Q4_0 GGUF checkpoints. Runny repacks selected higher-precision projections to Q4. ONNX Runtime and OpenVINO use their own INT4 exports, and PyTorch uses the precision listed in the benchmark notes.

[Method, model revisions and reproduction commands](docs/benchmarks/cpu-qwen2.5.md) · [Raw samples and outputs](docs/benchmarks/cpu-qwen2.5.json)
<!-- cpu-benchmark:end -->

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

## Earlier Intel Core i7-13620H measurements

All numbers below were directly measured on an **Intel Core i7-13620H** (6 P-cores + 4 E-cores, 24 MB L3 cache, 16 GB DDR5-5200).

### A. Real Trained Model: `Qwen/Qwen2.5-0.5B-Instruct` (Lossless `Q4_0` + Full 151k BPE Vocab)

| Runtime | Model | Prompt | Output (Verified) | ms / tok | Speed |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **RUNNY v0.4 (`Q4_0` AVX2)** | `qwen2.5-0.5b-instruct.rny` | English Q&A | `The capital of Egypt is Cairo.` | **15.88 ms** | **63.0 tok/s** |
| **PyTorch 2.12.1 (CPU)** | `Qwen/Qwen2.5-0.5B-Instruct` | English Q&A | `The capital of Egypt is Cairo.` | 119.56 ms | 8.36 tok/s |
| **RUNNY v0.4 (`Q4_0` AVX2)** | `qwen2.5-0.5b-instruct.rny` | Arabic Q&A (`ما هي عاصمة مصر؟`) | `القاهرة هي عاصمة مصر.` | **15.38 ms** | **65.0 tok/s** |
| **PyTorch 2.12.1 (CPU)** | `Qwen/Qwen2.5-0.5B-Instruct` | Arabic Q&A (`ما هي عاصمة مصر؟`) | `عاصمة مصر هي القاهرة.` | 547.98 ms | 1.82 tok/s |

* **CLI sustained decode (`--no-spec`, 84 tokens):** **`74.5 tok/s`** (`13.42 ms/pass`) on English technical explanation, **`86.0 tok/s`** (`11.63 ms/pass`) on Arabic Q&A.
* **Average speedup over PyTorch CPU on the exact same model & prompt suite:** **`12.5x` average (`64.0` vs `5.1 tok/s`), and up to `35.7x` on Arabic tokens.**

### B. Synthetic 6.86B MoE benchmark (1.58-bit)

The Runny rows below use the built-in synthetic MoE and include multi-token and early-exit modes. The table includes heterogeneous model architectures and precisions.

The Runny rows below use the built-in synthetic MoE and include multi-token and early-exit modes. The table includes heterogeneous model architectures and precisions.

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
* [`crates/runny-lut`](crates/runny-lut) — `1.58-bit` `VPSHUFB` lookup-table kernels (`i7` & `i6-FAST`) + lossless `Q4_0` `VPMADDUBSW` kernels
* [`crates/runny-format`](crates/runny-format) — `RNY1`/`RNY2`/`RNY3` zero-copy aligned container format (`HotL3`/`ColdDram`, BPE vocab/merges, `SiLU`/`GeLU`/`ReLU²`, `rope_theta`, `rms_eps`)
* [`crates/runny-engine`](crates/runny-engine) — Hybrid `PCorePool`, ByteLevel `BpeTokenizer`, `SparseMoEModel` runtime, `SuffixDrafter`, Builtin Tools, CLI, Interactive REPL, and HTTP/SSE server
* [`crates/runny-bench`](crates/runny-bench) — CPU topology probe, L2/L3/DDR5 bandwidth benchmark, and microkernel profiler
* [`tools/`](tools) — Universal converter (`rny_convert.py`), Hugging Face scanner & live downloader (`hf_manager.py`), and comparison suites (`compare_runtimes.py`, `compare_suite.py`)
* [`ui/`](ui) — Antigravity + Gemini-inspired Studio web interface

---

## Quickstart

### 1. Build & Run Tests
```powershell
cargo test --release
cargo build --release --bin runny
```

### 2. Convert Any Model to `.rny`
```powershell
# Pull & convert directly from Hugging Face (lossless Q4_0 + BPE tokenizer)
.\target\release\runny.exe convert --hf Qwen/Qwen2.5-0.5B-Instruct --quant q4 -o models\qwen2.5-0.5b-instruct.rny

# Or convert local Safetensors / PyTorch / GGUF / ONNX
.\target\release\runny.exe convert path\to\model.safetensors -o models\custom.rny
```

### 3. Run Inference, Terminal, Benchmarks, or Studio UI
```powershell
# Run real inference
.\target\release\runny.exe run models\qwen2.5-0.5b-instruct.rny -p "What is the capital of Egypt?"

# Inspect .rny header & L3 cache placement
.\target\release\runny.exe inspect models\qwen2.5-0.5b-instruct.rny

# Launch interactive terminal with builtin tools
.\target\release\runny.exe terminal

# Launch local Studio UI at http://127.0.0.1:8420
.\target\release\runny.exe serve --port 8420
```
