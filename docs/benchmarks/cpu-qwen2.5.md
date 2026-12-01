# Qwen2.5 CPU benchmark

Run on 2026-12-01, Cairo time, in a Linux x86-64 VM with an AMD EPYC 9V74, 9 visible vCPUs, 9.7 GiB RAM and no GPU offload. Every runtime was restricted to six logical CPUs (0–5). Engine versions, every measured sample, generated outputs and the median are in the [measurement data](cpu-qwen2.5.json).

The workload is one request at a time, batch size 1, with a fixed English ChatML prompt and up to 64 generated tokens. Each entry passed a separate Cairo Q&A check, one unscored warmup and three runs that produced all 64 requested tokens. Decoding was greedy, with no speculative decoding or early exit. The median counts the 63 decode steps after the first token. Runny reloads the checkpoint for each CLI request before timing begins. Timing excludes model loading and prompt processing and uses the respective runtime's decode timing or the timed generation loop. Output text can diverge across formats and kernels. The Q&A check is a basic inference sanity check. It does not measure answer quality across a dataset.

## Model artifacts

Each row uses Qwen2.5 Instruct at the indicated scale. Artifact revisions are included in the links.

| Runtime | 0.5B | 3B | 7B |
| --- | --- | --- | --- |
| Runny, llama.cpp and Ollama | [Qwen Q4_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | [Qwen Q4_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe) | [Qwen Q4_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f) |
| ONNX Runtime GenAI | [INT4 RTN export](https://huggingface.co/xiaoyao9184/Qwen2.5-0.5B-Instruct-onnx-genai/tree/455ccdae478e4149475923256cc27bfa6f775b02/cpu_and_mobile/cpu-int4-rtn-block-32-acc-level-4) | [INT4 export](https://huggingface.co/izaaku16/qwen2.5-3b-instruct-onnx-genai/tree/815d5161ed0073b6a23d8eb8620d1c27397d8a23) | [INT4 export with repacked embedding](https://huggingface.co/elbruno/Qwen2.5-7B-Instruct-onnx/tree/30bef7a02cebcbbd0bcbb27d39e27f3a58b5621b) |
| OpenVINO GenAI | [INT4 export](https://huggingface.co/Godreign/qwen2.5-0.5b-instruct-openvino-int4-model/tree/e364f5cf7f2992f84d659ccfe5d58446c6c7b765) | [INT4 export](https://huggingface.co/anish12/Qwen2.5-3B-Instruct-openvino-int4/tree/7a2789c066d07f8cfff295e2da5303419d36e628/INT4_compressed_weights) | [INT4 export](https://huggingface.co/OpenVINO/Qwen2.5-7B-Instruct-int4-ov/tree/51f38f02586876c08ca2a604224da20ea61685b8) |
| PyTorch + Transformers | [Qwen BF16](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | [Qwen BF16](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) | [Unsloth bitsandbytes NF4](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct-bnb-4bit/tree/bdd404162d94997f390efbfa660eb3f21cbbc81d) |

The Runny repacker copies Q4_0 nibbles and widens existing scales to FP32 without changing their values. It writes 0.5B and 3B embedding lookups as FP32 and keeps the 7B embeddings in Q4, decoding only the selected rows. It converts higher-precision matrices, including the output projection, to Runny Q4. llama.cpp and Ollama use the source GGUF weights directly. The ONNX, OpenVINO and PyTorch model formats have different weight and activation precision. The 7B ONNX run repacks its FP32 embedding lookup to a block-32 INT4 Gather for the RAM available on this VM. Treat the table as an application-level comparison of these configurations.

## Reproduce

Put the matching Qwen `config.json` beside the source GGUF files for Runny. For the 7B split model, pass all shards to the Runny repacker and use `--packed-embedding`. llama.cpp can load the first shard directly. Merge with `llama-gguf-split --merge first-shard.gguf merged.gguf` for Ollama import.

```bash
python -m pip install gguf numpy
cargo build --release --locked --bin runny
python tools/repack_qwen_gguf.py models/qwen-0.5b.gguf -o models/qwen-0.5b.rny
taskset -c 0-5 python tools/benchmark_cpu.py runny --size 0.5B \
  --version "$(git rev-parse --short HEAD)" --model models/qwen-0.5b.rny --output runny-0.5b.json
```

Start both servers on the same CPU set, one at a time for measurement. The llama.cpp command uses a CPU build.

```bash
taskset -c 0-5 llama-server -m models/qwen-0.5b.gguf -ngl 0 -t 6 -tb 6 -c 512 -np 1 --port 11438
taskset -c 0-5 python tools/benchmark_cpu.py llama.cpp --size 0.5B \
  --version 1f1e6cb --url http://127.0.0.1:11438 --output llama-0.5b.json

OLLAMA_NUM_PARALLEL=1 taskset -c 0-5 ollama serve
printf 'FROM %s\n' "$PWD/models/qwen-0.5b.gguf" > Modelfile
ollama create qwen-bench -f Modelfile
taskset -c 0-5 python tools/benchmark_cpu.py ollama --size 0.5B \
  --version 0.40.19 --model qwen-bench --url http://127.0.0.1:11434 --output ollama-0.5b.json
```

For in-process runtimes, install `onnxruntime-genai`, `openvino-genai`, or CPU `torch` and `transformers` in the relevant Python environment. Pass the unpacked model directory via `--model` and select the corresponding `onnx`, `openvino` or `pytorch` backend. Use `python tools/benchmark_cpu.py --help` for arguments.

For the ONNX 7B run, install `onnx` and `numpy`, then repack the embedding and point the decoder to the resulting graph.

```bash
python tools/repack_onnx_embedding.py models/ort-7b/model.onnx models/ort-7b/model-int4-embed.onnx
```

Set `model.decoder.filename` in `models/ort-7b/genai_config.json` to `model-int4-embed.onnx` and pass `models/ort-7b` as the model directory to the `onnx` backend.

The PyTorch 7B configuration uses `bitsandbytes==0.50.2` with BF16 compute and the packaged CPU implementation. Install `bitsandbytes` and `accelerate` in the PyTorch environment. The 0.5B and 3B PyTorch runs use native BF16 weights.
