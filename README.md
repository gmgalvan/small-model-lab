# Qwen3.5-0.8B Local with llama.cpp

Run Qwen3.5-0.8B on your local machine with llama.cpp, without Ollama and with minimal overhead.

## Requirements

```bash
sudo apt update
sudo apt install git cmake build-essential curl
```

## 1. Build llama.cpp

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
```

**CPU-only (static portable binaries):**

```bash
cmake -B build -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)
```

**NVIDIA GPU (requires CUDA toolkit):**

```bash
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)
```

`-DBUILD_SHARED_LIBS=OFF` produces binaries that do not depend on external `.so` files.

## 2. Download the model

```bash
cd ..
curl -L -o qwen3.5-0.8b-q4.gguf \
  https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf
```

Model size is about 500 MB (4-bit Q4_K_M quantization).

## 3. Project structure

```text
~/llama-lab/
  ├── llama-cli              # interactive chat
  ├── llama-server           # API server
  ├── qwen3.5-0.8b-q4.gguf   # model file
  ├── test_qwen.py           # quick API checks
  ├── benchmark_qwen.py      # quality + performance benchmark
  ├── benchmark_results.json # benchmark output
  └── README.md
```

## 4. Run the model

### Interactive chat

```bash
./llama-cli \
  -m qwen3.5-0.8b-q4.gguf \
  -c 1024 \
  --threads 4 \
  --reasoning off
```

For GPU, add `-ngl 99`.

### API server

```bash
./llama-server \
  -m qwen3.5-0.8b-q4.gguf \
  -c 1024 \
  --threads 4 \
  --port 8080 \
  --reasoning off
```

OpenAI-compatible endpoint: `http://localhost:8080/v1/chat/completions`

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-0.8b",
    "messages": [
      {"role": "user", "content": "What does an RSI of 28 indicate?"}
    ]
  }'
```

### Python test script

```bash
pip install requests
python3 test_qwen.py
```

Requires `llama-server` running in another terminal.

## 5. Benchmark baseline (before distillation)

Purpose of `benchmark_qwen.py`:
- Measure base-model quality across 15 trading tests (concepts, calculations, scenarios, indicators, patterns, risk).
- Measure runtime performance per prompt (`latency`, `tokens/second`) and system usage (`RAM`, `CPU`, `llama-server` process).
- Save output to `benchmark_results.json` for before/after distillation comparisons.

Run:

```bash
python3 benchmark_qwen.py
```

Baseline example:

```text
============================================================
  RESULTS
============================================================

Overall score: 42% (5/15 tests passed)
Average latency: 8.20s per question
Average speed: 30.1 tokens/second
Total time: 123.0s

By category:
   Concepts     ########------------ 40% (8.4s avg)
   Calculation  ##########---------- 50% (7.8s avg)
   Scenario     ########------------ 40% (8.6s avg)
   Indicators   ####---------------- 19% (8.0s avg)
   Patterns     ##########---------- 50% (8.5s avg)
   Risk         #############------- 67% (8.5s avg)

System resources:
   RAM used: 3720 MB
   RAM available: 4032 MB
   CPU load: 3.54
   llama-server RAM: 1292.2 MB
   llama-server CPU: 280.0%

Results saved to: benchmark_results.json
(Run again after distillation to compare)
```

## 6. Distillation workflow

Generate a trading dataset with Claude:

```bash
pip install anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
python3 distill_with_claude.py
```

This generates `trading_distillation_claude.jsonl`.

## Useful parameters

| Parameter | Purpose | Recommended |
|-----------|---------|-------------|
| `-c` | Context window (tokens) | `1024` for Pi/VM, `2048` for laptop |
| `--threads` | CPU threads | Number of CPU cores |
| `-ngl` | Layers on GPU | `99` (all) or omit for CPU-only |
| `--temp` | Temperature | `0.7` for trading |
| `-n` | Max generated tokens | `256` for short answers |
| `--reasoning` | Thinking mode | `off` to disable |

## Minimum hardware

| Device | RAM | Works | Approx speed |
|--------|-----|-------|--------------|
| Raspberry Pi 4 (4GB) | 4 GB | Yes (context 512) | ~8 tok/s |
| Raspberry Pi 5 (8GB) | 8 GB | Yes | ~15-20 tok/s |
| Laptop without GPU | 4+ GB | Yes | ~15-25 tok/s |
| Laptop with GPU (4GB VRAM) | 8 GB | Yes, with `-ngl 99` | ~30-50 tok/s |
| Oracle Cloud Free (24GB ARM) | 24 GB | Yes | ~10-15 tok/s |

## Portability

| File | Portable |
|------|----------|
| `qwen3.5-0.8b-q4.gguf` | Yes, OS/architecture-independent |
| `llama-cli` / `llama-server` | No, Linux x86_64 build only |

## Troubleshooting

**Error: `libmtmd.so.0: cannot open shared object file`**

Rebuild with static linking:

```bash
cd llama.cpp
rm -rf build
cmake -B build -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)
```

**Model gets stuck in reasoning loops**

Start with `--reasoning off`.

**Empty API responses**

Restart `llama-server` with `--reasoning off`.
