# Qwen3.5-0.8B Local Lab Guidelines

## Project Overview
This workspace is for running Qwen3.5-0.8B locally using llama.cpp. The setup includes compiling llama.cpp, downloading the quantized model, and using CLI/server tools for inference and API testing from Python.

## Build and Setup
- Compile llama.cpp with `cmake -B build -DBUILD_SHARED_LIBS=OFF` for static binaries
- For GPU support: add `-DGGML_CUDA=ON`
- Download the model from Hugging Face: `Qwen3.5-0.8B-Q4_K_M.gguf` (saved here as `qwen3.5-0.8b-q4.gguf`, ~500MB)
- Use `llama-cli` for text generation, `llama-server` for API access

## Usage Patterns
- Run inference:
  `./llama-cli -m qwen3.5-0.8b-q4.gguf -c 1024 --threads 4 --reasoning off`
- Start server:
  `./llama-server -m qwen3.5-0.8b-q4.gguf -c 1024 --threads 4 --port 8080 --reasoning off`
- For GPU, add `-ngl 99`
- Test API locally with `test_qwen.py` (requires `llama-server` running on `localhost:8080`)
- Run baseline benchmark with `benchmark_qwen.py` and compare `benchmark_results.json` before/after distillation
- Python sandbox flow:
  `uv venv .venv && source .venv/bin/activate && uv pip install requests`

## Conventions
- Keep binaries in root for portability
- Use static linking to avoid dependency issues
- Quantized models are architecture-independent
- Use `--reasoning off` with Qwen3.5-0.8B to avoid small-model thinking loops
