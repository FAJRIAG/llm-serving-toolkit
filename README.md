# Open-Weight LLM Serving Toolkit

Production-oriented templates and notebooks for deploying **OpenAI-compatible (`/v1`) open-weight LLM inference** across three GPU backends: **Serverless vLLM (Modal)**, **AMD Instinct MI300X (ROCm)**, and **Dual NVIDIA Tesla T4 (Ollama + GGUF)**.

Works out of the box with any OpenAI-compatible client (`openai` Python/JS SDK, OpenCode, Cursor, Cline, Continue, LiteLLM, etc.).

## Architecture

```mermaid
flowchart LR
    Client["OpenAI SDK / Coding CLI / Web UI"] -->|"POST /v1/chat/completions"| GW["OpenAI-Compatible Endpoint"]
    GW --> B1["Modal Serverless vLLM<br/>(L40S / H100 · FP8 + MTP)"]
    GW --> B2["Dual NVIDIA T4 (30 GB)<br/>(Ollama · GGUF + Tool Calling)"]
    Local["Jupyter Interactive UI"] --> B3["AMD Instinct MI300X (192 GB)<br/>(ROCm · Transformers + TPS Meter)"]
```

## Included Backends

| Directory | Hardware | Engine | Key Highlights |
| :--- | :--- | :--- | :--- |
| [`modal/vllm_serverless.py`](modal/vllm_serverless.py) | NVIDIA L40S / H100 | **vLLM** (`v0.24.0`) | Native block-FP8, MTP speculative decoding, FP8 KV cache, persistent HF cache volume, scale-to-zero (`scaledown_window=120s`). |
| [`amd-rocm/mi300x_chat_benchmark.ipynb`](amd-rocm/mi300x_chat_benchmark.ipynb) | AMD Instinct MI300X (192 GB) | **PyTorch ROCm + Transformers** | Workaround for ROCm Triton FP8 autotuner bug via `FineGrainedFP8Config(dequantize=True)`, Markdown streaming chat UI, real-time **tok/s & TTFT** telemetry, Stop/Clear thread safety. |
| [`kaggle-dual-t4/ollama_openai_server.ipynb`](kaggle-dual-t4/ollama_openai_server.ipynb) | 2× NVIDIA Tesla T4 (30 GB) | **Ollama + GGUF** | Multi-GPU split (`q8_0` KV cache + Flash Attention), direct Hugging Face GGUF download, custom **Qwen3 Tool-Calling + Thinking `Modelfile`** (`num_ctx=32768`), HTTPS tunnel via `pyngrok`. |

## Measured Benchmarks (27B Parameter Model)

| Backend | Precision / Format | VRAM Used | Decode Speed | Notes |
| :--- | :--- | :--- | :--- | :--- |
| AMD Instinct MI300X (192 GB) | BF16 (dequantized from FP8) | 53.8 GB | **~14.3 tok/s** | `transformers` eager inference, 16s weight load from cache |
| 2× NVIDIA Tesla T4 (30 GB) | GGUF `IQ4_XS` | 15.8 GB (7.6 + 8.1 GB) | **~14.4 tok/s** | Ollama multi-GPU, full tool-calling & reasoning separation |

## Quick Start

### 1. Modal Serverless vLLM
```bash
pip install modal
modal token new
modal secret create huggingface-secret HF_TOKEN=hf_xxx VLLM_API_KEY=sk-your-key
modal deploy modal/vllm_serverless.py
```

### 2. AMD MI300X (ROCm) Notebook
Upload `amd-rocm/mi300x_chat_benchmark.ipynb` to an AMD ROCm Jupyter environment and run all cells. Set `HF_TOKEN` if using a gated model.

### 3. Dual-T4 Ollama OpenAI-Compatible Server
Upload `kaggle-dual-t4/ollama_openai_server.ipynb` to a dual-T4 environment (`GPU T4 x2`, Internet enabled), provide your `NGROK_AUTHTOKEN` when prompted, and run all cells. Connect any OpenAI client to the printed `Base URL` (`/v1`).

## Security Notes
- Never commit API keys, `HF_TOKEN`, or `NGROK_AUTHTOKEN` to version control.
- All scripts read credentials from environment variables, platform secrets, or interactive runtime prompts.
