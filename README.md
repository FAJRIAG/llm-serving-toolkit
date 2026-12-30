# Open-Weight LLM Serving Toolkit

[![CI](https://github.com/FAJRIAG/llm-serving-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/FAJRIAG/llm-serving-toolkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20Compatible-10a37f.svg)](#quick-start)

Production-oriented templates, benchmarks, and notebooks for deploying **OpenAI-compatible (`/v1`) open-weight LLM inference** across heterogeneous GPU infrastructure: **Modal Serverless vLLM (L40S/H100)**, **AMD Instinct MI300X (ROCm)**, and **Dual NVIDIA Tesla T4 (Ollama + GGUF)**.

Designed to drop directly into any OpenAI-compatible client (`openai` SDK, OpenCode, Cursor, Cline, Continue, LiteLLM, or custom API gateways).

---

## Architecture

```mermaid
flowchart LR
    Client["OpenAI SDK / Coding CLI / Web UI"] -->|"POST /v1/chat/completions"| GW["OpenAI-Compatible Endpoint"]
    GW --> B1["Modal Serverless vLLM<br/>(L40S / H100 · Block-FP8 + MTP)"]
    GW --> B2["Dual NVIDIA T4 (30 GB)<br/>(Ollama · GGUF + Tool Calling)"]
    Notebook["Jupyter Interactive UI"] --> B3["AMD Instinct MI300X (192 GB)<br/>(ROCm · Transformers + TPS Meter)"]
```

---

## Backends & Engineering Highlights

| Component | Target Hardware | Serving Stack | Engineering Highlights |
| :--- | :--- | :--- | :--- |
| [`modal/vllm_serverless.py`](modal/vllm_serverless.py) | NVIDIA L40S / H100 | **vLLM** (`v0.24.0`) | Native block-FP8, MTP speculative decoding (`num_speculative_tokens=3`), FP8 KV cache, persistent HF cache `Volume`, scale-to-zero (`scaledown_window=120s`), Bearer API key auth. |
| [`amd-rocm/mi300x_chat_benchmark.ipynb`](amd-rocm/mi300x_chat_benchmark.ipynb) | AMD Instinct MI300X (192 GB) | **PyTorch ROCm + Transformers** | Bypasses ROCm Triton FP8 autotuner crash via `FineGrainedFP8Config(dequantize=True)`, Markdown streaming chat UI, real-time **tok/s & TTFT** telemetry, thread-safe Stop/Clear controls. |
| [`dual-t4/ollama_openai_server.ipynb`](dual-t4/ollama_openai_server.ipynb) | 2× NVIDIA Tesla T4 (30 GB) | **Ollama + GGUF** | Multi-GPU layer split (`q8_0` KV cache + Flash Attention), direct Hugging Face GGUF fetch, custom **Qwen3 Tool-Calling & Thinking `Modelfile`** (`num_ctx=32768`), IPv4 HTTPS tunnel via `pyngrok`. |
| [`examples/test_openai_client.py`](examples/test_openai_client.py) | Any client | **Python stdlib** | Zero-dependency streaming SSE client that measures **TTFT** and decode throughput against any `/v1/chat/completions` endpoint. |

---

## Measured Benchmarks (27B Parameter Model)

| Backend | Precision / Format | VRAM Footprint | Decode Speed | Notes |
| :--- | :--- | :--- | :--- | :--- |
| AMD Instinct MI300X (192 GB) | BF16 (dequantized from FP8) | 53.8 GB | **~14.3 tok/s** | `transformers` eager inference, 16s weight load from local cache |
| 2× NVIDIA Tesla T4 (30 GB) | GGUF `IQ4_XS` | 15.8 GB (7.6 + 8.1 GB) | **~14.4 tok/s** | Ollama multi-GPU, full tool-calling & `<think>` reasoning separation |

---

## Engineering Notes & Troubleshooting

- **ROCm 10.2 Triton FP8 Autotuner Bug:** Community `finegrained-fp8` Triton kernels can raise `TypeError: 'NoneType' object is not a mapping` in `triton/runtime/autotuner.py` on ROCm. Loading with `FineGrainedFP8Config(dequantize=True)` dequantizes FP8 checkpoints directly into BF16 rocBLAS GEMMs on MI300X with zero re-download.
- **Ollama Tool-Calling + Reasoning Separation:** Importing raw GGUF weights without a tool-aware `TEMPLATE` causes `does not support tools` (HTTP 400) or leaks raw `<think>` tags into `message.content`. The included `Modelfile` implements the full Qwen3 `.Tools` + `.Thinking` template so coding agents receive clean tool calls and structured reasoning.

---

## Quick Start

### 1. Modal Serverless vLLM
```bash
pip install modal
modal token new
modal secret create huggingface-secret HF_TOKEN=hf_xxx VLLM_API_KEY=sk-your-key
modal deploy modal/vllm_serverless.py
```

### 2. AMD MI300X (ROCm) Notebook
Upload `amd-rocm/mi300x_chat_benchmark.ipynb` to an AMD ROCm Jupyter environment and click **Run All**.

### 3. Dual-T4 Ollama OpenAI-Compatible Server
Upload `dual-t4/ollama_openai_server.ipynb` to a dual-T4 environment (`GPU T4 x2`, Internet enabled), provide `NGROK_AUTHTOKEN` when prompted, and click **Run All**.

### 4. Verify with the Included Client
```bash
export LLM_BASE_URL="https://your-endpoint/v1"
export LLM_API_KEY="your-api-key"
export LLM_MODEL="Qwen3.8-27B"
python3 examples/test_openai_client.py "Explain KV cache quantization in 3 bullet points."
```

---

## Repository Structure

```text
llm-serving-toolkit/
├── .github/workflows/ci.yml              # Syntax, notebook JSON, and secret hygiene CI
├── amd-rocm/
│   └── mi300x_chat_benchmark.ipynb       # MI300X ROCm inference + Markdown UI + TPS meter
├── examples/
│   └── test_openai_client.py             # Zero-dependency streaming OpenAI client & benchmark
├── dual-t4/
│   └── ollama_openai_server.ipynb        # Dual-T4 Ollama GGUF + Tool-Calling OpenAI server
├── modal/
│   └── vllm_serverless.py                # Serverless vLLM (FP8 + MTP + scale-to-zero)
├── .gitignore
├── LICENSE
└── README.md
```

## Security
All credentials (`HF_TOKEN`, `VLLM_API_KEY`, `NGROK_AUTHTOKEN`) are loaded strictly from environment variables, platform secrets, or runtime prompts. CI enforces a secret hygiene check on every push and pull request.

---

## Author

Built and maintained by **FAJRI AG** ([@FAJRIAG](https://github.com/FAJRIAG)).

Licensed under the [MIT License](LICENSE).
