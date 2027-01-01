# Toolkit Serving LLM Open-Weight

[![CI](https://github.com/FAJRIAG/llm-serving-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/FAJRIAG/llm-serving-toolkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20Compatible-10a37f.svg)](#mulai-cepat)

Kumpulan template, notebook, dan benchmark siap pakai untuk men-deploy **inference LLM open-weight yang kompatibel dengan API OpenAI (`/v1`)** di tiga jenis infrastruktur GPU: **Modal Serverless vLLM (L40S/H100)**, **AMD Instinct MI300X (ROCm)**, dan **Dual NVIDIA Tesla T4 (Ollama + GGUF)**.

Langsung dapat dihubungkan ke klien OpenAI-compatible mana pun (`openai` SDK, OpenCode, Cursor, Cline, Continue, LiteLLM, maupun API gateway internal).

---

## Arsitektur

```mermaid
flowchart LR
    Client["OpenAI SDK / Coding CLI / Web UI"] -->|"POST /v1/chat/completions"| GW["Endpoint OpenAI-Compatible"]
    GW --> B1["Modal Serverless vLLM<br/>(L40S / H100 · Block-FP8 + MTP)"]
    GW --> B2["Dual NVIDIA T4 (30 GB)<br/>(Ollama · GGUF + Tool Calling)"]
    Notebook["UI Interaktif Jupyter"] --> B3["AMD Instinct MI300X (192 GB)<br/>(ROCm · Transformers + Meter TPS)"]
```

---

## Daftar Backend & Sorotan Teknis

| Komponen | Target Hardware | Stack Serving | Sorotan Teknis |
| :--- | :--- | :--- | :--- |
| [`modal/vllm_serverless.py`](modal/vllm_serverless.py) | NVIDIA L40S / H100 | **vLLM** (`v0.24.0`) | Block-FP8 native, speculative decoding MTP (`num_speculative_tokens=3`), KV cache FP8, persistent cache Hugging Face via `Volume`, scale-to-zero (`scaledown_window=120s`), dan autentikasi Bearer API key. |
| [`amd-rocm/mi300x_chat_benchmark.ipynb`](amd-rocm/mi300x_chat_benchmark.ipynb) | AMD Instinct MI300X (192 GB) | **PyTorch ROCm + Transformers** | Workaround bug autotuner Triton FP8 di ROCm lewat `FineGrainedFP8Config(dequantize=True)`, UI chat streaming Markdown, telemetri **tok/s & TTFT** real-time, serta tombol Stop/Clear thread-safe. |
| [`dual-t4/ollama_openai_server.ipynb`](dual-t4/ollama_openai_server.ipynb) | 2× NVIDIA Tesla T4 (30 GB) | **Ollama + GGUF** | Split layer multi-GPU (KV cache `q8_0` + Flash Attention), unduh GGUF langsung dari Hugging Face, **`Modelfile` kustom Qwen3 Tool-Calling & Thinking** (`num_ctx=32768`), dan tunnel HTTPS IPv4 via `pyngrok`. |
| [`examples/test_openai_client.py`](examples/test_openai_client.py) | Klien apa pun | **Python stdlib** | Klien SSE streaming tanpa dependensi tambahan untuk mengukur **TTFT** dan throughput decode ke endpoint `/v1/chat/completions`. |

---

## Hasil Benchmark Terukur (Model 27B Parameter)

| Backend | Presisi / Format | Penggunaan VRAM | Kecepatan Decode | Catatan |
| :--- | :--- | :--- | :--- | :--- |
| AMD Instinct MI300X (192 GB) | BF16 (dequantized dari FP8) | 53,8 GB | **~14,3 tok/s** | `transformers` eager inference, muat bobot dari cache lokal 16 detik |
| 2× NVIDIA Tesla T4 (30 GB) | GGUF `IQ4_XS` | 15,8–18,2 GB | **~14,4–17,5 tok/s** | Ollama multi-GPU, dukungan penuh tool-calling & pemisahan `<think>` |

---

## Catatan Teknis & Troubleshooting

- **Bug Autotuner Triton FP8 di ROCm 10.2:** Kernel komunitas `finegrained-fp8` dapat memicu `TypeError: 'NoneType' object is not a mapping` di `triton/runtime/autotuner.py` pada ROCm. Memuat model dengan `FineGrainedFP8Config(dequantize=True)` langsung men-dequantize bobot FP8 ke BF16 rocBLAS di MI300X tanpa perlu mengunduh ulang.
- **Tool-Calling & Pemisahan Reasoning di Ollama:** Mengimpor file GGUF mentah tanpa `TEMPLATE` khusus menimbulkan error `does not support tools` (HTTP 400) atau membocorkan tag `<think>` ke `message.content`. `Modelfile` di repositori ini menyertakan template `.Tools` dan `.Thinking` Qwen3 lengkap agar coding agent menerima tool call dan reasoning yang bersih.

---

## Mulai Cepat

### 1. Modal Serverless vLLM
```bash
pip install modal
modal token new
modal secret create huggingface-secret HF_TOKEN=hf_xxx VLLM_API_KEY=sk-key-anda
modal deploy modal/vllm_serverless.py
```

### 2. Notebook AMD MI300X (ROCm)
Unggah `amd-rocm/mi300x_chat_benchmark.ipynb` ke environment Jupyter AMD ROCm, lalu klik **Run All**.

### 3. Server Ollama Dual-T4 (OpenAI-Compatible)
Unggah `dual-t4/ollama_openai_server.ipynb` ke environment dual-T4 (`GPU T4 x2`, akses internet aktif), isi `NGROK_AUTHTOKEN` saat diminta, lalu klik **Run All**.

### 4. Uji Endpoint dengan Klien Bawaan
```bash
export LLM_BASE_URL="https://endpoint-anda/v1"
export LLM_API_KEY="api-key-anda"
export LLM_MODEL="Qwen3.8-27B"
python3 examples/test_openai_client.py "Jelaskan kuantisasi KV cache dalam 3 poin singkat."
```

---

## Struktur Direktori

```text
llm-serving-toolkit/
├── .github/workflows/ci.yml              # CI validasi sintaks, JSON notebook, & secret hygiene
├── amd-rocm/
│   └── mi300x_chat_benchmark.ipynb       # Inference MI300X ROCm + UI Markdown + meter TPS
├── dual-t4/
│   └── ollama_openai_server.ipynb        # Server Ollama dual-T4 GGUF + Tool-Calling OpenAI
├── examples/
│   └── test_openai_client.py             # Klien streaming OpenAI & benchmark tanpa dependensi
├── modal/
│   └── vllm_serverless.py                # Serverless vLLM (FP8 + MTP + scale-to-zero)
├── .gitignore
├── LICENSE
└── README.md
```

---

## Keamanan
Seluruh kredensial (`HF_TOKEN`, `VLLM_API_KEY`, `NGROK_AUTHTOKEN`) dibaca dari environment variable, secret platform, atau prompt saat runtime. GitHub Actions CI menjalankan pemeriksaan *secret hygiene* pada setiap push dan pull request.

---

## Penulis

Dibangun dan dikelola oleh **FAJRI AG** ([@FAJRIAG](https://github.com/FAJRIAG)).

Berlisensi di bawah [MIT License](LICENSE).
