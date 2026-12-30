"""Modal Serverless vLLM deployment for open-weight FP8 models.

Deploy:
    modal secret create huggingface-secret HF_TOKEN=hf_... VLLM_API_KEY=sk-...
    modal deploy modal/vllm_serverless.py

Usage (OpenAI SDK):
    Base URL: https://<workspace>--qwen38-vllm-serve.modal.run/v1
    Model:    Qwen3.8-27B
    API Key:  <VLLM_API_KEY>
"""

import os
import subprocess
import modal

APP_NAME = "qwen38-vllm"
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3.8-27B-FP8")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "Qwen3.8-27B")
VLLM_PORT = 8000

vllm_image = modal.Image.from_registry("vllm/vllm-openai:v0.24.0").env(
    {
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": "/root/.cache/huggingface",
    }
)

hf_cache_vol = modal.Volume.from_name("hf-cache-vllm", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache-vllm", create_if_missing=True)

app = modal.App(APP_NAME)


@app.function(
    image=vllm_image,
    gpu="L40S",
    scaledown_window=120,
    timeout=600,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=300)
def serve():
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--language-model-only",
        "--kv-cache-dtype",
        "fp8",
        "--gpu-memory-utilization",
        "0.92",
        "--max-model-len",
        "32768",
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":3}',
        "--trust-remote-code",
        "--reasoning-parser",
        "qwen3",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
    ]
    api_key = os.environ.get("VLLM_API_KEY")
    if api_key:
        cmd.extend(["--api-key", api_key])

    print("Launching vLLM:", " ".join(cmd), flush=True)
    subprocess.Popen(cmd)
