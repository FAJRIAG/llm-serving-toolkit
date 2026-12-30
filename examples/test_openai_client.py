"""Minimal OpenAI-compatible client with real-time TTFT & TPS benchmarking.

Usage:
    export LLM_BASE_URL="https://your-endpoint/v1"
    export LLM_API_KEY="your-api-key"
    export LLM_MODEL="Qwen3.8-27B"
    python3 examples/test_openai_client.py "Explain KV cache quantization in 3 bullet points."
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from typing import Any


def stream_chat(base_url: str, api_key: str, model: str, prompt: str) -> None:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.7,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "ngrok-skip-browser-warning": "true",
        },
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: float | None = None
    chunks = 0

    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            event = json.loads(data)
            delta = event.get("choices", [{}])[0].get("delta", {})
            text = delta.get("content") or ""
            if text:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
                print(text, end="", flush=True)

    t_end = time.perf_counter()
    total_s = max(t_end - t_start, 1e-6)
    ttft_s = (t_first - t_start) if t_first else total_s
    decode_s = max(t_end - (t_first or t_start), 1e-6)
    print(
        f"\n\n--- Benchmark ---\n"
        f"TTFT   : {ttft_s:.2f}s\n"
        f"Decode : {chunks / decode_s:.1f} chunks/s ({chunks} chunks in {decode_s:.2f}s)\n"
        f"Total  : {total_s:.2f}s"
    )


if __name__ == "__main__":
    base_url = os.environ.get("LLM_BASE_URL")
    if not base_url:
        sys.exit("Error: set LLM_BASE_URL (e.g. https://your-endpoint/v1)")
    api_key = os.environ.get("LLM_API_KEY", "EMPTY")
    model = os.environ.get("LLM_MODEL", "Qwen3.8-27B")
    prompt = " ".join(sys.argv[1:]) or "Explain KV cache quantization in 3 bullet points."
    stream_chat(base_url, api_key, model, prompt)
