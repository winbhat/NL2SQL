"""
qwen_client.py
---------------
Thin client for talking to a Qwen2.5-Coder-Instruct GGUF model served by
llama.cpp's built-in OpenAI-compatible server (llama-server), or
equivalently Ollama — both expose the same /v1/completions-style API,
so swapping between them is a one-line base_url change.

Why llama.cpp/GGUF + quantization for CPU deployment (continuing the
same rationale used for SQLCoder):
- Qwen2.5-Coder-7B-Instruct in Q4_K_M GGUF quantization runs at
  acceptable latency (single-digit seconds per query) on a modern
  multi-core CPU with no GPU, at ~4.5-5GB RAM footprint — same
  CPU-deployment constraint you scoped for SQLCoder.
- Q4_K_M is the standard "quality/size" sweet spot quantization;
  for tighter SQL-correctness requirements, Q5_K_M or Q6_K trade
  ~20-30% more RAM for measurably better numeric/identifier accuracy.
- 7B is the recommended size here: per the benchmark data, 7B already
  reaches ~85-88% execution accuracy on Spider-style schemas and
  60%+ on harder BIRD-style schemas — 14B improves further but roughly
  doubles RAM/latency, often not worth it for a 6-table warehouse schema
  this small. Scale up to 14B only if your real schema is far larger
  or your accuracy testing shows 7B falling short.

Setup (run once, outside this script):
    # Pull / convert the model to GGUF (community quantized builds exist
    # on Hugging Face under Qwen/Qwen2.5-Coder-7B-Instruct-GGUF)
    ./llama-server \\
        -m models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \\
        -c 4096 -t 8 --port 8080

    # OR with Ollama:
    ollama pull qwen2.5-coder:7b-instruct-q4_K_M
    ollama serve
"""

from __future__ import annotations

import os

import requests

DEFAULT_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://localhost:8080")
REQUEST_TIMEOUT_SECONDS = 60


class QwenClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, backend: str = "llamacpp"):
        self.base_url = base_url.rstrip("/")
        self.backend = backend  # "llamacpp" | "ollama"

    def generate_sql(self, prompt: str, max_tokens: int = 300, temperature: float = 0.0) -> str:
        """Sends the already-formatted ChatML prompt as a raw completion
        request (not /v1/chat/completions) since prompt_builder.py builds
        the full ChatML string itself — this keeps exact control over the
        special tokens rather than letting a chat-template wrapper
        reformat them differently than what the GGUF model expects.

        temperature=0.0 is intentional: SQL generation wants determinism,
        not creative variation — same rationale as greedy decoding for
        SQLCoder.
        """
        if self.backend == "llamacpp":
            return self._generate_llamacpp(prompt, max_tokens, temperature)
        elif self.backend == "ollama":
            return self._generate_ollama(prompt, max_tokens, temperature)
        raise ValueError(f"Unknown backend: {self.backend}")

    def _generate_llamacpp(self, prompt: str, max_tokens: int, temperature: float) -> str:
        resp = requests.post(
            f"{self.base_url}/completion",
            json={
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": temperature,
                "stop": ["<|im_end|>", "</s>"],
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        return resp.json()["content"]

    def _generate_ollama(self, prompt: str, max_tokens: int, temperature: float) -> str:
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": "qwen2.5-coder:7b-instruct-q4_K_M",
                "prompt": prompt,
                "raw": True,  # we already built the full ChatML prompt ourselves
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens,
                            "stop": ["<|im_end|>"]},
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        return resp.json()["response"]
