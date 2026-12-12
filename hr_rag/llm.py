"""Thin OpenAI client for chat and embeddings."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

import numpy as np
from openai import OpenAI

from hr_rag import config


class LLMClient(Protocol):
    def chat(self, system: str, user: str, max_tokens: int = 400) -> str: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class OpenAILLM:
    def __init__(
        self,
        api_key: str | None = None,
        gen_model: str | None = None,
        embed_model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        key = (api_key if api_key is not None else config.OPENAI_API_KEY).strip()
        if not key or key in {"sk-...", "sk-"} or key.endswith("..."):
            raise RuntimeError(
                "OPENAI_API_KEY is missing or still the placeholder from .env.example. "
                "Edit .env and paste a real key from https://platform.openai.com/account/api-keys"
            )
        self.client = OpenAI(api_key=key, base_url=base_url or config.OPENAI_BASE_URL)
        self.gen_model = gen_model or config.GEN_MODEL
        self.embed_model = embed_model or config.EMBED_MODEL

    def chat(self, system: str, user: str, max_tokens: int = 400) -> str:
        kwargs: dict[str, Any] = {
            "model": self.gen_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": max_tokens,
        }
        # Keep routing / judging cheap and deterministic when the model supports it.
        try:
            response = self.client.chat.completions.create(
                **kwargs, temperature=0, reasoning_effort="none"
            )
        except Exception:
            response = self.client.chat.completions.create(**kwargs, temperature=0)
        content = response.choices[0].message.content
        return (content or "").strip()

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype="float32")
        vectors: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(model=self.embed_model, input=batch)
            ordered = sorted(response.data, key=lambda row: row.index)
            vectors.extend(item.embedding for item in ordered)
        arr = np.asarray(vectors, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        return arr / norms


_JSON_RE = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)
_FLOAT_RE = re.compile(r"[01](?:\.\d+)?")


def parse_json_payload(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_RE.search(text)
        if not match:
            raise
        return json.loads(match.group(0))


def parse_unit_score(text: str, default: float = 0.0) -> float:
    match = _FLOAT_RE.search(text.replace(",", "."))
    if not match:
        return default
    return max(0.0, min(1.0, float(match.group(0))))
