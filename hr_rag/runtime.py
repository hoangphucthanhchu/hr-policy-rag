"""Lazy process-wide agent used by the API and optional Streamlit fallback."""

from __future__ import annotations

from hr_rag.agent import HRAgent
from hr_rag.config import ARTIFACTS_DIR
from hr_rag.index import HybridIndex
from hr_rag.llm import OpenAILLM

_AGENT: HRAgent | None = None


def get_agent() -> HRAgent:
    global _AGENT
    if _AGENT is None:
        index = HybridIndex.load(ARTIFACTS_DIR)
        llm = OpenAILLM()
        _AGENT = HRAgent(index, llm)
    return _AGENT


def index_ready() -> bool:
    return (ARTIFACTS_DIR / "chunks.jsonl").exists()
