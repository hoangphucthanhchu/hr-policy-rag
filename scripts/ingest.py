#!/usr/bin/env python3
"""Chunk the handbook, embed it, and write the hybrid index."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hr_rag.chunk import load_policy_chunks
from hr_rag.config import ARTIFACTS_DIR, DATA_DIR
from hr_rag.index import HybridIndex
from hr_rag.llm import OpenAILLM


def main() -> None:
    chunks = load_policy_chunks(DATA_DIR)
    if not chunks:
        raise SystemExit(f"No policy markdown files found in {DATA_DIR}")
    try:
        llm = OpenAILLM()
        vectors = llm.embed([c.text for c in chunks])
        HybridIndex.build(chunks, vectors, ARTIFACTS_DIR)
    except Exception as exc:
        raise SystemExit(f"[ingest] failed: {exc}") from exc
    print(f"[ingest] policies={len(list(DATA_DIR.glob('*.md')))} chunks={len(chunks)}")
    print(f"[ingest] wrote index to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
