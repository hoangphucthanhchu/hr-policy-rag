"""Cited generation constrained to retrieved handbook passages."""

from __future__ import annotations

from hr_rag.citations import parse_citations
from hr_rag.llm import LLMClient
from hr_rag.schemas import CitedDraft, RetrievedChunk

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"

GENERATION_SYSTEM_PROMPT = (
    "You are the Northline Labs HR policy assistant. Answer strictly from the "
    "numbered context passages. Rules:\n"
    "1. Use ONLY facts in the passages, never outside knowledge.\n"
    f"2. If the passages do not contain the answer, reply with exactly: {ABSTAIN_TOKEN}\n"
    "3. Every sentence MUST end with a citation to the passage id(s) it uses, "
    "like [pto-policy#annual-leave].\n"
    "4. Be concise, factual, and specific with numbers and eligibility rules.\n"
    "5. This handbook is fictional demo content, not legal advice."
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"[{chunk.id}] ({chunk.policy} / {chunk.section}, effective {chunk.effective_date})\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


class CitedGenerator:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> CitedDraft:
        user = (
            f"Context passages:\n{format_context(chunks)}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        raw = self.llm.chat(GENERATION_SYSTEM_PROMPT, user, max_tokens=500).strip()
        if ABSTAIN_TOKEN in raw:
            return CitedDraft(text="", cited_ids=[], abstained=True, raw=raw)
        cited, cleaned = parse_citations(raw, {c.id for c in chunks})
        return CitedDraft(text=cleaned, cited_ids=cited, abstained=False, raw=raw)
