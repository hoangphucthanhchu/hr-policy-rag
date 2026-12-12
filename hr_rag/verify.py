"""Atomic-claim extraction and faithfulness gating."""

from __future__ import annotations

import re

from hr_rag.citations import strip_citations
from hr_rag.llm import LLMClient, parse_unit_score
from hr_rag.schemas import CitedDraft, ClaimVerdict, GateResult, RetrievedChunk

CLAIM_DECOMP_PROMPT = (
    "Split the answer into atomic factual claims, one per line, no numbering. "
    "Drop citations. If the answer has no factual claim, return an empty response.\n\n"
    "Answer:\n{answer}"
)

JUDGE_PROMPT = (
    "You are a strict fact-checker for an HR handbook. Decide whether the CONTEXT "
    "supports the CLAIM.\n\nCONTEXT:\n{context}\n\nCLAIM: {claim}\n\n"
    "Output ONLY a number: 1.0 if the context clearly states or entails the claim, "
    "0.0 if it contradicts or does not mention it, or a value in between."
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class ClaimExtractor:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm

    def extract(self, answer: str) -> list[str]:
        clean = strip_citations(answer)
        if self.llm is not None:
            raw = self.llm.chat(
                "You extract atomic factual claims.",
                CLAIM_DECOMP_PROMPT.format(answer=clean),
                max_tokens=300,
            )
            claims = [
                re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip()
                for line in raw.splitlines()
                if line.strip()
            ]
            claims = [c for c in claims if len(c) > 3]
            if claims:
                return claims
        return [s.strip() for s in _SENTENCE_RE.split(clean) if len(s.strip()) > 3]


class JudgeVerifier:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def support(self, claim: str, context: str) -> float:
        raw = self.llm.chat(
            "You are a strict faithfulness grader. Reply with a number only.",
            JUDGE_PROMPT.format(context=context[:6000], claim=claim),
            max_tokens=16,
        )
        return parse_unit_score(raw, default=0.0)


class VerificationGate:
    def __init__(self, extractor: ClaimExtractor, verifier: JudgeVerifier, tau: float) -> None:
        self.extractor = extractor
        self.verifier = verifier
        self.tau = tau

    def check(self, cited: CitedDraft, chunks: list[RetrievedChunk]) -> GateResult:
        claims = self.extractor.extract(cited.text)
        used = [c for c in chunks if c.id in set(cited.cited_ids)] or chunks
        context = "\n\n".join(f"[{c.id}]\n{c.text}" for c in used)
        verdicts: list[ClaimVerdict] = []
        for claim in claims:
            score = self.verifier.support(claim, context)
            verdicts.append(
                ClaimVerdict(claim=claim, score=score, supported=score >= self.tau)
            )
        min_support = min((v.score for v in verdicts), default=0.0)
        passed = len(verdicts) > 0 and all(v.supported for v in verdicts)
        return GateResult(passed=passed, verdicts=verdicts, min_support=min_support)
