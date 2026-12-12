"""Abstention policy: answered only when every gate passes."""

from __future__ import annotations

from hr_rag.config import ABSTAIN_MESSAGE
from hr_rag.schemas import AskResponse, Citation, CitedDraft, GateResult, RetrievedChunk


def citations_from_chunks(
    cited_ids: list[str], chunks: list[RetrievedChunk]
) -> list[Citation]:
    by_id = {c.id: c for c in chunks}
    out: list[Citation] = []
    for cid in cited_ids:
        chunk = by_id.get(cid)
        if chunk is None:
            continue
        excerpt = chunk.text.strip().replace("\n", " ")
        if len(excerpt) > 280:
            excerpt = excerpt[:277] + "..."
        out.append(
            Citation(
                id=chunk.id,
                policy=chunk.policy,
                section=chunk.section,
                title=chunk.title,
                excerpt=excerpt,
                effective_date=chunk.effective_date,
            )
        )
    return out


class AbstentionPolicy:
    def __init__(self, tau: float) -> None:
        self.tau = tau

    def decide(
        self,
        *,
        route: str,
        cited: CitedDraft | None,
        gate: GateResult | None,
        evidence: list[RetrievedChunk],
        hops: int,
        latency_s: float,
    ) -> AskResponse:
        if route == "no_retrieval":
            return self._abstain("routed_no_retrieval", evidence, gate, route, hops, latency_s)
        if cited is None or cited.abstained:
            return self._abstain("model_abstained", evidence, gate, route, hops, latency_s)
        if not cited.cited_ids:
            return self._abstain("missing_citations", evidence, gate, route, hops, latency_s)
        if gate is None or not gate.passed or gate.min_support < self.tau:
            return self._abstain("unsupported_claims", evidence, gate, route, hops, latency_s)
        return AskResponse(
            status="answered",
            answer=cited.text,
            citations=citations_from_chunks(cited.cited_ids, evidence),
            reason="verified",
            min_support=gate.min_support,
            route=route,
            hops=hops,
            evidence=evidence,
            claims=gate.verdicts,
            latency_s=latency_s,
        )

    def _abstain(
        self,
        reason: str,
        evidence: list[RetrievedChunk],
        gate: GateResult | None,
        route: str,
        hops: int,
        latency_s: float,
    ) -> AskResponse:
        return AskResponse(
            status="abstained",
            answer=ABSTAIN_MESSAGE,
            citations=[],
            reason=reason,
            min_support=gate.min_support if gate else 0.0,
            route=route,
            hops=hops,
            evidence=evidence,
            claims=gate.verdicts if gate else [],
            latency_s=latency_s,
        )
