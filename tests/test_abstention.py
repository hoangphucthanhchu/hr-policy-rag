from hr_rag.policy import AbstentionPolicy
from hr_rag.schemas import CitedDraft, ClaimVerdict, GateResult, RetrievedChunk


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        id="pto-policy#annual-leave",
        policy="pto-policy",
        section="annual-leave",
        title="Leave: Annual leave",
        text="Full-time employees accrue 15 paid vacation days during the first year.",
        effective_date="2026-01-01",
        source_path="data/policies/pto-policy.md",
        score=0.9,
        source="reranked",
    )


def test_no_retrieval_route_abstains():
    policy = AbstentionPolicy(tau=0.5)
    result = policy.decide(
        route="no_retrieval",
        cited=None,
        gate=None,
        evidence=[],
        hops=0,
        latency_s=0.1,
    )
    assert result.status == "abstained"
    assert result.reason == "routed_no_retrieval"


def test_unsupported_claim_abstains():
    policy = AbstentionPolicy(tau=0.5)
    cited = CitedDraft(
        text="Employees receive 90 vacation days [pto-policy#annual-leave].",
        cited_ids=["pto-policy#annual-leave"],
        abstained=False,
    )
    gate = GateResult(
        passed=False,
        min_support=0.1,
        verdicts=[ClaimVerdict(claim="Employees receive 90 vacation days.", score=0.1, supported=False)],
    )
    result = policy.decide(
        route="single_hop",
        cited=cited,
        gate=gate,
        evidence=[_chunk()],
        hops=0,
        latency_s=0.2,
    )
    assert result.status == "abstained"
    assert result.reason == "unsupported_claims"


def test_verified_answer_is_returned_with_citation():
    policy = AbstentionPolicy(tau=0.5)
    cited = CitedDraft(
        text="Full-time employees accrue 15 paid vacation days during the first year [pto-policy#annual-leave].",
        cited_ids=["pto-policy#annual-leave"],
        abstained=False,
    )
    gate = GateResult(
        passed=True,
        min_support=0.95,
        verdicts=[
            ClaimVerdict(
                claim="Full-time employees accrue 15 paid vacation days during the first year.",
                score=0.95,
                supported=True,
            )
        ],
    )
    result = policy.decide(
        route="single_hop",
        cited=cited,
        gate=gate,
        evidence=[_chunk()],
        hops=0,
        latency_s=0.3,
    )
    assert result.status == "answered"
    assert result.reason == "verified"
    assert result.citations[0].id == "pto-policy#annual-leave"


def test_missing_citations_abstain():
    policy = AbstentionPolicy(tau=0.5)
    cited = CitedDraft(text="Employees get 15 days.", cited_ids=[], abstained=False)
    gate = GateResult(passed=True, min_support=1.0, verdicts=[])
    result = policy.decide(
        route="single_hop",
        cited=cited,
        gate=gate,
        evidence=[_chunk()],
        hops=0,
        latency_s=0.1,
    )
    assert result.status == "abstained"
    assert result.reason == "missing_citations"
