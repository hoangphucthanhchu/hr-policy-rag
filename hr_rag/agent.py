"""CRAG-style HR agent: route, retrieve, grade, generate, verify, abstain."""

from __future__ import annotations

import time

from hr_rag import config
from hr_rag.generate import CitedGenerator
from hr_rag.index import HybridIndex
from hr_rag.llm import LLMClient, parse_unit_score
from hr_rag.policy import AbstentionPolicy
from hr_rag.retrieve import HybridRetriever
from hr_rag.schemas import AskResponse
from hr_rag.verify import ClaimExtractor, JudgeVerifier, VerificationGate

ROUTER_PROMPT = (
    "Classify the employee question into exactly one label:\n"
    "- no_retrieval: greetings, opinions, or questions no HR handbook could answer\n"
    "- single_hop: answerable by finding one policy fact\n"
    "- multi_hop: needs combining facts from multiple policy sections\n"
    "Question: {q}\nReply with only the label."
)

GRADE_PROMPT = (
    "Score from 0 to 1 how completely the passages answer the question. "
    "1 means the answer is explicitly in the passages. 0 means they are unrelated.\n"
    "Question: {q}\n\nPassages:\n{ctx}\n\nScore:"
)

REWRITE_PROMPT = (
    "Rewrite the HR question as a short search query that includes likely policy "
    "keywords (PTO, remote work, stipend, notice period, and similar). "
    "Return only the rewritten query.\nQuestion: {q}"
)


class QueryRouter:
    LABELS = ("no_retrieval", "single_hop", "multi_hop")

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def route(self, question: str) -> str:
        lowered = question.strip().lower()
        if lowered in {"hi", "hello", "hey", "thanks", "thank you"}:
            return "no_retrieval"
        raw = self.llm.chat(
            "You are a precise query classifier.",
            ROUTER_PROMPT.format(q=question),
            max_tokens=16,
        ).strip().lower()
        for label in self.LABELS:
            if label in raw:
                return label
        return "single_hop"


class HRAgent:
    def __init__(self, index: HybridIndex, llm: LLMClient) -> None:
        self.index = index
        self.llm = llm
        self.router = QueryRouter(llm)
        self.retriever = HybridRetriever(index, llm)
        self.generator = CitedGenerator(llm)
        self.gate = VerificationGate(
            ClaimExtractor(llm),
            JudgeVerifier(llm),
            tau=config.TAU_CLAIM,
        )
        self.abstention = AbstentionPolicy(tau=config.TAU_CLAIM)

    def ask(self, question: str) -> AskResponse:
        started = time.time()
        question = question.strip()
        route = self.router.route(question)
        if route == "no_retrieval":
            return self.abstention.decide(
                route=route,
                cited=None,
                gate=None,
                evidence=[],
                hops=0,
                latency_s=round(time.time() - started, 3),
            )

        query = question
        hops = 0
        evidence = self.retriever.rerank(query, self.retriever.retrieve(query))
        grade = self._grade(query, evidence)

        while grade < config.CRAG_OK and grade >= config.CRAG_BAD and hops < config.MAX_HOPS:
            hops += 1
            query = self._rewrite(question)
            evidence = self.retriever.rerank(query, self.retriever.retrieve(query))
            grade = self._grade(query, evidence)

        if grade < config.CRAG_BAD:
            response = self.abstention.decide(
                route=route,
                cited=None,
                gate=None,
                evidence=evidence,
                hops=hops,
                latency_s=round(time.time() - started, 3),
            )
            response.reason = "weak_evidence"
            response.debug = {"grade": grade, "query": query}
            return response

        cited = self.generator.generate(question, evidence)
        gate = None
        if not cited.abstained and cited.text:
            gate = self.gate.check(cited, evidence)
        response = self.abstention.decide(
            route=route,
            cited=cited,
            gate=gate,
            evidence=evidence,
            hops=hops,
            latency_s=round(time.time() - started, 3),
        )
        response.debug = {"grade": grade, "query": query, "raw": cited.raw}
        return response

    def _grade(self, query: str, evidence: list) -> float:
        if not evidence:
            return 0.0
        ctx = "\n".join(f"- {c.id}: {c.text[:240]}" for c in evidence[:8])
        raw = self.llm.chat(
            "You grade retrieval sufficiency. Reply with a number only.",
            GRADE_PROMPT.format(q=query, ctx=ctx),
            max_tokens=16,
        )
        return parse_unit_score(raw, default=0.5)

    def _rewrite(self, question: str) -> str:
        rewritten = self.llm.chat(
            "You rewrite employee questions into search queries.",
            REWRITE_PROMPT.format(q=question),
            max_tokens=64,
        ).strip()
        return rewritten or question
