"""Hybrid retrieval: dense + BM25 fused with RRF, then LLM rerank."""

from __future__ import annotations

from hr_rag import config
from hr_rag.index import HybridIndex
from hr_rag.llm import LLMClient, parse_json_payload
from hr_rag.schemas import RetrievedChunk


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: -item[1])


RERANK_PROMPT = (
    "Score how well each passage answers the question. "
    "Return ONLY a JSON array of objects with keys id and score. "
    "score is a number from 0 to 1.\n\n"
    "Question: {question}\n\nPassages:\n{passages}"
)


class HybridRetriever:
    def __init__(self, index: HybridIndex, llm: LLMClient) -> None:
        self.index = index
        self.llm = llm

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        k = k or config.RETRIEVE_K
        qvec = self.llm.embed([query])[0]
        dense = self.index.dense_search(qvec, k)
        sparse = self.index.sparse_search(query, k)
        fused = rrf_fuse(
            [[cid for cid, _ in dense], [cid for cid, _ in sparse]],
            k=config.RRF_K,
        )[:k]
        out: list[RetrievedChunk] = []
        for cid, score in fused:
            item = self.index.as_retrieved(cid, score, "hybrid")
            if item is not None:
                out.append(item)
        return out

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_n: int | None = None
    ) -> list[RetrievedChunk]:
        top_n = top_n or config.RERANK_TOP_N
        if not candidates:
            return []
        passages = "\n\n".join(
            f"id={c.id}\n{c.title}\n{c.text[:900]}" for c in candidates
        )
        raw = self.llm.chat(
            "You are a precise passage reranker. Reply with JSON only.",
            RERANK_PROMPT.format(question=query, passages=passages),
            max_tokens=400,
        )
        scores: dict[str, float] = {}
        try:
            payload = parse_json_payload(raw)
            if isinstance(payload, list):
                for row in payload:
                    if isinstance(row, dict) and "id" in row:
                        scores[str(row["id"])] = float(row.get("score", 0.0))
        except Exception:
            scores = {}

        ranked = sorted(
            candidates,
            key=lambda c: scores.get(c.id, c.score),
            reverse=True,
        )[:top_n]
        out: list[RetrievedChunk] = []
        for item in ranked:
            score = scores.get(item.id, item.score)
            out.append(item.model_copy(update={"score": float(score), "source": "reranked"}))
        return out
