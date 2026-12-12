"""Structured records passed between ingest, retrieval, generation, and the API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    policy: str
    section: str
    title: str
    text: str
    effective_date: str
    source_path: str


class RetrievedChunk(Chunk):
    score: float = 0.0
    source: str = "hybrid"


class Citation(BaseModel):
    id: str
    policy: str
    section: str
    title: str
    excerpt: str
    effective_date: str


class ClaimVerdict(BaseModel):
    claim: str
    score: float
    supported: bool


class GateResult(BaseModel):
    passed: bool
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    min_support: float = 0.0


class CitedDraft(BaseModel):
    text: str
    cited_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
    raw: str = ""


class AskResponse(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    reason: str
    min_support: float = 0.0
    route: str = ""
    hops: int = 0
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    claims: list[ClaimVerdict] = Field(default_factory=list)
    latency_s: float = 0.0
    debug: dict[str, Any] = Field(default_factory=dict)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
