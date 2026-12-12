"""FastAPI surface for grounded HR policy Q&A."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from hr_rag.config import COMPANY_NAME
from hr_rag.runtime import get_agent, index_ready
from hr_rag.schemas import AskRequest, AskResponse

app = FastAPI(
    title="Northline Labs HR Policy RAG",
    description="Grounded handbook Q&A with citations and calibrated abstention.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "company": COMPANY_NAME,
        "index_ready": index_ready(),
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    if not index_ready():
        raise HTTPException(
            status_code=503,
            detail="Index missing. Run python scripts/ingest.py first.",
        )
    try:
        return get_agent().ask(payload.question)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
