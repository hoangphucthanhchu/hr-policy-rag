"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / "data" / "policies"
EVAL_PATH = ROOT / "data" / "eval" / "golden.jsonl"
ARTIFACTS_DIR = Path(os.getenv("HR_RAG_ARTIFACTS", str(ROOT / "artifacts")))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
GEN_MODEL = os.getenv("OPENAI_GEN_MODEL", "gpt-6-luna")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

RETRIEVE_K = int(os.getenv("RETRIEVE_K", "12"))
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "6"))
RRF_K = int(os.getenv("RRF_K", "60"))
TAU_CLAIM = float(os.getenv("TAU_CLAIM", "0.5"))
CRAG_OK = float(os.getenv("CRAG_OK", "0.70"))
CRAG_BAD = float(os.getenv("CRAG_BAD", "0.40"))
MAX_HOPS = int(os.getenv("MAX_HOPS", "1"))

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_URL = os.getenv("HR_RAG_API_URL", f"http://{API_HOST}:{API_PORT}")

ABSTAIN_MESSAGE = (
    "I do not have enough supporting evidence in the Northline Labs handbook "
    "to answer this confidently. Please contact People Operations."
)

COMPANY_NAME = "Northline Labs"
