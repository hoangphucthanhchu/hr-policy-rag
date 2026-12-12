"""On-disk hybrid index: LanceDB dense vectors + bm25s sparse postings."""

from __future__ import annotations

import json
from pathlib import Path

import bm25s
import lancedb
import numpy as np
import Stemmer

from hr_rag.schemas import Chunk, RetrievedChunk


def _stemmer() -> Stemmer.Stemmer:
    return Stemmer.Stemmer("english")


class HybridIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        lance_dir: Path,
        bm25_dir: Path,
        table_name: str = "hr_chunks",
    ) -> None:
        self.chunks = {c.id: c for c in chunks}
        self.ids = [c.id for c in chunks]
        self.lance_dir = lance_dir
        self.bm25_dir = bm25_dir
        self.table_name = table_name
        self.stemmer = _stemmer()
        self.db = lancedb.connect(str(lance_dir))
        self.table = self.db.open_table(table_name)
        self.bm25 = bm25s.BM25.load(str(bm25_dir), load_corpus=False)
        self.bm25_ids = json.loads((bm25_dir / "ids.json").read_text(encoding="utf-8"))

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        vectors: np.ndarray,
        artifacts_dir: Path,
    ) -> "HybridIndex":
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        lance_dir = artifacts_dir / "lancedb"
        bm25_dir = artifacts_dir / "bm25"
        bm25_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        for chunk, vector in zip(chunks, vectors):
            row = chunk.model_dump()
            row["vector"] = vector.astype("float32").tolist()
            rows.append(row)

        db = lancedb.connect(str(lance_dir))
        db.create_table("hr_chunks", data=rows, mode="overwrite")

        stemmer = _stemmer()
        corpus_tokens = bm25s.tokenize(
            [c.text for c in chunks],
            stemmer=stemmer,
            stopwords="en",
        )
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens)
        retriever.save(str(bm25_dir))
        (bm25_dir / "ids.json").write_text(
            json.dumps([c.id for c in chunks]), encoding="utf-8"
        )

        meta_path = artifacts_dir / "chunks.jsonl"
        with meta_path.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(chunk.model_dump_json() + "\n")

        return cls(chunks, lance_dir, bm25_dir)

    @classmethod
    def load(cls, artifacts_dir: Path) -> "HybridIndex":
        meta_path = artifacts_dir / "chunks.jsonl"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Index not found at {artifacts_dir}. Run: python scripts/ingest.py"
            )
        chunks = [
            Chunk.model_validate_json(line)
            for line in meta_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(chunks, artifacts_dir / "lancedb", artifacts_dir / "bm25")

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        k = min(k, max(1, len(self.ids)))
        hits = self.table.search(query_vec.tolist()).metric("cosine").limit(k).to_list()
        out: list[tuple[str, float]] = []
        for hit in hits:
            distance = float(hit.get("_distance", 1.0))
            similarity = 1.0 - distance / 2.0
            out.append((hit["id"], similarity))
        return out

    def sparse_search(self, query: str, k: int) -> list[tuple[str, float]]:
        k = min(k, max(1, len(self.bm25_ids)))
        tokens = bm25s.tokenize(query, stemmer=self.stemmer, stopwords="en")
        idx, scores = self.bm25.retrieve(tokens, k=k)
        out: list[tuple[str, float]] = []
        for i, score in zip(idx[0], scores[0]):
            out.append((self.bm25_ids[int(i)], float(score)))
        return out

    def get(self, chunk_id: str) -> Chunk | None:
        return self.chunks.get(chunk_id)

    def as_retrieved(self, chunk_id: str, score: float, source: str) -> RetrievedChunk | None:
        chunk = self.get(chunk_id)
        if chunk is None:
            return None
        return RetrievedChunk(**chunk.model_dump(), score=score, source=source)
