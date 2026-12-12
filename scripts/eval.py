#!/usr/bin/env python3
"""Score the agent on the golden set: 2x2 confusion, hallucination, coverage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hr_rag.config import ARTIFACTS_DIR, EVAL_PATH
from hr_rag.runtime import get_agent


def load_golden(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def confusion_2x2(results: list[dict], items: list[dict]) -> list[list[int]]:
    # rows: answerable / unanswerable; cols: answered / abstained
    matrix = [[0, 0], [0, 0]]
    for result, item in zip(results, items):
        i = 0 if item["answerable"] else 1
        j = 0 if result["status"] == "answered" else 1
        matrix[i][j] += 1
    return matrix


def main() -> None:
    items = load_golden(EVAL_PATH)
    agent = get_agent()
    results = []
    for item in items:
        response = agent.ask(item["question"])
        citation_ok = bool(response.citations) if response.status == "answered" else True
        row = {
            "id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "status": response.status,
            "reason": response.reason,
            "answer": response.answer,
            "citation_ids": [c.id for c in response.citations],
            "citation_ok": citation_ok,
            "min_support": response.min_support,
            "latency_s": response.latency_s,
        }
        results.append(row)
        print(
            f"[{item['id']}] answerable={item['answerable']} "
            f"status={response.status} reason={response.reason}"
        )

    matrix = confusion_2x2(results, items)
    n_answerable = sum(1 for i in items if i["answerable"])
    n_unanswerable = sum(1 for i in items if not i["answerable"])
    answered_unanswerable = matrix[1][0]
    answered_answerable = matrix[0][0]
    answered_rows = [r for r in results if r["status"] == "answered"]
    citation_hit = (
        sum(1 for r in answered_rows if r["citation_ok"]) / len(answered_rows)
        if answered_rows
        else 0.0
    )
    report = {
        "n": len(items),
        "n_answerable": n_answerable,
        "n_unanswerable": n_unanswerable,
        "confusion_2x2": {
            "rows": ["answerable", "unanswerable"],
            "cols": ["answered", "abstained"],
            "matrix": matrix,
        },
        "hallucination_rate": (
            answered_unanswerable / n_unanswerable if n_unanswerable else 0.0
        ),
        "coverage": answered_answerable / n_answerable if n_answerable else 0.0,
        "abstention_on_unanswerable": (
            matrix[1][1] / n_unanswerable if n_unanswerable else 0.0
        ),
        "citation_hit_on_answered": citation_hit,
        "mean_latency_s": (
            sum(r["latency_s"] for r in results) / len(results) if results else 0.0
        ),
        "results": results,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS_DIR / "eval_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k != "results"}, indent=2))
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
