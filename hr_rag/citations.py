"""Citation parsing and validation."""

from __future__ import annotations

import re

# Chunk ids look like pto-policy#annual-leave
CITE_RE = re.compile(r"\[([a-z0-9][a-z0-9\-]*#[a-z0-9][a-z0-9\-]*)\]")


def parse_citations(text: str, valid_ids: set[str]) -> tuple[list[str], str]:
    """Keep real chunk ids and strip citations the model invented."""
    found = CITE_RE.findall(text)
    valid = [cid for cid in dict.fromkeys(found) if cid in valid_ids]
    invalid = [cid for cid in dict.fromkeys(found) if cid not in valid_ids]
    cleaned = text
    for bad in invalid:
        cleaned = cleaned.replace(f"[{bad}]", "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +\.", ".", cleaned)
    return valid, cleaned.strip()


def strip_citations(text: str) -> str:
    return CITE_RE.sub("", text).strip()
