"""Heading-aware chunking for markdown HR policies."""

from __future__ import annotations

import re
from pathlib import Path

from hr_rag.schemas import Chunk

HEADING_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)
SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    slug = SLUG_RE.sub("-", value.strip().lower()).strip("-")
    return slug or "section"


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, raw
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, parts[2]


def chunk_markdown(path: Path, raw: str | None = None) -> list[Chunk]:
    text = raw if raw is not None else path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(text)
    policy = meta.get("policy_id") or path.stem
    title = meta.get("title") or path.stem.replace("-", " ").title()
    effective_date = meta.get("effective_date", "")
    source_path = str(path)

    matches = list(HEADING_RE.finditer(body))
    chunks: list[Chunk] = []

    preamble = body[: matches[0].start()].strip() if matches else body.strip()
    if preamble:
        section = "overview"
        chunks.append(
            Chunk(
                id=f"{policy}#{section}",
                policy=policy,
                section=section,
                title=title,
                text=preamble,
                effective_date=effective_date,
                source_path=source_path,
            )
        )

    for i, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        section_body = body[start:end].strip()
        if not section_body:
            continue
        section = slugify(heading)
        chunk_text = f"{heading}\n\n{section_body}"
        chunks.append(
            Chunk(
                id=f"{policy}#{section}",
                policy=policy,
                section=section,
                title=f"{title}: {heading}",
                text=chunk_text,
                effective_date=effective_date,
                source_path=source_path,
            )
        )
    return chunks


def load_policy_chunks(data_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in sorted(data_dir.glob("*.md")):
        for chunk in chunk_markdown(path):
            cid = chunk.id
            n = 2
            while cid in seen:
                cid = f"{chunk.id}-{n}"
                n += 1
            seen.add(cid)
            chunks.append(chunk.model_copy(update={"id": cid}))
    return chunks
