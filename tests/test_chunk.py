from pathlib import Path

from hr_rag.chunk import chunk_markdown, load_policy_chunks, parse_front_matter, slugify
from hr_rag.config import DATA_DIR


SAMPLE = """---
policy_id: pto-policy
title: Leave and Paid Time Off
effective_date: 2026-01-01
---

# Leave and Paid Time Off

Intro paragraph.

## Annual leave

Fifteen days in year one.

## Sick leave

Ten sick days.
"""


def test_slugify_heading():
    assert slugify("Annual leave") == "annual-leave"


def test_parse_front_matter_reads_policy_id():
    meta, body = parse_front_matter(SAMPLE)
    assert meta["policy_id"] == "pto-policy"
    assert "Annual leave" in body


def test_chunk_markdown_uses_heading_ids():
    chunks = chunk_markdown(Path("pto-policy.md"), SAMPLE)
    ids = [c.id for c in chunks]
    assert "pto-policy#overview" in ids
    assert "pto-policy#annual-leave" in ids
    assert "pto-policy#sick-leave" in ids
    annual = next(c for c in chunks if c.id == "pto-policy#annual-leave")
    assert "Fifteen days" in annual.text
    assert annual.effective_date == "2026-01-01"


def test_handbook_loads_all_policies():
    chunks = load_policy_chunks(DATA_DIR)
    policies = {c.policy for c in chunks}
    assert policies == {
        "pto-policy",
        "remote-work",
        "code-of-conduct",
        "benefits",
        "expenses",
        "performance-review",
        "security",
        "offboarding",
    }
    assert len(chunks) >= 20
