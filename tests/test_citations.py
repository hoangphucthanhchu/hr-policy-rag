from hr_rag.citations import parse_citations, strip_citations


def test_keeps_valid_citation_and_strips_invented_id():
    text = (
        "Employees accrue 15 vacation days in year one [pto-policy#annual-leave]. "
        "The CEO salary is confidential [made-up#secret]."
    )
    valid, cleaned = parse_citations(text, {"pto-policy#annual-leave"})
    assert valid == ["pto-policy#annual-leave"]
    assert "[pto-policy#annual-leave]" in cleaned
    assert "made-up#secret" not in cleaned


def test_strip_citations_removes_markers():
    assert strip_citations("Twenty days [pto-policy#annual-leave].") == "Twenty days ."
