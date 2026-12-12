from hr_rag.retrieve import rrf_fuse


def test_rrf_prefers_docs_ranked_high_by_both_retrievers():
    fused = rrf_fuse([["a", "b", "c"], ["b", "c", "a"]])
    ids = [cid for cid, _ in fused]
    assert ids[0] == "b"
    assert set(ids) == {"a", "b", "c"}
