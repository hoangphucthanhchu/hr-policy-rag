from scripts.eval import confusion_2x2


def test_confusion_counts_hallucination_cell():
    items = [
        {"answerable": True},
        {"answerable": True},
        {"answerable": False},
        {"answerable": False},
    ]
    results = [
        {"status": "answered"},
        {"status": "abstained"},
        {"status": "answered"},
        {"status": "abstained"},
    ]
    matrix = confusion_2x2(results, items)
    assert matrix == [[1, 1], [1, 1]]
