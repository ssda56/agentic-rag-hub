from app.retrieval.hybrid import reciprocal_rank_fusion, should_refuse_by_rerank, tokenize_zh


def test_rrf_boosts_items_present_in_both_lists() -> None:
    dense = ["c1", "c2", "c3"]
    lexical = ["c2", "c4", "c1"]
    fused = reciprocal_rank_fusion([dense, lexical], k=60, top_n=4)
    top_ids = [item_id for item_id, _ in fused]
    assert set(top_ids[:2]) == {"c1", "c2"}


def test_refusal_threshold() -> None:
    assert should_refuse_by_rerank(None, 0.35) is True
    assert should_refuse_by_rerank(0.20, 0.35) is True
    assert should_refuse_by_rerank(0.62, 0.35) is False


def test_tokenize_zh_extracts_terms() -> None:
    tokens = tokenize_zh("牙膏监督管理办法第十三条")
    assert len(tokens) >= 2
