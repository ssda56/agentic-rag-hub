from __future__ import annotations

import jieba


def tokenize_zh(text: str) -> list[str]:
    return [tok.strip().lower() for tok in jieba.cut_for_search(text) if tok.strip()]


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[str, float]]:
    """Merge multiple ranked chunk ID lists via Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]


def should_refuse_by_rerank(top_score: float | None, threshold: float = 0.35) -> bool:
    if top_score is None:
        return True
    return top_score < threshold
