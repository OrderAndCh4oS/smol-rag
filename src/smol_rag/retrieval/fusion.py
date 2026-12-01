from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked (id, score) lists via weighted Reciprocal Rank Fusion."""
    if not ranked_lists:
        return []
    list_weights = weights if weights is not None else [1.0] * len(ranked_lists)
    scores: dict[str, float] = defaultdict(float)

    for rlist, w in zip(ranked_lists, list_weights, strict=True):
        seen_in_list: set[str] = set()
        for rank, (item_id, _raw_score) in enumerate(rlist, start=1):
            if item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            scores[item_id] += w / (k + rank)

    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-12:
        return {k: 1.0 if v > 0 else 0.0 for k, v in scores.items()}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def blend_scores(
    primary: dict[str, float],
    secondary: dict[str, float],
    *,
    primary_weight: float = 0.65,
) -> dict[str, float]:
    """Blend two score maps after min-max normalization so neither scale dominates."""
    norm_a = min_max_normalize(primary)
    norm_b = min_max_normalize(secondary)
    keys = set(norm_a.keys()) | set(norm_b.keys())
    sec_weight = 1.0 - primary_weight
    return {
        k: primary_weight * norm_a.get(k, 0.0) + sec_weight * norm_b.get(k, 0.0)
        for k in keys
    }
