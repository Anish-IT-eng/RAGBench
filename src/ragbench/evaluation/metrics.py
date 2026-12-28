from __future__ import annotations

from typing import Iterable, Sequence


def _deduplicate_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Compute binary Recall@K: |retrieved[:k] ∩ relevant| / |relevant|.

    Duplicate retrieved IDs are deduplicated preserving rank order.
    Returns 0.0 when relevant_ids is empty.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = _deduplicate_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / len(rel_set)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank (1 / 1-based rank of first relevant item).

    Duplicate retrieved IDs are deduplicated preserving rank order.
    Returns 0.0 if no relevant item is found (or if relevant_ids is empty).
    """
    if k is not None and k <= 0:
        raise ValueError(f"k must be positive when specified, got {k}.")
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    candidates = _deduplicate_preserve_order(retrieved_ids)
    if k is not None:
        candidates = candidates[:k]
    for rank, doc_id in enumerate(candidates, start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def mean_recall_at_k(per_query_recalls: Sequence[float]) -> float:
    """Compute mean Recall@K across queries."""
    if not per_query_recalls:
        return 0.0
    return sum(per_query_recalls) / len(per_query_recalls)


def mean_reciprocal_rank(per_query_rrs: Sequence[float]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across queries."""
    if not per_query_rrs:
        return 0.0
    return sum(per_query_rrs) / len(per_query_rrs)
