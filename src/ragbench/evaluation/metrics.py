from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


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


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Compute binary Precision@K: |retrieved[:k] ∩ relevant| / K.

    Policy for short result lists (len(retrieved) < k): denominator remains K.
    Duplicate retrieved IDs are deduplicated preserving rank order.
    Returns 0.0 when relevant_ids or retrieved_ids is empty.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    rel_set = set(relevant_ids)
    if not rel_set or not retrieved_ids:
        return 0.0
    top_k = _deduplicate_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / k


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_scores: Mapping[str, float],
    k: int,
) -> float:
    """Compute Discounted Cumulative Gain at K using exponential gain (2^rel - 1) / log2(rank + 1)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    if not retrieved_ids or not relevance_scores:
        return 0.0
    top_k = _deduplicate_preserve_order(retrieved_ids)[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        rel = float(relevance_scores.get(doc_id, 0.0))
        if rel > 0.0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1)
    return dcg


def idcg_at_k(relevance_scores: Mapping[str, float], k: int) -> float:
    """Compute Ideal DCG at K by sorting positive relevance scores descending."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    if not relevance_scores:
        return 0.0
    positive_rels = sorted((float(r) for r in relevance_scores.values() if r > 0.0), reverse=True)[:k]
    idcg = 0.0
    for rank, rel in enumerate(positive_rels, start=1):
        idcg += (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1)
    return idcg


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_scores: Mapping[str, float],
    k: int,
) -> float:
    """Compute normalized Discounted Cumulative Gain at K (supports graded relevance).

    Returns 0.0 if there are no positive relevance judgments or retrieved_ids is empty.
    """
    ideal = idcg_at_k(relevance_scores, k=k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(retrieved_ids, relevance_scores, k=k) / ideal


def mean_precision_at_k(per_query_precisions: Sequence[float]) -> float:
    """Compute mean Precision@K across queries."""
    if not per_query_precisions:
        return 0.0
    return sum(per_query_precisions) / len(per_query_precisions)


def mean_ndcg_at_k(per_query_ndcgs: Sequence[float]) -> float:
    """Compute mean nDCG@K across queries."""
    if not per_query_ndcgs:
        return 0.0
    return sum(per_query_ndcgs) / len(per_query_ndcgs)


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Compute binary Hit Rate@K (Success@K): 1.0 if any relevant doc is in top-K, else 0.0."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    rel_set = set(relevant_ids)
    if not rel_set or not retrieved_ids:
        return 0.0
    top_k = _deduplicate_preserve_order(retrieved_ids)[:k]
    return 1.0 if any(doc_id in rel_set for doc_id in top_k) else 0.0


def average_precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Compute Average Precision@K (AP@K), normalized by min(|relevant|, K).

    Duplicate retrieved IDs are deduplicated preserving rank order.
    Returns 0.0 when relevant_ids or retrieved_ids is empty.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    rel_set = set(relevant_ids)
    if not rel_set or not retrieved_ids:
        return 0.0
    top_k = _deduplicate_preserve_order(retrieved_ids)[:k]
    hits = 0
    prec_sum = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in rel_set:
            hits += 1
            prec_sum += hits / rank
    denom = min(len(rel_set), k)
    return prec_sum / denom if denom > 0 else 0.0


def mean_hit_rate_at_k(per_query_hits: Sequence[float]) -> float:
    """Compute mean Hit Rate@K (Success@K) across queries."""
    if not per_query_hits:
        return 0.0
    return sum(per_query_hits) / len(per_query_hits)


def mean_average_precision_at_k(per_query_aps: Sequence[float]) -> float:
    """Compute Mean Average Precision@K (MAP@K) across queries."""
    if not per_query_aps:
        return 0.0
    return sum(per_query_aps) / len(per_query_aps)


def compute_throughput_qps(latencies_ms: Sequence[float]) -> float:
    """Compute steady-state query throughput in queries/second from per-query latencies."""
    if not latencies_ms:
        return 0.0
    total_ms = sum(latencies_ms)
    if total_ms <= 0.0:
        return 0.0
    return (len(latencies_ms) * 1000.0) / total_ms
