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
    if not per_query_recalls:
        return 0.0
    return sum(per_query_recalls) / len(per_query_recalls)


def mean_reciprocal_rank(per_query_rrs: Sequence[float]) -> float:
    if not per_query_rrs:
        return 0.0
    return sum(per_query_rrs) / len(per_query_rrs)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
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
    ideal = idcg_at_k(relevance_scores, k=k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(retrieved_ids, relevance_scores, k=k) / ideal


def mean_precision_at_k(per_query_precisions: Sequence[float]) -> float:
    if not per_query_precisions:
        return 0.0
    return sum(per_query_precisions) / len(per_query_precisions)


def mean_ndcg_at_k(per_query_ndcgs: Sequence[float]) -> float:
    if not per_query_ndcgs:
        return 0.0
    return sum(per_query_ndcgs) / len(per_query_ndcgs)
