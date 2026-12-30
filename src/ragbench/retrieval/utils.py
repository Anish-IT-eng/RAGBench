from __future__ import annotations

from typing import Sequence

import numpy as np

from ragbench.domain.models import Chunk


def select_top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Select top-k indices sorted descending with deterministic tie-breaking."""
    n = len(scores)
    k = min(k, n)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.int64)
    if k == n:
        return np.argsort(-scores, kind="mergesort")
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part], kind="mergesort")]


def deduplicate_chunks_to_documents(
    chunk_hits: Sequence[tuple[Chunk, float]],
    top_k: int,
) -> tuple[list[str], list[float]]:
    """Map ranked chunk hits to top-k unique document IDs preserving max-score rank."""
    doc_ids: list[str] = []
    doc_scores: list[float] = []
    seen: set[str] = set()
    for chunk, score in chunk_hits:
        if chunk.document_id in seen:
            continue
        seen.add(chunk.document_id)
        doc_ids.append(chunk.document_id)
        doc_scores.append(score)
        if len(doc_ids) >= top_k:
            break
    return doc_ids, doc_scores
