from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ragbench.retrieval.bm25 import BM25Retriever
from ragbench.retrieval.dense import DenseRetriever


@dataclass(frozen=True, slots=True)
class RRFResult:
    """Fused retrieval item preserving component ranks and raw scores."""

    item_id: str
    rrf_score: float
    final_rank: int
    bm25_rank: int | None
    bm25_score: float | None
    dense_rank: int | None
    dense_score: float | None


def reciprocal_rank_fusion(
    bm25_ranked: Sequence[tuple[str, float]],
    dense_ranked: Sequence[tuple[str, float]],
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[RRFResult]:
    """Fuse two ranked lists using Reciprocal Rank Fusion (1 / (rrf_k + rank)).

    Tie-breaking is deterministic: (-rrf_score, best_component_rank, item_id).
    """
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be positive, got {rrf_k}.")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    bm25_info: dict[str, tuple[int, float]] = {}
    for rank, (item_id, score) in enumerate(bm25_ranked, start=1):
        if item_id not in bm25_info:
            bm25_info[item_id] = (rank, float(score))

    dense_info: dict[str, tuple[int, float]] = {}
    for rank, (item_id, score) in enumerate(dense_ranked, start=1):
        if item_id not in dense_info:
            dense_info[item_id] = (rank, float(score))

    all_ids = set(bm25_info.keys()) | set(dense_info.keys())
    scored: list[tuple[float, int, str, RRFResult]] = []

    for item_id in all_ids:
        b_rank, b_score = bm25_info.get(item_id, (None, None))
        d_rank, d_score = dense_info.get(item_id, (None, None))

        rrf_score = 0.0
        best_rank = 10**9
        if b_rank is not None:
            rrf_score += 1.0 / (rrf_k + b_rank)
            best_rank = min(best_rank, b_rank)
        if d_rank is not None:
            rrf_score += 1.0 / (rrf_k + d_rank)
            best_rank = min(best_rank, d_rank)

        scored.append(
            (
                -rrf_score,
                best_rank,
                item_id,
                RRFResult(
                    item_id=item_id,
                    rrf_score=rrf_score,
                    final_rank=0,
                    bm25_rank=b_rank,
                    bm25_score=b_score,
                    dense_rank=d_rank,
                    dense_score=d_score,
                ),
            )
        )

    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    results: list[RRFResult] = []
    for final_rank, (_, _, _, item) in enumerate(scored[:top_k], start=1):
        results.append(
            RRFResult(
                item_id=item.item_id,
                rrf_score=item.rrf_score,
                final_rank=final_rank,
                bm25_rank=item.bm25_rank,
                bm25_score=item.bm25_score,
                dense_rank=item.dense_rank,
                dense_score=item.dense_score,
            )
        )
    return results


class HybridRRFRetriever:
    """Hybrid retriever combining BM25 and DenseRetriever via Reciprocal Rank Fusion."""

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        rrf_k: int = 60,
        bm25_candidates: int = 50,
        dense_candidates: int = 50,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {rrf_k}.")
        if bm25_candidates <= 0 or dense_candidates <= 0:
            raise ValueError("Candidate depths must be positive.")
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.bm25_candidates = bm25_candidates
        self.dense_candidates = dense_candidates

    def retrieve_documents(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> list[RRFResult]:
        b_k = max(top_k, self.bm25_candidates)
        d_k = max(top_k, self.dense_candidates)

        b_ids, b_scores = self.bm25.retrieve_documents(query_text, top_k=b_k)
        d_ids, d_scores = self.dense.retrieve_documents(query_embedding, top_k=d_k)

        return reciprocal_rank_fusion(
            bm25_ranked=list(zip(b_ids, b_scores)),
            dense_ranked=list(zip(d_ids, d_scores)),
            rrf_k=self.rrf_k,
            top_k=top_k,
        )

    def retrieve_chunks(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> list[RRFResult]:
        """Fuse chunk-level BM25 and Dense rankings via Reciprocal Rank Fusion."""
        b_k = max(top_k, self.bm25_candidates)
        d_k = max(top_k, self.dense_candidates)

        b_hits = self.bm25.retrieve_chunks(query_text, top_k=b_k)
        d_hits = self.dense.retrieve_chunks(query_embedding, top_k=d_k)

        return reciprocal_rank_fusion(
            bm25_ranked=[(c.chunk_id, s) for c, s in b_hits],
            dense_ranked=[(c.chunk_id, s) for c, s in d_hits],
            rrf_k=self.rrf_k,
            top_k=top_k,
        )
