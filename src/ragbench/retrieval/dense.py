from __future__ import annotations

from typing import Sequence

import numpy as np

from ragbench.domain.models import Chunk


class DenseRetriever:
    """Exact-similarity dense retriever backed by NumPy dot product over float32 embeddings."""

    def __init__(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            raise ValueError("Cannot build DenseRetriever from empty chunks.")
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {embeddings.shape}.")
        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"Embedding count ({embeddings.shape[0]}) does not match chunk count ({len(chunks)})."
            )
        if not np.isfinite(embeddings).all():
            raise ValueError("Chunk embeddings contain NaN or infinite values.")

        self._chunks = list(chunks)
        self._embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.dim = int(self._embeddings.shape[1])

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    @property
    def index_size_bytes(self) -> int:
        return int(self._embeddings.nbytes)

    def retrieve_chunks(self, query_embedding: np.ndarray, top_k: int = 10) -> list[tuple[Chunk, float]]:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"Query embedding dim {q.shape[0]} != index dim {self.dim}.")
        if not np.isfinite(q).all():
            raise ValueError("Query embedding contains NaN or infinite values.")

        scores = self._embeddings @ q
        k = min(top_k, len(self._chunks))
        if k == len(self._chunks):
            top_indices = np.argsort(-scores, kind="mergesort")
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            top_indices = part[np.argsort(-scores[part], kind="mergesort")]
        return [(self._chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]

    def retrieve_documents(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        candidate_multiplier: int = 5,
    ) -> tuple[list[str], list[float]]:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        candidate_k = min(len(self._chunks), max(top_k * candidate_multiplier, top_k))
        chunk_hits = self.retrieve_chunks(query_embedding, top_k=candidate_k)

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
