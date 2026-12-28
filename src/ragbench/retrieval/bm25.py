from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from ragbench.domain.models import Chunk

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Deterministic lowercase word tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Reusable in-memory BM25 retriever over indexed chunks."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build BM25 index from empty chunks.")
        self._chunks = list(chunks)
        self._tokenized_corpus = [tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def retrieve_chunks(self, query_text: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """Retrieve top-k chunks and BM25 scores for a query."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        tokens = tokenize(query_text)
        scores = self._bm25.get_scores(tokens)
        k = min(top_k, len(self._chunks))
        if k == len(self._chunks):
            top_indices = np.argsort(-scores, kind="mergesort")
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            top_indices = part[np.argsort(-scores[part], kind="mergesort")]
        return [(self._chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]

    def retrieve_documents(
        self,
        query_text: str,
        top_k: int = 10,
        candidate_multiplier: int = 5,
    ) -> tuple[list[str], list[float]]:
        """Retrieve top-k unique document IDs by max chunk BM25 score."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        candidate_k = min(len(self._chunks), max(top_k * candidate_multiplier, top_k))
        chunk_hits = self.retrieve_chunks(query_text, top_k=candidate_k)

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
