from __future__ import annotations

import pickle
import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from ragbench.domain.models import Chunk
from ragbench.retrieval.utils import deduplicate_chunks_to_documents, select_top_k_indices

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
        tokenized_corpus = [tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        # Release tokenized_corpus immediately after BM25Okapi builds its internal tables.
        del tokenized_corpus

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    @property
    def estimated_index_size_bytes(self) -> int:
        """Estimate serialized BM25 index footprint via pickle byte length."""
        return len(pickle.dumps(self._bm25, protocol=pickle.HIGHEST_PROTOCOL))

    def retrieve_chunks(self, query_text: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """Retrieve top-k chunks and BM25 scores for a query."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        tokens = tokenize(query_text)
        scores = self._bm25.get_scores(tokens)
        top_indices = select_top_k_indices(scores, top_k)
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
        return deduplicate_chunks_to_documents(chunk_hits, top_k=top_k)
