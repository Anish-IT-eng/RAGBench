from __future__ import annotations

from dataclasses import dataclass

from ragbench.domain.models import PipelineConfig
from ragbench.embeddings.local import DEFAULT_EMBEDDING_MODEL
from ragbench.retrieval.reranker import DEFAULT_RERANKER_MODEL


@dataclass(frozen=True, slots=True)
class MatrixEntry:
    """Single frozen configuration in the 12-configuration benchmark matrix."""

    exp_id: str
    description: str
    config: PipelineConfig


def build_12_config_matrix(
    top_k: int = 10,
    chunk_size: int = 256,
    word_overlap: int = 32,
    sentence_overlap: int = 1,
    seed: int = 42,
    rerank_candidates: int = 20,
) -> list[MatrixEntry]:
    """Return the frozen 12-configuration matrix (E01..E12) with controlled settings."""
    specs = [
        ("E01", "Fixed + BM25", "fixed", "bm25", False),
        ("E02", "Sentence + BM25", "sentence", "bm25", False),
        ("E03", "Section + BM25", "section", "bm25", False),
        ("E04", "Fixed + Dense", "fixed", "dense", False),
        ("E05", "Sentence + Dense", "sentence", "dense", False),
        ("E06", "Section + Dense", "section", "dense", False),
        ("E07", "Fixed + Hybrid RRF", "fixed", "hybrid", False),
        ("E08", "Sentence + Hybrid RRF", "sentence", "hybrid", False),
        ("E09", "Section + Hybrid RRF", "section", "hybrid", False),
        ("E10", "Fixed + Hybrid RRF + Reranker", "fixed", "hybrid", True),
        ("E11", "Sentence + Hybrid RRF + Reranker", "sentence", "hybrid", True),
        ("E12", "Section + Hybrid RRF + Reranker", "section", "hybrid", True),
    ]
    entries: list[MatrixEntry] = []
    for exp_id, desc, chunking, retriever, rerank in specs:
        overlap = sentence_overlap if chunking == "sentence" else word_overlap
        cfg = PipelineConfig(
            chunking_method=chunking,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            chunk_unit="words",
            retriever_type=retriever,
            top_k=top_k,
            embedding_model=DEFAULT_EMBEDDING_MODEL if retriever in ("dense", "hybrid") else None,
            reranker_enabled=rerank,
            reranker_model=DEFAULT_RERANKER_MODEL if rerank else None,
            rerank_candidates=rerank_candidates,
            seed=seed,
            batch_size=32,
            max_length=256,
            normalize_embeddings=True,
            rrf_k=60,
            bm25_candidates=50,
            dense_candidates=50,
        )
        entries.append(MatrixEntry(exp_id=exp_id, description=desc, config=cfg))
    return entries
