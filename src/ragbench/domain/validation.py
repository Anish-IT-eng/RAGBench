from __future__ import annotations

import math
from typing import Any

from ragbench.domain.models import DatasetBundle, PipelineConfig


class DatasetValidationError(ValueError):
    """Raised when dataset identifiers, texts, or qrels fail integrity checks."""


class ConfigValidationError(ValueError):
    """Raised when a PipelineConfig contains invalid or incompatible parameters."""


def validate_pipeline_config(config: PipelineConfig) -> None:
    """Validate pipeline configuration before experiment execution."""
    if config.chunking_method not in ("fixed", "sentence", "section"):
        raise ConfigValidationError(
            f"Unsupported chunking_method '{config.chunking_method}'; expected 'fixed', 'sentence', or 'section'."
        )
    if config.chunk_size <= 0:
        raise ConfigValidationError(f"chunk_size must be positive, got {config.chunk_size}.")
    if config.chunk_overlap < 0:
        raise ConfigValidationError(f"chunk_overlap must be >= 0, got {config.chunk_overlap}.")
    if config.chunking_method in ("fixed", "section") and config.chunk_overlap >= config.chunk_size:
        raise ConfigValidationError(
            f"chunk_overlap ({config.chunk_overlap}) must be < chunk_size ({config.chunk_size})."
        )
    if config.retriever_type not in ("bm25", "dense", "hybrid"):
        raise ConfigValidationError(
            f"Unsupported retriever_type '{config.retriever_type}'; expected 'bm25', 'dense', or 'hybrid'."
        )
    if config.top_k <= 0:
        raise ConfigValidationError(f"top_k must be positive, got {config.top_k}.")
    if config.retriever_type in ("dense", "hybrid"):
        if not config.embedding_model or not str(config.embedding_model).strip():
            raise ConfigValidationError(
                f"embedding_model is required for retriever_type '{config.retriever_type}'."
            )
        if config.batch_size <= 0 or config.max_length <= 0:
            raise ConfigValidationError("batch_size and max_length must be positive.")
    if config.retriever_type == "hybrid":
        if config.rrf_k <= 0 or config.bm25_candidates <= 0 or config.dense_candidates <= 0:
            raise ConfigValidationError("rrf_k, bm25_candidates, and dense_candidates must be positive.")
    if config.reranker_enabled and config.rerank_candidates <= 0:
        raise ConfigValidationError("rerank_candidates must be positive when reranker is enabled.")


def validate_dataset(bundle: DatasetBundle) -> dict[str, Any]:
    """Validate dataset integrity and return summary counts.

    Checks missing/duplicate identifiers, empty texts/questions,
    invalid relevance scores, granularity, and unmatched qrel references.
    """
    if bundle.granularity not in ("document", "passage"):
        raise DatasetValidationError(
            f"Invalid granularity '{bundle.granularity}'; expected 'document' or 'passage'."
        )
    if not bundle.documents:
        raise DatasetValidationError("Dataset contains no documents.")
    if not bundle.queries:
        raise DatasetValidationError("Dataset contains no queries.")

    doc_ids: set[str] = set()
    for idx, doc in enumerate(bundle.documents):
        if not doc.document_id or not str(doc.document_id).strip():
            raise DatasetValidationError(f"Document at index {idx} has missing document_id.")
        if doc.document_id in doc_ids:
            raise DatasetValidationError(f"Duplicate document_id: '{doc.document_id}'.")
        if not doc.text or not doc.text.strip():
            raise DatasetValidationError(f"Document '{doc.document_id}' has empty text.")
        doc_ids.add(doc.document_id)

    query_ids: set[str] = set()
    for idx, q in enumerate(bundle.queries):
        if not q.query_id or not str(q.query_id).strip():
            raise DatasetValidationError(f"Query at index {idx} has missing query_id.")
        if q.query_id in query_ids:
            raise DatasetValidationError(f"Duplicate query_id: '{q.query_id}'.")
        if not q.question or not q.question.strip():
            raise DatasetValidationError(f"Query '{q.query_id}' has empty question.")
        query_ids.add(q.query_id)

    for idx, rel in enumerate(bundle.qrels):
        if not rel.query_id or not str(rel.query_id).strip():
            raise DatasetValidationError(f"Qrel at index {idx} has missing query_id.")
        if not rel.relevant_id or not str(rel.relevant_id).strip():
            raise DatasetValidationError(f"Qrel at index {idx} has missing relevant_id.")
        if math.isnan(rel.relevance_score) or rel.relevance_score < 0:
            raise DatasetValidationError(
                f"Qrel ({rel.query_id}, {rel.relevant_id}) has invalid score: {rel.relevance_score}."
            )
        if rel.query_id not in query_ids:
            raise DatasetValidationError(
                f"Qrel references unknown query_id: '{rel.query_id}'."
            )
        if bundle.granularity == "document" and rel.relevant_id not in doc_ids:
            raise DatasetValidationError(
                f"Qrel references unknown document_id: '{rel.relevant_id}'."
            )

    return {
        "num_documents": len(bundle.documents),
        "num_queries": len(bundle.queries),
        "num_qrels": len(bundle.qrels),
        "queries_with_qrels": len({r.query_id for r in bundle.qrels if r.relevance_score > 0}),
    }
