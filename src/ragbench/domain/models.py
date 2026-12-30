from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """Source document in a retrieval corpus."""

    document_id: str
    title: str
    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    """Chunk derived from a source document."""

    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    section: str | None = None
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Query:
    """Evaluation query with preserved original identifier."""

    query_id: str
    question: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RelevanceJudgment:
    """Gold relevance judgment linking a query to a document or passage."""

    query_id: str
    relevant_id: str
    relevance_score: float


@dataclass(slots=True)
class DatasetBundle:
    """Validated collection of documents, queries, qrels, and provenance."""

    dataset_id: str
    name: str
    version: str
    split: str
    fingerprint: str
    granularity: str
    documents: list[Document]
    queries: list[Query]
    qrels: list[RelevanceJudgment]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PipelineConfig:
    """Complete retrieval pipeline configuration."""

    chunking_method: str = "fixed"
    chunk_size: int = 256
    chunk_overlap: int = 32
    chunk_unit: str = "words"
    retriever_type: str = "bm25"
    top_k: int = 10
    embedding_model: str | None = None
    reranker_enabled: bool = False
    reranker_model: str | None = None
    rerank_candidates: int = 20
    seed: int = 42
    batch_size: int = 32
    max_length: int = 256
    normalize_embeddings: bool = True
    rrf_k: int = 60
    bm25_candidates: int = 50
    dense_candidates: int = 50
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ExperimentRun:
    """Metadata and lifecycle state of a single experiment execution."""

    run_id: str
    dataset_id: str
    configuration: PipelineConfig
    seed: int
    software_version: str
    model_revision: str | None
    status: str
    started_at: str
    completed_at: str | None = None
    error_message: str | None = None


@dataclass(slots=True)
class QueryResult:
    """Per-query retrieval output, metrics, and measured latency."""

    run_id: str
    query_id: str
    retrieved_ids: list[str]
    retrieved_scores: list[float]
    relevance_info: dict[str, float]
    metrics: dict[str, float]
    latency_ms: float
    details: dict[str, Any] = field(default_factory=dict)
