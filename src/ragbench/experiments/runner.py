from __future__ import annotations

import statistics
import time
import tracemalloc
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ragbench import __version__
from ragbench.caching.cache import EmbeddingCache, build_embedding_cache_key
from ragbench.chunking.fixed import fixed_chunk_documents
from ragbench.chunking.section import section_chunk_documents
from ragbench.chunking.sentence import sentence_chunk_documents
from ragbench.domain.models import Chunk, DatasetBundle, ExperimentRun, PipelineConfig, QueryResult
from ragbench.domain.validation import validate_pipeline_config
from ragbench.embeddings.local import DEFAULT_EMBEDDING_MODEL, get_embedder
from ragbench.evaluation.metrics import (
    average_precision_at_k,
    compute_throughput_qps,
    hit_rate_at_k,
    mean_average_precision_at_k,
    mean_hit_rate_at_k,
    mean_ndcg_at_k,
    mean_precision_at_k,
    mean_recall_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from ragbench.reporting.manifest import build_reproducibility_manifest
from ragbench.retrieval.base import RetrievalOutput, Retriever
from ragbench.retrieval.bm25 import BM25Retriever
from ragbench.retrieval.dense import DenseRetriever
from ragbench.retrieval.hybrid import HybridRRFRetriever
from ragbench.retrieval.reranker import DEFAULT_RERANKER_MODEL, get_reranker
from ragbench.storage.sqlite import SQLiteStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _BM25Adapter:
    def __init__(self, retriever: BM25Retriever) -> None:
        self._retriever = retriever

    def retrieve(
        self,
        query_text: str,
        query_embedding: np.ndarray | None,
        top_k: int,
        granularity: str = "document",
    ) -> RetrievalOutput:
        if granularity == "document":
            ids, scores = self._retriever.retrieve_documents(query_text, top_k=top_k)
        else:
            hits = self._retriever.retrieve_chunks(query_text, top_k=top_k)
            ids = [c.chunk_id for c, _ in hits]
            scores = [s for _, s in hits]
        return RetrievalOutput(ids=ids, scores=scores)


class _DenseAdapter:
    def __init__(self, retriever: DenseRetriever) -> None:
        self._retriever = retriever

    def retrieve(
        self,
        query_text: str,
        query_embedding: np.ndarray | None,
        top_k: int,
        granularity: str = "document",
    ) -> RetrievalOutput:
        assert query_embedding is not None
        if granularity == "document":
            ids, scores = self._retriever.retrieve_documents(query_embedding, top_k=top_k)
        else:
            hits = self._retriever.retrieve_chunks(query_embedding, top_k=top_k)
            ids = [c.chunk_id for c, _ in hits]
            scores = [s for _, s in hits]
        return RetrievalOutput(ids=ids, scores=scores)


class _HybridAdapter:
    def __init__(self, retriever: HybridRRFRetriever) -> None:
        self._retriever = retriever

    def retrieve(
        self,
        query_text: str,
        query_embedding: np.ndarray | None,
        top_k: int,
        granularity: str = "document",
    ) -> RetrievalOutput:
        assert query_embedding is not None
        if granularity == "document":
            rrf_hits = self._retriever.retrieve_documents(query_text, query_embedding, top_k=top_k)
        else:
            rrf_hits = self._retriever.retrieve_chunks(query_text, query_embedding, top_k=top_k)
        return RetrievalOutput(
            ids=[h.item_id for h in rrf_hits],
            scores=[h.rrf_score for h in rrf_hits],
            details={
                "rrf_components": [
                    {
                        "item_id": h.item_id,
                        "final_rank": h.final_rank,
                        "rrf_score": h.rrf_score,
                        "bm25_rank": h.bm25_rank,
                        "bm25_score": h.bm25_score,
                        "dense_rank": h.dense_rank,
                        "dense_score": h.dense_score,
                    }
                    for h in rrf_hits
                ]
            },
        )


def _chunk_documents(bundle: DatasetBundle, config: PipelineConfig) -> list[Chunk]:
    if config.chunking_method == "fixed":
        return fixed_chunk_documents(
            bundle.documents,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            unit=config.chunk_unit,
        )
    if config.chunking_method == "sentence":
        return sentence_chunk_documents(
            bundle.documents,
            chunk_size=config.chunk_size,
            overlap_sentences=config.chunk_overlap,
        )
    if config.chunking_method == "section":
        return section_chunk_documents(
            bundle.documents,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    raise ValueError(f"Unsupported chunking_method: '{config.chunking_method}'.")


def _resolve_models(
    config: PipelineConfig,
    _embedder: Any,
    _reranker: Any,
) -> tuple[Any, str | None, Any, str | None]:
    embedder = None
    model_revision: str | None = None
    if config.retriever_type in ("dense", "hybrid"):
        model_id = config.embedding_model or DEFAULT_EMBEDDING_MODEL
        embedder = (
            _embedder
            if _embedder is not None
            else get_embedder(
                model_id=model_id,
                max_length=config.max_length,
                normalize=config.normalize_embeddings,
            )
        )
        model_revision = getattr(embedder, "model_revision", None)

    reranker = None
    reranker_revision: str | None = None
    if config.reranker_enabled:
        reranker_id = config.reranker_model or DEFAULT_RERANKER_MODEL
        reranker = (
            _reranker
            if _reranker is not None
            else get_reranker(model_id=reranker_id, max_length=config.max_length)
        )
        reranker_revision = getattr(reranker, "model_revision", None)

    return embedder, model_revision, reranker, reranker_revision


def _prepare_chunk_embeddings(
    bundle: DatasetBundle,
    chunks: list[Chunk],
    config: PipelineConfig,
    embedder: Any,
    cache_dir: Path | str,
) -> tuple[np.ndarray | None, float, bool]:
    if config.retriever_type not in ("dense", "hybrid"):
        return None, 0.0, False
    assert embedder is not None
    cache = EmbeddingCache(cache_dir)
    cache_key = build_embedding_cache_key(
        dataset_fingerprint=bundle.fingerprint,
        chunking_method=config.chunking_method,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        chunk_unit=config.chunk_unit,
        model_id=embedder.model_id,
        model_revision=embedder.model_revision,
        normalize=config.normalize_embeddings,
        max_length=config.max_length,
    )
    t_emb = time.perf_counter()
    chunk_embeddings = cache.load(cache_key, expected_rows=len(chunks))
    if chunk_embeddings is not None:
        return chunk_embeddings, time.perf_counter() - t_emb, True

    chunk_embeddings = embedder.encode([c.text for c in chunks], batch_size=config.batch_size)
    cache.save(
        cache_key,
        chunk_embeddings,
        metadata={
            "model_id": embedder.model_id,
            "model_revision": embedder.model_revision,
            "dataset_id": bundle.dataset_id,
        },
    )
    return chunk_embeddings, time.perf_counter() - t_emb, False


def _build_retriever(
    chunks: list[Chunk],
    chunk_embeddings: np.ndarray | None,
    config: PipelineConfig,
) -> tuple[Retriever, int, str]:
    bm25 = BM25Retriever(chunks) if config.retriever_type in ("bm25", "hybrid") else None
    dense = (
        DenseRetriever(chunks, chunk_embeddings)
        if config.retriever_type in ("dense", "hybrid") and chunk_embeddings is not None
        else None
    )

    if config.retriever_type == "bm25":
        assert bm25 is not None
        return _BM25Adapter(bm25), bm25.estimated_index_size_bytes, "bm25_pickle_bytes_estimate"
    if config.retriever_type == "dense":
        assert dense is not None
        return _DenseAdapter(dense), dense.index_size_bytes, "dense_float32_matrix_nbytes"
    assert bm25 is not None and dense is not None
    hybrid = HybridRRFRetriever(
        bm25=bm25,
        dense=dense,
        rrf_k=config.rrf_k,
        bm25_candidates=config.bm25_candidates,
        dense_candidates=config.dense_candidates,
    )
    return (
        _HybridAdapter(hybrid),
        dense.index_size_bytes + bm25.estimated_index_size_bytes,
        "hybrid_dense_nbytes_plus_bm25_pickle_estimate",
    )


def _evaluate_queries(
    run_id: str,
    bundle: DatasetBundle,
    chunks: list[Chunk],
    config: PipelineConfig,
    retriever: Retriever,
    embedder: Any,
    reranker: Any,
    notify: Callable[[str, float], None],
) -> tuple[list[QueryResult], dict[str, float]]:
    has_qrels = any(rel.relevance_score > 0 for rel in bundle.qrels)
    qrel_map: dict[str, dict[str, float]] = defaultdict(dict)
    for rel in bundle.qrels:
        if rel.relevance_score > 0:
            qrel_map[rel.query_id][rel.relevant_id] = rel.relevance_score

    text_map = (
        {
            d.document_id: (f"{d.title}\n{d.text}".strip() if d.title.strip() else d.text.strip())
            for d in bundle.documents
        }
        if bundle.granularity == "document"
        else {c.chunk_id: c.text for c in chunks}
    )

    if bundle.queries:
        q0 = bundle.queries[0].question
        q0_emb = embedder.encode([q0], batch_size=1)[0] if embedder is not None else None
        warm_out = retriever.retrieve(q0, q0_emb, top_k=config.top_k, granularity=bundle.granularity)
        if reranker is not None and warm_out.ids:
            reranker.rerank(
                q0,
                [(iid, text_map.get(iid, "")) for iid in warm_out.ids[:2]],
                top_k=min(2, config.top_k),
            )

    k = config.top_k
    fetch_k = max(k, config.rerank_candidates) if reranker is not None else k
    recall_key, precision_key, ndcg_key, hit_key, map_key = (
        f"recall_at_{k}",
        f"precision_at_{k}",
        f"ndcg_at_{k}",
        f"hit_rate_at_{k}",
        f"map_at_{k}",
    )

    query_results: list[QueryResult] = []
    recalls, precisions, rrs, ndcgs, hit_rates, aps = [], [], [], [], [], []
    latencies_ms, retrieval_latencies_ms, rerank_latencies_ms = [], [], []
    total_q = max(1, len(bundle.queries))

    for idx, q in enumerate(bundle.queries):
        if idx % 25 == 0:
            notify(f"Retrieving query {idx + 1}/{len(bundle.queries)}...", 0.55 + 0.4 * (idx / total_q))

        t_q = time.perf_counter()
        q_emb = embedder.encode([q.question], batch_size=1)[0] if embedder is not None else None
        out = retriever.retrieve(q.question, q_emb, top_k=fetch_k, granularity=bundle.granularity)
        retrieval_ms = (time.perf_counter() - t_q) * 1000.0

        retrieved_ids, retrieved_scores, details = out.ids, out.scores, dict(out.details)
        rerank_ms = 0.0
        if reranker is not None:
            details["pre_rerank_ids"] = list(retrieved_ids)
            details["pre_rerank_scores"] = list(retrieved_scores)
            t_rr = time.perf_counter()
            reranked = reranker.rerank(
                q.question,
                [(iid, text_map.get(iid, "")) for iid in retrieved_ids],
                top_k=k,
            )
            rerank_ms = (time.perf_counter() - t_rr) * 1000.0
            retrieved_ids = [iid for iid, _ in reranked]
            retrieved_scores = [sc for _, sc in reranked]

        q_latency_ms = retrieval_ms + rerank_ms
        retrieval_latencies_ms.append(retrieval_ms)
        rerank_latencies_ms.append(rerank_ms)
        latencies_ms.append(q_latency_ms)

        rel_info = qrel_map.get(q.query_id, {})
        if has_qrels:
            rel_ids = rel_info.keys()
            q_recall = recall_at_k(retrieved_ids, rel_ids, k=k)
            q_precision = precision_at_k(retrieved_ids, rel_ids, k=k)
            q_rr = reciprocal_rank(retrieved_ids, rel_ids, k=k)
            q_ndcg = ndcg_at_k(retrieved_ids, rel_info, k=k)
            q_hit = hit_rate_at_k(retrieved_ids, rel_ids, k=k)
            q_ap = average_precision_at_k(retrieved_ids, rel_ids, k=k)

            recalls.append(q_recall)
            precisions.append(q_precision)
            rrs.append(q_rr)
            ndcgs.append(q_ndcg)
            hit_rates.append(q_hit)
            aps.append(q_ap)
            q_metrics: dict[str, float] = {
                recall_key: q_recall,
                precision_key: q_precision,
                "mrr": q_rr,
                ndcg_key: q_ndcg,
                hit_key: q_hit,
                map_key: q_ap,
            }
        else:
            q_metrics = {}

        query_results.append(
            QueryResult(
                run_id=run_id,
                query_id=q.query_id,
                retrieved_ids=retrieved_ids,
                retrieved_scores=retrieved_scores,
                relevance_info=rel_info,
                metrics=q_metrics,
                latency_ms=q_latency_ms,
                details=details,
            )
        )

    aggregate_metrics: dict[str, float] = {
        "mean_latency_ms": statistics.mean(latencies_ms) if latencies_ms else 0.0,
        "median_latency_ms": statistics.median(latencies_ms) if latencies_ms else 0.0,
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "throughput_qps": compute_throughput_qps(latencies_ms),
        "mean_retrieval_latency_ms": statistics.mean(retrieval_latencies_ms) if retrieval_latencies_ms else 0.0,
        "mean_rerank_latency_ms": statistics.mean(rerank_latencies_ms) if rerank_latencies_ms else 0.0,
    }
    if has_qrels:
        aggregate_metrics.update(
            {
                recall_key: mean_recall_at_k(recalls),
                precision_key: mean_precision_at_k(precisions),
                "mrr": mean_reciprocal_rank(rrs),
                ndcg_key: mean_ndcg_at_k(ndcgs),
                hit_key: mean_hit_rate_at_k(hit_rates),
                map_key: mean_average_precision_at_k(aps),
            }
        )
    return query_results, aggregate_metrics


def run_experiment(
    bundle: DatasetBundle,
    config: PipelineConfig,
    store: SQLiteStore,
    run_id: str | None = None,
    cache_dir: Path | str = "artifacts/cache/embeddings",
    progress_callback: Callable[[str, float], None] | None = None,
    _embedder: Any = None,
    _reranker: Any = None,
) -> dict[str, Any]:
    """Execute a complete retrieval experiment (BM25, Dense, or Hybrid RRF + optional Reranker)."""
    validate_pipeline_config(config)

    effective_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
    store.upsert_dataset(bundle)
    embedder, model_revision, reranker, reranker_revision = _resolve_models(config, _embedder, _reranker)

    store.create_experiment(
        ExperimentRun(
            run_id=effective_run_id,
            dataset_id=bundle.dataset_id,
            configuration=config,
            seed=config.seed,
            software_version=__version__,
            model_revision=model_revision,
            status="running",
            started_at=_utc_now_iso(),
        )
    )

    tracemalloc.start()
    exp_start = time.perf_counter()

    def _notify(stage: str, frac: float) -> None:
        if progress_callback is not None:
            progress_callback(stage, frac)

    try:
        _notify("Chunking documents...", 0.1)
        t0 = time.perf_counter()
        chunks = _chunk_documents(bundle, config)
        chunking_time_s = time.perf_counter() - t0
        if not chunks:
            raise ValueError("Chunking produced 0 chunks.")

        _notify("Loading/computing chunk embeddings...", 0.25)
        chunk_embeddings, embedding_time_s, embedding_cache_hit = _prepare_chunk_embeddings(
            bundle, chunks, config, embedder, cache_dir
        )

        _notify("Building retrieval index...", 0.5)
        t_idx = time.perf_counter()
        retriever, index_size_bytes, index_size_method = _build_retriever(chunks, chunk_embeddings, config)
        index_build_time_s = time.perf_counter() - t_idx

        query_results, aggregate_metrics = _evaluate_queries(
            effective_run_id, bundle, chunks, config, retriever, embedder, reranker, _notify
        )

        total_time_s = time.perf_counter() - exp_start
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        manifest = build_reproducibility_manifest(
            bundle=bundle,
            config=config,
            run_id=effective_run_id,
            software_version=__version__,
            embedding_revision=model_revision,
            reranker_revision=reranker_revision,
        )
        resource_info = {
            "num_documents": len(bundle.documents),
            "num_chunks": len(chunks),
            "num_queries": len(bundle.queries),
            "chunking_time_s": chunking_time_s,
            "embedding_time_s": embedding_time_s,
            "embedding_cache_hit": embedding_cache_hit,
            "index_build_time_s": index_build_time_s,
            "total_experiment_time_s": total_time_s,
            "peak_traced_memory_mb": peak_mem_bytes / (1024 * 1024),
            "reranker_enabled": config.reranker_enabled,
            "reranker_model": (config.reranker_model or DEFAULT_RERANKER_MODEL) if config.reranker_enabled else None,
            "reranker_revision": reranker_revision,
            "index_size_method": index_size_method,
            "has_qrels": any(rel.relevance_score > 0 for rel in bundle.qrels),
            "evaluation_mode": "evaluated" if any(rel.relevance_score > 0 for rel in bundle.qrels) else "retrieval_only",
            "reproducibility_manifest": manifest,
        }

        _notify("Persisting results to SQLite...", 0.96)
        store.complete_experiment(
            run_id=effective_run_id,
            status="completed",
            completed_at=_utc_now_iso(),
            query_results=query_results,
            aggregate_metrics=aggregate_metrics,
            build_time_s=chunking_time_s + embedding_time_s + index_build_time_s,
            index_size_bytes=index_size_bytes,
            resource_info=resource_info,
        )
        _notify("Completed.", 1.0)
        return {
            "run_id": effective_run_id,
            "status": "completed",
            "aggregate_metrics": aggregate_metrics,
            "resource_info": resource_info,
        }
    except Exception as exc:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        store.complete_experiment(
            run_id=effective_run_id,
            status="failed",
            completed_at=_utc_now_iso(),
            error_message=f"{type(exc).__name__}: {exc}",
        )
        raise


def run_bm25_experiment(
    bundle: DatasetBundle,
    config: PipelineConfig,
    store: SQLiteStore,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Backward-compatible Day 1 wrapper around run_experiment."""
    return run_experiment(bundle=bundle, config=config, store=store, run_id=run_id)
