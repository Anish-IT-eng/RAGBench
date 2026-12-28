from __future__ import annotations

import statistics
import time
import tracemalloc
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np

from ragbench import __version__
from ragbench.chunking.fixed import fixed_chunk_documents
from ragbench.domain.models import DatasetBundle, ExperimentRun, PipelineConfig, QueryResult
from ragbench.evaluation.metrics import (
    mean_recall_at_k,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)
from ragbench.retrieval.bm25 import BM25Retriever
from ragbench.storage.sqlite import SQLiteStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_bm25_experiment(
    bundle: DatasetBundle,
    config: PipelineConfig,
    store: SQLiteStore,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute a complete BM25 retrieval experiment and persist results in SQLite."""
    if config.retriever_type != "bm25":
        raise ValueError(f"Day 1 runner supports 'bm25' only, got '{config.retriever_type}'.")
    if config.chunking_method != "fixed":
        raise ValueError(f"Day 1 runner supports 'fixed' chunking only, got '{config.chunking_method}'.")

    effective_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
    store.upsert_dataset(bundle)

    experiment = ExperimentRun(
        run_id=effective_run_id,
        dataset_id=bundle.dataset_id,
        configuration=config,
        seed=config.seed,
        software_version=__version__,
        model_revision=None,
        status="running",
        started_at=_utc_now_iso(),
    )
    store.create_experiment(experiment)

    tracemalloc.start()
    exp_start = time.perf_counter()

    try:
        # 1. Chunking
        t0 = time.perf_counter()
        chunks = fixed_chunk_documents(
            bundle.documents,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            unit=config.chunk_unit,
        )
        chunking_time_s = time.perf_counter() - t0

        # 2. Index construction
        t1 = time.perf_counter()
        retriever = BM25Retriever(chunks)
        index_build_time_s = time.perf_counter() - t1

        # Build query -> {relevant_id: score} lookup
        qrel_map: dict[str, dict[str, float]] = defaultdict(dict)
        for rel in bundle.qrels:
            if rel.relevance_score > 0:
                qrel_map[rel.query_id][rel.relevant_id] = rel.relevance_score

        # Warm-up one query before steady-state latency measurement
        if bundle.queries:
            retriever.retrieve_documents(bundle.queries[0].question, top_k=config.top_k)

        # 3. Retrieval & per-query evaluation
        query_results: list[QueryResult] = []
        recalls: list[float] = []
        rrs: list[float] = []
        latencies_ms: list[float] = []

        k = config.top_k
        recall_key = f"recall_at_{k}"

        for q in bundle.queries:
            q_start = time.perf_counter()
            if bundle.granularity == "document":
                retrieved_ids, retrieved_scores = retriever.retrieve_documents(q.question, top_k=k)
            else:
                hits = retriever.retrieve_chunks(q.question, top_k=k)
                retrieved_ids = [c.chunk_id for c, _ in hits]
                retrieved_scores = [s for _, s in hits]
            q_latency_ms = (time.perf_counter() - q_start) * 1000.0

            rel_info = qrel_map.get(q.query_id, {})
            rel_ids = rel_info.keys()

            q_recall = recall_at_k(retrieved_ids, rel_ids, k=k)
            q_rr = reciprocal_rank(retrieved_ids, rel_ids, k=k)

            recalls.append(q_recall)
            rrs.append(q_rr)
            latencies_ms.append(q_latency_ms)

            query_results.append(
                QueryResult(
                    run_id=effective_run_id,
                    query_id=q.query_id,
                    retrieved_ids=retrieved_ids,
                    retrieved_scores=retrieved_scores,
                    relevance_info=rel_info,
                    metrics={recall_key: q_recall, "mrr": q_rr},
                    latency_ms=q_latency_ms,
                )
            )

        total_time_s = time.perf_counter() - exp_start
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        aggregate_metrics = {
            recall_key: mean_recall_at_k(recalls),
            "mrr": mean_reciprocal_rank(rrs),
            "mean_latency_ms": statistics.mean(latencies_ms) if latencies_ms else 0.0,
            "median_latency_ms": statistics.median(latencies_ms) if latencies_ms else 0.0,
            "p95_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        }
        resource_info = {
            "num_documents": len(bundle.documents),
            "num_chunks": len(chunks),
            "num_queries": len(bundle.queries),
            "chunking_time_s": chunking_time_s,
            "index_build_time_s": index_build_time_s,
            "total_experiment_time_s": total_time_s,
            "peak_traced_memory_mb": peak_mem_bytes / (1024 * 1024),
        }

        store.complete_experiment(
            run_id=effective_run_id,
            status="completed",
            completed_at=_utc_now_iso(),
            query_results=query_results,
            aggregate_metrics=aggregate_metrics,
            build_time_s=chunking_time_s + index_build_time_s,
            index_size_bytes=0,
            resource_info=resource_info,
        )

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
