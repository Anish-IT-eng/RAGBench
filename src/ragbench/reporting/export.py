from __future__ import annotations

import csv
import io
import json
from typing import Any

from ragbench.storage.sqlite import SQLiteStore


def export_query_results_csv(store: SQLiteStore, run_id: str) -> str:
    """Export persisted query-level results for a run as CSV."""
    exp = store.get_experiment(run_id)
    if exp is None:
        raise KeyError(f"Experiment '{run_id}' not found.")
    rows = store.get_query_results(run_id)

    buf = io.StringIO()
    metric_keys: list[str] = sorted({k for r in rows for k in r.get("metrics", {}).keys()})
    fieldnames = [
        "run_id",
        "query_id",
        "latency_ms",
        "retrieved_ids",
        "retrieved_scores",
        "gold_relevance",
        *metric_keys,
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        flat: dict[str, Any] = {
            "run_id": r["run_id"],
            "query_id": r["query_id"],
            "latency_ms": r["latency_ms"],
            "retrieved_ids": json.dumps(r["retrieved_ids"]),
            "retrieved_scores": json.dumps(r["retrieved_scores"]),
            "gold_relevance": json.dumps(r["relevance_info"]),
        }
        for mk in metric_keys:
            flat[mk] = r.get("metrics", {}).get(mk)
        writer.writerow(flat)
    return buf.getvalue()


def export_experiment_json(store: SQLiteStore, run_id: str) -> str:
    """Export persisted experiment configuration, metadata, and summary as JSON."""
    exp = store.get_experiment(run_id)
    if exp is None:
        raise KeyError(f"Experiment '{run_id}' not found.")
    summary = store.get_run_summary(run_id)
    dataset = store.get_dataset(exp["dataset_id"])
    payload = {
        "experiment": exp,
        "dataset": dataset,
        "summary": summary,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def export_comparison_csv(experiments: list[dict[str, Any]]) -> str:
    """Export persisted experiment comparison rows as CSV."""
    buf = io.StringIO()
    metric_keys = sorted(
        {k for e in experiments for k in (e.get("aggregate_metrics") or {}).keys()}
    )
    fieldnames = [
        "run_id",
        "dataset_id",
        "status",
        "chunking_method",
        "chunk_size",
        "chunk_overlap",
        "retriever_type",
        "top_k",
        "embedding_model",
        "build_time_s",
        "index_size_bytes",
        *metric_keys,
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for e in experiments:
        cfg = e.get("full_config") or {}
        agg = e.get("aggregate_metrics") or {}
        row: dict[str, Any] = {
            "run_id": e.get("run_id"),
            "dataset_id": e.get("dataset_id"),
            "status": e.get("status"),
            "chunking_method": cfg.get("chunking_method"),
            "chunk_size": cfg.get("chunk_size"),
            "chunk_overlap": cfg.get("chunk_overlap"),
            "retriever_type": cfg.get("retriever_type"),
            "top_k": cfg.get("top_k"),
            "embedding_model": cfg.get("embedding_model"),
            "build_time_s": e.get("build_time_s"),
            "index_size_bytes": e.get("index_size_bytes"),
        }
        for mk in metric_keys:
            row[mk] = agg.get(mk)
        writer.writerow(row)
    return buf.getvalue()


def export_regression_csv(report_dict: dict[str, Any]) -> str:
    """Export per-question regression comparison rows as CSV."""
    buf = io.StringIO()
    fieldnames = [
        "comparison_id",
        "baseline_run_id",
        "candidate_run_id",
        "overall_classification",
        "query_id",
        "status",
        "baseline_mrr",
        "candidate_mrr",
        "mrr_delta",
        "baseline_recall",
        "candidate_recall",
        "recall_delta",
        "baseline_ndcg",
        "candidate_ndcg",
        "ndcg_delta",
        "baseline_latency_ms",
        "candidate_latency_ms",
        "latency_delta_ms",
        "newly_retrieved_relevant",
        "lost_relevant",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for q in report_dict.get("query_comparisons", []):
        writer.writerow(
            {
                "comparison_id": report_dict.get("comparison_id"),
                "baseline_run_id": report_dict.get("baseline_run_id"),
                "candidate_run_id": report_dict.get("candidate_run_id"),
                "overall_classification": report_dict.get("overall_classification"),
                "query_id": q.get("query_id"),
                "status": q.get("status"),
                "baseline_mrr": q.get("baseline_mrr"),
                "candidate_mrr": q.get("candidate_mrr"),
                "mrr_delta": q.get("mrr_delta"),
                "baseline_recall": q.get("baseline_recall"),
                "candidate_recall": q.get("candidate_recall"),
                "recall_delta": q.get("recall_delta"),
                "baseline_ndcg": q.get("baseline_ndcg"),
                "candidate_ndcg": q.get("candidate_ndcg"),
                "ndcg_delta": q.get("ndcg_delta"),
                "baseline_latency_ms": q.get("baseline_latency_ms"),
                "candidate_latency_ms": q.get("candidate_latency_ms"),
                "latency_delta_ms": q.get("latency_delta_ms"),
                "newly_retrieved_relevant": json.dumps(q.get("newly_retrieved_relevant", [])),
                "lost_relevant": json.dumps(q.get("lost_relevant", [])),
            }
        )
    return buf.getvalue()


def export_regression_json(report_dict: dict[str, Any]) -> str:
    """Export complete regression report as formatted JSON."""
    return json.dumps(report_dict, indent=2, sort_keys=True)
