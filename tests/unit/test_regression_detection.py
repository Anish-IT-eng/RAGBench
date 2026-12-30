from __future__ import annotations

import json
from pathlib import Path

from ragbench.domain.models import (
    DatasetBundle,
    Document,
    ExperimentRun,
    PipelineConfig,
    Query,
    QueryResult,
    RelevanceJudgment,
)
from ragbench.evaluation.regression import (
    RegressionThresholds,
    compare_experiments_for_regression,
)
from ragbench.reporting.export import export_regression_csv, export_regression_json
from ragbench.storage.sqlite import SQLiteStore


def _seed_run(
    store: SQLiteStore,
    run_id: str,
    dataset_id: str = "ds_1",
    fingerprint: str = "fp_1",
    top_k: int = 5,
    mrr: float = 0.5,
    recall: float = 0.5,
    ndcg: float = 0.5,
    latency_ms: float = 10.0,
    index_bytes: int = 1000,
    q1_retrieved: list[str] | None = None,
    q1_mrr: float = 0.5,
    q1_recall: float = 0.5,
    q1_ndcg: float = 0.5,
    eval_mode: str = "evaluated",
    with_queries: bool = True,
) -> None:
    bundle = DatasetBundle(
        dataset_id=dataset_id,
        name=dataset_id,
        version="1.0",
        split="test",
        fingerprint=fingerprint,
        granularity="document",
        documents=[Document("d1", "T1", "Alpha text", "src"), Document("d2", "T2", "Beta text", "src")],
        queries=[Query("q1", "What is alpha?")],
        qrels=[RelevanceJudgment("q1", "d1", 1.0)] if eval_mode == "evaluated" else [],
    )
    store.upsert_dataset(bundle)
    store.create_experiment(
        ExperimentRun(
            run_id=run_id,
            dataset_id=dataset_id,
            configuration=PipelineConfig(top_k=top_k),
            seed=42,
            software_version="1.2.0",
            model_revision=None,
            status="running",
            started_at="2026-12-30T00:00:00+00:00",
        )
    )
    qrs = (
        [
            QueryResult(
                run_id=run_id,
                query_id="q1",
                retrieved_ids=q1_retrieved if q1_retrieved is not None else ["d2", "d1"],
                retrieved_scores=[0.9, 0.5][: len(q1_retrieved) if q1_retrieved is not None else 2],
                relevance_info={"d1": 1.0} if eval_mode == "evaluated" else {},
                metrics=(
                    {"mrr": q1_mrr, f"recall_at_{top_k}": q1_recall, f"ndcg_at_{top_k}": q1_ndcg}
                    if eval_mode == "evaluated"
                    else {}
                ),
                latency_ms=latency_ms,
            )
        ]
        if with_queries
        else []
    )
    agg: dict[str, float] = {"mean_latency_ms": latency_ms}
    if eval_mode == "evaluated":
        agg.update({"mrr": mrr, f"recall_at_{top_k}": recall, f"ndcg_at_{top_k}": ndcg})
    store.complete_experiment(
        run_id=run_id,
        status="completed",
        completed_at="2026-12-30T00:00:01+00:00",
        query_results=qrs,
        aggregate_metrics=agg,
        build_time_s=0.1,
        index_size_bytes=index_bytes,
        resource_info={"evaluation_mode": eval_mode},
    )


def test_identical_runs_and_reproducibility(tmp_path: Path):
    store = SQLiteStore(tmp_path / "reg.db")
    _seed_run(store, "r1")
    _seed_run(store, "r2")

    rep1 = compare_experiments_for_regression(store, "r1", "r2", comparison_id="c1")
    rep2 = compare_experiments_for_regression(store, "r1", "r2", comparison_id="c2")
    assert rep1.compatibility.compatible is True
    assert rep1.overall_classification == "Inconclusive"
    assert all(d.abs_delta == 0.0 for d in rep1.metric_deltas)
    assert rep1.query_comparisons[0].status == "Unchanged"
    assert [d.to_dict() for d in rep1.metric_deltas] == [d.to_dict() for d in rep2.metric_deltas]


def test_quality_improvement_and_newly_retrieved_relevant(tmp_path: Path):
    store = SQLiteStore(tmp_path / "imp.db")
    _seed_run(store, "base", mrr=0.0, recall=0.0, ndcg=0.0, q1_retrieved=["d2"], q1_mrr=0.0, q1_recall=0.0, q1_ndcg=0.0)
    _seed_run(store, "cand", mrr=1.0, recall=1.0, ndcg=1.0, q1_retrieved=["d1", "d2"], q1_mrr=1.0, q1_recall=1.0, q1_ndcg=1.0)

    rep = compare_experiments_for_regression(store, "base", "cand")
    assert rep.overall_classification == "Improved"
    # Zero baseline safely handled without ZeroDivisionError
    mrr_d = next(d for d in rep.metric_deltas if d.metric_name == "mrr")
    assert mrr_d.abs_delta == 1.0
    assert mrr_d.pct_change is None
    assert mrr_d.classification == "Improved"

    q1 = rep.query_comparisons[0]
    assert q1.status == "Improved"
    assert q1.newly_retrieved_relevant == ["d1"]
    assert q1.lost_relevant == []
    assert q1.rank_changes["d1"] == {"baseline_rank": None, "candidate_rank": 1}


def test_quality_regression_and_lost_relevant(tmp_path: Path):
    store = SQLiteStore(tmp_path / "deg.db")
    _seed_run(store, "base", mrr=1.0, recall=1.0, ndcg=1.0, q1_retrieved=["d1", "d2"], q1_mrr=1.0, q1_recall=1.0, q1_ndcg=1.0)
    _seed_run(store, "cand", mrr=0.5, recall=0.5, ndcg=0.6, q1_retrieved=["d2"], q1_mrr=0.5, q1_recall=0.5, q1_ndcg=0.6)

    rep = compare_experiments_for_regression(store, "base", "cand")
    assert rep.overall_classification == "Regression"
    assert rep.query_comparisons[0].status == "Degraded"
    assert rep.query_comparisons[0].lost_relevant == ["d1"]


def test_latency_degradation_and_mixed_tradeoffs_and_thresholds(tmp_path: Path):
    store = SQLiteStore(tmp_path / "mix.db")
    _seed_run(store, "base", mrr=0.5, recall=0.5, ndcg=0.5, latency_ms=10.0)
    _seed_run(store, "cand", mrr=0.8, recall=0.8, ndcg=0.8, latency_ms=15.0)  # +50% latency

    rep = compare_experiments_for_regression(store, "base", "cand")
    assert rep.overall_classification == "Regression"
    lat_d = next(d for d in rep.metric_deltas if d.metric_name == "mean_latency_ms")
    assert lat_d.classification == "Regression"

    # Raising latency threshold turns it into Improved
    relaxed = RegressionThresholds(latency_warning_pct=60.0, latency_regression_pct=100.0)
    rep_relaxed = compare_experiments_for_regression(store, "base", "cand", thresholds=relaxed)
    assert rep_relaxed.overall_classification == "Improved"


def test_incompatible_datasets_missing_ids_and_empty_results(tmp_path: Path):
    store = SQLiteStore(tmp_path / "incompat.db")
    _seed_run(store, "r_ds1", dataset_id="ds_1", fingerprint="fp_1")
    _seed_run(store, "r_ds2", dataset_id="ds_2", fingerprint="fp_2")
    _seed_run(store, "r_k10", dataset_id="ds_1", fingerprint="fp_1", top_k=10)
    _seed_run(store, "r_empty", dataset_id="ds_1", fingerprint="fp_1", with_queries=False)

    assert compare_experiments_for_regression(store, "r_ds1", "r_ds2").compatibility.compatible is False
    assert compare_experiments_for_regression(store, "r_ds1", "r_k10").compatibility.compatible is False
    assert compare_experiments_for_regression(store, "r_ds1", "missing_id").compatibility.compatible is False
    assert compare_experiments_for_regression(store, "r_ds1", "r_empty").compatibility.compatible is False


def test_persistence_and_exports(tmp_path: Path):
    store = SQLiteStore(tmp_path / "persist.db")
    _seed_run(store, "b1", mrr=0.5, recall=0.5, ndcg=0.5)
    _seed_run(store, "c1", mrr=1.0, recall=1.0, ndcg=1.0, q1_retrieved=["d1"], q1_mrr=1.0, q1_recall=1.0, q1_ndcg=1.0)

    rep = compare_experiments_for_regression(store, "b1", "c1", comparison_id="cmp_saved_1")
    rep_dict = rep.to_dict()
    store.save_regression_comparison(rep_dict)

    listed = store.list_regression_comparisons()
    assert len(listed) == 1
    assert listed[0]["comparison_id"] == "cmp_saved_1"
    loaded = store.get_regression_comparison("cmp_saved_1")
    assert loaded is not None
    assert loaded["overall_classification"] == "Improved"

    csv_text = export_regression_csv(rep_dict)
    assert "cmp_saved_1" in csv_text and "q1" in csv_text
    json_data = json.loads(export_regression_json(rep_dict))
    assert json_data["comparison_id"] == "cmp_saved_1"
