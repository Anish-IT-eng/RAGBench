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
from ragbench.storage.sqlite import SQLiteStore


def _sample_bundle() -> DatasetBundle:
    return DatasetBundle(
        dataset_id="ds_1",
        name="Sample",
        version="1.0",
        split="test",
        fingerprint="fp123",
        granularity="document",
        documents=[Document("d1", "T", "Body", "unit")],
        queries=[Query("q1", "Q?")],
        qrels=[RelevanceJudgment("q1", "d1", 1.0)],
    )


def test_sqlite_persists_completed_experiment(tmp_path: Path):
    store = SQLiteStore(tmp_path / "ragbench.db")
    store.upsert_dataset(_sample_bundle())

    run = ExperimentRun(
        run_id="run_001",
        dataset_id="ds_1",
        configuration=PipelineConfig(top_k=5),
        seed=42,
        software_version="0.1.0",
        model_revision=None,
        status="running",
        started_at="2026-12-26T00:00:00Z",
    )
    store.create_experiment(run)

    qres = [
        QueryResult(
            run_id="run_001",
            query_id="q1",
            retrieved_ids=["d1"],
            retrieved_scores=[1.25],
            relevance_info={"d1": 1.0},
            metrics={"recall_at_5": 1.0, "mrr": 1.0},
            latency_ms=1.5,
        )
    ]
    store.complete_experiment(
        run_id="run_001",
        status="completed",
        completed_at="2026-12-26T00:00:01Z",
        query_results=qres,
        aggregate_metrics={"recall_at_5": 1.0, "mrr": 1.0},
        build_time_s=0.1,
        index_size_bytes=1024,
        resource_info={"num_chunks": 1},
    )

    exp = store.get_experiment("run_001")
    assert exp is not None
    assert exp["status"] == "completed"
    assert exp["full_config"]["top_k"] == 5

    summary = store.get_run_summary("run_001")
    assert summary is not None
    assert summary["aggregate_metrics"]["mrr"] == 1.0

    results = store.get_query_results("run_001")
    assert len(results) == 1
    assert results[0]["retrieved_ids"] == ["d1"]


def test_sqlite_persists_failed_experiment(tmp_path: Path):
    store = SQLiteStore(tmp_path / "ragbench.db")
    store.upsert_dataset(_sample_bundle())
    run = ExperimentRun(
        run_id="run_fail",
        dataset_id="ds_1",
        configuration=PipelineConfig(),
        seed=42,
        software_version="0.1.0",
        model_revision=None,
        status="running",
        started_at="2026-12-26T00:00:00Z",
    )
    store.create_experiment(run)
    store.complete_experiment(
        run_id="run_fail",
        status="failed",
        completed_at="2026-12-26T00:00:01Z",
        error_message="Simulated failure",
    )
    exp = store.get_experiment("run_fail")
    assert exp is not None
    assert exp["status"] == "failed"
    assert exp["error_message"] == "Simulated failure"
    assert store.get_run_summary("run_fail") is None
