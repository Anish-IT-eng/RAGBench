from pathlib import Path

from ragbench.domain.models import (
    DatasetBundle,
    Document,
    PipelineConfig,
    Query,
    RelevanceJudgment,
)
from ragbench.experiments.runner import run_bm25_experiment
from ragbench.storage.sqlite import SQLiteStore


def test_end_to_end_bm25_pipeline(tmp_path: Path):
    bundle = DatasetBundle(
        dataset_id="mini_test",
        name="Mini",
        version="1.0",
        split="test",
        fingerprint="fp_mini",
        granularity="document",
        documents=[
            Document("d1", "Aspirin", "Aspirin inhibits platelet aggregation in humans.", "unit"),
            Document("d2", "Insulin", "Insulin regulates blood glucose metabolism.", "unit"),
            Document("d3", "Sort", "Merge sort runs in O(n log n) time.", "unit"),
        ],
        queries=[
            Query("q1", "What inhibits platelet aggregation?"),
            Query("q2", "How is blood glucose regulated?"),
        ],
        qrels=[
            RelevanceJudgment("q1", "d1", 1.0),
            RelevanceJudgment("q2", "d2", 1.0),
        ],
    )
    store = SQLiteStore(tmp_path / "test.db")
    config = PipelineConfig(chunk_size=50, chunk_overlap=0, top_k=2)
    res = run_bm25_experiment(bundle, config, store, run_id="run_int_1")

    assert res["status"] == "completed"
    assert res["aggregate_metrics"]["recall_at_2"] == 1.0
    assert res["aggregate_metrics"]["mrr"] == 1.0
    assert len(store.get_query_results("run_int_1")) == 2
