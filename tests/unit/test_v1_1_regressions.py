from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragbench.domain.models import DatasetBundle, Document, PipelineConfig, Query, RelevanceJudgment
from ragbench.domain.validation import DatasetValidationError
from ragbench.experiments.runner import run_experiment
from ragbench.ingestion.custom import load_custom_dataset_from_bytes
from ragbench.storage.sqlite import SQLiteStore


def test_custom_dataset_rejects_empty_and_non_utf8():
    with pytest.raises(DatasetValidationError, match="empty"):
        load_custom_dataset_from_bytes("ds", b"   ", "c.jsonl", b"a", "q.jsonl", b"a", "r.jsonl")

    with pytest.raises(DatasetValidationError, match="not valid UTF-8"):
        load_custom_dataset_from_bytes("ds", b"\xff\xfe", "c.jsonl", b"a", "q.jsonl", b"a", "r.jsonl")


def test_reranker_failure_records_failed_experiment_cleanly(tmp_path: Path):
    class _FailingReranker:
        model_id = "bad-reranker"
        model_revision = "rev0"

        def rerank(self, query_text, candidates, top_k=10):
            raise RuntimeError("Simulated OOM during reranking")

    bundle = DatasetBundle(
        dataset_id="fail_ds",
        name="Fail",
        version="1.0",
        split="test",
        fingerprint="fp_fail",
        granularity="document",
        documents=[Document("d1", "T", "Text one", "u")],
        queries=[Query("q1", "Query one")],
        qrels=[RelevanceJudgment("q1", "d1", 1.0)],
    )
    store = SQLiteStore(tmp_path / "fail.db")
    cfg = PipelineConfig(retriever_type="bm25", top_k=1, reranker_enabled=True)

    with pytest.raises(RuntimeError, match="Simulated OOM"):
        run_experiment(bundle, cfg, store, run_id="run_fail_rr", _reranker=_FailingReranker())

    exp = store.get_experiment("run_fail_rr")
    assert exp is not None
    assert exp["status"] == "failed"
    assert "Simulated OOM" in exp["error_message"]


def test_dashboard_pages_render_without_exceptions():
    root = Path(__file__).resolve().parents[2]
    for page in [
        "app/dashboard.py",
        "app/pages/1_Dataset_Manager.py",
        "app/pages/2_Pipeline_Configuration.py",
        "app/pages/3_Run_Experiments.py",
        "app/pages/4_Compare_Experiments.py",
        "app/pages/5_Query_Analysis.py",
        "app/pages/6_Reports_Export.py",
    ]:
        at = AppTest.from_file(str(root / page), default_timeout=15)
        at.run()
        assert not at.exception, f"{page} raised {at.exception}"
