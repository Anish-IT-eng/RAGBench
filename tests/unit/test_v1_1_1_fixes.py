from pathlib import Path

from streamlit.testing.v1 import AppTest

from ragbench.domain.models import DatasetBundle, Document, PipelineConfig, Query, RelevanceJudgment
from ragbench.experiments.runner import run_experiment
from ragbench.ingestion.sample import load_bundled_sample
from ragbench.reporting.drilldown import resolve_query_drilldown
from ragbench.storage.sqlite import SQLiteStore


def test_drilldown_document_and_passage_resolution():
    bundle_doc = DatasetBundle(
        dataset_id="ds_doc",
        name="Doc",
        version="1.0",
        split="test",
        fingerprint="fp_d",
        granularity="document",
        documents=[
            Document("d1", "Title One", "Full document one body text.", "u"),
            Document("d2", "Title Two", "Full document two body text.", "u"),
        ],
        queries=[Query("q1", "Question one?")],
        qrels=[RelevanceJudgment("q1", "d2", 1.0)],
    )
    qres_doc = {
        "query_id": "q1",
        "retrieved_ids": ["d1"],
        "retrieved_scores": [0.9],
        "relevance_info": {"d2": 1.0},
        "metrics": {"recall_at_1": 0.0},
        "latency_ms": 1.2,
        "details": {},
    }
    res_doc = resolve_query_drilldown(qres_doc, bundle_doc, {"chunking_method": "fixed"})
    assert res_doc["query_text"] == "Question one?"
    assert res_doc["retrieved_items"][0]["resolved"].text == "Full document one body text."
    assert res_doc["missed_items"][0]["resolved"].text == "Full document two body text."

    # Passage granularity resolves chunk IDs and section metadata
    bundle_pass = DatasetBundle(
        dataset_id="ds_pass",
        name="Pass",
        version="1.0",
        split="test",
        fingerprint="fp_p",
        granularity="passage",
        documents=[Document("d1", "Doc Title", "# Section A\nPassage alpha.\n# Section B\nPassage beta.", "u")],
        queries=[Query("q1", "beta?")],
        qrels=[RelevanceJudgment("q1", "d1::sec_0001", 1.0)],
    )
    qres_pass = {
        "query_id": "q1",
        "retrieved_ids": ["d1::sec_0001", "d1::missing_999"],
        "retrieved_scores": [1.5, 0.1],
        "relevance_info": {"d1::sec_0001": 1.0},
        "metrics": {"recall_at_2": 1.0},
        "latency_ms": 0.8,
        "details": {},
    }
    res_pass = resolve_query_drilldown(
        qres_pass,
        bundle_pass,
        {"chunking_method": "section", "chunk_size": 100, "chunk_overlap": 10},
    )
    hit0 = res_pass["retrieved_items"][0]["resolved"]
    assert hit0.resolved is True
    assert hit0.chunk_id == "d1::sec_0001"
    assert hit0.document_id == "d1"
    assert hit0.section == "Section B"
    assert "Passage beta." in hit0.text

    # Missing chunk ID handled gracefully
    hit1 = res_pass["retrieved_items"][1]["resolved"]
    assert hit1.resolved is False
    assert "not found" in (hit1.status_note or "")

    # Missing dataset & missing gold references handled gracefully
    res_missing = resolve_query_drilldown(
        {"query_id": "q1", "retrieved_ids": ["d1"], "retrieved_scores": [1.0], "relevance_info": {}, "metrics": {}, "latency_ms": 0.5},
        None,
        {},
    )
    assert res_missing["dataset_loaded"] is False
    assert res_missing["gold_items"] == []
    assert res_missing["retrieved_items"][0]["resolved"].resolved is False


def test_bm25_index_size_nonzero_and_bundled_sample_offline(tmp_path: Path):
    bundle = load_bundled_sample()
    assert len(bundle.documents) == 10
    assert len(bundle.queries) == 5
    assert len(bundle.qrels) == 5

    store = SQLiteStore(tmp_path / "sample.db")
    cfg = PipelineConfig(chunking_method="fixed", chunk_size=128, chunk_overlap=16, retriever_type="bm25", top_k=5)
    res = run_experiment(bundle, cfg, store, run_id="run_sample_bm25")

    assert res["status"] == "completed"
    assert res["resource_info"]["index_size_method"] == "bm25_pickle_bytes_estimate"
    summary = store.get_run_summary("run_sample_bm25")
    assert summary is not None
    assert summary["index_size_bytes"] > 0
    assert res["aggregate_metrics"]["recall_at_5"] == 1.0


def test_dashboard_pages_render_after_fixes():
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


def test_run_experiments_empty_load_and_execute_workflow(tmp_path: Path, monkeypatch):
    from app import state as app_state
    from ragbench.storage.sqlite import SQLiteStore

    temp_store = SQLiteStore(tmp_path / "ui_run.db")
    monkeypatch.setattr(app_state, "get_store", lambda db_path="": temp_store)

    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app/pages/3_Run_Experiments.py"), default_timeout=20)
    at.run()
    assert not at.exception
    # Empty state shows Load Bundled Sample button
    load_btns = [b for b in at.button if "Load Bundled Sample" in b.label]
    assert len(load_btns) == 1

    # Click Load Bundled Sample -> dataset loaded
    load_btns[0].click().run()
    assert not at.exception
    assert at.session_state["active_dataset_id"] == "ragbench_sample_v1"

    # Click Run Experiment -> completes BM25 run
    run_btns = [b for b in at.button if b.label == "Run Experiment"]
    assert len(run_btns) == 1
    run_btns[0].click().run()
    assert not at.exception
    assert at.session_state["last_run_result"]["status"] == "completed"
