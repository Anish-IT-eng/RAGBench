from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import state as app_state
from ragbench.domain.models import PipelineConfig
from ragbench.experiments.runner import run_experiment
from ragbench.ingestion.sample import load_bundled_sample
from ragbench.storage.sqlite import SQLiteStore

_ROOT = Path(__file__).resolve().parents[2]


def test_regression_page_empty_and_full_workflow(tmp_path: Path, monkeypatch):
    store = SQLiteStore(tmp_path / "reg_ui.db")
    monkeypatch.setattr(app_state, "get_store", lambda db_path="": store)

    # Empty state renders Run First Experiment
    at_empty = AppTest.from_file(str(_ROOT / "app/pages/7_Regression_Analysis.py"), default_timeout=20).run()
    assert not at_empty.exception
    assert "Run First Experiment" in [b.label for b in at_empty.button]

    # Seed two real BM25 experiments on bundled sample
    bundle = load_bundled_sample()
    run_experiment(
        bundle,
        PipelineConfig(chunking_method="fixed", retriever_type="bm25", top_k=5),
        store,
        run_id="ui_base",
        cache_dir=tmp_path / "cache",
    )
    run_experiment(
        bundle,
        PipelineConfig(chunking_method="sentence", chunk_overlap=1, retriever_type="bm25", top_k=5),
        store,
        run_id="ui_cand",
        cache_dir=tmp_path / "cache",
    )

    at = AppTest.from_file(str(_ROOT / "app/pages/7_Regression_Analysis.py"), default_timeout=25)
    at.session_state["datasets"] = {bundle.dataset_id: bundle}
    at.session_state["active_dataset_id"] = bundle.dataset_id
    at.run()
    assert not at.exception

    cmp_btn = next(b for b in at.button if b.label == "Compare Experiments")
    cmp_btn.click().run()
    assert not at.exception
    assert "active_regression_report" in at.session_state

    save_btn = next(b for b in at.button if b.label == "Save Comparison")
    save_btn.click().run()
    assert not at.exception
    assert len(store.list_regression_comparisons()) == 1
