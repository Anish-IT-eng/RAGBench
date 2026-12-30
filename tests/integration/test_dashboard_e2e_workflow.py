from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import state as app_state
from ragbench.reporting.export import (
    export_comparison_csv,
    export_experiment_json,
    export_query_results_csv,
)
from ragbench.storage.sqlite import SQLiteStore

_ROOT = Path(__file__).resolve().parents[2]


def test_default_db_path_is_repo_anchored():
    db_path = Path(app_state.DEFAULT_DB_PATH)
    assert db_path.is_absolute()
    assert db_path == _ROOT / "artifacts" / "ragbench.db"


def test_empty_states_have_run_first_experiment_action(tmp_path: Path, monkeypatch):
    empty_store = SQLiteStore(tmp_path / "empty.db")
    monkeypatch.setattr(app_state, "get_store", lambda db_path="": empty_store)

    for page in [
        "app/pages/4_Compare_Experiments.py",
        "app/pages/5_Query_Analysis.py",
        "app/pages/6_Reports_Export.py",
    ]:
        at = AppTest.from_file(str(_ROOT / page), default_timeout=20).run()
        assert not at.exception, f"{page} raised {at.exception}"
        labels = [b.label for b in at.button]
        assert "Run First Experiment" in labels, f"{page} missing 'Run First Experiment' button"


def test_end_to_end_sample_run_compare_drilldown_export_restart_repro(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "e2e.db"
    store1 = SQLiteStore(db_file)
    monkeypatch.setattr(app_state, "get_store", lambda db_path="": store1)

    # A/B/C: Load Bundled Sample & Run BM25 Experiment via 3_Run_Experiments.py
    at_run = AppTest.from_file(str(_ROOT / "app/pages/3_Run_Experiments.py"), default_timeout=30).run()
    assert not at_run.exception
    load_btn = next(b for b in at_run.button if "Load Bundled Sample" in b.label)
    load_btn.click().run()
    assert not at_run.exception
    assert at_run.session_state["active_dataset_id"] == "ragbench_sample_v1"

    run_btn = next(b for b in at_run.button if b.label == "Run Experiment")
    run_btn.click().run()
    assert not at_run.exception

    exps = store1.list_experiments()
    assert len(exps) == 1
    assert exps[0]["status"] == "completed"
    run_id_1 = exps[0]["run_id"]
    bundle = at_run.session_state["datasets"]["ragbench_sample_v1"]

    # D: Compare Experiments shows the completed run
    at_cmp = AppTest.from_file(str(_ROOT / "app/pages/4_Compare_Experiments.py"), default_timeout=20).run()
    assert not at_cmp.exception
    assert len(at_cmp.dataframe) >= 1

    # E: Question Analysis shows query, gold & retrieved passages
    at_qa = AppTest.from_file(str(_ROOT / "app/pages/5_Query_Analysis.py"), default_timeout=20)
    at_qa.session_state["datasets"] = {"ragbench_sample_v1": bundle}
    at_qa.session_state["active_dataset_id"] = "ragbench_sample_v1"
    at_qa.run()
    assert not at_qa.exception
    assert len(at_qa.dataframe) >= 1

    # F: Reports & Export renders and produces valid CSV/JSON
    at_exp = AppTest.from_file(str(_ROOT / "app/pages/6_Reports_Export.py"), default_timeout=20).run()
    assert not at_exp.exception
    csv_out = export_query_results_csv(store1, run_id_1)
    json_out = json.loads(export_experiment_json(store1, run_id_1))
    comp_csv = export_comparison_csv(exps)
    assert run_id_1 in csv_out
    assert json_out["experiment"]["run_id"] == run_id_1
    assert run_id_1 in comp_csv

    # G/H: Simulate restart with fresh SQLiteStore + repeat run for reproducibility
    store2 = SQLiteStore(db_file)
    monkeypatch.setattr(app_state, "get_store", lambda db_path="": store2)
    persisted = store2.list_experiments()
    assert len(persisted) == 1 and persisted[0]["run_id"] == run_id_1

    at_run2 = AppTest.from_file(str(_ROOT / "app/pages/3_Run_Experiments.py"), default_timeout=30)
    at_run2.session_state["datasets"] = {"ragbench_sample_v1": bundle}
    at_run2.session_state["active_dataset_id"] = "ragbench_sample_v1"
    at_run2.run()
    run_btn2 = next(b for b in at_run2.button if b.label == "Run Experiment")
    run_btn2.click().run()
    assert not at_run2.exception

    both = [e for e in store2.list_experiments() if e["status"] == "completed"]
    assert len(both) == 2
    assert both[0]["aggregate_metrics"]["mrr"] == both[1]["aggregate_metrics"]["mrr"]
    assert both[0]["aggregate_metrics"]["recall_at_10"] == both[1]["aggregate_metrics"]["recall_at_10"]
