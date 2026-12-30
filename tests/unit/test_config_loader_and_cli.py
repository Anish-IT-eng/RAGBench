from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragbench.cli import _resolve_dashboard_path, run_config_cli
from ragbench.domain.validation import ConfigValidationError
from ragbench.experiments.config_loader import (
    load_experiment_config_file,
    parse_experiment_config_dict,
    run_from_config_file,
)
from ragbench.storage.sqlite import SQLiteStore


def test_sample_bm25_json_config_valid_and_runs(tmp_path: Path):
    db_path = tmp_path / "cli_test.db"
    res = run_from_config_file(
        "configs/sample_bm25.json",
        db_path_override=db_path,
        run_id_override="run_cfg_sample_1",
    )
    assert res["status"] == "completed"
    assert res["run_id"] == "run_cfg_sample_1"
    assert res["aggregate_metrics"]["recall_at_5"] == 1.0

    store = SQLiteStore(db_path)
    exp = store.get_experiment("run_cfg_sample_1")
    assert exp is not None
    assert exp["full_config"]["retriever_type"] == "bm25"
    assert exp["full_config"]["seed"] == 42


def test_json_config_reproducibility(tmp_path: Path):
    db_path = tmp_path / "repro.db"
    r1 = run_from_config_file("configs/sample_bm25.json", db_path_override=db_path, run_id_override="rep_1")
    r2 = run_from_config_file("configs/sample_bm25.json", db_path_override=db_path, run_id_override="rep_2")
    for key in ("recall_at_5", "precision_at_5", "mrr", "ndcg_at_5"):
        assert r1["aggregate_metrics"][key] == r2["aggregate_metrics"][key]


def test_json_config_custom_retrieval_only(tmp_path: Path):
    corpus = tmp_path / "c.jsonl"
    queries = tmp_path / "q.jsonl"
    corpus.write_text('{"document_id": "d1", "text": "BM25 sparse retrieval."}\n', encoding="utf-8")
    queries.write_text('{"query_id": "q1", "question": "sparse retrieval"}\n', encoding="utf-8")

    cfg_path = tmp_path / "custom_ro.json"
    cfg_path.write_text(
        json.dumps(
            {
                "dataset": "custom",
                "dataset_name": "cli_custom_ro",
                "corpus_path": str(corpus),
                "queries_path": str(queries),
                "db_path": str(tmp_path / "ro.db"),
                "pipeline": {"chunking_method": "sentence", "retriever_type": "bm25", "top_k": 1, "chunk_overlap": 0},
            }
        ),
        encoding="utf-8",
    )
    res = run_from_config_file(cfg_path, run_id_override="ro_cli_1")
    assert res["resource_info"]["evaluation_mode"] == "retrieval_only"
    assert "mrr" not in res["aggregate_metrics"]


@pytest.mark.parametrize(
    "bad_raw,match",
    [
        ({"dataset": "unknown", "pipeline": {}}, "Unsupported dataset"),
        ({"dataset": "sample", "unknown_key": 1, "pipeline": {}}, "Unknown top-level"),
        ({"dataset": "sample", "pipeline": {"bad_param": 1}}, "Unknown pipeline parameter"),
        ({"dataset": "sample", "pipeline": {"chunking_method": "invalid"}}, "Unsupported chunking_method"),
        ({"dataset": "sample", "pipeline": {"retriever_type": "dense"}}, "embedding_model is required"),
        ({"dataset": "sample", "pipeline": {"top_k": True}}, "top_k must be an integer"),
        ({"dataset": "custom", "pipeline": {}}, "requires 'corpus_path' and 'queries_path'"),
    ],
)
def test_invalid_json_configs_raise_clear_errors(bad_raw, match):
    with pytest.raises(ConfigValidationError, match=match):
        parse_experiment_config_dict(bad_raw)


def test_missing_and_malformed_config_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_experiment_config_file(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="Invalid JSON"):
        load_experiment_config_file(bad_json)


def test_cli_entrypoints(tmp_path: Path, capsys):
    db_path = tmp_path / "cli.db"
    code = run_config_cli(["--config", "configs/sample_bm25.json", "--db", str(db_path), "--run-id", "cli_run_1"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run_id"] == "cli_run_1"
    assert out["status"] == "completed"

    bad_code = run_config_cli(["--config", str(tmp_path / "nonexistent.json")])
    assert bad_code == 2
    assert "Configuration/Dataset Error" in capsys.readouterr().err

    assert _resolve_dashboard_path().name == "dashboard.py"
