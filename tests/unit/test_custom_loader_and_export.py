import json
from pathlib import Path

import pytest

from ragbench.domain.models import PipelineConfig
from ragbench.domain.validation import DatasetValidationError
from ragbench.experiments.runner import run_experiment
from ragbench.ingestion.custom import load_custom_dataset_from_bytes
from ragbench.reporting.export import (
    export_comparison_csv,
    export_experiment_json,
    export_query_results_csv,
)
from ragbench.storage.sqlite import SQLiteStore


def test_custom_dataset_jsonl_and_tsv_roundtrip():
    corpus = (
        '{"document_id": "d1", "title": "Aspirin", "text": "Aspirin inhibits platelets."}\n'
        '{"document_id": "d2", "title": "Sort", "text": "Quicksort sorts arrays."}\n'
    ).encode("utf-8")
    queries = "query_id,question\nq1,What inhibits platelets?\n".encode("utf-8")
    qrels = "query_id\trelevant_id\tscore\nq1\td1\t1\n".encode("utf-8")

    bundle = load_custom_dataset_from_bytes(
        dataset_name="My Test Corpus",
        corpus_bytes=corpus,
        corpus_filename="corpus.jsonl",
        queries_bytes=queries,
        queries_filename="queries.csv",
        qrels_bytes=qrels,
        qrels_filename="qrels.tsv",
    )
    assert bundle.dataset_id.startswith("custom_my_test_corpus_")
    assert len(bundle.documents) == 2
    assert len(bundle.queries) == 1
    assert len(bundle.qrels) == 1


def test_custom_dataset_validation_errors():
    corpus = b'{"document_id": "d1", "text": "Valid text."}\n'
    queries = b'{"query_id": "q1", "question": "Valid?"}\n'
    bad_qrels = b'{"query_id": "q1", "relevant_id": "missing_doc", "score": 1}\n'

    with pytest.raises(DatasetValidationError, match="unknown document_id"):
        load_custom_dataset_from_bytes(
            "bad", corpus, "c.jsonl", queries, "q.jsonl", bad_qrels, "r.jsonl"
        )


def test_exports_and_sqlite_queries(tmp_path: Path):
    corpus = b'{"document_id": "d1", "title": "A", "text": "Aspirin inhibits platelets."}\n'
    queries = b'{"query_id": "q1", "question": "inhibits platelets"}\n'
    qrels = b'{"query_id": "q1", "relevant_id": "d1", "score": 2}\n'
    bundle = load_custom_dataset_from_bytes(
        "exp_ds", corpus, "c.jsonl", queries, "q.jsonl", qrels, "r.jsonl"
    )

    store = SQLiteStore(tmp_path / "db.sqlite")
    run_experiment(bundle, PipelineConfig(top_k=1), store, run_id="run_exp_1")

    assert len(store.list_datasets()) == 1
    exps = store.list_experiments()
    assert len(exps) == 1
    assert exps[0]["run_id"] == "run_exp_1"
    assert store.get_query_result("run_exp_1", "q1") is not None

    q_csv = export_query_results_csv(store, "run_exp_1")
    assert "run_exp_1" in q_csv
    assert "recall_at_1" in q_csv

    exp_json = json.loads(export_experiment_json(store, "run_exp_1"))
    assert exp_json["experiment"]["run_id"] == "run_exp_1"
    assert exp_json["summary"]["aggregate_metrics"]["ndcg_at_1"] == 1.0

    comp_csv = export_comparison_csv(exps)
    assert "run_exp_1" in comp_csv
