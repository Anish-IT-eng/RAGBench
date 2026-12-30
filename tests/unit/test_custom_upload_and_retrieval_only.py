from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from ragbench.domain.models import PipelineConfig
from ragbench.experiments.runner import run_experiment
from ragbench.ingestion.custom import (
    load_custom_dataset_from_bytes,
    validate_and_preview_custom_dataset,
)
from ragbench.storage.sqlite import SQLiteStore


class _FakeEmbedder:
    model_id = "fake/minilm"
    model_revision = "rev-test-1"

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            v = np.array(
                [
                    1.0 if "bm25" in low or "lexical" in low else 0.1,
                    1.0 if "dense" in low or "vector" in low else 0.1,
                    1.0 if "hybrid" in low or "fusion" in low else 0.1,
                    float(len(low) % 7 + 1) * 0.05,
                ],
                dtype=np.float32,
            )
            norm = np.linalg.norm(v)
            vecs.append(v / norm if norm > 0 else v)
        return np.vstack(vecs)


def test_validate_and_preview_csv_tsv_jsonl_with_metadata():
    corpus_csv = (
        'document_id,title,text,source,metadata\n'
        'd1,BM25 Intro,"BM25 is a lexical sparse retrieval method.",wiki,"{""year"": 2020}"\n'
        'd2,Dense Intro,"Dense retrieval uses vector embeddings.",wiki,"{""year"": 2022}"\n'
    ).encode("utf-8")
    queries_tsv = "query_id\tquestion\tmetadata\nq1\tWhat is lexical BM25 retrieval?\t{\"domain\":\"ir\"}\n".encode(
        "utf-8"
    )
    qrels_jsonl = b'{"query-id": "q1", "corpus-id": "d1", "score": 2}\n'

    res = validate_and_preview_custom_dataset(
        dataset_name="IR Mini Corpus",
        corpus_bytes=corpus_csv,
        corpus_filename="corpus.csv",
        queries_bytes=queries_tsv,
        queries_filename="queries.tsv",
        qrels_bytes=qrels_jsonl,
        qrels_filename="qrels.jsonl",
        description="Small IR benchmark",
    )
    assert res.is_valid is True
    assert res.errors == []
    assert res.num_documents == 2
    assert res.num_queries == 1
    assert res.num_qrels == 1
    assert res.has_qrels is True
    assert len(res.corpus_preview) == 2
    assert len(res.queries_preview) == 1
    assert len(res.qrels_preview) == 1
    assert res.bundle is not None
    assert res.bundle.documents[0].metadata == {"year": 2020}
    assert res.bundle.queries[0].metadata == {"domain": "ir"}
    assert res.bundle.metadata["description"] == "Small IR benchmark"


def test_validation_collects_duplicates_missing_fields_and_bad_qrels():
    corpus = (
        b'{"document_id": "d1", "text": "Valid doc"}\n'
        b'{"document_id": "d1", "text": "Duplicate doc"}\n'
        b'{"document_id": "d2", "text": ""}\n'
        b'{"text": "Missing id"}\n'
    )
    queries = (
        b'{"query_id": "q1", "question": "Valid question?"}\n'
        b'{"query_id": "q1", "question": "Duplicate query?"}\n'
        b'{"query_id": "q2", "question": "   "}\n'
    )
    qrels = (
        b'{"query_id": "q_missing", "relevant_id": "d1", "score": 1}\n'
        b'{"query_id": "q1", "relevant_id": "d_missing", "score": 1}\n'
        b'{"query_id": "q1", "relevant_id": "d1", "score": -2}\n'
    )

    res = validate_and_preview_custom_dataset(
        dataset_name="Broken",
        corpus_bytes=corpus,
        corpus_filename="c.jsonl",
        queries_bytes=queries,
        queries_filename="q.jsonl",
        qrels_bytes=qrels,
        qrels_filename="r.jsonl",
    )
    assert res.is_valid is False
    assert res.bundle is None
    joined = "\n".join(res.errors)
    assert "duplicate document_id 'd1'" in joined
    assert "empty 'text' field" in joined
    assert "missing 'document_id'" in joined
    assert "duplicate query_id 'q1'" in joined
    assert "empty 'question'" in joined
    assert "unknown query_id 'q_missing'" in joined
    assert "unknown document_id 'd_missing'" in joined
    assert "invalid/negative score -2.0" in joined


def test_deterministic_fingerprinting():
    c = b'{"document_id": "d1", "text": "Alpha"}\n'
    q = b'{"query_id": "q1", "question": "Alpha?"}\n'
    b1 = load_custom_dataset_from_bytes("DS", c, "c.jsonl", q, "q.jsonl")
    b2 = load_custom_dataset_from_bytes("DS", c, "c.jsonl", q, "q.jsonl")
    b3 = load_custom_dataset_from_bytes("DS", c + b'{"document_id": "d2", "text": "Beta"}\n', "c.jsonl", q, "q.jsonl")
    assert b1.fingerprint == b2.fingerprint
    assert b1.dataset_id == b2.dataset_id
    assert b1.fingerprint != b3.fingerprint


def test_retrieval_only_mode_suppresses_quality_metrics(tmp_path: Path):
    corpus = (
        b'{"document_id": "d1", "title": "BM25", "text": "BM25 lexical term matching."}\n'
        b'{"document_id": "d2", "title": "Dense", "text": "Dense vector cosine search."}\n'
    )
    queries = b'{"query_id": "q1", "question": "lexical term matching"}\n'

    bundle = load_custom_dataset_from_bytes(
        dataset_name="No Qrels Corpus",
        corpus_bytes=corpus,
        corpus_filename="c.jsonl",
        queries_bytes=queries,
        queries_filename="q.jsonl",
    )
    assert bundle.qrels == []
    assert bundle.metadata["evaluation_mode"] == "retrieval_only"

    store = SQLiteStore(tmp_path / "ro.db")
    result = run_experiment(
        bundle,
        PipelineConfig(chunking_method="fixed", retriever_type="bm25", top_k=2),
        store,
        run_id="run_ro_1",
        cache_dir=tmp_path / "cache",
    )
    assert result["status"] == "completed"
    assert result["resource_info"]["evaluation_mode"] == "retrieval_only"
    assert result["resource_info"]["has_qrels"] is False

    agg = result["aggregate_metrics"]
    for forbidden in ("recall_at_2", "precision_at_2", "mrr", "ndcg_at_2", "hit_rate_at_2", "map_at_2"):
        assert forbidden not in agg
    assert "mean_latency_ms" in agg

    qr = store.get_query_result("run_ro_1", "q1")
    assert qr is not None
    assert qr["metrics"] == {}
    assert qr["retrieved_ids"][0] == "d1"


def test_custom_dataset_bm25_dense_hybrid_and_isolation(tmp_path: Path):
    corpus_a = (
        b'{"document_id": "a1", "text": "BM25 lexical sparse retrieval engine."}\n'
        b'{"document_id": "a2", "text": "Dense vector embedding search."}\n'
    )
    queries_a = b'{"query_id": "qa1", "question": "BM25 lexical retrieval"}\n'
    qrels_a = b'{"query_id": "qa1", "relevant_id": "a1", "score": 1}\n'

    corpus_b = (
        b'{"document_id": "b1", "text": "Hybrid reciprocal rank fusion combines rankings."}\n'
        b'{"document_id": "b2", "text": "Unrelated gardening notes."}\n'
    )
    queries_b = b'{"query_id": "qb1", "question": "hybrid fusion rankings"}\n'
    qrels_b = b'{"query_id": "qb1", "relevant_id": "b1", "score": 1}\n'

    ds_a = load_custom_dataset_from_bytes("Dataset A", corpus_a, "c.jsonl", queries_a, "q.jsonl", qrels_a, "r.jsonl")
    ds_b = load_custom_dataset_from_bytes("Dataset B", corpus_b, "c.jsonl", queries_b, "q.jsonl", qrels_b, "r.jsonl")

    store = SQLiteStore(tmp_path / "iso.db")
    fake_emb = _FakeEmbedder()

    res_bm25 = run_experiment(
        ds_a,
        PipelineConfig(chunking_method="fixed", retriever_type="bm25", top_k=2),
        store,
        run_id="run_a_bm25",
        cache_dir=tmp_path / "cache",
    )
    res_dense = run_experiment(
        ds_a,
        PipelineConfig(chunking_method="sentence", retriever_type="dense", embedding_model="fake/minilm", top_k=2),
        store,
        run_id="run_a_dense",
        cache_dir=tmp_path / "cache",
        _embedder=fake_emb,
    )
    res_hybrid = run_experiment(
        ds_b,
        PipelineConfig(chunking_method="section", retriever_type="hybrid", embedding_model="fake/minilm", top_k=2),
        store,
        run_id="run_b_hybrid",
        cache_dir=tmp_path / "cache",
        _embedder=fake_emb,
    )

    assert res_bm25["aggregate_metrics"]["mrr"] == 1.0
    assert res_dense["aggregate_metrics"]["mrr"] == 1.0
    assert res_hybrid["aggregate_metrics"]["mrr"] == 1.0

    # Isolation check: stored datasets & query results do not mix
    stored_ds = {d["dataset_id"] for d in store.list_datasets()}
    assert ds_a.dataset_id in stored_ds and ds_b.dataset_id in stored_ds
    assert [r["query_id"] for r in store.get_query_results("run_a_bm25")] == ["qa1"]
    assert [r["query_id"] for r in store.get_query_results("run_b_hybrid")] == ["qb1"]
    assert store.get_query_results("run_a_bm25")[0]["retrieved_ids"][0] in ("a1", "a2")
    assert store.get_query_results("run_b_hybrid")[0]["retrieved_ids"][0] in ("b1", "b2")


def test_dataset_manager_and_pipeline_config_apptest():
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[2]
    at = AppTest.from_file(str(root / "app/pages/1_Dataset_Manager.py")).run(timeout=30)
    assert not at.exception

    # Register a custom dataset in session state and verify Pipeline Configuration sees it
    corpus = b'{"document_id": "d1", "text": "Sample custom doc."}\n'
    queries = b'{"query_id": "q1", "question": "Sample?"}\n'
    bundle = load_custom_dataset_from_bytes("AppTest DS", corpus, "c.jsonl", queries, "q.jsonl")

    at_cfg = AppTest.from_file(str(root / "app/pages/2_Pipeline_Configuration.py"))
    at_cfg.session_state["datasets"] = {bundle.dataset_id: bundle}
    at_cfg.session_state["active_dataset_id"] = bundle.dataset_id
    at_cfg.run(timeout=30)
    assert not at_cfg.exception
    assert any(bundle.dataset_id in sb.options for sb in at_cfg.selectbox)
