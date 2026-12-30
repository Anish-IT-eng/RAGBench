from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ragbench.domain.models import (
    DatasetBundle,
    Document,
    PipelineConfig,
    Query,
    RelevanceJudgment,
)
from ragbench.experiments.runner import run_experiment
from ragbench.retrieval.reranker import LocalCrossEncoderReranker
from ragbench.storage.sqlite import SQLiteStore


class _DummyRerankTokenizer:
    def __call__(self, pairs, padding=True, truncation=True, max_length=256, return_tensors="pt"):
        # Encode whether "aspirin" appears in doc text into input_ids[:, 0]
        ids = [[1 if "aspirin" in doc.lower() else 0] for _, doc in pairs]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


class _DummyRerankModel:
    config = SimpleNamespace(_commit_hash="rerank_rev_1")

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids):
        logits = torch.where(input_ids == 1, torch.tensor(5.0), torch.tensor(-5.0))
        return SimpleNamespace(logits=logits)


class _DummyEmbedder:
    model_id = "mock-emb"
    model_revision = "rev1"
    embedding_dim = 2

    def encode(self, texts, batch_size=32):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


def test_reranker_unit_ordering():
    rr = LocalCrossEncoderReranker(
        model_id="dummy-rerank",
        _tokenizer=_DummyRerankTokenizer(),
        _model=_DummyRerankModel(),
    )
    ranked = rr.rerank(
        "What inhibits platelets?",
        [("d2", "Quicksort algorithm"), ("d1", "Aspirin inhibits platelets")],
        top_k=2,
    )
    assert ranked[0][0] == "d1"
    assert ranked[0][1] > ranked[1][1]


def test_reranker_integration_preserves_pre_rerank_rankings(tmp_path: Path):
    bundle = DatasetBundle(
        dataset_id="rr_ds",
        name="RR",
        version="1.0",
        split="test",
        fingerprint="fp_rr",
        granularity="document",
        documents=[
            Document("d1", "Aspirin", "Aspirin inhibits platelet aggregation.", "unit"),
            Document("d2", "Sort", "Merge sort runs in O(n log n).", "unit"),
        ],
        queries=[Query("q1", "What inhibits platelets?")],
        qrels=[RelevanceJudgment("q1", "d1", 1.0)],
    )
    store = SQLiteStore(tmp_path / "rr.db")
    cfg = PipelineConfig(
        chunking_method="fixed",
        chunk_size=50,
        chunk_overlap=0,
        retriever_type="hybrid",
        top_k=2,
        embedding_model="mock-emb",
        reranker_enabled=True,
        reranker_model="dummy-rerank",
        rerank_candidates=2,
    )
    rr = LocalCrossEncoderReranker(
        model_id="dummy-rerank",
        _tokenizer=_DummyRerankTokenizer(),
        _model=_DummyRerankModel(),
    )
    res = run_experiment(
        bundle=bundle,
        config=cfg,
        store=store,
        run_id="run_rr_1",
        cache_dir=tmp_path / "cache",
        _embedder=_DummyEmbedder(),
        _reranker=rr,
    )
    assert res["status"] == "completed"
    assert res["aggregate_metrics"]["mrr"] == 1.0
    assert res["resource_info"]["reranker_revision"] == "rerank_rev_1"
    qres = store.get_query_result("run_rr_1", "q1")
    assert qres is not None
    assert "pre_rerank_ids" in qres["details"]
    assert "rrf_components" in qres["details"]
