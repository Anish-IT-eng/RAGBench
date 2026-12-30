from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ragbench.caching.cache import EmbeddingCache
from ragbench.domain.models import (
    DatasetBundle,
    Document,
    ExperimentRun,
    PipelineConfig,
    Query,
    RelevanceJudgment,
)
from ragbench.embeddings.local import LocalTransformerEmbedder
from ragbench.experiments.runner import run_experiment
from ragbench.retrieval.reranker import LocalCrossEncoderReranker
from ragbench.storage.sqlite import SQLiteStore


class _PassageEmbedder:
    model_id = "mock-passage"
    model_revision = "rev_p1"
    embedding_dim = 2

    def encode(self, texts, batch_size=32):
        vecs = []
        for t in texts:
            low = t.lower()
            if "platelet" in low:
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return np.array(vecs, dtype=np.float32)


class _PassageRerankTok:
    def __call__(self, pairs, padding=True, truncation=True, max_length=256, return_tensors="pt"):
        ids = [[1 if "platelet" in doc.lower() else 0] for _, doc in pairs]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


class _PassageRerankModel:
    config = SimpleNamespace(_commit_hash="rr_p1")

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids):
        logits = torch.where(input_ids == 1, torch.tensor(4.0), torch.tensor(-4.0))
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("retriever,rerank", [("bm25", False), ("dense", False), ("hybrid", False), ("hybrid", True)])
def test_passage_level_retrieval_all_strategies(tmp_path: Path, retriever: str, rerank: bool):
    # Document has 2 chunks; gold qrel points to chunk_0001 specifically
    bundle = DatasetBundle(
        dataset_id="passage_ds",
        name="Passage",
        version="1.0",
        split="test",
        fingerprint="fp_pass",
        granularity="passage",
        documents=[
            Document(
                "d1",
                "",
                "alpha beta gamma delta epsilon. zeta eta theta iota kappa. platelet aggregation inhibited by aspirin.",
                "unit",
            )
        ],
        queries=[Query("q1", "platelet aggregation")],
        qrels=[RelevanceJudgment("q1", "d1::chunk_0002", 1.0)],
    )
    store = SQLiteStore(tmp_path / "pass.db")
    cfg = PipelineConfig(
        chunking_method="fixed",
        chunk_size=5,
        chunk_overlap=0,
        retriever_type=retriever,
        top_k=2,
        embedding_model="mock-passage" if retriever in ("dense", "hybrid") else None,
        reranker_enabled=rerank,
        reranker_model="mock-rr" if rerank else None,
        rerank_candidates=2,
        bm25_candidates=2,
        dense_candidates=2,
    )
    rr = (
        LocalCrossEncoderReranker(
            model_id="mock-rr",
            _tokenizer=_PassageRerankTok(),
            _model=_PassageRerankModel(),
        )
        if rerank
        else None
    )
    res = run_experiment(
        bundle=bundle,
        config=cfg,
        store=store,
        cache_dir=tmp_path / "cache",
        _embedder=_PassageEmbedder(),
        _reranker=rr,
    )
    assert res["status"] == "completed"
    assert res["aggregate_metrics"]["recall_at_2"] == 1.0
    assert res["aggregate_metrics"]["mrr"] == 1.0


def test_embedder_revision_resolution_and_offline_fallback(monkeypatch):
    class _Tok:
        pass

    class _ModelNoHash:
        config = SimpleNamespace(hidden_size=4)

        def to(self, d):
            return self

        def eval(self):
            return self

    # When _model is injected, stays "unknown" without network
    emb = LocalTransformerEmbedder("m", _tokenizer=_Tok(), _model=_ModelNoHash())
    assert emb.model_revision == "unknown"

    # Simulate from_pretrained with missing _commit_hash -> HfApi fallback
    import transformers
    import huggingface_hub

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda m: _Tok())
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda m: _ModelNoHash())

    class _FakeApi:
        def model_info(self, m):
            return SimpleNamespace(sha="abc123sha")

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    emb_online = LocalTransformerEmbedder("fake/model")
    assert emb_online.model_revision == "abc123sha"

    # Simulate offline error -> safe fallback to "unknown"
    class _FailApi:
        def model_info(self, m):
            raise ConnectionError("Offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", _FailApi)
    emb_offline = LocalTransformerEmbedder("fake/model")
    assert emb_offline.model_revision == "unknown"


def test_cache_concurrency_and_corruption_handling(tmp_path: Path):
    cache = EmbeddingCache(tmp_path / "cache")
    arr = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    def _write(i: int):
        cache.save("shared_key", arr, metadata={"worker": i})
        return cache.load("shared_key", expected_rows=2)

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_write, range(8)))

    for loaded in results:
        assert loaded is not None
        assert np.allclose(loaded, arr)

    # Corrupted metadata -> returns None safely
    _, meta_path = cache._paths("shared_key")
    meta_path.write_text("{corrupt json", encoding="utf-8")
    assert cache.load("shared_key") is None


def test_sqlite_concurrency_and_stale_run_recovery(tmp_path: Path):
    store = SQLiteStore(tmp_path / "conc.db")
    bundle = DatasetBundle(
        dataset_id="ds_conc",
        name="Conc",
        version="1.0",
        split="test",
        fingerprint="fp_c",
        granularity="document",
        documents=[Document("d1", "T", "Body", "u")],
        queries=[Query("q1", "Q?")],
        qrels=[RelevanceJudgment("q1", "d1", 1.0)],
    )
    store.upsert_dataset(bundle)

    def _worker(i: int):
        rid = f"run_w_{i}"
        store.create_experiment(
            ExperimentRun(
                run_id=rid,
                dataset_id="ds_conc",
                configuration=PipelineConfig(),
                seed=42,
                software_version="1.1.0",
                model_revision=None,
                status="running",
                started_at="2026-12-27T00:00:00Z",
            )
        )
        if i % 2 == 0:
            store.complete_experiment(
                run_id=rid,
                status="completed",
                completed_at="2026-12-27T00:00:01Z",
                aggregate_metrics={"mrr": 1.0},
            )
        return len(store.list_experiments())

    with ThreadPoolExecutor(max_workers=4) as ex:
        counts = list(ex.map(_worker, range(6)))
    assert max(counts) == 6

    # Odd runs remain "running" -> mark_stale_running_as_failed marks only those 3
    recovered = store.mark_stale_running_as_failed()
    assert recovered == 3
    assert store.get_experiment("run_w_0")["status"] == "completed"
    assert store.get_experiment("run_w_1")["status"] == "failed"
