from pathlib import Path

import numpy as np
import pytest

from ragbench.domain.models import (
    DatasetBundle,
    Document,
    PipelineConfig,
    Query,
    RelevanceJudgment,
)
from ragbench.experiments.runner import run_experiment
from ragbench.storage.sqlite import SQLiteStore


class _DeterministicMockEmbedder:
    model_id = "mock-minilm"
    model_revision = "rev_mock_1"
    embedding_dim = 2

    def encode(self, texts, batch_size=32):
        vecs = []
        for t in texts:
            low = t.lower()
            if "platelet" in low or "aspirin" in low:
                vecs.append([1.0, 0.0])
            elif "glucose" in low or "insulin" in low:
                vecs.append([0.0, 1.0])
            else:
                vecs.append([0.70710677, 0.70710677])
        return np.array(vecs, dtype=np.float32)


def _make_bundle() -> DatasetBundle:
    return DatasetBundle(
        dataset_id="unified_ds",
        name="Unified",
        version="1.0",
        split="test",
        fingerprint="fp_unified",
        granularity="document",
        documents=[
            Document("d1", "Aspirin", "# Intro\nAspirin inhibits platelet aggregation.", "unit"),
            Document("d2", "Insulin", "# Intro\nInsulin regulates blood glucose.", "unit"),
            Document("d3", "Sort", "# Intro\nMerge sort runs in O(n log n).", "unit"),
        ],
        queries=[
            Query("q1", "What inhibits platelet aggregation?"),
            Query("q2", "What regulates blood glucose?"),
        ],
        qrels=[
            RelevanceJudgment("q1", "d1", 1.0),
            RelevanceJudgment("q2", "d2", 1.0),
        ],
    )


@pytest.mark.parametrize("chunking", ["fixed", "sentence", "section"])
@pytest.mark.parametrize("retriever", ["bm25", "dense", "hybrid"])
def test_unified_runner_all_combinations(tmp_path: Path, chunking: str, retriever: str):
    store = SQLiteStore(tmp_path / "unified.db")
    bundle = _make_bundle()
    cfg = PipelineConfig(
        chunking_method=chunking,
        chunk_size=50,
        chunk_overlap=1 if chunking == "sentence" else 5,
        retriever_type=retriever,
        top_k=2,
        embedding_model="mock-minilm" if retriever in ("dense", "hybrid") else None,
        bm25_candidates=3,
        dense_candidates=3,
    )
    res = run_experiment(
        bundle=bundle,
        config=cfg,
        store=store,
        cache_dir=tmp_path / "cache",
        _embedder=_DeterministicMockEmbedder(),
    )
    assert res["status"] == "completed"
    agg = res["aggregate_metrics"]
    assert agg["recall_at_2"] == 1.0
    assert agg["mrr"] == 1.0
    assert agg["ndcg_at_2"] == 1.0
    assert agg["precision_at_2"] == 0.5

    if retriever == "hybrid":
        qres = store.get_query_result(res["run_id"], "q1")
        assert qres is not None
        assert len(qres["details"]["rrf_components"]) > 0


def test_unified_runner_reuses_embedding_cache(tmp_path: Path):
    store = SQLiteStore(tmp_path / "cache_test.db")
    bundle = _make_bundle()
    cache_dir = tmp_path / "cache"
    cfg = PipelineConfig(
        chunking_method="fixed",
        chunk_size=50,
        chunk_overlap=0,
        retriever_type="dense",
        top_k=2,
        embedding_model="mock-minilm",
    )
    r1 = run_experiment(bundle, cfg, store, cache_dir=cache_dir, _embedder=_DeterministicMockEmbedder())
    assert r1["resource_info"]["embedding_cache_hit"] is False

    r2 = run_experiment(bundle, cfg, store, cache_dir=cache_dir, _embedder=_DeterministicMockEmbedder())
    assert r2["resource_info"]["embedding_cache_hit"] is True
