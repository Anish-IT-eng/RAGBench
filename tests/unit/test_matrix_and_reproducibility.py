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
from ragbench.domain.validation import validate_pipeline_config
from ragbench.experiments.matrix import build_12_config_matrix
from ragbench.experiments.runner import run_experiment
from ragbench.storage.sqlite import SQLiteStore


class _ReproEmbedder:
    model_id = "mock-repro"
    model_revision = "rev_repro_1"
    embedding_dim = 2

    def encode(self, texts, batch_size=32):
        vecs = []
        for t in texts:
            low = t.lower()
            if "contract" in low or "consent" in low:
                vecs.append([1.0, 0.0])
            elif "sort" in low:
                vecs.append([0.0, 1.0])
            else:
                vecs.append([0.70710677, 0.70710677])
        return np.array(vecs, dtype=np.float32)


def _repro_bundle() -> DatasetBundle:
    return DatasetBundle(
        dataset_id="repro_ds",
        name="Repro",
        version="1.0",
        split="test",
        fingerprint="fp_repro",
        granularity="document",
        documents=[
            Document("d1", "Contract", "All agreements are contracts if made by free consent.", "unit"),
            Document("d2", "Sort", "Quicksort sorts lists in place.", "unit"),
        ],
        queries=[Query("q1", "When are agreements contracts?")],
        qrels=[RelevanceJudgment("q1", "d1", 1.0)],
    )


def test_12_config_matrix_valid_and_unique():
    matrix = build_12_config_matrix()
    assert len(matrix) == 12
    assert [m.exp_id for m in matrix] == [f"E{i:02d}" for i in range(1, 13)]
    for m in matrix:
        validate_pipeline_config(m.config)


@pytest.mark.parametrize("retriever", ["bm25", "dense", "hybrid"])
def test_repeated_run_reproducibility(tmp_path: Path, retriever: str):
    bundle = _repro_bundle()
    store = SQLiteStore(tmp_path / "repro.db")
    cfg = PipelineConfig(
        chunking_method="fixed",
        chunk_size=50,
        chunk_overlap=0,
        retriever_type=retriever,
        top_k=2,
        embedding_model="mock-repro" if retriever in ("dense", "hybrid") else None,
        seed=42,
        bm25_candidates=2,
        dense_candidates=2,
    )
    r1 = run_experiment(bundle, cfg, store, run_id=f"{retriever}_1", cache_dir=tmp_path / "cache", _embedder=_ReproEmbedder())
    r2 = run_experiment(bundle, cfg, store, run_id=f"{retriever}_2", cache_dir=tmp_path / "cache", _embedder=_ReproEmbedder())

    assert r1["aggregate_metrics"]["recall_at_2"] == r2["aggregate_metrics"]["recall_at_2"]
    assert r1["aggregate_metrics"]["mrr"] == r2["aggregate_metrics"]["mrr"]
    assert r1["aggregate_metrics"]["ndcg_at_2"] == r2["aggregate_metrics"]["ndcg_at_2"]

    q1 = store.get_query_result(f"{retriever}_1", "q1")
    q2 = store.get_query_result(f"{retriever}_2", "q1")
    assert q1 is not None and q2 is not None
    assert q1["retrieved_ids"] == q2["retrieved_ids"]
