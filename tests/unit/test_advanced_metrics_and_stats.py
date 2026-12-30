import pytest

from ragbench.domain.models import DatasetBundle, Document, PipelineConfig, Query, RelevanceJudgment
from ragbench.evaluation.metrics import (
    average_precision_at_k,
    compute_throughput_qps,
    hit_rate_at_k,
    mean_average_precision_at_k,
    mean_hit_rate_at_k,
)
from ragbench.evaluation.stats import (
    bootstrap_confidence_interval,
    paired_comparison,
    summarize_distribution,
)
from ragbench.reporting.manifest import build_reproducibility_manifest


def test_hit_rate_and_map_hand_calculated():
    # Relevant: {d1, d3}. Retrieved: [d2, d1, d4, d3]
    # Hit@1 = 0, Hit@2 = 1
    assert hit_rate_at_k(["d2", "d1", "d4", "d3"], {"d1", "d3"}, k=1) == 0.0
    assert hit_rate_at_k(["d2", "d1", "d4", "d3"], {"d1", "d3"}, k=2) == 1.0
    assert hit_rate_at_k([], {"d1"}, k=5) == 0.0
    assert hit_rate_at_k(["d1"], set(), k=5) == 0.0

    # AP@4: hits at rank 2 (1/2 = 0.5) and rank 4 (2/4 = 0.5) -> (0.5 + 0.5) / min(2, 4) = 0.5
    assert average_precision_at_k(["d2", "d1", "d4", "d3"], {"d1", "d3"}, k=4) == pytest.approx(0.5)
    # Duplicate IDs deduplicated
    assert average_precision_at_k(["d1", "d1", "d3"], {"d1", "d3"}, k=3) == pytest.approx(1.0)
    assert mean_hit_rate_at_k([1.0, 0.0]) == 0.5
    assert mean_average_precision_at_k([1.0, 0.5]) == 0.75
    assert compute_throughput_qps([50.0, 50.0]) == pytest.approx(20.0)


def test_distribution_bootstrap_and_paired_comparison():
    vals = [0.0, 1.0, 1.0, 0.5, 1.0]
    summary = summarize_distribution(vals)
    assert summary["n"] == 5
    assert summary["mean"] == pytest.approx(0.7)

    mean, low, high = bootstrap_confidence_interval(vals, seed=42)
    assert low <= mean <= high

    a = [0.0, 0.5, 0.0, 0.5, 0.0, 0.0]
    b = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    comp = paired_comparison(a, b, n_resamples=500, seed=42)
    assert comp["mean_diff"] > 0.0
    assert comp["wins_b"] == 6
    assert comp["p_value"] < 0.05


def test_reproducibility_manifest_fields():
    bundle = DatasetBundle(
        dataset_id="ds1",
        name="Test",
        version="1.0",
        split="test",
        fingerprint="fp_abc",
        granularity="document",
        documents=[Document("d1", "T", "Text", "u")],
        queries=[Query("q1", "Q?")],
        qrels=[RelevanceJudgment("q1", "d1", 1.0)],
    )
    cfg = PipelineConfig(retriever_type="bm25", top_k=10, seed=42)
    manifest = build_reproducibility_manifest(bundle, cfg, run_id="r1", software_version="1.1.0")
    assert manifest["manifest_version"] == "1.1"
    assert manifest["dataset"]["fingerprint"] == "fp_abc"
    assert manifest["software"]["ragbench"] == "1.1.0"
    assert manifest["seed"] == 42
