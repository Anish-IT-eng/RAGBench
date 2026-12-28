import pytest

from ragbench.evaluation.metrics import (
    mean_recall_at_k,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_hand_calculated():
    # 2 relevant docs: d2, d5. Retrieved top-3: [d1, d2, d3] -> 1/2 = 0.5
    assert recall_at_k(["d1", "d2", "d3", "d5"], {"d2", "d5"}, k=3) == pytest.approx(0.5)
    # At k=4 -> 2/2 = 1.0
    assert recall_at_k(["d1", "d2", "d3", "d5"], {"d2", "d5"}, k=4) == pytest.approx(1.0)


def test_recall_at_k_edge_cases():
    # No relevant docs
    assert recall_at_k(["d1", "d2"], set(), k=5) == 0.0
    # Short retrieval list (k > len(retrieved))
    assert recall_at_k(["d1"], {"d1", "d2"}, k=10) == pytest.approx(0.5)
    # Duplicate retrieved IDs must not double-count
    assert recall_at_k(["d1", "d1", "d2"], {"d1", "d2"}, k=2) == pytest.approx(1.0)
    assert recall_at_k(["d1", "d1", "d3"], {"d1", "d2"}, k=2) == pytest.approx(0.5)


def test_reciprocal_rank_hand_calculated():
    assert reciprocal_rank(["d1", "d2", "d3"], {"d2", "d3"}) == pytest.approx(0.5)
    assert reciprocal_rank(["d1", "d2", "d3"], {"d3"}) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(["d1", "d2"], {"d9"}) == 0.0
    assert reciprocal_rank(["d1", "d2"], set()) == 0.0
    assert reciprocal_rank(["d1", "d2", "d3"], {"d3"}, k=2) == 0.0


def test_mean_aggregations():
    # Query 1: RR = 1.0, Query 2: RR = 0.5, Query 3: RR = 0.0 -> MRR = 0.5
    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert mean_recall_at_k([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert mean_reciprocal_rank([]) == 0.0
    assert mean_recall_at_k([]) == 0.0
