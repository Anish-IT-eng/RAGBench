import math

import pytest

from ragbench.evaluation.metrics import (
    dcg_at_k,
    idcg_at_k,
    mean_ndcg_at_k,
    mean_precision_at_k,
    mean_recall_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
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
    assert mean_precision_at_k([0.5, 0.25]) == pytest.approx(0.375)
    assert mean_ndcg_at_k([1.0, 0.5]) == pytest.approx(0.75)
    assert mean_reciprocal_rank([]) == 0.0
    assert mean_recall_at_k([]) == 0.0
    assert mean_precision_at_k([]) == 0.0
    assert mean_ndcg_at_k([]) == 0.0


def test_precision_at_k_hand_calculated():
    # Top-4 has 2 relevant -> 2/4 = 0.5
    assert precision_at_k(["d1", "d2", "d3", "d4"], {"d2", "d4", "d5"}, k=4) == pytest.approx(0.5)
    # Short retrieval list: 1 hit in 2 retrieved, k=5 -> 1/5 = 0.2
    assert precision_at_k(["d1", "d2"], {"d2"}, k=5) == pytest.approx(0.2)
    # Duplicate IDs cannot inflate precision
    assert precision_at_k(["d1", "d1", "d3"], {"d1"}, k=2) == pytest.approx(0.5)
    # Empty rankings or no relevant docs
    assert precision_at_k([], {"d1"}, k=5) == 0.0
    assert precision_at_k(["d1"], set(), k=5) == 0.0


def test_ndcg_graded_hand_calculated():
    qrels = {"d1": 3.0, "d2": 2.0, "d3": 1.0}
    # Ideal order at k=3: d1 (3), d2 (2), d3 (1)
    expected_idcg = (
        (2**3 - 1) / math.log2(2)
        + (2**2 - 1) / math.log2(3)
        + (2**1 - 1) / math.log2(4)
    )
    assert idcg_at_k(qrels, k=3) == pytest.approx(expected_idcg)

    # Retrieved order: [d3 (1), d1 (3), d4 (0)] at k=3
    expected_dcg = (2**1 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3)
    assert dcg_at_k(["d3", "d1", "d4"], qrels, k=3) == pytest.approx(expected_dcg)
    assert ndcg_at_k(["d3", "d1", "d4"], qrels, k=3) == pytest.approx(expected_dcg / expected_idcg)

    # Ideal ranking achieves 1.0
    assert ndcg_at_k(["d1", "d2", "d3"], qrels, k=3) == pytest.approx(1.0)
    # Empty/missing/duplicates
    assert ndcg_at_k([], qrels, k=3) == 0.0
    assert ndcg_at_k(["d1"], {}, k=3) == 0.0
    # Duplicate retrieved IDs at k=2 should only score d1 once, normalized by IDCG@2
    expected_idcg_k2 = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    assert ndcg_at_k(["d1", "d1"], qrels, k=2) == pytest.approx(((2**3 - 1) / math.log2(2)) / expected_idcg_k2)
