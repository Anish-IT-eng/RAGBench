import numpy as np
import pytest

from ragbench.chunking.fixed import fixed_chunk_documents
from ragbench.domain.models import Document
from ragbench.retrieval.bm25 import BM25Retriever
from ragbench.retrieval.dense import DenseRetriever
from ragbench.retrieval.hybrid import HybridRRFRetriever, reciprocal_rank_fusion


def test_rrf_hand_calculated_and_tie_breaking():
    bm25 = [("d1", 10.0), ("d2", 5.0)]
    dense = [("d2", 0.9), ("d3", 0.8)]
    # rrf_k = 60:
    # d2: 1/62 + 1/61
    # d1: 1/61
    # d3: 1/62
    results = reciprocal_rank_fusion(bm25, dense, rrf_k=60, top_k=3)
    assert [r.item_id for r in results] == ["d2", "d1", "d3"]
    assert results[0].final_rank == 1
    assert results[0].bm25_rank == 2
    assert results[0].bm25_score == 5.0
    assert results[0].dense_rank == 1
    assert results[0].dense_score == pytest.approx(0.9)
    assert results[0].rrf_score == pytest.approx(1.0 / 62.0 + 1.0 / 61.0)
    assert results[1].dense_rank is None
    assert results[2].bm25_rank is None


def test_hybrid_retriever_end_to_end():
    docs = [
        Document("d1", "A", "platelet aggregation aspirin", "u"),
        Document("d2", "B", "photosynthesis chloroplast light", "u"),
    ]
    chunks = fixed_chunk_documents(docs, chunk_size=50, chunk_overlap=0)
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(
        chunks,
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    hybrid = HybridRRFRetriever(bm25, dense, rrf_k=60, bm25_candidates=2, dense_candidates=2)
    hits = hybrid.retrieve_documents("aspirin platelet", np.array([1.0, 0.0], dtype=np.float32), top_k=2)
    assert hits[0].item_id == "d1"
    assert hits[0].bm25_rank == 1
    assert hits[0].dense_rank == 1
