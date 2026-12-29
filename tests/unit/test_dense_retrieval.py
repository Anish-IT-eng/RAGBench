import numpy as np
import pytest

from ragbench.domain.models import Chunk
from ragbench.retrieval.dense import DenseRetriever


def test_dense_retriever_ranking_and_doc_dedup():
    chunks = [
        Chunk("d1::c0", "d1", "doc1 chunk0", 0),
        Chunk("d1::c1", "d1", "doc1 chunk1", 1),
        Chunk("d2::c0", "d2", "doc2 chunk0", 0),
        Chunk("d3::c0", "d3", "doc3 chunk0", 0),
    ]
    # Normalized 2D embeddings
    emb = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    retriever = DenseRetriever(chunks, emb)
    assert retriever.index_size_bytes == 4 * 2 * 4

    q = np.array([1.0, 0.0], dtype=np.float32)
    doc_ids, scores = retriever.retrieve_documents(q, top_k=3)
    assert doc_ids == ["d1", "d2", "d3"]
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(-1.0)


def test_dense_retriever_validation():
    chunks = [Chunk("d1::c0", "d1", "text", 0)]
    with pytest.raises(ValueError, match="empty chunks"):
        DenseRetriever([], np.empty((0, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="does not match"):
        DenseRetriever(chunks, np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="NaN"):
        DenseRetriever(chunks, np.array([[np.nan, 0.0]], dtype=np.float32))

    retriever = DenseRetriever(chunks, np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="dim"):
        retriever.retrieve_documents(np.array([1.0, 0.0, 0.0], dtype=np.float32))
