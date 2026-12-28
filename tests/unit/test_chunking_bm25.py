import pytest

from ragbench.chunking.fixed import fixed_chunk_documents
from ragbench.domain.models import Document
from ragbench.retrieval.bm25 import BM25Retriever


def test_fixed_chunking_words_and_stable_ids():
    docs = [
        Document("d1", "Title", "one two three four five six", "unit"),
        Document("d2", "", "alpha beta", "unit"),
    ]
    chunks = fixed_chunk_documents(docs, chunk_size=4, chunk_overlap=1, unit="words", include_title=True)
    assert [c.chunk_id for c in chunks] == [
        "d1::chunk_0000",
        "d1::chunk_0001",
        "d2::chunk_0000",
    ]
    assert chunks[0].text == "Title one two three"
    assert chunks[1].text == "three four five six"
    assert chunks[2].text == "alpha beta"


def test_fixed_chunking_validation():
    docs = [Document("d1", "T", "hello world", "unit")]
    with pytest.raises(ValueError, match="chunk_overlap"):
        fixed_chunk_documents(docs, chunk_size=4, chunk_overlap=4)
    with pytest.raises(ValueError, match="chunk_size"):
        fixed_chunk_documents(docs, chunk_size=0, chunk_overlap=0)


def test_bm25_retrieves_relevant_document_first():
    docs = [
        Document("d1", "Aspirin", "Aspirin reduces platelet aggregation and cardiovascular risk.", "unit"),
        Document("d2", "Photosynthesis", "Chloroplasts convert sunlight into chemical energy.", "unit"),
        Document("d3", "Sort", "Quicksort is a divide and conquer sorting algorithm.", "unit"),
    ]
    chunks = fixed_chunk_documents(docs, chunk_size=50, chunk_overlap=0)
    retriever = BM25Retriever(chunks)

    doc_ids, scores = retriever.retrieve_documents("platelet aggregation cardiovascular", top_k=2)
    assert len(doc_ids) == 2
    assert doc_ids[0] == "d1"
    assert scores[0] >= scores[1]
