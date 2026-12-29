import pytest

from ragbench.chunking.sentence import sentence_chunk_documents, split_sentences
from ragbench.domain.models import Document


def test_split_sentences_handles_punctuation_and_decimals():
    text = "Dr. Smith measured 3.14 mg. Did it work? Yes! Another test."
    sents = split_sentences(text)
    assert sents == [
        "Dr. Smith measured 3.14 mg.",
        "Did it work?",
        "Yes!",
        "Another test.",
    ]


def test_sentence_chunking_empty_text():
    docs = [Document("d_empty", "", "   ", "unit")]
    assert sentence_chunk_documents(docs) == []


def test_sentence_chunking_overlap_and_deterministic_ids():
    doc = Document(
        "d1",
        "Study",
        "First sentence here. Second sentence here. Third sentence here. Fourth sentence here.",
        "unit",
    )
    chunks_a = sentence_chunk_documents([doc], chunk_size=8, overlap_sentences=1, include_title=False)
    chunks_b = sentence_chunk_documents([doc], chunk_size=8, overlap_sentences=1, include_title=False)

    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert chunks_a[0].chunk_id == "d1::sent_0000"
    assert chunks_a[0].text == "First sentence here. Second sentence here."
    assert chunks_a[1].text == "Second sentence here. Third sentence here."
    assert chunks_a[0].metadata["source"] == "unit"
    assert chunks_a[0].metadata["title"] == "Study"


def test_sentence_chunking_unusually_long_sentence():
    long_sent = " ".join(f"w{i}" for i in range(15)) + "."
    doc = Document("d2", "", long_sent, "unit")
    chunks = sentence_chunk_documents([doc], chunk_size=6, overlap_sentences=0, include_title=False)
    assert len(chunks) == 3
    assert len(chunks[0].text.split()) == 6
    assert len(chunks[1].text.split()) == 6
    assert len(chunks[2].text.split()) == 3


def test_sentence_chunking_validation():
    doc = Document("d1", "T", "Hello world.", "unit")
    with pytest.raises(ValueError, match="chunk_size"):
        sentence_chunk_documents([doc], chunk_size=0)
    with pytest.raises(ValueError, match="overlap_sentences"):
        sentence_chunk_documents([doc], chunk_size=10, overlap_sentences=-1)
