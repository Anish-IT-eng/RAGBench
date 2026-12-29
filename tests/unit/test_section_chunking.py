from ragbench.chunking.section import section_chunk_documents
from ragbench.domain.models import Document


def test_section_chunking_nested_headings_and_metadata():
    text = (
        "# Chapter 1\n"
        "Introductory paragraph.\n"
        "## Methods\n"
        "We measured retrieval recall.\n"
        "## Results\n"
        "Recall improved.\n"
    )
    doc = Document("d1", "Paper", text, "unit")
    chunks = section_chunk_documents([doc], chunk_size=100, chunk_overlap=10)

    assert [c.chunk_id for c in chunks] == ["d1::sec_0000", "d1::sec_0001", "d1::sec_0002"]
    assert chunks[0].section == "Chapter 1"
    assert chunks[0].metadata["heading_path"] == ["Chapter 1"]
    assert chunks[1].section == "Chapter 1 > Methods"
    assert chunks[1].metadata["heading_path"] == ["Chapter 1", "Methods"]
    assert chunks[2].section == "Chapter 1 > Results"
    assert chunks[2].metadata["fallback_no_headings"] is False


def test_section_chunking_skips_empty_sections():
    text = (
        "# Empty Top Section\n"
        "## Non-Empty Sub\n"
        "Actual content here.\n"
        "## Empty Trailing\n"
    )
    doc = Document("d2", "Doc", text, "unit")
    chunks = section_chunk_documents([doc], chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].section == "Empty Top Section > Non-Empty Sub"
    assert "Actual content here." in chunks[0].text


def test_section_chunking_missing_headings_fallback():
    doc = Document("d3", "Plain Title", "Just plain prose without headings.", "unit")
    chunks = section_chunk_documents([doc], chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].section == "Plain Title"
    assert chunks[0].metadata["fallback_no_headings"] is True
    assert chunks[0].metadata["heading_path"] == []


def test_section_chunking_legal_headings():
    text = (
        "CHAPTER II\n"
        "OF CONTRACTS\n"
        "Section 10. What agreements are contracts.\n"
        "All agreements are contracts if made by free consent.\n"
    )
    doc = Document("act1", "Contract Act", text, "indiacode")
    chunks = section_chunk_documents([doc], chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 2
    assert chunks[0].section == "CHAPTER II"
    assert chunks[1].section == "CHAPTER II > Section 10. What agreements are contracts."
