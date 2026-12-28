from __future__ import annotations

from ragbench.domain.models import Chunk, Document


def fixed_chunk_documents(
    documents: list[Document],
    chunk_size: int = 256,
    chunk_overlap: int = 32,
    unit: str = "words",
    include_title: bool = True,
) -> list[Chunk]:
    """Split documents into fixed-size overlapping chunks with stable IDs."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size, got {chunk_overlap} (size={chunk_size})."
        )
    if unit not in ("words", "chars"):
        raise ValueError(f"Unsupported chunking unit '{unit}'; expected 'words' or 'chars'.")

    step = chunk_size - chunk_overlap
    chunks: list[Chunk] = []

    for doc in documents:
        full_text = f"{doc.title}\n{doc.text}".strip() if (include_title and doc.title.strip()) else doc.text.strip()
        if not full_text:
            continue

        if unit == "words":
            tokens = full_text.split()
            if not tokens:
                continue
            spans: list[str] = []
            for start in range(0, len(tokens), step):
                window = tokens[start : start + chunk_size]
                if not window:
                    break
                spans.append(" ".join(window))
                if start + chunk_size >= len(tokens):
                    break
        else:
            spans = []
            for start in range(0, len(full_text), step):
                window = full_text[start : start + chunk_size].strip()
                if window:
                    spans.append(window)
                if start + chunk_size >= len(full_text):
                    break

        seen_texts: set[str] = set()
        chunk_idx = 0
        for span in spans:
            if not span or span in seen_texts:
                continue
            seen_texts.add(span)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.document_id}::chunk_{chunk_idx:04d}",
                    document_id=doc.document_id,
                    text=span,
                    chunk_index=chunk_idx,
                    metadata={"source": doc.source, "unit": unit},
                )
            )
            chunk_idx += 1

    return chunks
