from __future__ import annotations

import re

from ragbench.domain.models import Chunk, Document

# Split on sentence-ending punctuation (. ! ?) followed by whitespace and a likely sentence start,
# while avoiding splits on common abbreviations or decimal numbers.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bProf\.)(?<!\bFig\.)(?<!\bvs\.)(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)"
    r"(?<!\d\.)(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using a lightweight regex heuristic.

    Limitations:
    - Does not require external NLP models (NLTK/spaCy), so uncommon abbreviations
      ending in a period followed by a capitalized word may still split.
    - Lowercase sentence starts after punctuation are not split.
    """
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def sentence_chunk_documents(
    documents: list[Document],
    chunk_size: int = 256,
    overlap_sentences: int = 1,
    include_title: bool = True,
) -> list[Chunk]:
    """Group complete sentences into chunks up to `chunk_size` words with sentence overlap."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if overlap_sentences < 0:
        raise ValueError(f"overlap_sentences must be >= 0, got {overlap_sentences}.")

    chunks: list[Chunk] = []

    for doc in documents:
        full_text = f"{doc.title}. {doc.text}".strip() if (include_title and doc.title.strip()) else doc.text.strip()
        if not full_text:
            continue

        raw_sentences = split_sentences(full_text)
        if not raw_sentences:
            continue

        sentences: list[str] = []
        for s in raw_sentences:
            sentences.extend(_split_long_sentence(s, chunk_size))

        seen_texts: set[str] = set()
        chunk_idx = 0
        i = 0
        n = len(sentences)

        while i < n:
            current: list[str] = []
            current_words = 0
            j = i
            while j < n:
                s_words = len(sentences[j].split())
                if current and current_words + s_words > chunk_size:
                    break
                current.append(sentences[j])
                current_words += s_words
                j += 1

            chunk_text = " ".join(current).strip()
            if chunk_text and chunk_text not in seen_texts:
                seen_texts.add(chunk_text)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.document_id}::sent_{chunk_idx:04d}",
                        document_id=doc.document_id,
                        text=chunk_text,
                        chunk_index=chunk_idx,
                        metadata={
                            "source": doc.source,
                            "title": doc.title,
                            "strategy": "sentence",
                            "sentence_count": len(current),
                        },
                    )
                )
                chunk_idx += 1

            if j >= n:
                break
            # Advance while keeping up to `overlap_sentences` trailing sentences, guaranteeing progress.
            next_i = max(i + 1, j - overlap_sentences)
            i = next_i

    return chunks
