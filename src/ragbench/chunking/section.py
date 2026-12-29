from __future__ import annotations

import re

from ragbench.chunking.sentence import split_sentences
from ragbench.domain.models import Chunk, Document

# Markdown headings (# .. ######)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Legal / structured headings: "Section 10. Title", "CHAPTER II", "ARTICLE 1", "1.2.3 Heading"
_STRUCT_HEADING_RE = re.compile(
    r"^(?:"
    r"(?P<chapter>(?:CHAPTER|PART|ARTICLE)\s+[IVXLCDM0-9]+(?:\s*[-.:]\s*.+)?)"
    r"|(?P<section>Section\s+\d+[A-Za-z]?(?:\.\s*.+)?)"
    r"|(?P<numbered>\d+(?:\.\d+)+\s+[A-Z][^\n]{1,80})"
    r")$"
)


def _detect_heading(line: str) -> tuple[int, str] | None:
    """Return (level, heading_text) if line is a recognized heading, else None."""
    stripped = line.strip()
    if not stripped:
        return None

    md = _MD_HEADING_RE.match(stripped)
    if md:
        return len(md.group(1)), md.group(2).strip()

    st = _STRUCT_HEADING_RE.match(stripped)
    if st:
        if st.group("chapter"):
            return 1, st.group("chapter").strip()
        if st.group("section"):
            return 2, st.group("section").strip()
        if st.group("numbered"):
            prefix = stripped.split()[0]
            level = min(6, prefix.count(".") + 1)
            return level, stripped
    return None


def _split_section_body(body: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single section body into chunks <= chunk_size words without crossing sections."""
    words = body.split()
    if len(words) <= chunk_size:
        return [body.strip()] if body.strip() else []

    sentences = split_sentences(body)
    if not sentences:
        return []

    spans: list[str] = []
    i = 0
    n = len(sentences)
    while i < n:
        cur: list[str] = []
        cur_words = 0
        j = i
        while j < n:
            s = sentences[j]
            s_words = len(s.split())
            if s_words > chunk_size:
                if cur:
                    break
                # Single sentence exceeds chunk_size: fall back to word windows
                s_toks = s.split()
                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, len(s_toks), step):
                    spans.append(" ".join(s_toks[start : start + chunk_size]))
                    if start + chunk_size >= len(s_toks):
                        break
                j += 1
                break
            if cur and cur_words + s_words > chunk_size:
                break
            cur.append(s)
            cur_words += s_words
            j += 1

        if cur:
            spans.append(" ".join(cur))
        if j >= n:
            break
        i = max(i + 1, j - (1 if chunk_overlap > 0 else 0))

    return [s for s in spans if s.strip()]


def section_chunk_documents(
    documents: list[Document],
    chunk_size: int = 256,
    chunk_overlap: int = 32,
    include_title: bool = True,
) -> list[Chunk]:
    """Split documents along detected section boundaries without merging unrelated sections.

    Fallback for documents without detectable headings:
    Treats the entire document as a single section (using `doc.title` if present, else None)
    and splits by sentence/word windows only if it exceeds `chunk_size` words.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size, got {chunk_overlap}."
        )

    chunks: list[Chunk] = []

    for doc in documents:
        if not doc.text or not doc.text.strip():
            continue

        lines = doc.text.splitlines()
        heading_stack: list[tuple[int, str]] = []
        sections: list[tuple[list[str], str]] = []
        current_lines: list[str] = []
        saw_any_heading = False

        def _flush() -> None:
            body = "\n".join(current_lines).strip()
            if body:
                path = [h for _, h in heading_stack]
                sections.append((path, body))

        for line in lines:
            detected = _detect_heading(line)
            if detected is not None:
                saw_any_heading = True
                _flush()
                current_lines = []
                level, title = detected
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            else:
                current_lines.append(line)

        _flush()

        # Fallback when no headings were detected: single section
        if not saw_any_heading and not sections and doc.text.strip():
            sections = [([], doc.text.strip())]

        seen_texts: set[str] = set()
        chunk_idx = 0

        for heading_path, body in sections:
            section_label = " > ".join(heading_path) if heading_path else (doc.title.strip() or None)
            prefix = f"{section_label}\n" if section_label else (f"{doc.title.strip()}\n" if include_title and doc.title.strip() else "")
            for span in _split_section_body(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                full_chunk_text = f"{prefix}{span}".strip() if prefix else span.strip()
                if not full_chunk_text or full_chunk_text in seen_texts:
                    continue
                seen_texts.add(full_chunk_text)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.document_id}::sec_{chunk_idx:04d}",
                        document_id=doc.document_id,
                        text=full_chunk_text,
                        chunk_index=chunk_idx,
                        section=section_label,
                        metadata={
                            "source": doc.source,
                            "title": doc.title,
                            "heading_path": heading_path,
                            "strategy": "section",
                            "fallback_no_headings": not saw_any_heading,
                        },
                    )
                )
                chunk_idx += 1

    return chunks
