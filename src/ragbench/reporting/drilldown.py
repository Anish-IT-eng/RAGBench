from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ragbench.chunking.fixed import fixed_chunk_documents
from ragbench.chunking.section import section_chunk_documents
from ragbench.chunking.sentence import sentence_chunk_documents
from ragbench.domain.models import Chunk, DatasetBundle, Document


@dataclass(slots=True)
class ResolvedPassageItem:
    """Resolved gold or retrieved passage/document item for drill-down inspection."""

    item_id: str
    document_id: str | None
    chunk_id: str | None
    title: str | None
    text: str | None
    section: str | None
    page: int | None
    resolved: bool
    status_note: str | None = None


def _build_chunk_lookup(bundle: DatasetBundle, config: dict[str, Any]) -> dict[str, Chunk]:
    method = config.get("chunking_method", "fixed")
    size = int(config.get("chunk_size", 256))
    overlap = int(config.get("chunk_overlap", 32))
    unit = config.get("chunk_unit", "words")

    if method == "fixed":
        chunks = fixed_chunk_documents(bundle.documents, chunk_size=size, chunk_overlap=overlap, unit=unit)
    elif method == "sentence":
        chunks = sentence_chunk_documents(bundle.documents, chunk_size=size, overlap_sentences=overlap)
    elif method == "section":
        chunks = section_chunk_documents(bundle.documents, chunk_size=size, chunk_overlap=overlap)
    else:
        chunks = []
    return {c.chunk_id: c for c in chunks}


def _resolve_item(
    item_id: str,
    granularity: str,
    doc_lookup: dict[str, Document],
    chunk_lookup: dict[str, Chunk],
    dataset_loaded: bool,
    doc_first_chunk: dict[str, Chunk] | None = None,
) -> ResolvedPassageItem:
    if not dataset_loaded:
        return ResolvedPassageItem(
            item_id=item_id,
            document_id=None,
            chunk_id=item_id if granularity == "passage" else None,
            title=None,
            text=None,
            section=None,
            page=None,
            resolved=False,
            status_note="Dataset not loaded in current session; load the dataset in Dataset Manager to view text.",
        )

    if granularity == "passage":
        chunk = chunk_lookup.get(item_id)
        if chunk is None:
            return ResolvedPassageItem(
                item_id=item_id,
                document_id=None,
                chunk_id=item_id,
                title=None,
                text=None,
                section=None,
                page=None,
                resolved=False,
                status_note=f"Chunk ID '{item_id}' not found under current chunking configuration.",
            )
        parent = doc_lookup.get(chunk.document_id)
        return ResolvedPassageItem(
            item_id=item_id,
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            title=parent.title if parent and parent.title else None,
            text=chunk.text,
            section=chunk.section or (parent.title[:60] if parent and parent.title else "Document Body"),
            page=chunk.page if chunk.page is not None else 1,
            resolved=True,
        )

    doc = doc_lookup.get(item_id)
    if doc is None:
        return ResolvedPassageItem(
            item_id=item_id,
            document_id=item_id,
            chunk_id=None,
            title=None,
            text=None,
            section=None,
            page=None,
            resolved=False,
            status_note=f"Document ID '{item_id}' not found in loaded dataset.",
        )
    first_chunk = (doc_first_chunk or {}).get(doc.document_id)
    doc_meta = doc.metadata or {}
    resolved_section = (
        doc_meta.get("section")
        or (first_chunk.section if first_chunk is not None and first_chunk.section else None)
        or (doc.title[:60] if doc.title else "Document Body")
    )
    resolved_page = (
        doc_meta.get("page")
        if doc_meta.get("page") is not None
        else (first_chunk.page if first_chunk is not None and first_chunk.page is not None else 1)
    )
    return ResolvedPassageItem(
        item_id=item_id,
        document_id=doc.document_id,
        chunk_id=first_chunk.chunk_id if first_chunk is not None else f"{doc.document_id}::chunk_0000",
        title=doc.title if doc.title else None,
        text=doc.text,
        section=resolved_section,
        page=resolved_page,
        resolved=True,
    )


def resolve_query_drilldown(
    query_result: dict[str, Any],
    dataset_bundle: DatasetBundle | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Resolve gold, missed, and retrieved passages/documents for Question Analysis."""
    granularity = dataset_bundle.granularity if dataset_bundle is not None else "document"
    dataset_loaded = dataset_bundle is not None

    doc_lookup: dict[str, Document] = (
        {d.document_id: d for d in dataset_bundle.documents} if dataset_bundle is not None else {}
    )
    chunk_lookup: dict[str, Chunk] = (
        _build_chunk_lookup(dataset_bundle, config)
        if dataset_bundle is not None
        else {}
    )
    doc_first_chunk: dict[str, Chunk] = {}
    for ch in chunk_lookup.values():
        if ch.document_id not in doc_first_chunk:
            doc_first_chunk[ch.document_id] = ch

    query_text: str | None = None
    if dataset_bundle is not None:
        qid = query_result["query_id"]
        for q in dataset_bundle.queries:
            if q.query_id == qid:
                query_text = q.question
                break

    gold_info: dict[str, float] = query_result.get("relevance_info") or {}
    retrieved_ids: list[str] = query_result.get("retrieved_ids") or []
    retrieved_scores: list[float] = query_result.get("retrieved_scores") or []
    rrf_components = {
        c["item_id"]: c for c in (query_result.get("details") or {}).get("rrf_components", [])
    }

    retrieved_set = set(retrieved_ids)

    gold_items: list[dict[str, Any]] = []
    missed_items: list[dict[str, Any]] = []
    for gid, gscore in gold_info.items():
        resolved = _resolve_item(gid, granularity, doc_lookup, chunk_lookup, dataset_loaded, doc_first_chunk=doc_first_chunk)
        entry = {
            "resolved": resolved,
            "gold_score": float(gscore),
            "is_retrieved": gid in retrieved_set,
        }
        gold_items.append(entry)
        if gid not in retrieved_set:
            missed_items.append(entry)

    retrieved_items: list[dict[str, Any]] = []
    for rank, (rid, rscore) in enumerate(zip(retrieved_ids, retrieved_scores), start=1):
        resolved = _resolve_item(rid, granularity, doc_lookup, chunk_lookup, dataset_loaded, doc_first_chunk=doc_first_chunk)
        comp = rrf_components.get(rid, {})
        retrieved_items.append(
            {
                "rank": rank,
                "score": float(rscore),
                "is_relevant": rid in gold_info,
                "resolved": resolved,
                "bm25_rank": comp.get("bm25_rank"),
                "bm25_score": comp.get("bm25_score"),
                "dense_rank": comp.get("dense_rank"),
                "dense_score": comp.get("dense_score"),
                "rrf_score": comp.get("rrf_score"),
            }
        )

    return {
        "granularity": granularity,
        "dataset_loaded": dataset_loaded,
        "query_text": query_text,
        "gold_items": gold_items,
        "missed_items": missed_items,
        "retrieved_items": retrieved_items,
    }
