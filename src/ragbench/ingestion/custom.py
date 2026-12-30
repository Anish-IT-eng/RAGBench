from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import re
from typing import Any

import pandas as pd

from ragbench.domain.models import DatasetBundle, Document, Query, RelevanceJudgment
from ragbench.domain.validation import DatasetValidationError, validate_dataset

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB safety limit per file


@dataclass(slots=True)
class CustomDatasetValidationResult:
    """Structured validation and preview result for uploaded custom datasets."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    num_documents: int = 0
    num_queries: int = 0
    num_qrels: int = 0
    has_qrels: bool = False
    corpus_preview: list[dict[str, Any]] = field(default_factory=list)
    queries_preview: list[dict[str, Any]] = field(default_factory=list)
    qrels_preview: list[dict[str, Any]] = field(default_factory=list)
    bundle: DatasetBundle | None = None


def _parse_records(raw_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    if not raw_bytes or not raw_bytes.strip():
        raise DatasetValidationError(f"File '{filename}' is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise DatasetValidationError(
            f"File '{filename}' exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
        )
    lower = filename.lower()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            f"File '{filename}' is not valid UTF-8 text ({exc}). Please re-save as UTF-8."
        ) from exc
    if lower.endswith(".jsonl"):
        records: list[dict[str, Any]] = []
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"{filename} line {idx}: invalid JSON ({exc}).") from exc
            if not isinstance(obj, dict):
                raise DatasetValidationError(f"{filename} line {idx}: expected JSON object.")
            records.append(obj)
        if not records:
            raise DatasetValidationError(f"File '{filename}' contains no JSONL records.")
        return records
    if lower.endswith(".csv"):
        try:
            df = pd.read_csv(io.StringIO(text), keep_default_na=False)
        except Exception as exc:
            raise DatasetValidationError(f"Failed to parse CSV '{filename}': {exc}") from exc
        if df.empty and len(df.columns) == 0:
            raise DatasetValidationError(f"CSV file '{filename}' contains no columns or rows.")
        return df.to_dict(orient="records")
    if lower.endswith(".tsv"):
        try:
            df = pd.read_csv(io.StringIO(text), sep="\t", keep_default_na=False)
        except Exception as exc:
            raise DatasetValidationError(f"Failed to parse TSV '{filename}': {exc}") from exc
        if df.empty and len(df.columns) == 0:
            raise DatasetValidationError(f"TSV file '{filename}' contains no columns or rows.")
        return df.to_dict(orient="records")
    raise DatasetValidationError(
        f"Unsupported file format for '{filename}'. Expected .jsonl, .csv, or .tsv."
    )


def _parse_optional_metadata(raw_meta: Any) -> dict[str, Any]:
    if raw_meta is None or raw_meta == "":
        return {}
    if isinstance(raw_meta, dict):
        return dict(raw_meta)
    if isinstance(raw_meta, str):
        stripped = raw_meta.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {"raw": stripped}
    return {"value": raw_meta}


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug or "custom_dataset"


def validate_and_preview_custom_dataset(
    dataset_name: str,
    corpus_bytes: bytes,
    corpus_filename: str,
    queries_bytes: bytes,
    queries_filename: str,
    qrels_bytes: bytes | None = None,
    qrels_filename: str | None = None,
    granularity: str = "document",
    description: str = "",
) -> CustomDatasetValidationResult:
    """Parse, validate, and preview an uploaded custom dataset (with optional qrels)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not dataset_name or not dataset_name.strip():
        errors.append("Dataset name must not be empty.")
    if granularity not in ("document", "passage"):
        errors.append(f"Invalid granularity '{granularity}'; expected 'document' or 'passage'.")

    corpus_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    qrel_rows: list[dict[str, Any]] = []

    try:
        corpus_rows = _parse_records(corpus_bytes, corpus_filename)
    except DatasetValidationError as exc:
        errors.append(f"Corpus: {exc}")

    try:
        query_rows = _parse_records(queries_bytes, queries_filename)
    except DatasetValidationError as exc:
        errors.append(f"Queries: {exc}")

    has_qrels_file = qrels_bytes is not None and qrels_filename is not None
    if has_qrels_file:
        assert qrels_bytes is not None and qrels_filename is not None
        try:
            qrel_rows = _parse_records(qrels_bytes, qrels_filename)
        except DatasetValidationError as exc:
            errors.append(f"Qrels: {exc}")
    else:
        warnings.append(
            "No qrels file uploaded — dataset will be imported in Retrieval-Only Mode "
            "(Recall, Precision, MRR, and nDCG will be suppressed)."
        )

    documents: list[Document] = []
    doc_ids: set[str] = set()
    for idx, row in enumerate(corpus_rows):
        raw_doc_id = row.get("document_id", row.get("_id", row.get("id", "")))
        doc_id = str(raw_doc_id).strip() if raw_doc_id is not None else ""
        title = str(row.get("title", "") or "")
        text = str(row.get("text", "") or "")
        source = str(row.get("source", "") or dataset_name.strip() or "custom_upload")
        meta = _parse_optional_metadata(row.get("metadata"))

        if not doc_id:
            errors.append(f"Corpus row {idx}: missing 'document_id' (or '_id'/'id').")
            continue
        if doc_id in doc_ids:
            errors.append(f"Corpus row {idx}: duplicate document_id '{doc_id}'.")
            continue
        if not text.strip():
            errors.append(f"Corpus row {idx} ('{doc_id}'): empty 'text' field.")
            continue
        doc_ids.add(doc_id)
        documents.append(
            Document(
                document_id=doc_id,
                title=title,
                text=text,
                source=source,
                metadata=meta,
            )
        )

    queries: list[Query] = []
    query_ids: set[str] = set()
    for idx, row in enumerate(query_rows):
        raw_q_id = row.get("query_id", row.get("_id", row.get("id", "")))
        q_id = str(raw_q_id).strip() if raw_q_id is not None else ""
        question = str(row.get("question", row.get("text", "")) or "")
        meta = _parse_optional_metadata(row.get("metadata"))

        if not q_id:
            errors.append(f"Query row {idx}: missing 'query_id' (or '_id'/'id').")
            continue
        if q_id in query_ids:
            errors.append(f"Query row {idx}: duplicate query_id '{q_id}'.")
            continue
        if not question.strip():
            errors.append(f"Query row {idx} ('{q_id}'): empty 'question' (or 'text') field.")
            continue
        query_ids.add(q_id)
        queries.append(Query(query_id=q_id, question=question, metadata=meta))

    qrels: list[RelevanceJudgment] = []
    for idx, row in enumerate(qrel_rows):
        raw_q_id = row.get("query_id", row.get("query-id", ""))
        raw_rel_id = row.get("relevant_id", row.get("corpus-id", row.get("document_id", "")))
        q_id = str(raw_q_id).strip() if raw_q_id is not None else ""
        rel_id = str(raw_rel_id).strip() if raw_rel_id is not None else ""
        score_raw = row.get("relevance_score", row.get("score"))

        if not q_id:
            errors.append(f"Qrel row {idx}: missing 'query_id' (or 'query-id').")
            continue
        if not rel_id:
            errors.append(f"Qrel row {idx}: missing 'relevant_id' (or 'corpus-id'/'document_id').")
            continue
        if score_raw is None or str(score_raw).strip() == "":
            errors.append(f"Qrel row {idx}: missing 'score' (or 'relevance_score').")
            continue
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            errors.append(f"Qrel row {idx}: non-numeric score '{score_raw}'.")
            continue
        if math.isnan(score) or math.isinf(score) or score < 0:
            errors.append(f"Qrel row {idx} ({q_id}, {rel_id}): invalid/negative score {score}.")
            continue
        if query_ids and q_id not in query_ids:
            errors.append(f"Qrel row {idx}: references unknown query_id '{q_id}'.")
            continue
        if granularity == "document" and doc_ids and rel_id not in doc_ids:
            errors.append(f"Qrel row {idx}: references unknown document_id '{rel_id}'.")
            continue
        qrels.append(
            RelevanceJudgment(
                query_id=q_id,
                relevant_id=rel_id,
                relevance_score=score,
            )
        )

    if corpus_rows and not documents and not errors:
        errors.append("Dataset contains no valid documents.")
    if query_rows and not queries and not errors:
        errors.append("Dataset contains no valid queries.")

    corpus_preview = [
        {
            "document_id": d.document_id,
            "title": d.title[:80],
            "text_preview": d.text[:140],
            "source": d.source,
        }
        for d in documents[:5]
    ]
    queries_preview = [
        {"query_id": q.query_id, "question": q.question[:160]}
        for q in queries[:5]
    ]
    qrels_preview = [
        {"query_id": r.query_id, "relevant_id": r.relevant_id, "score": r.relevance_score}
        for r in qrels[:5]
    ]

    bundle: DatasetBundle | None = None
    if not errors:
        hasher = hashlib.sha256()
        hasher.update(corpus_bytes)
        hasher.update(queries_bytes)
        if qrels_bytes is not None:
            hasher.update(qrels_bytes)
        fingerprint = hasher.hexdigest()

        has_positive_qrels = any(r.relevance_score > 0 for r in qrels)
        if has_qrels_file and not has_positive_qrels:
            warnings.append(
                "Uploaded qrels file has no positive relevance scores (> 0); "
                "experiments will run in Retrieval-Only Mode."
            )
        elif has_qrels_file:
            q_with_pos = {r.query_id for r in qrels if r.relevance_score > 0}
            missing_q = len(query_ids - q_with_pos)
            if missing_q > 0:
                warnings.append(f"{missing_q} query(s) have no positive qrels.")

        bundle = DatasetBundle(
            dataset_id=f"custom_{_slugify(dataset_name)}_{fingerprint[:8]}",
            name=dataset_name.strip(),
            version="custom-1.0",
            split="custom",
            fingerprint=fingerprint,
            granularity=granularity,
            documents=documents,
            queries=queries,
            qrels=qrels,
            metadata={
                "source": "custom_upload",
                "description": description.strip(),
                "corpus_file": corpus_filename,
                "queries_file": queries_filename,
                "qrels_file": qrels_filename,
                "has_qrels": has_positive_qrels,
                "evaluation_mode": "evaluated" if has_positive_qrels else "retrieval_only",
                "num_documents": len(documents),
                "num_queries": len(queries),
                "num_qrels": len(qrels),
            },
        )
        try:
            validate_dataset(bundle)
        except DatasetValidationError as exc:
            errors.append(str(exc))
            bundle = None

    return CustomDatasetValidationResult(
        is_valid=(len(errors) == 0 and bundle is not None),
        errors=errors[:30] + ([f"...and {len(errors) - 30} more error(s)."] if len(errors) > 30 else []),
        warnings=warnings,
        num_documents=len(documents),
        num_queries=len(queries),
        num_qrels=len(qrels),
        has_qrels=any(r.relevance_score > 0 for r in qrels),
        corpus_preview=corpus_preview,
        queries_preview=queries_preview,
        qrels_preview=qrels_preview,
        bundle=bundle,
    )


def load_custom_dataset_from_bytes(
    dataset_name: str,
    corpus_bytes: bytes,
    corpus_filename: str,
    queries_bytes: bytes,
    queries_filename: str,
    qrels_bytes: bytes | None = None,
    qrels_filename: str | None = None,
    granularity: str = "document",
    description: str = "",
) -> DatasetBundle:
    """Parse and validate a user-uploaded custom corpus, queries, and optional qrels dataset."""
    result = validate_and_preview_custom_dataset(
        dataset_name=dataset_name,
        corpus_bytes=corpus_bytes,
        corpus_filename=corpus_filename,
        queries_bytes=queries_bytes,
        queries_filename=queries_filename,
        qrels_bytes=qrels_bytes,
        qrels_filename=qrels_filename,
        granularity=granularity,
        description=description,
    )
    if not result.is_valid or result.bundle is None:
        raise DatasetValidationError("; ".join(result.errors))
    return result.bundle
