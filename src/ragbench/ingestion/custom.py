from __future__ import annotations

import hashlib
import io
import json
import re
from typing import Any

import pandas as pd

from ragbench.domain.models import DatasetBundle, Document, Query, RelevanceJudgment
from ragbench.domain.validation import DatasetValidationError, validate_dataset


def _parse_records(raw_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    if not raw_bytes or not raw_bytes.strip():
        raise DatasetValidationError(f"File '{filename}' is empty.")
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
        return df.to_dict(orient="records")
    if lower.endswith(".tsv"):
        try:
            df = pd.read_csv(io.StringIO(text), sep="\t", keep_default_na=False)
        except Exception as exc:
            raise DatasetValidationError(f"Failed to parse TSV '{filename}': {exc}") from exc
        return df.to_dict(orient="records")
    raise DatasetValidationError(
        f"Unsupported file format for '{filename}'. Expected .jsonl, .csv, or .tsv."
    )


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug or "custom_dataset"


def load_custom_dataset_from_bytes(
    dataset_name: str,
    corpus_bytes: bytes,
    corpus_filename: str,
    queries_bytes: bytes,
    queries_filename: str,
    qrels_bytes: bytes,
    qrels_filename: str,
    granularity: str = "document",
) -> DatasetBundle:
    """Parse and validate a user-uploaded custom corpus, queries, and qrels dataset."""
    if not dataset_name or not dataset_name.strip():
        raise DatasetValidationError("Dataset name must not be empty.")

    corpus_rows = _parse_records(corpus_bytes, corpus_filename)
    query_rows = _parse_records(queries_bytes, queries_filename)
    qrel_rows = _parse_records(qrels_bytes, qrels_filename)

    documents: list[Document] = []
    for idx, row in enumerate(corpus_rows):
        doc_id = row.get("document_id", row.get("_id", row.get("id", "")))
        title = row.get("title", "")
        text = row.get("text", "")
        source = row.get("source", dataset_name.strip())
        if doc_id is None or str(doc_id).strip() == "":
            raise DatasetValidationError(f"Corpus row {idx} missing 'document_id' (or '_id'/'id').")
        documents.append(
            Document(
                document_id=str(doc_id),
                title=str(title or ""),
                text=str(text or ""),
                source=str(source or dataset_name.strip()),
            )
        )

    queries: list[Query] = []
    for idx, row in enumerate(query_rows):
        q_id = row.get("query_id", row.get("_id", row.get("id", "")))
        question = row.get("question", row.get("text", ""))
        if q_id is None or str(q_id).strip() == "":
            raise DatasetValidationError(f"Query row {idx} missing 'query_id' (or '_id'/'id').")
        queries.append(Query(query_id=str(q_id), question=str(question or "")))

    qrels: list[RelevanceJudgment] = []
    for idx, row in enumerate(qrel_rows):
        q_id = row.get("query_id", row.get("query-id", ""))
        rel_id = row.get("relevant_id", row.get("corpus-id", row.get("document_id", "")))
        score_raw = row.get("relevance_score", row.get("score"))
        if score_raw is None or str(score_raw).strip() == "":
            raise DatasetValidationError(f"Qrel row {idx} missing 'score' or 'relevance_score'.")
        try:
            score = float(score_raw)
        except (TypeError, ValueError) as exc:
            raise DatasetValidationError(f"Qrel row {idx} has non-numeric score '{score_raw}'.") from exc
        qrels.append(
            RelevanceJudgment(
                query_id=str(q_id),
                relevant_id=str(rel_id),
                relevance_score=score,
            )
        )

    hasher = hashlib.sha256()
    hasher.update(corpus_bytes)
    hasher.update(queries_bytes)
    hasher.update(qrels_bytes)
    fingerprint = hasher.hexdigest()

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
            "corpus_file": corpus_filename,
            "queries_file": queries_filename,
            "qrels_file": qrels_filename,
            "num_documents": len(documents),
            "num_queries": len(queries),
            "num_qrels": len(qrels),
        },
    )
    validate_dataset(bundle)
    return bundle
