from __future__ import annotations

import math
from typing import Any

from ragbench.domain.models import DatasetBundle


class DatasetValidationError(ValueError):
    """Raised when dataset identifiers, texts, or qrels fail integrity checks."""


def validate_dataset(bundle: DatasetBundle) -> dict[str, Any]:
    """Validate dataset integrity and return summary counts.

    Checks missing/duplicate identifiers, empty texts/questions,
    invalid relevance scores, granularity, and unmatched qrel references.
    """
    if bundle.granularity not in ("document", "passage"):
        raise DatasetValidationError(
            f"Invalid granularity '{bundle.granularity}'; expected 'document' or 'passage'."
        )
    if not bundle.documents:
        raise DatasetValidationError("Dataset contains no documents.")
    if not bundle.queries:
        raise DatasetValidationError("Dataset contains no queries.")

    doc_ids: set[str] = set()
    for idx, doc in enumerate(bundle.documents):
        if not doc.document_id or not str(doc.document_id).strip():
            raise DatasetValidationError(f"Document at index {idx} has missing document_id.")
        if doc.document_id in doc_ids:
            raise DatasetValidationError(f"Duplicate document_id: '{doc.document_id}'.")
        if not doc.text or not doc.text.strip():
            raise DatasetValidationError(f"Document '{doc.document_id}' has empty text.")
        doc_ids.add(doc.document_id)

    query_ids: set[str] = set()
    for idx, q in enumerate(bundle.queries):
        if not q.query_id or not str(q.query_id).strip():
            raise DatasetValidationError(f"Query at index {idx} has missing query_id.")
        if q.query_id in query_ids:
            raise DatasetValidationError(f"Duplicate query_id: '{q.query_id}'.")
        if not q.question or not q.question.strip():
            raise DatasetValidationError(f"Query '{q.query_id}' has empty question.")
        query_ids.add(q.query_id)

    for idx, rel in enumerate(bundle.qrels):
        if not rel.query_id or not str(rel.query_id).strip():
            raise DatasetValidationError(f"Qrel at index {idx} has missing query_id.")
        if not rel.relevant_id or not str(rel.relevant_id).strip():
            raise DatasetValidationError(f"Qrel at index {idx} has missing relevant_id.")
        if math.isnan(rel.relevance_score) or rel.relevance_score < 0:
            raise DatasetValidationError(
                f"Qrel ({rel.query_id}, {rel.relevant_id}) has invalid score: {rel.relevance_score}."
            )
        if rel.query_id not in query_ids:
            raise DatasetValidationError(
                f"Qrel references unknown query_id: '{rel.query_id}'."
            )
        if bundle.granularity == "document" and rel.relevant_id not in doc_ids:
            raise DatasetValidationError(
                f"Qrel references unknown document_id: '{rel.relevant_id}'."
            )

    return {
        "num_documents": len(bundle.documents),
        "num_queries": len(bundle.queries),
        "num_qrels": len(bundle.qrels),
        "queries_with_qrels": len({r.query_id for r in bundle.qrels if r.relevance_score > 0}),
    }
