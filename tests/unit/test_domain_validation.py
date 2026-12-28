import pytest

from ragbench.domain.models import DatasetBundle, Document, Query, RelevanceJudgment
from ragbench.domain.validation import DatasetValidationError, validate_dataset


def _make_bundle(**overrides) -> DatasetBundle:
    defaults = dict(
        dataset_id="test_ds",
        name="test",
        version="1.0",
        split="test",
        fingerprint="abc123",
        granularity="document",
        documents=[Document("d1", "Title 1", "Body text one.", "unit")],
        queries=[Query("q1", "What is one?")],
        qrels=[RelevanceJudgment("q1", "d1", 1.0)],
    )
    defaults.update(overrides)
    return DatasetBundle(**defaults)


def test_validate_dataset_success():
    stats = validate_dataset(_make_bundle())
    assert stats == {
        "num_documents": 1,
        "num_queries": 1,
        "num_qrels": 1,
        "queries_with_qrels": 1,
    }


def test_validate_duplicate_document_id():
    docs = [
        Document("d1", "T1", "Text 1", "u"),
        Document("d1", "T2", "Text 2", "u"),
    ]
    with pytest.raises(DatasetValidationError, match="Duplicate document_id"):
        validate_dataset(_make_bundle(documents=docs))


def test_validate_empty_document_text():
    docs = [Document("d1", "T1", "   ", "u")]
    with pytest.raises(DatasetValidationError, match="empty text"):
        validate_dataset(_make_bundle(documents=docs))


def test_validate_duplicate_query_id():
    queries = [Query("q1", "Question 1?"), Query("q1", "Question 2?")]
    with pytest.raises(DatasetValidationError, match="Duplicate query_id"):
        validate_dataset(_make_bundle(queries=queries))


def test_validate_unmatched_query_in_qrels():
    qrels = [RelevanceJudgment("q_missing", "d1", 1.0)]
    with pytest.raises(DatasetValidationError, match="unknown query_id"):
        validate_dataset(_make_bundle(qrels=qrels))


def test_validate_unmatched_document_in_qrels():
    qrels = [RelevanceJudgment("q1", "d_missing", 1.0)]
    with pytest.raises(DatasetValidationError, match="unknown document_id"):
        validate_dataset(_make_bundle(qrels=qrels))


def test_validate_negative_score():
    qrels = [RelevanceJudgment("q1", "d1", -1.0)]
    with pytest.raises(DatasetValidationError, match="invalid score"):
        validate_dataset(_make_bundle(qrels=qrels))


def test_validate_invalid_granularity():
    with pytest.raises(DatasetValidationError, match="Invalid granularity"):
        validate_dataset(_make_bundle(granularity="sentence"))
