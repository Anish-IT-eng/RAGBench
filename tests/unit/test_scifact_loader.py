import pandas as pd
import pytest

from ragbench.domain.validation import DatasetValidationError
from ragbench.ingestion.scifact import load_scifact_from_dataframes


def _sample_dfs(qrels_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    corpus_df = pd.DataFrame(
        [
            {"_id": "101", "title": "Doc A", "text": "Alpha biomedical claim evidence."},
            {"_id": "102", "title": "Doc B", "text": "Beta control document text."},
        ]
    )
    queries_df = pd.DataFrame(
        [
            {"_id": "1", "title": "", "text": "Test query one?"},
            {"_id": "2", "title": "", "text": "Train-only query two?"},
        ]
    )
    qrels_df = pd.DataFrame(qrels_rows)
    return corpus_df, queries_df, qrels_df


def test_load_scifact_filters_to_split_queries():
    c, q, t = _sample_dfs([{"query-id": 1, "corpus-id": 101, "score": 1}])
    bundle = load_scifact_from_dataframes(c, q, t, split="test")

    assert bundle.dataset_id == "scifact_test"
    assert len(bundle.documents) == 2
    assert len(bundle.queries) == 1
    assert bundle.queries[0].query_id == "1"
    assert len(bundle.qrels) == 1
    assert bundle.qrels[0].relevant_id == "101"
    assert bundle.metadata["num_raw_queries"] == 2
    assert bundle.metadata["num_filtered_queries"] == 1
    assert len(bundle.fingerprint) == 64


def test_load_scifact_rejects_unmatched_document():
    c, q, t = _sample_dfs([{"query-id": 1, "corpus-id": 999, "score": 1}])
    with pytest.raises(DatasetValidationError, match="unknown document_id"):
        load_scifact_from_dataframes(c, q, t, split="test")
