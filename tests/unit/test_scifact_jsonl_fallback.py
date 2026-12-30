import json
import zipfile
from pathlib import Path

import pytest

from ragbench.domain.validation import DatasetValidationError
from ragbench.ingestion.scifact import load_scifact_from_zip


def _make_beir_zip(
    zip_path: Path,
    corpus_items: list[dict],
    query_items: list[dict],
    qrel_lines: list[str],
    include_corpus: bool = True,
    include_qrels: bool = True,
) -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        if include_corpus:
            zf.writestr(
                "scifact/corpus.jsonl",
                "\n".join(json.dumps(x) for x in corpus_items),
            )
        zf.writestr(
            "scifact/queries.jsonl",
            "\n".join(json.dumps(x) for x in query_items),
        )
        if include_qrels:
            zf.writestr(
                "scifact/qrels/test.tsv",
                "\n".join(["query-id\tcorpus-id\tscore", *qrel_lines]),
            )


def test_load_scifact_from_zip_success(tmp_path: Path):
    zp = tmp_path / "scifact.zip"
    _make_beir_zip(
        zp,
        corpus_items=[
            {"_id": "101", "title": "Doc A", "text": "Alpha claim."},
            {"_id": "102", "title": "Doc B", "text": "Beta claim."},
        ],
        query_items=[
            {"_id": "1", "text": "Test query one?"},
            {"_id": "2", "text": "Train-only query?"},
        ],
        qrel_lines=["1\t101\t1"],
    )
    bundle = load_scifact_from_zip(zp, split="test")
    assert len(bundle.documents) == 2
    assert len(bundle.queries) == 1
    assert bundle.queries[0].query_id == "1"
    assert len(bundle.qrels) == 1
    assert bundle.qrels[0].relevant_id == "101"
    assert bundle.metadata["loading_path"] == "beir_jsonl_zip_fallback"
    assert len(bundle.fingerprint) == 64


def test_load_scifact_from_zip_malformed_and_missing_files(tmp_path: Path):
    bad_zip = tmp_path / "bad.zip"
    bad_zip.write_bytes(b"not a zip file")
    with pytest.raises(ValueError, match="Malformed SciFact ZIP"):
        load_scifact_from_zip(bad_zip, split="test")

    missing_corpus = tmp_path / "missing_corpus.zip"
    _make_beir_zip(missing_corpus, [], [{"_id": "1", "text": "Q"}], ["1\t101\t1"], include_corpus=False)
    with pytest.raises(ValueError, match="corpus.jsonl"):
        load_scifact_from_zip(missing_corpus, split="test")

    missing_qrels = tmp_path / "missing_qrels.zip"
    _make_beir_zip(missing_qrels, [{"_id": "101", "title": "", "text": "T"}], [{"_id": "1", "text": "Q"}], [], include_qrels=False)
    with pytest.raises(ValueError, match="qrels/test.tsv"):
        load_scifact_from_zip(missing_qrels, split="test")


def test_load_scifact_from_zip_duplicate_ids_and_invalid_qrels(tmp_path: Path):
    dup_zip = tmp_path / "dup.zip"
    _make_beir_zip(
        dup_zip,
        corpus_items=[
            {"_id": "101", "title": "A", "text": "Text 1"},
            {"_id": "101", "title": "B", "text": "Text 2"},
        ],
        query_items=[{"_id": "1", "text": "Q?"}],
        qrel_lines=["1\t101\t1"],
    )
    with pytest.raises(DatasetValidationError, match="Duplicate document_id"):
        load_scifact_from_zip(dup_zip, split="test")

    bad_qrel_zip = tmp_path / "bad_qrel.zip"
    _make_beir_zip(
        bad_qrel_zip,
        corpus_items=[{"_id": "101", "title": "A", "text": "Text 1"}],
        query_items=[{"_id": "1", "text": "Q?"}],
        qrel_lines=["1\t999\t1"],
    )
    with pytest.raises(DatasetValidationError, match="unknown document_id"):
        load_scifact_from_zip(bad_qrel_zip, split="test")
