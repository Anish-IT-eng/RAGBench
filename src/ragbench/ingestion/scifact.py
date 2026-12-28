from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download

from ragbench.domain.models import DatasetBundle, Document, Query, RelevanceJudgment
from ragbench.domain.validation import validate_dataset

SCIFACT_CORPUS_REPO = "BeIR/scifact"
SCIFACT_QRELS_REPO = "BeIR/scifact-qrels"
SCIFACT_LICENSE = "cc-by-sa-4.0"


def _sha256_files(paths: list[Path]) -> str:
    hasher = hashlib.sha256()
    for path in paths:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
    return hasher.hexdigest()


def load_scifact_from_files(
    corpus_parquet: Path,
    queries_parquet: Path,
    qrels_tsv: Path,
    split: str = "test",
    extra_metadata: dict[str, Any] | None = None,
) -> DatasetBundle:
    """Load and validate SciFact from local parquet and TSV files."""
    if split not in ("test", "train"):
        raise ValueError(f"Unsupported SciFact split '{split}'; expected 'test' or 'train'.")

    corpus_df = pd.read_parquet(corpus_parquet)
    queries_df = pd.read_parquet(queries_parquet)
    qrels_df = pd.read_csv(qrels_tsv, sep="\t")

    required_corpus_cols = {"_id", "title", "text"}
    required_queries_cols = {"_id", "text"}
    required_qrels_cols = {"query-id", "corpus-id", "score"}

    if not required_corpus_cols.issubset(corpus_df.columns):
        raise ValueError(f"Corpus parquet missing columns: {required_corpus_cols - set(corpus_df.columns)}")
    if not required_queries_cols.issubset(queries_df.columns):
        raise ValueError(f"Queries parquet missing columns: {required_queries_cols - set(queries_df.columns)}")
    if not required_qrels_cols.issubset(qrels_df.columns):
        raise ValueError(f"Qrels TSV missing columns: {required_qrels_cols - set(qrels_df.columns)}")

    qrels_df["query-id"] = qrels_df["query-id"].astype(str)
    qrels_df["corpus-id"] = qrels_df["corpus-id"].astype(str)
    qrels_df["score"] = qrels_df["score"].astype(float)

    split_query_ids = set(qrels_df["query-id"].tolist())

    queries_df["_id"] = queries_df["_id"].astype(str)
    filtered_queries_df = queries_df[queries_df["_id"].isin(split_query_ids)]

    documents = [
        Document(
            document_id=str(row["_id"]),
            title=str(row["title"] or ""),
            text=str(row["text"] or ""),
            source=SCIFACT_CORPUS_REPO,
        )
        for row in corpus_df.to_dict(orient="records")
    ]

    queries = [
        Query(
            query_id=str(row["_id"]),
            question=str(row["text"] or ""),
        )
        for row in filtered_queries_df.to_dict(orient="records")
    ]

    qrels = [
        RelevanceJudgment(
            query_id=str(row["query-id"]),
            relevant_id=str(row["corpus-id"]),
            relevance_score=float(row["score"]),
        )
        for row in qrels_df.to_dict(orient="records")
    ]

    fingerprint = _sha256_files([corpus_parquet, queries_parquet, qrels_tsv])
    metadata: dict[str, Any] = {
        "corpus_repo": SCIFACT_CORPUS_REPO,
        "qrels_repo": SCIFACT_QRELS_REPO,
        "license": SCIFACT_LICENSE,
        "split": split,
        "num_raw_queries": int(len(queries_df)),
        "num_filtered_queries": len(queries),
        "num_documents": len(documents),
        "num_qrels": len(qrels),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    bundle = DatasetBundle(
        dataset_id=f"scifact_{split}",
        name="BEIR SciFact",
        version="beir-scifact",
        split=split,
        fingerprint=fingerprint,
        granularity="document",
        documents=documents,
        queries=queries,
        qrels=qrels,
        metadata=metadata,
    )
    validate_dataset(bundle)
    return bundle


def load_scifact(split: str = "test", cache_dir: Path | None = None) -> DatasetBundle:
    """Download (via Hugging Face Hub cache) and load the SciFact benchmark."""
    if split not in ("test", "train"):
        raise ValueError(f"Unsupported SciFact split '{split}'; expected 'test' or 'train'.")

    kwargs = {"cache_dir": str(cache_dir)} if cache_dir is not None else {}
    corpus_path = Path(
        hf_hub_download(
            SCIFACT_CORPUS_REPO,
            "corpus/corpus-00000-of-00001.parquet",
            repo_type="dataset",
            **kwargs,
        )
    )
    queries_path = Path(
        hf_hub_download(
            SCIFACT_CORPUS_REPO,
            "queries/queries-00000-of-00001.parquet",
            repo_type="dataset",
            **kwargs,
        )
    )
    qrels_path = Path(
        hf_hub_download(
            SCIFACT_QRELS_REPO,
            f"{split}.tsv",
            repo_type="dataset",
            **kwargs,
        )
    )
    return load_scifact_from_files(
        corpus_parquet=corpus_path,
        queries_parquet=queries_path,
        qrels_tsv=qrels_path,
        split=split,
    )
