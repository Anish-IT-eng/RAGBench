from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download

from ragbench.domain.models import DatasetBundle, Document, Query, RelevanceJudgment
from ragbench.domain.validation import validate_dataset

SCIFACT_CORPUS_REPO = "BeIR/scifact"
SCIFACT_QRELS_REPO = "BeIR/scifact-qrels"
SCIFACT_BEIR_ZIP_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SCIFACT_LICENSE = "cc-by-sa-4.0"


def _sha256_files(paths: list[Path]) -> str:
    hasher = hashlib.sha256()
    for path in paths:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
    return hasher.hexdigest()


def load_scifact_from_dataframes(
    corpus_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    qrels_df: pd.DataFrame,
    split: str = "test",
    fingerprint: str = "",
    extra_metadata: dict[str, Any] | None = None,
) -> DatasetBundle:
    """Load and validate SciFact from in-memory corpus, queries, and qrels DataFrames."""
    if split not in ("test", "train"):
        raise ValueError(f"Unsupported SciFact split '{split}'; expected 'test' or 'train'.")

    required_corpus_cols = {"_id", "title", "text"}
    required_queries_cols = {"_id", "text"}
    required_qrels_cols = {"query-id", "corpus-id", "score"}

    if not required_corpus_cols.issubset(corpus_df.columns):
        raise ValueError(f"Corpus missing columns: {required_corpus_cols - set(corpus_df.columns)}")
    if not required_queries_cols.issubset(queries_df.columns):
        raise ValueError(f"Queries missing columns: {required_queries_cols - set(queries_df.columns)}")
    if not required_qrels_cols.issubset(qrels_df.columns):
        raise ValueError(f"Qrels missing columns: {required_qrels_cols - set(qrels_df.columns)}")

    qrels_df = qrels_df.copy()
    queries_df = queries_df.copy()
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
        Query(query_id=str(row["_id"]), question=str(row["text"] or ""))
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

    if not fingerprint:
        fingerprint = hashlib.sha256(
            f"{len(documents)}:{len(queries)}:{len(qrels)}:{split}".encode("utf-8")
        ).hexdigest()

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


def load_scifact_from_files(
    corpus_parquet: Path,
    queries_parquet: Path,
    qrels_tsv: Path,
    split: str = "test",
    extra_metadata: dict[str, Any] | None = None,
) -> DatasetBundle:
    """Load and validate SciFact from local parquet and TSV files."""
    corpus_df = pd.read_parquet(corpus_parquet)
    queries_df = pd.read_parquet(queries_parquet)
    qrels_df = pd.read_csv(qrels_tsv, sep="\t")
    fingerprint = _sha256_files([corpus_parquet, queries_parquet, qrels_tsv])
    return load_scifact_from_dataframes(
        corpus_df=corpus_df,
        queries_df=queries_df,
        qrels_df=qrels_df,
        split=split,
        fingerprint=fingerprint,
        extra_metadata=extra_metadata,
    )


def _find_zip_member(names: list[str], suffix: str) -> str:
    matches = [n for n in names if n.endswith(suffix) and not n.startswith("__MACOSX")]
    if not matches:
        raise ValueError(f"SciFact archive missing required file ending with '{suffix}'.")
    return sorted(matches, key=len)[0]


def load_scifact_from_zip(
    zip_path: Path,
    split: str = "test",
    extra_metadata: dict[str, Any] | None = None,
) -> DatasetBundle:
    """Load and validate SciFact from a BEIR JSONL/TSV ZIP archive using stdlib parsers."""
    if split not in ("test", "train"):
        raise ValueError(f"Unsupported SciFact split '{split}'; expected 'test' or 'train'.")
    if not zip_path.exists():
        raise FileNotFoundError(f"SciFact ZIP archive not found: {zip_path}")

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"Corrupt entry in SciFact archive: {bad}")
            names = zf.namelist()
            corpus_member = _find_zip_member(names, "corpus.jsonl")
            queries_member = _find_zip_member(names, "queries.jsonl")
            qrels_member = _find_zip_member(names, f"qrels/{split}.tsv")

            corpus_rows = []
            with zf.open(corpus_member, "r") as cf:
                for line in io.TextIOWrapper(cf, encoding="utf-8"):
                    if line.strip():
                        obj = json.loads(line)
                        corpus_rows.append(
                            {
                                "_id": obj["_id"],
                                "title": obj.get("title", ""),
                                "text": obj["text"],
                            }
                        )

            query_rows = []
            with zf.open(queries_member, "r") as qf:
                for line in io.TextIOWrapper(qf, encoding="utf-8"):
                    if line.strip():
                        obj = json.loads(line)
                        query_rows.append(
                            {
                                "_id": obj["_id"],
                                "title": obj.get("title", ""),
                                "text": obj["text"],
                            }
                        )

            qrel_rows = []
            with zf.open(qrels_member, "r") as rf:
                reader = csv.DictReader(io.TextIOWrapper(rf, encoding="utf-8"), delimiter="\t")
                for row in reader:
                    qrel_rows.append(
                        {
                            "query-id": row["query-id"],
                            "corpus-id": row["corpus-id"],
                            "score": float(row["score"]),
                        }
                    )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Malformed SciFact ZIP archive '{zip_path}': {exc}") from exc

    fingerprint = _sha256_files([zip_path])
    meta = {"loading_path": "beir_jsonl_zip_fallback", "archive_url": SCIFACT_BEIR_ZIP_URL}
    if extra_metadata:
        meta.update(extra_metadata)

    return load_scifact_from_dataframes(
        corpus_df=pd.DataFrame(corpus_rows),
        queries_df=pd.DataFrame(query_rows),
        qrels_df=pd.DataFrame(qrel_rows),
        split=split,
        fingerprint=fingerprint,
        extra_metadata=meta,
    )


def _download_beir_scifact_zip(cache_dir: Path | None = None) -> Path:
    target_dir = cache_dir if cache_dir is not None else (Path.home() / ".cache" / "ragbench")
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "scifact.zip"
    if zip_path.exists():
        return zip_path

    req = urllib.request.Request(SCIFACT_BEIR_ZIP_URL, headers={"User-Agent": "RAGBench/1.1.0"})
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target_dir, prefix="scifact.", suffix=".tmp.zip", delete=False) as tf:
            tmp_path = Path(tf.name)
            with urllib.request.urlopen(req, timeout=60) as resp:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    tf.write(chunk)
            tf.flush()
        os.replace(tmp_path, zip_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return zip_path


def load_scifact(split: str = "test", cache_dir: Path | None = None) -> DatasetBundle:
    """Download and load SciFact, using Hugging Face Parquet with pure-Python BEIR JSONL fallback."""
    if split not in ("test", "train"):
        raise ValueError(f"Unsupported SciFact split '{split}'; expected 'test' or 'train'.")

    kwargs = {"cache_dir": str(cache_dir)} if cache_dir is not None else {}
    try:
        pd.io.parquet.get_engine("auto")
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
            extra_metadata={"loading_path": "hf_parquet"},
        )
    except ImportError:
        zip_path = _download_beir_scifact_zip(cache_dir=cache_dir)
        return load_scifact_from_zip(zip_path=zip_path, split=split)
