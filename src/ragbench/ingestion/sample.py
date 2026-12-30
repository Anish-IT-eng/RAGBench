from __future__ import annotations

from pathlib import Path

from ragbench.domain.models import DatasetBundle
from ragbench.ingestion.custom import load_custom_dataset_from_bytes

_DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "sample"


def _resolve_default_sample_dir() -> Path:
    if _DEFAULT_SAMPLE_DIR.is_dir():
        return _DEFAULT_SAMPLE_DIR
    cwd_candidate = Path.cwd() / "data" / "sample"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return _DEFAULT_SAMPLE_DIR


def load_bundled_sample(sample_dir: Path | None = None) -> DatasetBundle:
    """Load the bundled 10-document offline sample dataset."""
    root = sample_dir or _resolve_default_sample_dir()
    corpus_path = root / "corpus.jsonl"
    queries_path = root / "queries.jsonl"
    qrels_path = root / "qrels.tsv"
    for p in (corpus_path, queries_path, qrels_path):
        if not p.exists():
            raise FileNotFoundError(f"Bundled sample file missing: {p}")

    bundle = load_custom_dataset_from_bytes(
        dataset_name="ragbench_sample",
        corpus_bytes=corpus_path.read_bytes(),
        corpus_filename="corpus.jsonl",
        queries_bytes=queries_path.read_bytes(),
        queries_filename="queries.jsonl",
        qrels_bytes=qrels_path.read_bytes(),
        qrels_filename="qrels.tsv",
        granularity="document",
    )
    bundle.dataset_id = "ragbench_sample_v1"
    bundle.name = "RAGBench Bundled Sample (Offline)"
    bundle.metadata["source"] = "bundled_sample"
    return bundle
