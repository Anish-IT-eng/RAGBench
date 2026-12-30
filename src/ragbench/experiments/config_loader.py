from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import Any

from ragbench.domain.models import DatasetBundle, PipelineConfig
from ragbench.domain.validation import ConfigValidationError, validate_pipeline_config
from ragbench.experiments.runner import run_experiment
from ragbench.ingestion.custom import load_custom_dataset_from_bytes
from ragbench.ingestion.sample import load_bundled_sample
from ragbench.ingestion.scifact import load_scifact
from ragbench.storage.sqlite import SQLiteStore

_PIPELINE_FIELDS = {f.name for f in fields(PipelineConfig)}
_TOP_LEVEL_KEYS = {
    "dataset",
    "split",
    "dataset_name",
    "corpus_path",
    "queries_path",
    "qrels_path",
    "granularity",
    "description",
    "pipeline",
    "run_id",
    "db_path",
    "cache_dir",
}


@dataclass(slots=True)
class LoadedExperimentConfig:
    """Validated experiment specification parsed from a JSON configuration file."""

    dataset: str
    split: str
    dataset_name: str
    corpus_path: str | None
    queries_path: str | None
    qrels_path: str | None
    granularity: str
    description: str
    pipeline: PipelineConfig
    run_id: str | None
    db_path: str
    cache_dir: str


def parse_experiment_config_dict(raw: dict[str, Any]) -> LoadedExperimentConfig:
    """Validate and deserialize a raw dictionary into a LoadedExperimentConfig."""
    if not isinstance(raw, dict):
        raise ConfigValidationError("Experiment configuration must be a JSON object.")

    unknown_top = set(raw.keys()) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise ConfigValidationError(f"Unknown top-level configuration key(s): {sorted(unknown_top)}")

    dataset = raw.get("dataset", "sample")
    if dataset not in ("sample", "scifact", "custom"):
        raise ConfigValidationError(
            f"Unsupported dataset '{dataset}'; expected 'sample', 'scifact', or 'custom'."
        )

    pipeline_raw = raw.get("pipeline")
    if not isinstance(pipeline_raw, dict):
        raise ConfigValidationError("Configuration must include a 'pipeline' object.")

    unknown_pipe = set(pipeline_raw.keys()) - _PIPELINE_FIELDS
    if unknown_pipe:
        raise ConfigValidationError(f"Unknown pipeline parameter(s): {sorted(unknown_pipe)}")

    # Support flat or nested PipelineConfig values with explicit validation
    try:
        pipeline = PipelineConfig(**pipeline_raw)
    except TypeError as exc:
        raise ConfigValidationError(f"Invalid pipeline configuration: {exc}") from exc

    if not isinstance(pipeline.chunk_size, int) or isinstance(pipeline.chunk_size, bool):
        raise ConfigValidationError("pipeline.chunk_size must be an integer.")
    if not isinstance(pipeline.chunk_overlap, int) or isinstance(pipeline.chunk_overlap, bool):
        raise ConfigValidationError("pipeline.chunk_overlap must be an integer.")
    if not isinstance(pipeline.top_k, int) or isinstance(pipeline.top_k, bool):
        raise ConfigValidationError("pipeline.top_k must be an integer.")
    if not isinstance(pipeline.seed, int) or isinstance(pipeline.seed, bool):
        raise ConfigValidationError("pipeline.seed must be an integer.")
    if not isinstance(pipeline.reranker_enabled, bool):
        raise ConfigValidationError("pipeline.reranker_enabled must be a boolean.")

    validate_pipeline_config(pipeline)

    corpus_path = raw.get("corpus_path")
    queries_path = raw.get("queries_path")
    qrels_path = raw.get("qrels_path")
    if dataset == "custom" and (not corpus_path or not queries_path):
        raise ConfigValidationError("Custom dataset config requires 'corpus_path' and 'queries_path'.")

    return LoadedExperimentConfig(
        dataset=dataset,
        split=str(raw.get("split", "test")),
        dataset_name=str(raw.get("dataset_name", "custom_cli_dataset")),
        corpus_path=str(corpus_path) if corpus_path else None,
        queries_path=str(queries_path) if queries_path else None,
        qrels_path=str(qrels_path) if qrels_path else None,
        granularity=str(raw.get("granularity", "document")),
        description=str(raw.get("description", "")),
        pipeline=pipeline,
        run_id=str(raw["run_id"]) if raw.get("run_id") else None,
        db_path=str(raw.get("db_path", "artifacts/ragbench.db")),
        cache_dir=str(raw.get("cache_dir", "artifacts/cache/embeddings")),
    )


def load_experiment_config_file(config_path: Path | str) -> LoadedExperimentConfig:
    """Read and validate a JSON experiment configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: '{path}'.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"Invalid JSON in '{path}': {exc}") from exc
    return parse_experiment_config_dict(raw)


def _load_bundle_for_config(cfg: LoadedExperimentConfig) -> DatasetBundle:
    if cfg.dataset == "sample":
        return load_bundled_sample()
    if cfg.dataset == "scifact":
        return load_scifact(split=cfg.split)
    assert cfg.corpus_path and cfg.queries_path
    c_path = Path(cfg.corpus_path)
    q_path = Path(cfg.queries_path)
    r_path = Path(cfg.qrels_path) if cfg.qrels_path else None
    return load_custom_dataset_from_bytes(
        dataset_name=cfg.dataset_name,
        corpus_bytes=c_path.read_bytes(),
        corpus_filename=c_path.name,
        queries_bytes=q_path.read_bytes(),
        queries_filename=q_path.name,
        qrels_bytes=r_path.read_bytes() if r_path else None,
        qrels_filename=r_path.name if r_path else None,
        granularity=cfg.granularity,
        description=cfg.description,
    )


def run_from_config_file(
    config_path: Path | str,
    db_path_override: Path | str | None = None,
    run_id_override: str | None = None,
) -> dict[str, Any]:
    """Load a JSON config file and execute it through the unified experiment runner."""
    cfg = load_experiment_config_file(config_path)
    bundle = _load_bundle_for_config(cfg)
    store = SQLiteStore(db_path_override or cfg.db_path)
    return run_experiment(
        bundle=bundle,
        config=cfg.pipeline,
        store=store,
        run_id=run_id_override or cfg.run_id,
        cache_dir=cfg.cache_dir,
    )
