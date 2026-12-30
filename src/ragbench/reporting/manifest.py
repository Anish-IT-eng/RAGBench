from __future__ import annotations

import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np

from ragbench.domain.models import DatasetBundle, PipelineConfig


def build_reproducibility_manifest(
    bundle: DatasetBundle,
    config: PipelineConfig,
    run_id: str,
    software_version: str,
    embedding_revision: str | None = None,
    reranker_revision: str | None = None,
) -> dict[str, Any]:
    """Build a structured reproducibility manifest for an experiment run."""
    torch_version = None
    cuda_available = False
    try:
        import torch

        torch_version = getattr(torch, "__version__", None)
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        pass

    transformers_version = None
    try:
        import transformers

        transformers_version = getattr(transformers, "__version__", None)
    except Exception:
        pass

    return {
        "manifest_version": "1.1",
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "dataset_id": bundle.dataset_id,
            "name": bundle.name,
            "version": bundle.version,
            "split": bundle.split,
            "granularity": bundle.granularity,
            "fingerprint": bundle.fingerprint,
            "num_documents": len(bundle.documents),
            "num_queries": len(bundle.queries),
            "num_qrels": len(bundle.qrels),
        },
        "configuration": config.to_dict(),
        "models": {
            "embedding_model": config.embedding_model,
            "embedding_revision": embedding_revision,
            "reranker_enabled": config.reranker_enabled,
            "reranker_model": config.reranker_model if config.reranker_enabled else None,
            "reranker_revision": reranker_revision if config.reranker_enabled else None,
        },
        "seed": config.seed,
        "software": {
            "ragbench": software_version,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch_version,
            "transformers": transformers_version,
        },
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "cpu_count": os.cpu_count(),
            "cuda_available": cuda_available,
        },
    }
