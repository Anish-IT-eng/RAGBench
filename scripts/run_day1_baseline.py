from __future__ import annotations

import json
import time
from pathlib import Path

from ragbench.domain.models import PipelineConfig
from ragbench.experiments.runner import run_bm25_experiment
from ragbench.ingestion.scifact import load_scifact
from ragbench.storage.sqlite import SQLiteStore


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_scifact(split="test")
    load_time_s = time.perf_counter() - t0

    config = PipelineConfig(
        chunking_method="fixed",
        chunk_size=256,
        chunk_overlap=32,
        chunk_unit="words",
        retriever_type="bm25",
        top_k=10,
        seed=42,
    )

    db_path = Path("artifacts/ragbench_day1.db")
    store = SQLiteStore(db_path)
    result = run_bm25_experiment(bundle=bundle, config=config, store=store)
    result["dataset_load_time_s"] = load_time_s
    result["dataset_stats"] = {
        "documents": len(bundle.documents),
        "queries": len(bundle.queries),
        "qrels": len(bundle.qrels),
        "fingerprint": bundle.fingerprint,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
