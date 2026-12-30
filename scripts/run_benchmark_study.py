from __future__ import annotations

import json
from pathlib import Path

from ragbench.experiments.matrix import build_12_config_matrix
from ragbench.experiments.runner import run_experiment
from ragbench.ingestion.scifact import load_scifact
from ragbench.storage.sqlite import SQLiteStore


def main() -> None:
    bundle = load_scifact(split="test")
    store = SQLiteStore("artifacts/ragbench.db")
    matrix = build_12_config_matrix()

    results = []
    for entry in matrix:
        run_id = f"{entry.exp_id}_{bundle.dataset_id}"
        print(f"Running {entry.exp_id}: {entry.description} ({run_id})...", flush=True)
        try:
            res = run_experiment(bundle=bundle, config=entry.config, store=store, run_id=run_id)
            res["exp_id"] = entry.exp_id
            res["description"] = entry.description
            results.append(res)
            agg = res["aggregate_metrics"]
            print(
                f"  -> Recall@10={agg['recall_at_10']:.4f} MRR={agg['mrr']:.4f} "
                f"nDCG@10={agg['ndcg_at_10']:.4f} MeanLat={agg['mean_latency_ms']:.2f}ms",
                flush=True,
            )
        except Exception as exc:
            print(f"  -> FAILED: {type(exc).__name__}: {exc}", flush=True)
            results.append(
                {
                    "exp_id": entry.exp_id,
                    "description": entry.description,
                    "run_id": run_id,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    out_path = Path("reports/scifact_12config_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved study results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
