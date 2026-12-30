from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import streamlit as st

from app.state import get_store, init_session_state

st.set_page_config(
    page_title="RAGBench — Retrieval Evaluation Workbench",
    page_icon="📊",
    layout="wide",
)

init_session_state()
store = get_store()

st.title("RAGBench — Retrieval Evaluation Workbench")
st.caption("Measure. Compare. Optimize. | Reproducible Document Retrieval Benchmarking")

datasets = store.list_datasets()
experiments = store.list_experiments()
completed = [e for e in experiments if e["status"] == "completed"]
failed = [e for e in experiments if e["status"] == "failed"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Registered Datasets", len(datasets))
col2.metric("Total Experiments", len(experiments))
col3.metric("Completed Runs", len(completed))
col4.metric("Failed Runs", len(failed))

st.divider()

if not experiments:
    st.info(
        "No experiments recorded yet. Start by loading a dataset in **Dataset Manager**, "
        "configuring a pipeline in **Pipeline Configuration**, and executing it in **Run Experiments**."
    )
else:
    left, right = st.columns(2)

    with left:
        st.subheader("Latest Experiment")
        latest = experiments[0]
        cfg = latest["full_config"]
        st.markdown(
            f"- **Run ID:** `{latest['run_id']}`\n"
            f"- **Dataset:** `{latest['dataset_id']}`\n"
            f"- **Status:** `{latest['status']}`\n"
            f"- **Pipeline:** `{cfg.get('chunking_method')}` chunking + `{cfg.get('retriever_type')}` (top-{cfg.get('top_k')})\n"
            f"- **Started:** `{latest['started_at']}`"
        )
        if latest["status"] == "completed" and latest.get("aggregate_metrics"):
            agg = latest["aggregate_metrics"]
            k = cfg.get("top_k", 10)
            m1, m2, m3 = st.columns(3)
            m1.metric(f"Recall@{k}", f"{agg.get(f'recall_at_{k}', 0.0):.4f}")
            m2.metric("MRR", f"{agg.get('mrr', 0.0):.4f}")
            m3.metric("Mean Latency", f"{agg.get('mean_latency_ms', 0.0):.2f} ms")
        elif latest.get("error_message"):
            st.error(f"Failure reason: {latest['error_message']}")

    with right:
        st.subheader("Best Observed Retrieval Quality")
        if not completed:
            st.warning("No completed experiments yet.")
        else:
            rank_by = st.selectbox(
                "Rank Best By",
                ["MRR (highest)", "Recall@K (highest)", "nDCG@K (highest)", "Mean Latency (lowest)"],
                index=0,
            )

            def _score_run(e: dict) -> float:
                agg = e.get("aggregate_metrics") or {}
                rk = e["full_config"].get("top_k", 10)
                if rank_by.startswith("Recall"):
                    return float(agg.get(f"recall_at_{rk}", -1.0))
                if rank_by.startswith("nDCG"):
                    return float(agg.get(f"ndcg_at_{rk}", -1.0))
                if rank_by.startswith("Mean Latency"):
                    return -float(agg.get("mean_latency_ms", 1e9))
                return float(agg.get("mrr", -1.0))

            best_run = max(completed, key=_score_run)
            best_agg = best_run.get("aggregate_metrics") or {}
            best_cfg = best_run["full_config"]
            k = best_cfg.get("top_k", 10)
            st.markdown(
                f"- **MRR:** `{best_agg.get('mrr', 0.0):.4f}` | **Recall@{k}:** `{best_agg.get(f'recall_at_{k}', 0.0):.4f}` | **nDCG@{k}:** `{best_agg.get(f'ndcg_at_{k}', 0.0):.4f}`\n"
                f"- **Mean Latency:** `{best_agg.get('mean_latency_ms', 0.0):.2f} ms`\n"
                f"- **Run ID:** `{best_run['run_id']}` (`{best_run['dataset_id']}`)\n"
                f"- **Configuration:** `{best_cfg.get('chunking_method')}` "
                f"(size={best_cfg.get('chunk_size')}, overlap={best_cfg.get('chunk_overlap')}) + "
                f"`{best_cfg.get('retriever_type')}` (reranker={best_cfg.get('reranker_enabled', False)})"
            )

    st.subheader("Recent Experiment History")
    history_rows = []
    for e in experiments[:20]:
        cfg = e["full_config"]
        agg = e.get("aggregate_metrics") or {}
        k = cfg.get("top_k", 10)
        history_rows.append(
            {
                "run_id": e["run_id"],
                "dataset_id": e["dataset_id"],
                "status": e["status"],
                "chunking": cfg.get("chunking_method"),
                "retriever": cfg.get("retriever_type"),
                "top_k": k,
                "recall@k": agg.get(f"recall_at_{k}"),
                "mrr": agg.get("mrr"),
                "mean_latency_ms": agg.get("mean_latency_ms"),
                "started_at": e["started_at"],
            }
        )
    st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
