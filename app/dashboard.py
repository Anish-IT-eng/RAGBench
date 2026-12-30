from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import plotly.express as px
import streamlit as st

from app.state import get_store, init_session_state, register_dataset
from app.ui import render_app_header
from ragbench.ingestion.sample import load_bundled_sample

st.set_page_config(
    page_title="RAGBench — Overview",
    page_icon="📊",
    layout="wide",
)

init_session_state()
store = get_store()

datasets = store.list_datasets()
experiments = store.list_experiments()
completed = [e for e in experiments if e["status"] == "completed"]
failed = [e for e in experiments if e["status"] == "failed"]

render_app_header(
    "Overview",
    "Measure, compare, and optimize document & passage retrieval pipelines",
    total_runs=len(experiments),
)

intro_col, action_col = st.columns([2.2, 1])
with intro_col:
    st.markdown(
        """
        <div class="rag-hero">
            <div class="rag-hero-title">Reproducible RAG Retrieval Evaluation Workbench</div>
            <p class="rag-hero-desc">
                Benchmark chunking strategies (<code>fixed</code>, <code>sentence</code>, <code>section</code>)
                and retrieval pipelines (<code>BM25</code>, <code>Dense</code>, <code>Hybrid RRF</code>,
                <code>Cross-Encoder</code>) with stage-separated latency and SQLite experiment tracking.
            </p>
            <div class="rag-pipeline-pills">
                <span class="rag-pill">1. Load Dataset</span>
                <span class="rag-pill-arrow">&rarr;</span>
                <span class="rag-pill">2. Configure Pipeline</span>
                <span class="rag-pill-arrow">&rarr;</span>
                <span class="rag-pill">3. Run &amp; Persist</span>
                <span class="rag-pill-arrow">&rarr;</span>
                <span class="rag-pill">4. Compare &amp; Drill-Down</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with action_col:
    st.markdown("##### Quick Start")
    if st.button("Load Bundled Offline Sample (10 Docs)", type="primary", use_container_width=True):
        bundle = load_bundled_sample()
        register_dataset(bundle)
        st.success(f"Loaded `{bundle.dataset_id}` ({len(bundle.documents)} docs, {len(bundle.queries)} queries).")
    q1, q2 = st.columns(2)
    with q1:
        if st.button("Datasets", use_container_width=True):
            st.switch_page("pages/1_Dataset_Manager.py")
    with q2:
        if st.button("Run Pipeline", use_container_width=True):
            st.switch_page("pages/3_Run_Experiments.py")

st.divider()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Datasets", len(datasets))
k2.metric("Total Experiments", len(experiments))
k3.metric("Completed Runs", len(completed))
latest_status = experiments[0]["status"].upper() if experiments else "NONE"
k4.metric("Latest Run Status", latest_status, delta=f"{len(failed)} failed" if failed else None, delta_color="inverse")

if not experiments:
    st.info(
        "No experiments recorded yet. Click **Load Bundled Offline Sample (10 Docs)** above or open "
        "**Dataset Manager** to load a corpus and run your first experiment."
    )
    st.stop()

if completed:
    evaluated_runs = [
        e for e in completed
        if (e.get("resource_info") or {}).get("evaluation_mode") != "retrieval_only"
        and "mrr" in (e.get("aggregate_metrics") or {})
    ]
    if evaluated_runs:
        def _best_for(metric_fn):
            return max(evaluated_runs, key=metric_fn)

        best_recall_run = _best_for(
            lambda e: float((e.get("aggregate_metrics") or {}).get(f"recall_at_{e['full_config'].get('top_k', 10)}", -1.0))
        )
        best_mrr_run = _best_for(lambda e: float((e.get("aggregate_metrics") or {}).get("mrr", -1.0)))
        best_ndcg_run = _best_for(
            lambda e: float((e.get("aggregate_metrics") or {}).get(f"ndcg_at_{e['full_config'].get('top_k', 10)}", -1.0))
        )

        st.subheader("Best Observed Retrieval Quality (Across Evaluated Runs)")
        b1, b2, b3 = st.columns(3)

        rk = best_recall_run["full_config"].get("top_k", 10)
        b1.metric(
            f"Best Recall@{rk}",
            f"{(best_recall_run.get('aggregate_metrics') or {}).get(f'recall_at_{rk}', 0.0):.4f}",
            help=f"Run: {best_recall_run['run_id']} ({best_recall_run['dataset_id']})",
        )
        b1.caption(
            f"`{best_recall_run['run_id']}` &middot; {best_recall_run['full_config'].get('chunking_method')} + "
            f"{best_recall_run['full_config'].get('retriever_type')}"
            f"{' + rerank' if best_recall_run['full_config'].get('reranker_enabled') else ''}"
        )

        b2.metric(
            "Best MRR",
            f"{(best_mrr_run.get('aggregate_metrics') or {}).get('mrr', 0.0):.4f}",
            help=f"Run: {best_mrr_run['run_id']} ({best_mrr_run['dataset_id']})",
        )
        b2.caption(
            f"`{best_mrr_run['run_id']}` &middot; {best_mrr_run['full_config'].get('chunking_method')} + "
            f"{best_mrr_run['full_config'].get('retriever_type')}"
        )

        nk = best_ndcg_run["full_config"].get("top_k", 10)
        b3.metric(
            f"Best nDCG@{nk}",
            f"{(best_ndcg_run.get('aggregate_metrics') or {}).get(f'ndcg_at_{nk}', 0.0):.4f}",
            help=f"Run: {best_ndcg_run['run_id']} ({best_ndcg_run['dataset_id']})",
        )
        b3.caption(
            f"`{best_ndcg_run['run_id']}` &middot; {best_ndcg_run['full_config'].get('chunking_method')} + "
            f"{best_ndcg_run['full_config'].get('retriever_type')}"
        )

        chart_rows = []
        for e in evaluated_runs[:20]:
            cfg = e["full_config"]
            agg = e.get("aggregate_metrics") or {}
            k = cfg.get("top_k", 10)
            chart_rows.append(
                {
                    "run_label": f"{e['run_id']} ({cfg.get('chunking_method')}+{cfg.get('retriever_type')})",
                    "dataset_id": e["dataset_id"],
                    "MRR": float(agg.get("mrr", 0.0)),
                    "Recall@K": float(agg.get(f"recall_at_{k}", 0.0)),
                    "mean_latency_ms": float(agg.get("mean_latency_ms", 0.0)),
                }
            )
        chart_df = pd.DataFrame(chart_rows)
        fig = px.scatter(
            chart_df,
            x="mean_latency_ms",
            y="MRR",
            color="dataset_id",
            size="Recall@K",
            hover_name="run_label",
            title="Stored Benchmark Overview: Quality (MRR) vs. Mean Query Latency (ms)",
        )
        fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Completed runs are in Retrieval-Only Mode (no gold qrels); quality metrics are suppressed.")

st.subheader("Recent Experiment Activity")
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
            "reranker": bool(cfg.get("reranker_enabled", False)),
            "top_k": k,
            "recall@k": agg.get(f"recall_at_{k}"),
            "mrr": agg.get("mrr"),
            "ndcg@k": agg.get(f"ndcg_at_{k}"),
            "mean_latency_ms": agg.get("mean_latency_ms"),
            "started_at": e["started_at"],
        }
    )
st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
