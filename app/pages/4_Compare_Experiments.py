from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import plotly.express as px
import streamlit as st

from app.state import get_store, init_session_state
from app.ui import render_app_header, render_empty_experiments_state
from ragbench.evaluation.stats import paired_comparison

st.set_page_config(page_title="Compare Experiments | RAGBench", layout="wide")
init_session_state()
store = get_store()

experiments = [e for e in store.list_experiments() if e["status"] == "completed"]
render_app_header(
    "Compare Experiments",
    "Side-by-side retrieval quality, latency, index footprint, and paired significance",
    total_runs=len(experiments),
)

if not experiments:
    render_empty_experiments_state("Compare Experiments", key_prefix="cmp")
    ref_path = Path(_ROOT) / "reports" / "scifact_12config_results.json"
    if ref_path.is_file():
        with st.expander("Reference Study: Precomputed 12-Config SciFact Benchmark (Read-Only)", expanded=False):
            st.caption(
                "Precomputed study data from `reports/scifact_12config_results.json` "
                "(CPU-only BEIR SciFact test split). These are reference study records, not live database runs."
            )
            ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
            ref_rows = [
                {
                    "exp_id": item.get("exp_id"),
                    "description": item.get("description"),
                    "recall_at_10": (item.get("aggregate_metrics") or {}).get("recall_at_10"),
                    "precision_at_10": (item.get("aggregate_metrics") or {}).get("precision_at_10"),
                    "mrr": (item.get("aggregate_metrics") or {}).get("mrr"),
                    "ndcg_at_10": (item.get("aggregate_metrics") or {}).get("ndcg_at_10"),
                    "mean_latency_ms": (item.get("aggregate_metrics") or {}).get("mean_latency_ms"),
                    "p95_latency_ms": (item.get("aggregate_metrics") or {}).get("p95_latency_ms"),
                }
                for item in ref_data
            ]
            st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)
    st.stop()

dataset_ids = sorted({e["dataset_id"] for e in experiments})
selected_dataset = st.selectbox(
    "Filter by Dataset",
    ["All Datasets (grouped)"] + dataset_ids,
    index=1 if len(dataset_ids) == 1 else 0,
)

if selected_dataset == "All Datasets (grouped)":
    if len(dataset_ids) > 1:
        st.warning("Multiple datasets selected. Metrics across different datasets are not directly comparable and are labeled by dataset.")
    filtered = experiments
else:
    filtered = [e for e in experiments if e["dataset_id"] == selected_dataset]

label_map = {}
for e in filtered:
    cfg = e["full_config"]
    rr = "+rerank" if cfg.get("reranker_enabled") else ""
    label_map[e["run_id"]] = (
        f"{e['run_id']} | {e['dataset_id']} | {cfg.get('chunking_method')} + {cfg.get('retriever_type')}{rr} (k={cfg.get('top_k')})"
    )

selected_runs = st.multiselect(
    "Select Experiments to Compare",
    options=list(label_map.keys()),
    default=list(label_map.keys())[:6],
    format_func=lambda rid: label_map[rid],
)

if not selected_runs:
    st.info("Select one or more experiments to compare.")
    st.stop()

rows = []
for e in filtered:
    if e["run_id"] not in selected_runs:
        continue
    cfg = e["full_config"]
    agg = e.get("aggregate_metrics") or {}
    res = e.get("resource_info") or {}
    k = cfg.get("top_k", 10)
    rr = "+rerank" if cfg.get("reranker_enabled") else ""
    is_eval = res.get("evaluation_mode") != "retrieval_only" and "mrr" in agg
    rows.append(
        {
            "run_id": e["run_id"],
            "label": f"{cfg.get('chunking_method')}+{cfg.get('retriever_type')}{rr} ({e['run_id'][-6:]})",
            "dataset_id": e["dataset_id"],
            "mode": "Evaluated" if is_eval else "Retrieval-Only",
            "chunking": cfg.get("chunking_method"),
            "retriever": cfg.get("retriever_type"),
            "reranker": bool(cfg.get("reranker_enabled", False)),
            "top_k": k,
            "recall_at_k": agg.get(f"recall_at_{k}") if is_eval else None,
            "precision_at_k": agg.get(f"precision_at_{k}") if is_eval else None,
            "mrr": agg.get("mrr") if is_eval else None,
            "ndcg_at_k": agg.get(f"ndcg_at_{k}") if is_eval else None,
            "mean_latency_ms": agg.get("mean_latency_ms", 0.0),
            "p95_latency_ms": agg.get("p95_latency_ms", 0.0),
            "total_time_s": res.get("total_experiment_time_s", 0.0),
            "build_time_s": e.get("build_time_s", 0.0),
            "index_size_mb": (e.get("index_size_bytes") or 0) / (1024 * 1024),
            "index_size_method": res.get("index_size_method", "n/a"),
            "num_chunks": res.get("num_chunks", 0),
        }
    )

df = pd.DataFrame(rows)
st.subheader("Comparison Table")
st.dataframe(df.drop(columns=["label"]), use_container_width=True, hide_index=True)

st.caption("Trade-off note: Optimal configuration depends on your latency SLA, recall target, and corpus characteristics.")

eval_df = df[df["mode"] == "Evaluated"]
c1, c2 = st.columns(2)
with c1:
    if eval_df.empty:
        st.info("Selected runs are in Retrieval-Only Mode (no gold qrels); quality metric charts are suppressed.")
    else:
        melted_q = eval_df.melt(
            id_vars=["label", "dataset_id"],
            value_vars=["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k"],
            var_name="metric",
            value_name="score",
        )
        fig_q = px.bar(
            melted_q,
            x="label",
            y="score",
            color="metric",
            barmode="group",
            title="Retrieval Quality Metrics",
        )
        st.plotly_chart(fig_q, use_container_width=True)

with c2:
    if eval_df.empty:
        st.info("Quality vs. Latency scatter is unavailable for Retrieval-Only runs.")
    else:
        fig_lat = px.scatter(
            eval_df,
            x="mean_latency_ms",
            y="mrr",
            color="dataset_id",
            size="index_size_mb" if eval_df["index_size_mb"].max() > 0 else None,
            hover_name="run_id",
            hover_data=["p95_latency_ms", "recall_at_k", "ndcg_at_k"],
            text="label",
            title="Quality (MRR) vs. Mean Query Latency (ms)",
        )
        fig_lat.update_traces(textposition="top center")
        st.plotly_chart(fig_lat, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    melted_l = df.melt(
        id_vars=["label"],
        value_vars=["mean_latency_ms", "p95_latency_ms"],
        var_name="latency_type",
        value_name="ms",
    )
    fig_b = px.bar(melted_l, x="label", y="ms", color="latency_type", barmode="group", title="Mean vs. P95 Query Latency (ms)")
    st.plotly_chart(fig_b, use_container_width=True)
with c4:
    fig_s = px.bar(
        df,
        x="label",
        y="index_size_mb",
        color="dataset_id",
        hover_data=["index_size_method", "total_time_s"],
        title="Index Footprint (MB) — Dense float32 bytes / BM25 pickle estimate",
    )
    st.plotly_chart(fig_s, use_container_width=True)

if len(selected_runs) == 2:
    st.divider()
    st.subheader("Paired Statistical Comparison (2 Selected Runs)")
    exp_a = next(e for e in filtered if e["run_id"] == selected_runs[0])
    exp_b = next(e for e in filtered if e["run_id"] == selected_runs[1])
    if exp_a["dataset_id"] != exp_b["dataset_id"]:
        st.warning("Paired statistical comparison requires two runs on the same dataset.")
    elif (exp_a.get("resource_info") or {}).get("evaluation_mode") == "retrieval_only" or (exp_b.get("resource_info") or {}).get("evaluation_mode") == "retrieval_only":
        st.info("Paired quality comparison is unavailable for Retrieval-Only runs (no gold qrels).")
    else:
        qr_a = {r["query_id"]: r["metrics"] for r in store.get_query_results(exp_a["run_id"])}
        qr_b = {r["query_id"]: r["metrics"] for r in store.get_query_results(exp_b["run_id"])}
        common_q = sorted(set(qr_a.keys()) & set(qr_b.keys()))
        if common_q:
            metric_choice = st.selectbox(
                "Paired Metric",
                ["mrr", f"recall_at_{exp_a['full_config'].get('top_k', 10)}", f"ndcg_at_{exp_a['full_config'].get('top_k', 10)}"],
            )
            scores_a = [float(qr_a[q].get(metric_choice, 0.0)) for q in common_q]
            scores_b = [float(qr_b[q].get(metric_choice, 0.0)) for q in common_q]
            stat = paired_comparison(scores_a, scores_b)
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Mean Diff (B - A)", f"{stat['mean_diff']:+.4f}")
            s2.metric("95% Bootstrap CI", f"[{stat['ci_low']:+.4f}, {stat['ci_high']:+.4f}]")
            s3.metric("Paired p-value", f"{stat['p_value']:.4f}")
            s4.metric("Wins (B / A / Ties)", f"{stat['wins_b']} / {stat['wins_a']} / {stat['ties']}")
            st.caption(stat["assumption"])
