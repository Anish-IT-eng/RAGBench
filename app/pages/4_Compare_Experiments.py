from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import plotly.express as px
import streamlit as st

from app.state import get_store, init_session_state
from ragbench.evaluation.stats import paired_comparison

st.set_page_config(page_title="Compare Experiments | RAGBench", layout="wide")
init_session_state()
store = get_store()

st.title("Compare Experiments")
st.caption("Side-by-side quality, latency, index size, and build-time comparison.")

experiments = [e for e in store.list_experiments() if e["status"] == "completed"]
if not experiments:
    st.info("No completed experiments found. Run at least one experiment first.")
    st.stop()

dataset_ids = sorted({e["dataset_id"] for e in experiments})
selected_dataset = st.selectbox("Filter by Dataset", ["All Datasets (grouped)"] + dataset_ids, index=1 if len(dataset_ids) == 1 else 0)

if selected_dataset == "All Datasets (grouped)":
    if len(dataset_ids) > 1:
        st.warning("Multiple datasets selected. Metrics across different datasets are not directly comparable and are labeled by dataset.")
    filtered = experiments
else:
    filtered = [e for e in experiments if e["dataset_id"] == selected_dataset]

label_map = {}
for e in filtered:
    cfg = e["full_config"]
    label_map[e["run_id"]] = (
        f"{e['run_id']} | {e['dataset_id']} | {cfg.get('chunking_method')} + {cfg.get('retriever_type')} (k={cfg.get('top_k')})"
    )

selected_runs = st.multiselect(
    "Select Experiments to Compare",
    options=list(label_map.keys()),
    default=list(label_map.keys())[:5],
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
    rows.append(
        {
            "run_id": e["run_id"],
            "label": f"{cfg.get('chunking_method')}+{cfg.get('retriever_type')} ({e['run_id'][-6:]})",
            "dataset_id": e["dataset_id"],
            "chunking": cfg.get("chunking_method"),
            "retriever": cfg.get("retriever_type"),
            "reranker": bool(cfg.get("reranker_enabled", False)),
            "top_k": k,
            "recall_at_k": agg.get(f"recall_at_{k}", 0.0),
            "precision_at_k": agg.get(f"precision_at_{k}", 0.0),
            "mrr": agg.get("mrr", 0.0),
            "ndcg_at_k": agg.get(f"ndcg_at_{k}", 0.0),
            "hit_rate_at_k": agg.get(f"hit_rate_at_{k}"),
            "map_at_k": agg.get(f"map_at_{k}"),
            "mean_latency_ms": agg.get("mean_latency_ms", 0.0),
            "p95_latency_ms": agg.get("p95_latency_ms", 0.0),
            "build_time_s": e.get("build_time_s", 0.0),
            "index_size_mb": (e.get("index_size_bytes") or 0) / (1024 * 1024),
            "index_size_method": res.get("index_size_method", "n/a"),
            "num_chunks": res.get("num_chunks", 0),
        }
    )

df = pd.DataFrame(rows)
st.subheader("Comparison Table")
st.dataframe(df.drop(columns=["label"]), use_container_width=True, hide_index=True)

c1, c2 = st.columns(2)
with c1:
    melted_q = df.melt(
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
    fig_lat = px.scatter(
        df,
        x="mean_latency_ms",
        y="mrr",
        color="dataset_id",
        size="index_size_mb" if df["index_size_mb"].max() > 0 else None,
        hover_name="run_id",
        text="label",
        title="Quality (MRR) vs Mean Query Latency (ms)",
    )
    fig_lat.update_traces(textposition="top center")
    st.plotly_chart(fig_lat, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    fig_b = px.bar(df, x="label", y="build_time_s", color="dataset_id", title="Build Time (s)")
    st.plotly_chart(fig_b, use_container_width=True)
with c4:
    fig_s = px.bar(
        df,
        x="label",
        y="index_size_mb",
        color="dataset_id",
        hover_data=["index_size_method"],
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
    else:
        qr_a = {r["query_id"]: r["metrics"] for r in store.get_query_results(exp_a["run_id"])}
        qr_b = {r["query_id"]: r["metrics"] for r in store.get_query_results(exp_b["run_id"])}
        common_q = sorted(set(qr_a.keys()) & set(qr_b.keys()))
        if common_q:
            metric_choice = st.selectbox("Paired Metric", ["mrr", f"recall_at_{exp_a['full_config'].get('top_k', 10)}", f"ndcg_at_{exp_a['full_config'].get('top_k', 10)}"])
            scores_a = [float(qr_a[q].get(metric_choice, 0.0)) for q in common_q]
            scores_b = [float(qr_b[q].get(metric_choice, 0.0)) for q in common_q]
            stat = paired_comparison(scores_a, scores_b)
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Mean Diff (B - A)", f"{stat['mean_diff']:+.4f}")
            s2.metric("95% Bootstrap CI", f"[{stat['ci_low']:+.4f}, {stat['ci_high']:+.4f}]")
            s3.metric("Paired p-value", f"{stat['p_value']:.4f}")
            s4.metric("Wins (B / A / Ties)", f"{stat['wins_b']} / {stat['wins_a']} / {stat['ties']}")
            st.caption(stat["assumption"])
