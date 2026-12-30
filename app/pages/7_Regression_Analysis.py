from __future__ import annotations

import html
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
from ragbench.evaluation.regression import (
    RegressionThresholds,
    compare_experiments_for_regression,
)
from ragbench.reporting.drilldown import resolve_query_drilldown
from ragbench.reporting.export import export_regression_csv, export_regression_json

st.set_page_config(page_title="Regression Analysis | RAGBench", layout="wide")
init_session_state()
store = get_store()

experiments = [e for e in store.list_experiments() if e["status"] == "completed"]
render_app_header(
    "Regression Analysis",
    "Compare baseline vs. candidate runs for quality, latency, and per-question regressions",
    total_runs=len(experiments),
)

if not experiments:
    render_empty_experiments_state("Regression Analysis", key_prefix="reg")
    st.stop()

run_map = {
    e["run_id"]: (
        f"{e['run_id']} | {e['dataset_id']} | "
        f"{e['full_config'].get('chunking_method')} + {e['full_config'].get('retriever_type')}"
        f"{'+rerank' if e['full_config'].get('reranker_enabled') else ''} "
        f"(k={e['full_config'].get('top_k')})"
    )
    for e in experiments
}
run_ids = list(run_map.keys())

st.subheader("1. Select Baseline & Candidate Experiments")
if len(experiments) == 1:
    st.warning(
        "Only **1** completed experiment is stored in the database. "
        "Run a second experiment with a different chunking or retrieval configuration to compare two runs."
    )
    if st.button("Run Second Experiment", type="secondary"):
        st.switch_page("pages/3_Run_Experiments.py")

c_sel1, c_sel2 = st.columns(2)
baseline_id = c_sel1.selectbox("Baseline Experiment", run_ids, index=min(1, len(run_ids) - 1), format_func=lambda r: run_map[r])
candidate_id = c_sel2.selectbox("Candidate Experiment", run_ids, index=0, format_func=lambda r: run_map[r])
if baseline_id == candidate_id and len(experiments) > 1:
    st.info(f"Baseline and Candidate are both `{baseline_id}` — all metric deltas will be zero.")

with st.expander("Threshold Configuration", expanded=False):
    t1, t2, t3 = st.columns(3)
    q_warn = t1.number_input("Quality Warning Drop (%)", min_value=0.0, max_value=100.0, value=0.5, step=0.5)
    q_reg = t1.number_input("Quality Regression Drop (%)", min_value=0.1, max_value=100.0, value=2.0, step=0.5)
    l_warn = t2.number_input("Latency Warning Increase (%)", min_value=0.0, max_value=500.0, value=10.0, step=5.0)
    l_reg = t2.number_input("Latency Regression Increase (%)", min_value=1.0, max_value=500.0, value=20.0, step=5.0)
    i_warn = t3.number_input("Index Size Warning Increase (%)", min_value=0.0, max_value=500.0, value=25.0, step=5.0)
    i_reg = t3.number_input("Index Size Regression Increase (%)", min_value=1.0, max_value=500.0, value=50.0, step=5.0)

thresholds = RegressionThresholds(
    quality_warning_pct=float(q_warn),
    quality_regression_pct=float(q_reg),
    latency_warning_pct=float(l_warn),
    latency_regression_pct=float(l_reg),
    index_size_warning_pct=float(i_warn),
    index_size_regression_pct=float(i_reg),
)

b_act1, b_act2, _ = st.columns([1.2, 1.2, 2.0])
if b_act1.button("Compare Experiments", type="primary", use_container_width=True):
    report = compare_experiments_for_regression(
        store=store,
        baseline_run_id=baseline_id,
        candidate_run_id=candidate_id,
        thresholds=thresholds,
    )
    st.session_state["active_regression_report"] = report.to_dict()

report_dict = st.session_state.get("active_regression_report")
if report_dict is not None:
    if b_act2.button("Save Comparison", type="secondary", use_container_width=True):
        store.save_regression_comparison(report_dict)
        st.success(f"Saved comparison `{report_dict['comparison_id']}` to SQLite.")

    st.divider()
    compat = report_dict["compatibility"]
    overall = report_dict["overall_classification"]
    st.subheader(f"2. Regression Summary — `{overall}`")

    if not compat["compatible"]:
        st.error(f"Incompatible experiments: {'; '.join(compat['issues'])}")
    else:
        for warn in compat.get("warnings", []):
            st.warning(warn)
        if overall == "Regression":
            st.error(report_dict["summary_reason"])
        elif overall == "Warning":
            st.warning(report_dict["summary_reason"])
        elif overall == "Improved":
            st.success(report_dict["summary_reason"])
        else:
            st.info(report_dict["summary_reason"])

        deltas = report_dict["metric_deltas"]
        m_cols = st.columns(len(deltas))
        for idx, d in enumerate(deltas):
            cv = d["candidate_value"]
            ad = d["abs_delta"]
            pc = d["pct_change"]
            val_str = f"{cv:.4f}" if cv is not None and "bytes" not in d["metric_name"] and "latency" not in d["metric_name"] else (f"{cv:.2f}" if cv is not None else "N/A")
            if ad is not None and pc is not None:
                delta_str = f"{ad:+.4f} ({pc:+.1f}%)" if "bytes" not in d["metric_name"] and "latency" not in d["metric_name"] else f"{ad:+.2f} ({pc:+.1f}%)"
            elif ad is not None:
                delta_str = f"{ad:+.4f}"
            else:
                delta_str = d["classification"]
            delta_color = "normal" if d["higher_is_better"] else "inverse"
            m_cols[idx].metric(
                f"{d['display_name']} [{d['classification']}]",
                val_str,
                delta=delta_str,
                delta_color=delta_color,
            )

        q_deltas = [d for d in deltas if d["higher_is_better"] and d["baseline_value"] is not None]
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            if q_deltas:
                q_rows = []
                for d in q_deltas:
                    q_rows.append({"Metric": d["display_name"], "Run": "Baseline", "Value": d["baseline_value"]})
                    q_rows.append({"Metric": d["display_name"], "Run": "Candidate", "Value": d["candidate_value"]})
                fig_q = px.bar(
                    pd.DataFrame(q_rows),
                    x="Metric",
                    y="Value",
                    color="Run",
                    barmode="group",
                    title="Retrieval Quality: Baseline vs. Candidate",
                )
                st.plotly_chart(fig_q, use_container_width=True)
            else:
                st.info("Quality chart unavailable (Retrieval-Only Mode).")

        with c_chart2:
            lat_delta = next((d for d in deltas if d["metric_name"] == "mean_latency_ms"), None)
            if lat_delta and lat_delta["baseline_value"] is not None:
                lat_df = pd.DataFrame(
                    [
                        {"Run": "Baseline", "Mean Latency (ms)": lat_delta["baseline_value"]},
                        {"Run": "Candidate", "Mean Latency (ms)": lat_delta["candidate_value"]},
                    ]
                )
                fig_l = px.bar(lat_df, x="Run", y="Mean Latency (ms)", color="Run", title="Mean Query Latency (ms)")
                st.plotly_chart(fig_l, use_container_width=True)

        st.subheader("3. Per-Question Regression Breakdown")
        q_items = report_dict.get("query_comparisons", [])
        status_filter = st.selectbox("Filter Questions by Status", ["All", "Degraded", "Improved", "Unchanged"])
        filtered_q = q_items if status_filter == "All" else [q for q in q_items if q["status"] == status_filter]

        if not filtered_q:
            st.info(f"No questions with status '{status_filter}'.")
        else:
            q_df = pd.DataFrame(
                [
                    {
                        "query_id": q["query_id"],
                        "status": q["status"],
                        "mrr_delta": q["mrr_delta"],
                        "recall_delta": q["recall_delta"],
                        "ndcg_delta": q["ndcg_delta"],
                        "latency_delta_ms": round(q["latency_delta_ms"], 3),
                        "newly_retrieved_relevant": ", ".join(q["newly_retrieved_relevant"]) or "—",
                        "lost_relevant": ", ".join(q["lost_relevant"]) or "—",
                    }
                    for q in filtered_q
                ]
            )
            st.dataframe(q_df, use_container_width=True, hide_index=True)

            sel_qid = st.selectbox("Inspect Question Drill-Down", [q["query_id"] for q in filtered_q])
            sel_item = next(q for q in filtered_q if q["query_id"] == sel_qid)

            d_col1, d_col2, d_col3 = st.columns(3)
            d_col1.metric("Question Status", sel_item["status"])
            d_col2.metric("Newly Retrieved Relevant", len(sel_item["newly_retrieved_relevant"]))
            d_col3.metric("Lost Relevant", len(sel_item["lost_relevant"]))

            if sel_item["rank_changes"]:
                st.write("**Gold Passage Rank Changes:**")
                st.json(sel_item["rank_changes"])

            ds_bundle = st.session_state["datasets"].get(compat["dataset_id"])
            b_exp = store.get_experiment(report_dict["baseline_run_id"])
            c_exp = store.get_experiment(report_dict["candidate_run_id"])
            b_qr = store.get_query_result(report_dict["baseline_run_id"], sel_qid)
            c_qr = store.get_query_result(report_dict["candidate_run_id"], sel_qid)

            if b_qr and c_qr:
                b_drill = resolve_query_drilldown(b_qr, ds_bundle, b_exp["full_config"] if b_exp else {})
                c_drill = resolve_query_drilldown(c_qr, ds_bundle, c_exp["full_config"] if c_exp else {})
                if b_drill["query_text"]:
                    st.info(f"**Query:** {b_drill['query_text']}")
                p_left, p_right = st.columns(2)
                with p_left:
                    st.markdown("**Baseline Top Retrieved**")
                    for it in b_drill["retrieved_items"][:3]:
                        res = it["resolved"]
                        st.markdown(f"- Rank #{it['rank']} `{res.item_id}` (score={it['score']:.4f})")
                        if res.resolved and res.text:
                            st.markdown(f"<div class='passage-box'>{html.escape(res.text[:400])}</div>", unsafe_allow_html=True)
                with p_right:
                    st.markdown("**Candidate Top Retrieved**")
                    for it in c_drill["retrieved_items"][:3]:
                        res = it["resolved"]
                        st.markdown(f"- Rank #{it['rank']} `{res.item_id}` (score={it['score']:.4f})")
                        if res.resolved and res.text:
                            st.markdown(f"<div class='passage-box'>{html.escape(res.text[:400])}</div>", unsafe_allow_html=True)

        st.subheader("4. Export Regression Report")
        ex1, ex2 = st.columns(2)
        ex1.download_button(
            "Download Per-Question Regression (CSV)",
            data=export_regression_csv(report_dict),
            file_name=f"{report_dict['comparison_id']}_regression.csv",
            mime="text/csv",
            use_container_width=True,
        )
        ex2.download_button(
            "Download Full Regression Report (JSON)",
            data=export_regression_json(report_dict),
            file_name=f"{report_dict['comparison_id']}_regression.json",
            mime="application/json",
            use_container_width=True,
        )

saved = store.list_regression_comparisons()
if saved:
    st.divider()
    st.subheader("Saved Regression Comparisons")
    st.dataframe(pd.DataFrame(saved), use_container_width=True, hide_index=True)
    load_cmp_id = st.selectbox("Load Saved Comparison", [s["comparison_id"] for s in saved])
    if st.button("Load Selected Comparison"):
        loaded = store.get_regression_comparison(load_cmp_id)
        if loaded is not None:
            st.session_state["active_regression_report"] = loaded
            st.rerun()
