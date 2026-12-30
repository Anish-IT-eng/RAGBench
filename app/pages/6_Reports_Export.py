from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import streamlit as st

from app.state import get_store, init_session_state
from app.ui import render_app_header, render_empty_experiments_state
from ragbench.reporting.export import (
    export_comparison_csv,
    export_experiment_json,
    export_query_results_csv,
)

st.set_page_config(page_title="Reports & Export | RAGBench", layout="wide")
init_session_state()
store = get_store()

experiments = [e for e in store.list_experiments() if e["status"] == "completed"]
render_app_header(
    "Reports & Export",
    "Download persisted query-level CSVs, summaries, and reproducibility manifests",
    total_runs=len(experiments),
)

if not experiments:
    render_empty_experiments_state("Reports & Export", key_prefix="exp")
    st.stop()

run_map = {
    e["run_id"]: f"{e['run_id']} | {e['dataset_id']} | {e['full_config'].get('chunking_method')} + {e['full_config'].get('retriever_type')}"
    for e in experiments
}

st.subheader("Single Experiment Export")
selected_run = st.selectbox("Select Experiment", list(run_map.keys()), format_func=lambda r: run_map[r])
exp_rec = store.get_experiment(selected_run) or {}
summary_rec = store.get_run_summary(selected_run) or {}

m1, m2, m3, m4 = st.columns(4)
m1.metric("Run ID", selected_run)
m2.metric("Dataset", exp_rec.get("dataset_id", "n/a"))
m3.metric("Seed", str(exp_rec.get("seed", "n/a")))
m4.metric("Software Version", str(exp_rec.get("software_version", "n/a")))

c1, c2, c3 = st.columns(3)
with c1:
    csv_data = export_query_results_csv(store, selected_run)
    st.download_button(
        label="Download Query-Level Results (CSV)",
        data=csv_data,
        file_name=f"{selected_run}_query_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
with c2:
    json_data = export_experiment_json(store, selected_run)
    st.download_button(
        label="Download Config & Summary (JSON)",
        data=json_data,
        file_name=f"{selected_run}_summary.json",
        mime="application/json",
        use_container_width=True,
    )
with c3:
    manifest = (summary_rec.get("resource_info") or {}).get("reproducibility_manifest")
    if manifest is None:
        ds_rec = store.get_dataset(exp_rec.get("dataset_id", "")) or {}
        manifest = {
            "run_id": selected_run,
            "dataset_fingerprint": ds_rec.get("fingerprint"),
            "configuration": exp_rec.get("full_config"),
            "seed": exp_rec.get("seed"),
            "software_version": exp_rec.get("software_version"),
            "model_revision": exp_rec.get("model_revision"),
        }
    st.download_button(
        label="Download Reproducibility Manifest (JSON)",
        data=json.dumps(manifest, indent=2, sort_keys=True),
        file_name=f"{selected_run}_manifest.json",
        mime="application/json",
        use_container_width=True,
    )

st.divider()
st.subheader("Comparison Table Export")
comp_runs = st.multiselect(
    "Select Experiments for Comparison CSV",
    options=list(run_map.keys()),
    default=list(run_map.keys()),
    format_func=lambda r: run_map[r],
)
if comp_runs:
    selected_exps = [e for e in experiments if e["run_id"] in comp_runs]
    comp_csv = export_comparison_csv(selected_exps)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "run_id": e["run_id"],
                    "dataset_id": e["dataset_id"],
                    "chunking": e["full_config"].get("chunking_method"),
                    "retriever": e["full_config"].get("retriever_type"),
                    "mrr": (e.get("aggregate_metrics") or {}).get("mrr"),
                    "mean_latency_ms": (e.get("aggregate_metrics") or {}).get("mean_latency_ms"),
                }
                for e in selected_exps
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        label="Download Comparison Results (CSV)",
        data=comp_csv,
        file_name="ragbench_comparison.csv",
        mime="text/csv",
    )
