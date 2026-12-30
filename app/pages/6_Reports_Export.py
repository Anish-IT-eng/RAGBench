from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import json
import streamlit as st

from app.state import get_store, init_session_state
from ragbench.reporting.export import (
    export_comparison_csv,
    export_experiment_json,
    export_query_results_csv,
)

st.set_page_config(page_title="Reports & Export | RAGBench", layout="wide")
init_session_state()
store = get_store()

st.title("Reports & Export")
st.caption("Download persisted query-level CSVs, experiment JSON summaries, and comparison tables.")

experiments = [e for e in store.list_experiments() if e["status"] == "completed"]
if not experiments:
    st.info("No completed experiments available for export.")
    st.stop()

run_map = {
    e["run_id"]: f"{e['run_id']} | {e['dataset_id']} | {e['full_config'].get('chunking_method')} + {e['full_config'].get('retriever_type')}"
    for e in experiments
}

st.subheader("Single Experiment Export")
selected_run = st.selectbox("Select Experiment", list(run_map.keys()), format_func=lambda r: run_map[r])

c1, c2, c3 = st.columns(3)
with c1:
    csv_data = export_query_results_csv(store, selected_run)
    st.download_button(
        label="Download Query-Level Results (CSV)",
        data=csv_data,
        file_name=f"{selected_run}_query_results.csv",
        mime="text/csv",
    )
with c2:
    json_data = export_experiment_json(store, selected_run)
    st.download_button(
        label="Download Config & Summary (JSON)",
        data=json_data,
        file_name=f"{selected_run}_summary.json",
        mime="application/json",
    )
with c3:
    summary = store.get_run_summary(selected_run) or {}
    manifest = (summary.get("resource_info") or {}).get("reproducibility_manifest")
    if manifest is None:
        exp_rec = store.get_experiment(selected_run) or {}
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
    st.download_button(
        label="Download Comparison Results (CSV)",
        data=comp_csv,
        file_name="ragbench_comparison.csv",
        mime="text/csv",
    )
