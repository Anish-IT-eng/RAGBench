from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from app.state import get_active_dataset, get_store, init_session_state
from ragbench.domain.models import PipelineConfig
from ragbench.domain.validation import ConfigValidationError, validate_pipeline_config
from ragbench.experiments.runner import run_experiment

st.set_page_config(page_title="Run Experiments | RAGBench", layout="wide")
init_session_state()
store = get_store()

st.title("Run Experiments")
st.caption("Execute configured retrieval pipelines with stage-level timing and SQLite persistence.")

active_dataset = get_active_dataset()
config: PipelineConfig = st.session_state["pending_config"]

if active_dataset is None:
    st.warning("No dataset loaded in the current session. Go to **Dataset Manager** to load one.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Target Dataset")
    st.markdown(
        f"- **Dataset ID:** `{active_dataset.dataset_id}`\n"
        f"- **Documents:** {len(active_dataset.documents)}\n"
        f"- **Queries:** {len(active_dataset.queries)}\n"
        f"- **Qrels:** {len(active_dataset.qrels)}"
    )
with c2:
    st.subheader("Effective Pipeline Configuration")
    st.json(config.to_dict())

try:
    validate_pipeline_config(config)
    config_valid = True
except ConfigValidationError as exc:
    config_valid = False
    st.error(f"Configuration error: {exc}")

run_disabled = (not config_valid) or st.session_state["is_running"]

if st.button("Run Experiment", type="primary", disabled=run_disabled):
    st.session_state["is_running"] = True
    progress_bar = st.progress(0.0, text="Starting experiment...")
    try:
        def _on_progress(stage: str, frac: float) -> None:
            progress_bar.progress(min(max(frac, 0.0), 1.0), text=stage)

        result = run_experiment(
            bundle=active_dataset,
            config=config,
            store=store,
            progress_callback=_on_progress,
        )
        st.session_state["last_run_result"] = result
        st.success(f"Experiment `{result['run_id']}` completed and saved to SQLite.")
    except Exception as exc:
        st.error(f"Experiment failed: {type(exc).__name__}: {exc}")
    finally:
        st.session_state["is_running"] = False

last_res = st.session_state.get("last_run_result")
if last_res:
    st.divider()
    st.subheader(f"Latest Run Summary — `{last_res['run_id']}`")
    agg = last_res["aggregate_metrics"]
    res = last_res["resource_info"]
    k = config.top_k

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"Recall@{k}", f"{agg.get(f'recall_at_{k}', 0.0):.4f}")
    m2.metric(f"Precision@{k}", f"{agg.get(f'precision_at_{k}', 0.0):.4f}")
    m3.metric("MRR", f"{agg.get('mrr', 0.0):.4f}")
    m4.metric(f"nDCG@{k}", f"{agg.get(f'ndcg_at_{k}', 0.0):.4f}")
    m5.metric("Mean Latency", f"{agg.get('mean_latency_ms', 0.0):.2f} ms")

    t1, t2, t3, t4, t5 = st.columns(5)
    t1.metric("Chunking Time", f"{res.get('chunking_time_s', 0.0):.2f} s")
    t2.metric("Embedding Time", f"{res.get('embedding_time_s', 0.0):.2f} s")
    t3.metric("Embedding Cache Hit", str(res.get("embedding_cache_hit", False)))
    t4.metric("Index Build Time", f"{res.get('index_build_time_s', 0.0):.3f} s")
    t5.metric("Peak Traced Mem", f"{res.get('peak_traced_memory_mb', 0.0):.1f} MB")
