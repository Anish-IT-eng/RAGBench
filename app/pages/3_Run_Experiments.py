from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from app.state import get_active_dataset, get_store, init_session_state, register_dataset
from app.ui import render_app_header, render_workflow_stepper
from ragbench.domain.models import PipelineConfig
from ragbench.domain.validation import ConfigValidationError, validate_pipeline_config
from ragbench.experiments.runner import run_experiment
from ragbench.ingestion.sample import load_bundled_sample

st.set_page_config(page_title="Run Experiments | RAGBench", layout="wide")
init_session_state()
store = get_store()

all_exps = store.list_experiments()
render_app_header(
    "Run Experiments",
    "Validate configuration, execute retrieval pipeline, and persist results",
    total_runs=len(all_exps),
)

active_dataset = get_active_dataset()
config: PipelineConfig = st.session_state["pending_config"]
last_res = st.session_state.get("last_run_result")

try:
    validate_pipeline_config(config)
    config_valid = True
    config_err = None
except ConfigValidationError as exc:
    config_valid = False
    config_err = str(exc)

render_workflow_stepper(
    [
        ("1. Dataset", "done" if active_dataset is not None else "active"),
        ("2. Configuration", "done" if active_dataset is not None else "pending"),
        ("3. Validation", "done" if (active_dataset is not None and config_valid) else ("active" if active_dataset else "pending")),
        ("4. Execution", "done" if last_res else ("active" if (active_dataset and config_valid) else "pending")),
        ("5. Results", "done" if last_res else "pending"),
    ]
)

if active_dataset is None:
    st.markdown(
        """
        <div class="rag-empty-state">
            <div class="rag-empty-title">No dataset loaded in the current session</div>
            <p class="rag-empty-desc">
                Load the bundled 10-document offline sample below to run a BM25 experiment immediately,
                or open <strong>Dataset Manager</strong> to load BEIR SciFact or upload custom files.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    a1, a2, _ = st.columns([1.2, 1.2, 2.0])
    with a1:
        if st.button("Load Bundled Sample (10 Docs)", type="primary", use_container_width=True):
            bundle = load_bundled_sample()
            register_dataset(bundle)
            st.rerun()
    with a2:
        st.info("Or use **Dataset Manager** in the sidebar for SciFact / custom CSV/JSONL.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    st.subheader("1. Selected Dataset")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Documents", len(active_dataset.documents))
    d2.metric("Queries", len(active_dataset.queries))
    d3.metric("Qrels", len(active_dataset.qrels))
    d4.metric("Granularity", active_dataset.granularity)
    st.caption(f"Dataset ID: `{active_dataset.dataset_id}` &middot; Fingerprint: `{active_dataset.fingerprint[:16]}...`")
    if not any(r.relevance_score > 0 for r in active_dataset.qrels):
        st.info(
            "Retrieval-Only Mode: This dataset has no positive gold qrels. "
            "Quality metrics (Recall, Precision, MRR, nDCG) will be suppressed."
        )

with c2:
    st.subheader("2. Effective Pipeline Configuration")
    st.json(config.to_dict())

st.subheader("3. Validation & Execution")
if config_valid:
    st.success("Configuration validated and ready to execute.")
else:
    st.error(f"Configuration error: {config_err}")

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
        st.success(f"Experiment `{result['run_id']}` completed and persisted to SQLite.")
    except MemoryError:
        st.error(
            "Experiment failed due to insufficient memory (`MemoryError`). "
            "Switch to `bm25` or reduce `batch_size` / disable reranking on memory-constrained hosts."
        )
    except Exception as exc:
        st.error(
            f"Experiment failed: {type(exc).__name__}: {exc}. "
            "If model download or memory failed on a cloud host, switch to `bm25` with the Bundled Sample."
        )
    finally:
        st.session_state["is_running"] = False

last_res = st.session_state.get("last_run_result")
if last_res:
    st.divider()
    st.subheader(f"5. Results — `{last_res['run_id']}`")
    agg = last_res["aggregate_metrics"]
    res = last_res["resource_info"]
    k = config.top_k

    if res.get("evaluation_mode") == "retrieval_only":
        st.info("Retrieval-Only Mode (No Gold Qrels): Quality metrics (Recall, Precision, MRR, nDCG) are suppressed.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean Latency", f"{agg.get('mean_latency_ms', 0.0):.2f} ms")
        m2.metric("P95 Latency", f"{agg.get('p95_latency_ms', 0.0):.2f} ms")
        m3.metric("Throughput", f"{agg.get('throughput_qps', 0.0):.2f} qps")
    else:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(f"Recall@{k}", f"{agg.get(f'recall_at_{k}', 0.0):.4f}")
        m2.metric(f"Precision@{k}", f"{agg.get(f'precision_at_{k}', 0.0):.4f}")
        m3.metric("MRR", f"{agg.get('mrr', 0.0):.4f}")
        m4.metric(f"nDCG@{k}", f"{agg.get(f'ndcg_at_{k}', 0.0):.4f}")
        m5.metric("Mean Latency", f"{agg.get('mean_latency_ms', 0.0):.2f} ms")

    t1, t2, t3, t4, t5 = st.columns(5)
    t1.metric("Chunking Time", f"{res.get('chunking_time_s', 0.0):.3f} s")
    t2.metric("Embedding Time", f"{res.get('embedding_time_s', 0.0):.3f} s")
    t3.metric("Cache Hit", str(res.get("embedding_cache_hit", False)))
    t4.metric("Total Time", f"{res.get('total_experiment_time_s', 0.0):.3f} s")
    t5.metric("Peak Traced Mem", f"{res.get('peak_traced_memory_mb', 0.0):.2f} MB")
