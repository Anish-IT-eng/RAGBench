from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from app.state import get_active_dataset, get_store, init_session_state
from app.ui import render_app_header
from ragbench.domain.models import PipelineConfig
from ragbench.domain.validation import ConfigValidationError, validate_pipeline_config
from ragbench.embeddings.local import DEFAULT_EMBEDDING_MODEL

st.set_page_config(page_title="Pipeline Configuration | RAGBench", layout="wide")
init_session_state()
store = get_store()

render_app_header(
    "Pipeline Configuration",
    "Configure chunking, retrieval, optional reranking, and evaluation settings",
    total_runs=len(store.list_experiments()),
)

st.subheader("1. Dataset Selection (Required)")
loaded_ids = list(st.session_state["datasets"].keys())
if not loaded_ids:
    st.warning("No dataset loaded in the current session. Go to **Dataset Manager** to load one.")
else:
    selected_ds = st.selectbox(
        "Target Dataset",
        loaded_ids,
        index=loaded_ids.index(st.session_state["active_dataset_id"])
        if st.session_state["active_dataset_id"] in loaded_ids
        else 0,
    )
    st.session_state["active_dataset_id"] = selected_ds

prev: PipelineConfig = st.session_state["pending_config"]

st.divider()
c_left, c_right = st.columns(2)

with c_left:
    st.subheader("2. Chunking Strategy (Required)")
    chunking_method = st.selectbox(
        "Chunking Strategy",
        ["fixed", "sentence", "section"],
        index=["fixed", "sentence", "section"].index(prev.chunking_method)
        if prev.chunking_method in ("fixed", "sentence", "section")
        else 0,
        help="fixed: sliding word window; sentence: preserves sentence boundaries; section: respects headings.",
    )
    chunk_size = st.number_input("Chunk Size (words)", min_value=16, max_value=2048, value=int(prev.chunk_size), step=16)
    overlap_label = "Overlap (sentences)" if chunking_method == "sentence" else "Chunk Overlap (words)"
    max_overlap = 10 if chunking_method == "sentence" else max(0, int(chunk_size) - 1)
    default_overlap = min(int(prev.chunk_overlap), max_overlap)
    chunk_overlap = st.number_input(overlap_label, min_value=0, max_value=max_overlap, value=default_overlap, step=1)

with c_right:
    st.subheader("3. Retrieval & Evaluation Settings (Required)")
    retriever_type = st.selectbox(
        "Retrieval Method",
        ["bm25", "dense", "hybrid"],
        index=["bm25", "dense", "hybrid"].index(prev.retriever_type)
        if prev.retriever_type in ("bm25", "dense", "hybrid")
        else 0,
        help="bm25: keyword sparse; dense: MiniLM cosine; hybrid: Reciprocal Rank Fusion.",
    )
    e1, e2 = st.columns(2)
    top_k = e1.number_input("Top-K", min_value=1, max_value=100, value=int(prev.top_k), step=1)
    seed = e2.number_input("Random Seed", min_value=0, max_value=999999, value=int(prev.seed), step=1)

embedding_model = None
batch_size = int(prev.batch_size)
max_length = int(prev.max_length)
normalize_embeddings = bool(prev.normalize_embeddings)
rrf_k = int(prev.rrf_k)
bm25_candidates = int(prev.bm25_candidates)
dense_candidates = int(prev.dense_candidates)
reranker_enabled = bool(prev.reranker_enabled)
reranker_model = prev.reranker_model
rerank_candidates = int(prev.rerank_candidates)

if retriever_type in ("dense", "hybrid"):
    st.divider()
    st.subheader("4. Embedding Model (Required for Dense / Hybrid)")
    st.info(
        "Resource Notice: Dense/Hybrid retrieval loads a local Hugging Face transformer (~90 MB download on first run). "
        "On free-tier cloud hosts (~1 GB RAM), prefer `bm25` if memory is constrained."
    )
    m1, m2, m3, m4 = st.columns(4)
    embedding_model = m1.text_input("Embedding Model", value=prev.embedding_model or DEFAULT_EMBEDDING_MODEL)
    batch_size = int(m2.number_input("Batch Size", min_value=1, max_value=256, value=int(prev.batch_size), step=8))
    max_length = int(m3.number_input("Max Token Length", min_value=32, max_value=512, value=int(prev.max_length), step=32))
    normalize_embeddings = m4.checkbox("L2 Normalize", value=bool(prev.normalize_embeddings))

if retriever_type == "hybrid":
    st.divider()
    st.subheader("5. Hybrid RRF & Optional Reranking")
    h1, h2, h3 = st.columns(3)
    rrf_k = int(h1.number_input("RRF Constant (k)", min_value=1, max_value=500, value=int(prev.rrf_k), step=5))
    bm25_candidates = int(h2.number_input("BM25 Candidate Depth", min_value=int(top_k), max_value=500, value=max(int(top_k), int(prev.bm25_candidates)), step=10))
    dense_candidates = int(h3.number_input("Dense Candidate Depth", min_value=int(top_k), max_value=500, value=max(int(top_k), int(prev.dense_candidates)), step=10))

    r1, r2, r3 = st.columns(3)
    reranker_enabled = r1.checkbox(
        "Enable Cross-Encoder Reranker (Optional)",
        value=bool(prev.reranker_enabled),
        help="Re-scores top candidate documents with a local Cross-Encoder.",
    )
    if reranker_enabled:
        st.warning("CPU Resource Notice: Cross-Encoder reranking adds ~600-850 ms per query on CPU-only systems.")
        reranker_model = r2.text_input("Reranker Model", value=prev.reranker_model or "cross-encoder/ms-marco-MiniLM-L-6-v2")
        rerank_candidates = int(r3.number_input("Rerank Candidates", min_value=int(top_k), max_value=100, value=max(int(top_k), int(prev.rerank_candidates)), step=5))
else:
    reranker_enabled = False

candidate_config = PipelineConfig(
    chunking_method=chunking_method,
    chunk_size=int(chunk_size),
    chunk_overlap=int(chunk_overlap),
    chunk_unit="words",
    retriever_type=retriever_type,
    top_k=int(top_k),
    embedding_model=embedding_model,
    reranker_enabled=reranker_enabled,
    reranker_model=reranker_model if reranker_enabled else None,
    rerank_candidates=rerank_candidates,
    seed=int(seed),
    batch_size=batch_size,
    max_length=max_length,
    normalize_embeddings=normalize_embeddings,
    rrf_k=rrf_k,
    bm25_candidates=bm25_candidates,
    dense_candidates=dense_candidates,
)

st.divider()
st.subheader("6. Effective Configuration Preview")
st.json(candidate_config.to_dict())

if st.button("Validate & Save Configuration", type="primary"):
    try:
        validate_pipeline_config(candidate_config)
        st.session_state["pending_config"] = candidate_config
        active = get_active_dataset()
        ds_msg = f" for `{active.dataset_id}`" if active else ""
        st.success(f"Configuration validated and saved{ds_msg}. Proceed to **Run Experiments**.")
    except ConfigValidationError as exc:
        st.error(f"Invalid configuration: {exc}")
