from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import streamlit as st

from app.state import get_active_dataset, get_store, init_session_state, register_dataset
from ragbench.domain.validation import DatasetValidationError
from ragbench.ingestion.custom import load_custom_dataset_from_bytes
from ragbench.ingestion.sample import load_bundled_sample
from ragbench.ingestion.scifact import load_scifact

st.set_page_config(page_title="Dataset Manager | RAGBench", layout="wide")
init_session_state()
store = get_store()

st.title("Dataset Manager")
st.caption("Load verified benchmarks, the offline bundled sample, or custom corpora, queries, and relevance judgments.")

tab_sample, tab_scifact, tab_custom = st.tabs(
    ["Bundled Sample (Offline)", "BEIR SciFact Benchmark", "Upload Custom Dataset"]
)

with tab_sample:
    st.subheader("Load Bundled Offline Sample (10 Documents)")
    st.write("Self-contained 10-document corpus with 5 queries and gold qrels for fast offline BM25 verification.")
    if st.button("Load Bundled Sample", type="primary"):
        try:
            bundle = load_bundled_sample()
            register_dataset(bundle)
            st.success(
                f"Loaded `{bundle.dataset_id}`: {len(bundle.documents)} documents, "
                f"{len(bundle.queries)} queries, {len(bundle.qrels)} relevance judgments."
            )
        except Exception as exc:
            st.error(f"Failed to load bundled sample: {exc}")

with tab_scifact:
    st.subheader("Load BEIR SciFact (Hugging Face Hub)")
    split = st.selectbox("Split", ["test", "train"], index=0)
    if st.button("Load SciFact Dataset", type="primary"):
        with st.spinner(f"Loading SciFact ({split} split)..."):
            try:
                bundle = load_scifact(split=split)
                register_dataset(bundle)
                st.success(
                    f"Loaded `{bundle.dataset_id}`: {len(bundle.documents)} documents, "
                    f"{len(bundle.queries)} queries, {len(bundle.qrels)} relevance judgments."
                )
            except Exception as exc:
                st.error(f"Failed to load SciFact: {exc}")

with tab_custom:
    st.subheader("Upload Custom Dataset")
    with st.expander("Expected File Formats & Required Fields", expanded=False):
        st.markdown(
            """
            Supported formats: **`.jsonl`**, **`.csv`**, or **`.tsv`**.
            - **Corpus:** `document_id` (or `_id`/`id`), `text` (required, non-empty), optional `title`, `source`
            - **Queries:** `query_id` (or `_id`/`id`), `question` (or `text`, required, non-empty)
            - **Qrels:** `query_id` (or `query-id`), `relevant_id` (or `corpus-id`/`document_id`), `score` (or `relevance_score`, numeric `>= 0`)
            """
        )

    custom_name = st.text_input("Dataset Name", placeholder="e.g. my_domain_corpus")
    granularity = st.selectbox("Relevance Granularity", ["document", "passage"], index=0)
    c1, c2, c3 = st.columns(3)
    corpus_file = c1.file_uploader("Corpus File", type=["jsonl", "csv", "tsv"], key="up_corpus")
    queries_file = c2.file_uploader("Queries File", type=["jsonl", "csv", "tsv"], key="up_queries")
    qrels_file = c3.file_uploader("Qrels File", type=["jsonl", "csv", "tsv"], key="up_qrels")

    if st.button("Validate & Load Custom Dataset", type="primary"):
        if not corpus_file or not queries_file or not qrels_file:
            st.warning("Please upload all three files: corpus, queries, and qrels.")
        else:
            try:
                bundle = load_custom_dataset_from_bytes(
                    dataset_name=custom_name,
                    corpus_bytes=corpus_file.getvalue(),
                    corpus_filename=corpus_file.name,
                    queries_bytes=queries_file.getvalue(),
                    queries_filename=queries_file.name,
                    qrels_bytes=qrels_file.getvalue(),
                    qrels_filename=qrels_file.name,
                    granularity=granularity,
                )
                register_dataset(bundle)
                st.success(
                    f"Validated and loaded `{bundle.dataset_id}`: "
                    f"{len(bundle.documents)} documents, {len(bundle.queries)} queries, {len(bundle.qrels)} qrels."
                )
            except DatasetValidationError as exc:
                st.error(f"Validation error: {exc}")
            except Exception as exc:
                st.error(f"Failed to parse uploaded files: {exc}")

st.divider()
st.subheader("Active In-Memory Dataset")

loaded_ids = list(st.session_state["datasets"].keys())
if not loaded_ids:
    st.info("No dataset loaded in the current session yet. Load SciFact or upload a custom dataset above.")
else:
    selected_id = st.selectbox(
        "Select Active Dataset",
        loaded_ids,
        index=loaded_ids.index(st.session_state["active_dataset_id"])
        if st.session_state["active_dataset_id"] in loaded_ids
        else 0,
    )
    st.session_state["active_dataset_id"] = selected_id
    active = get_active_dataset()
    if active is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Documents", len(active.documents))
        m2.metric("Queries", len(active.queries))
        m3.metric("Qrels", len(active.qrels))
        m4.metric("Granularity", active.granularity)
        st.caption(f"Fingerprint: `{active.fingerprint}` | Version: `{active.version}`")

        with st.expander("Preview Documents & Queries (first 5)"):
            st.write("**Documents**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "document_id": d.document_id,
                            "title": d.title[:80],
                            "text_preview": d.text[:160],
                        }
                        for d in active.documents[:5]
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.write("**Queries**")
            st.dataframe(
                pd.DataFrame(
                    [{"query_id": q.query_id, "question": q.question} for q in active.queries[:5]]
                ),
                use_container_width=True,
                hide_index=True,
            )
