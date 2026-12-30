from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import streamlit as st

from app.state import get_active_dataset, get_store, init_session_state, register_dataset
from app.ui import render_app_header
from ragbench.ingestion.custom import (
    CustomDatasetValidationResult,
    validate_and_preview_custom_dataset,
)
from ragbench.ingestion.sample import load_bundled_sample
from ragbench.ingestion.scifact import load_scifact

st.set_page_config(page_title="Dataset Manager | RAGBench", layout="wide")
init_session_state()
store = get_store()

render_app_header(
    "Dataset Manager",
    "Load the offline sample, BEIR SciFact benchmark, or upload your own dataset",
    total_runs=len(store.list_experiments()),
)

tab_sample, tab_scifact, tab_custom = st.tabs(
    ["Bundled Offline Sample", "SciFact Benchmark", "Upload Custom Dataset"]
)

with tab_sample:
    st.subheader("Bundled Offline Sample (Recommended for Quick Verification)")
    st.markdown(
        "Self-contained **10-document** corpus with **5 queries** and **5 gold qrels** (`data/sample/`). "
        "Runs offline in seconds with BM25—no internet connection or model downloads required."
    )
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
    st.subheader("BEIR SciFact Benchmark (`BeIR/scifact`)")
    st.markdown(
        "Biomedical claim-verification benchmark (`5,183` documents, `300` test queries, `339` test qrels). "
        "Uses Hugging Face Parquet with an automatic pure-Python BEIR JSONL/TSV fallback."
    )
    split = st.selectbox("Select Split", ["test", "train"], index=0)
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
    st.subheader("Custom Dataset -> Upload Your Own Dataset")
    st.markdown(
        "Upload UTF-8 **`.jsonl`**, **`.csv`**, or **`.tsv`** files. "
        "You may upload **Corpus + Queries + Qrels** for full evaluation, or **Corpus + Queries only** for retrieval-only testing."
    )
    with st.expander("Supported Schemas & Field Aliases", expanded=False):
        st.table(
            pd.DataFrame(
                [
                    {
                        "File": "Corpus (Required)",
                        "Required Fields": "document_id (or _id / id), text (non-empty)",
                        "Optional Fields": "title, source, metadata",
                    },
                    {
                        "File": "Queries (Required)",
                        "Required Fields": "query_id (or _id / id), question (or text)",
                        "Optional Fields": "metadata",
                    },
                    {
                        "File": "Qrels (Optional)",
                        "Required Fields": "query_id (or query-id), relevant_id (or corpus-id / document_id), score (>= 0)",
                        "Optional Fields": "—",
                    },
                ]
            )
        )

    col_meta1, col_meta2, col_meta3 = st.columns([1.4, 1.8, 1.0])
    custom_name = col_meta1.text_input("Dataset Name *", placeholder="e.g. my_domain_corpus")
    custom_desc = col_meta2.text_input("Description (Optional)", placeholder="Short notes on corpus or split")
    granularity = col_meta3.selectbox(
        "Relevance Granularity",
        ["document", "passage"],
        index=0,
        help="Use 'document' if qrel IDs match document_id; use 'passage' if qrel IDs match chunk_id.",
    )

    c1, c2, c3 = st.columns(3)
    corpus_file = c1.file_uploader("1. Corpus File *", type=["jsonl", "csv", "tsv"], key="up_corpus")
    queries_file = c2.file_uploader("2. Queries File *", type=["jsonl", "csv", "tsv"], key="up_queries")
    qrels_file = c3.file_uploader(
        "3. Qrels File (Optional)",
        type=["jsonl", "csv", "tsv"],
        key="up_qrels",
        help="Leave empty to run in Retrieval-Only Mode without gold relevance metrics.",
    )

    if st.button("Validate & Preview Dataset", type="secondary"):
        if not corpus_file or not queries_file:
            st.warning("Please upload at least the Corpus and Queries files.")
            st.session_state.pop("custom_validation_result", None)
        else:
            res = validate_and_preview_custom_dataset(
                dataset_name=custom_name,
                corpus_bytes=corpus_file.getvalue(),
                corpus_filename=corpus_file.name,
                queries_bytes=queries_file.getvalue(),
                queries_filename=queries_file.name,
                qrels_bytes=qrels_file.getvalue() if qrels_file else None,
                qrels_filename=qrels_file.name if qrels_file else None,
                granularity=granularity,
                description=custom_desc,
            )
            st.session_state["custom_validation_result"] = res

    val_res: CustomDatasetValidationResult | None = st.session_state.get("custom_validation_result")
    if val_res is not None:
        st.divider()
        st.markdown("#### Validation Summary & Preview")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Documents", val_res.num_documents)
        v2.metric("Queries", val_res.num_queries)
        v3.metric("Qrels", val_res.num_qrels)
        v4.metric("Mode", "Evaluated" if val_res.has_qrels else "Retrieval-Only")

        for warn in val_res.warnings:
            st.info(warn)

        if not val_res.is_valid:
            st.error("Validation failed. Fix the issues below and re-validate:")
            for err in val_res.errors:
                st.markdown(f"- {err}")
        else:
            assert val_res.bundle is not None
            existing_db_ds = store.get_dataset(val_res.bundle.dataset_id)
            existing_sess_ds = val_res.bundle.dataset_id in st.session_state["datasets"]
            collision = existing_db_ds is not None or existing_sess_ds

            if collision:
                st.warning(
                    f"Dataset ID `{val_res.bundle.dataset_id}` already exists. "
                    "Choose a different Dataset Name to avoid overwriting existing records."
                )
            else:
                st.success(
                    f"Validation passed! Ready to import `{val_res.bundle.dataset_id}` "
                    f"(fingerprint: `{val_res.bundle.fingerprint[:16]}...`)."
                )

            p_tab1, p_tab2, p_tab3 = st.tabs(["Corpus Preview", "Queries Preview", "Qrels Preview"])
            with p_tab1:
                st.dataframe(pd.DataFrame(val_res.corpus_preview), use_container_width=True, hide_index=True)
            with p_tab2:
                st.dataframe(pd.DataFrame(val_res.queries_preview), use_container_width=True, hide_index=True)
            with p_tab3:
                if val_res.qrels_preview:
                    st.dataframe(pd.DataFrame(val_res.qrels_preview), use_container_width=True, hide_index=True)
                else:
                    st.info("No qrels provided (Retrieval-Only Mode).")

            if st.button("Import Dataset", type="primary", disabled=collision):
                register_dataset(val_res.bundle)
                st.session_state.pop("custom_validation_result", None)
                st.success(
                    f"Imported `{val_res.bundle.dataset_id}`: {len(val_res.bundle.documents)} documents, "
                    f"{len(val_res.bundle.queries)} queries, {len(val_res.bundle.qrels)} qrels."
                )
                st.rerun()

st.divider()
st.subheader("Active Session Dataset")
st.caption(
    "Storage note: Uploaded custom corpus and query records live in the active Streamlit session (`st.session_state`), "
    "while dataset fingerprints, experiment configs, metrics, and retrieved IDs are persisted to SQLite (`artifacts/ragbench.db`)."
)

loaded_ids = list(st.session_state["datasets"].keys())
if not loaded_ids:
    st.info("No dataset loaded in the current session yet. Select a tab above to load one.")
else:
    selected_id = st.selectbox(
        "Active Dataset",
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
        desc_text = active.metadata.get("description")
        desc_suffix = f" | Description: {desc_text}" if desc_text else ""
        st.caption(f"Fingerprint: `{active.fingerprint}` | Version: `{active.version}`{desc_suffix}")

        with st.expander("Preview Corpus & Queries (first 5 rows)"):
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
