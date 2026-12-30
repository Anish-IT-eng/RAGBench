from __future__ import annotations

import html
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import streamlit as st

from app.state import get_store, init_session_state
from app.ui import render_app_header, render_empty_experiments_state
from ragbench.ingestion.sample import load_bundled_sample
from ragbench.reporting.drilldown import resolve_query_drilldown

st.set_page_config(page_title="Question Analysis | RAGBench", layout="wide")
init_session_state()
store = get_store()

experiments = [e for e in store.list_experiments() if e["status"] == "completed"]
render_app_header(
    "Question Analysis",
    "Inspect original query, gold vs. retrieved passage text, ranks, and missed items",
    total_runs=len(experiments),
)

if not experiments:
    render_empty_experiments_state("Question Analysis", key_prefix="qa")
    st.stop()

run_map = {
    e["run_id"]: f"{e['run_id']} | {e['dataset_id']} | {e['full_config'].get('chunking_method')} + {e['full_config'].get('retriever_type')}"
    for e in experiments
}
c_sel1, c_sel2 = st.columns(2)
selected_run_id = c_sel1.selectbox("Select Experiment", list(run_map.keys()), format_func=lambda r: run_map[r])
query_rows = store.get_query_results(selected_run_id)

if not query_rows:
    st.warning("No query-level results recorded for this experiment.")
    st.stop()

query_ids = [r["query_id"] for r in query_rows]
selected_qid = c_sel2.selectbox("Select Query ID", query_ids)
qres = next(r for r in query_rows if r["query_id"] == selected_qid)

exp = store.get_experiment(selected_run_id)
ds_bundle = st.session_state["datasets"].get(exp["dataset_id"]) if exp else None
if ds_bundle is None and exp and exp.get("dataset_id") == "ragbench_sample_v1":
    ds_bundle = load_bundled_sample()
    st.session_state["datasets"]["ragbench_sample_v1"] = ds_bundle
drill = resolve_query_drilldown(qres, ds_bundle, exp["full_config"] if exp else {})
summary_rec = store.get_run_summary(selected_run_id) or {}
is_retrieval_only = (summary_rec.get("resource_info") or {}).get("evaluation_mode") == "retrieval_only"

if not drill["dataset_loaded"]:
    st.warning(
        f"Dataset `{exp['dataset_id'] if exp else ''}` is not loaded in the current session. "
        "Load it in **Dataset Manager** to inspect full gold and retrieved passage text."
    )

if drill["query_text"]:
    st.subheader("Original Query")
    st.info(drill["query_text"])

if is_retrieval_only or not qres["metrics"]:
    st.info("Retrieval-Only Mode: No gold relevance judgments — quality metrics are suppressed.")
    st.metric("Query Latency", f"{qres['latency_ms']:.2f} ms")
else:
    m_cols = st.columns(len(qres["metrics"]) + 1)
    for idx, (m_name, m_val) in enumerate(sorted(qres["metrics"].items())):
        m_cols[idx].metric(m_name, f"{m_val:.4f}")
    m_cols[-1].metric("Query Latency", f"{qres['latency_ms']:.2f} ms")

left, right = st.columns(2)
with left:
    st.subheader(f"Gold Passages / Documents ({drill['granularity']})")
    if not drill["gold_items"]:
        st.info("No positive gold judgments for this query.")
    else:
        for item in drill["gold_items"]:
            res = item["resolved"]
            badge = "Retrieved" if item["is_retrieved"] else "Missed"
            header = f"[{badge}] {res.item_id} (gold score={item['gold_score']})"
            with st.expander(header, expanded=not item["is_retrieved"]):
                st.markdown(
                    f"- **Document ID:** `{res.document_id or 'N/A'}` | **Chunk ID:** `{res.chunk_id or 'N/A'}`\n"
                    f"- **Section:** `{res.section or '—'}` | **Page:** `{res.page if res.page is not None else '—'}`"
                )
                if res.title:
                    st.caption(f"Title: {res.title}")
                if res.resolved and res.text is not None:
                    st.markdown(f"<div class='passage-box'>{html.escape(res.text)}</div>", unsafe_allow_html=True)
                else:
                    st.warning(res.status_note or "Passage text unavailable.")

with right:
    st.subheader("Missed Gold Passages / Documents")
    if not drill["gold_items"]:
        st.info("No gold references defined for this query.")
    elif not drill["missed_items"]:
        st.success("All gold relevant items were retrieved within top-K.")
    else:
        st.error(f"Missed {len(drill['missed_items'])} relevant item(s):")
        for item in drill["missed_items"]:
            res = item["resolved"]
            st.markdown(f"- `{res.item_id}` (gold={item['gold_score']})")

st.divider()
st.subheader("Retrieved Passages / Documents & Rankings")

summary_rows = []
for item in drill["retrieved_items"]:
    res = item["resolved"]
    row = {
        "rank": item["rank"],
        "relevance": "Unjudged (Retrieval-Only)" if is_retrieval_only else ("Relevant" if item["is_relevant"] else "Irrelevant"),
        "item_id": res.item_id,
        "document_id": res.document_id or "N/A",
        "chunk_id": res.chunk_id or "N/A",
        "section": res.section or "—",
        "page": res.page if res.page is not None else "—",
        "score": round(item["score"], 6),
    }
    if item["rrf_score"] is not None:
        row["bm25_rank"] = item["bm25_rank"]
        row["dense_rank"] = item["dense_rank"]
        row["rrf_score"] = round(float(item["rrf_score"]), 6)
    summary_rows.append(row)

st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

for item in drill["retrieved_items"]:
    res = item["resolved"]
    rel_label = "UNJUDGED" if is_retrieval_only else ("RELEVANT" if item["is_relevant"] else "IRRELEVANT")
    header = f"Rank #{item['rank']} [{rel_label}] — `{res.item_id}` (score={item['score']:.4f})"
    with st.expander(header, expanded=(item["rank"] <= 3)):
        st.markdown(
            f"- **Document ID:** `{res.document_id or 'N/A'}` | **Chunk ID:** `{res.chunk_id or 'N/A'}`\n"
            f"- **Section:** `{res.section or '—'}` | **Page:** `{res.page if res.page is not None else '—'}`"
        )
        if res.title:
            st.caption(f"Title: {res.title}")
        if res.resolved and res.text is not None:
            st.markdown(f"<div class='passage-box'>{html.escape(res.text)}</div>", unsafe_allow_html=True)
        else:
            st.warning(res.status_note or "Passage text unavailable.")
