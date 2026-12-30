from __future__ import annotations

import streamlit as st

from ragbench import __version__


_CUSTOM_CSS = """
<style>
/* High-craft AI observability dashboard styling (W&B / Linear / Vercel inspired) */
.stApp {
    background-color: #F1F5F9;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}
.block-container {
    padding-top: 3.75rem !important;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

/* Deep midnight-slate sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1120 0%, #0F172A 100%);
    border-right: 1px solid #1E293B;
}
section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
    border-radius: 8px;
    margin: 3px 8px;
    padding: 0.42rem 0.75rem;
    transition: background-color 0.15s ease;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {
    background-color: rgba(56, 189, 248, 0.12);
}
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.28) 0%, rgba(99, 102, 241, 0.12) 100%);
    border-left: 3px solid #38BDF8;
    font-weight: 600;
}
section[data-testid="stSidebar"] code {
    background: rgba(56, 189, 248, 0.16) !important;
    color: #BAE6FD !important;
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 4px;
    padding: 0.1rem 0.35rem;
}
section[data-testid="stSidebar"] .stAlert,
section[data-testid="stSidebar"] [data-testid="stAlertContainer"] {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 8px;
    color: #E2E8F0 !important;
}
section[data-testid="stSidebar"] [data-testid="stAlertContainer"] * {
    color: #E2E8F0 !important;
}

/* Compact top header bar */
.rag-topbar {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.75rem 1.15rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem;
}
.rag-brand {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.rag-title {
    font-size: 1.18rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
}
.rag-sep {
    color: #CBD5E1;
}
.rag-subtitle {
    font-size: 0.86rem;
    color: #64748B;
}
.rag-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}
.rag-badge {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
}
.rag-badge-accent {
    background: #EEF2FF;
    color: #4338CA;
    border: 1px solid #C7D2FE;
}
.rag-badge-neutral {
    background: #F8FAFC;
    color: #334155;
    border: 1px solid #CBD5E1;
}

/* Overview Hero Banner */
.rag-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #1E1B4B 100%);
    border-radius: 12px;
    padding: 1.35rem 1.5rem;
    margin-bottom: 1.1rem;
    color: #F8FAFC;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
}
.rag-hero-title {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
    color: #FFFFFF;
}
.rag-hero-desc {
    font-size: 0.92rem;
    color: #CBD5E1;
    margin: 0 0 0.9rem 0;
    line-height: 1.5;
}
.rag-hero code {
    background: rgba(56, 189, 248, 0.16) !important;
    color: #BAE6FD !important;
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 0.1rem 0.4rem;
    border-radius: 5px;
    font-size: 0.82rem;
}
.rag-pipeline-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}
.rag-pill {
    background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #E2E8F0;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.25rem 0.65rem;
    border-radius: 6px;
}
.rag-pill-arrow {
    color: #38BDF8;
    font-weight: 700;
    font-size: 0.85rem;
}

/* Workflow stepper */
.rag-stepper {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 1rem;
}
.rag-step {
    flex: 1 1 120px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    font-size: 0.8rem;
    color: #64748B;
    font-weight: 500;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.rag-step-done {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #065F46;
    font-weight: 600;
}
.rag-step-active {
    background: #EFF6FF;
    border-color: #93C5FD;
    color: #1D4ED8;
    font-weight: 600;
}

/* Elevated KPI metric cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #2563EB;
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}
div[data-testid="stMetric"] label {
    color: #64748B !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #0F172A !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums;
}

/* Empty-state & passage cards */
.rag-empty-state {
    background: #FFFFFF;
    border: 1.5px dashed #93C5FD;
    border-radius: 12px;
    padding: 1.5rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.rag-empty-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.35rem;
}
.rag-empty-desc {
    font-size: 0.9rem;
    color: #475569;
    margin-bottom: 0;
}
.passage-box {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 3px solid #2563EB;
    border-radius: 6px;
    padding: 0.8rem 1rem;
    font-size: 0.9rem;
    line-height: 1.6;
    color: #1E293B;
    max-height: 220px;
    overflow-y: auto;
    white-space: pre-wrap;
}

/* Tabs & buttons */
button[data-baseweb="tab"] {
    font-weight: 600;
    font-size: 0.88rem;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
    border: none;
    border-radius: 8px;
    font-weight: 600;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25);
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #1D4ED8 0%, #4338CA 100%);
}
.stButton > button[kind="secondary"] {
    background: #FFFFFF;
    border-radius: 8px;
    border: 1px solid #CBD5E1;
    font-weight: 600;
    color: #0F172A;
}
[data-testid="stPageLink-NavLink"] {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 0.45rem 0.75rem;
    justify-content: center;
    font-weight: 600;
    color: #0F172A !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
[data-testid="stPageLink-NavLink"]:hover {
    border-color: #2563EB;
    background: #EFF6FF;
    color: #1D4ED8 !important;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }
    .rag-hero-title {
        font-size: 1.2rem;
    }
}
</style>
"""


def render_app_header(page_title: str, page_description: str, total_runs: int | None = None) -> None:
    """Render compact RAGBench developer-tool header and dark-slate sidebar status."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    active_ds = st.session_state.get("active_dataset_id")
    ds_label = f"Dataset: {active_ds}" if active_ds else "No Active Dataset"
    runs_badge = f"<span class='rag-badge rag-badge-accent'>Runs: {total_runs}</span>" if total_runs is not None else ""

    st.markdown(
        f"""
        <div class="rag-topbar">
            <div class="rag-brand">
                <span class="rag-title">RAGBench</span>
                <span class="rag-sep">/</span>
                <span class="rag-title" style="font-weight:600;color:#2563EB;">{page_title}</span>
                <span class="rag-subtitle">&mdash; {page_description}</span>
            </div>
            <div class="rag-badges">
                <span class="rag-badge">v{__version__}</span>
                <span class="rag-badge rag-badge-neutral">{ds_label}</span>
                {runs_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            f"""
            <div style="margin-bottom:0.5rem;">
                <span style="font-size:1.25rem;font-weight:700;color:#F8FAFC;">RAGBench</span>
                <span style="display:inline-block;margin-left:0.4rem;padding:0.15rem 0.5rem;border-radius:6px;background:rgba(56,189,248,0.18);border:1px solid rgba(56,189,248,0.35);color:#BAE6FD;font-size:0.78rem;font-weight:600;">v{__version__}</span>
                <div style="font-size:0.82rem;color:#94A3B8;margin-top:0.2rem;">Measure. Compare. Optimize.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if active_ds:
            st.markdown(
                f"""
                <div style="background:#0F2922;border:1px solid #10B981;border-radius:8px;padding:0.6rem 0.75rem;margin-bottom:0.5rem;font-size:0.85rem;color:#D1FAE5;">
                    <div style="font-weight:600;color:#6EE7B7;">Active dataset</div>
                    <div style="font-family:monospace;color:#F8FAFC;margin-top:0.15rem;word-break:break-all;">{active_ds}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="background:#1E293B;border:1px solid #334155;border-radius:8px;padding:0.6rem 0.75rem;margin-bottom:0.5rem;font-size:0.85rem;color:#CBD5E1;">
                    No dataset loaded in session
                </div>
                """,
                unsafe_allow_html=True,
            )
        if total_runs is not None:
            st.caption(f"Stored experiments: **{total_runs}**")


def render_workflow_stepper(stages: list[tuple[str, str]]) -> None:
    """Render a 5-stage horizontal workflow bar."""
    items_html = []
    for label, state in stages:
        cls = "rag-step"
        if state == "done":
            cls = "rag-step rag-step-done"
        elif state == "active":
            cls = "rag-step rag-step-active"
        items_html.append(f"<div class='{cls}'>{label}</div>")
    st.markdown(f"<div class='rag-stepper'>{''.join(items_html)}</div>", unsafe_allow_html=True)


def render_empty_experiments_state(page_title: str, key_prefix: str) -> None:
    """Render a consistent empty-state card with a Run First Experiment action."""
    st.markdown(
        f"""
        <div class="rag-empty-state">
            <div class="rag-empty-title">No completed experiments in database yet</div>
            <p class="rag-empty-desc">
                Run an experiment on <strong>Run Experiments</strong> to populate <strong>{page_title}</strong>.
                On local installations, results persist in <code>artifacts/ragbench.db</code> across restarts;
                on Streamlit Community Cloud, container storage is ephemeral and resets when the app sleeps or reboots.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Run First Experiment", type="primary", key=f"{key_prefix}_run_first"):
        st.switch_page("pages/3_Run_Experiments.py")
