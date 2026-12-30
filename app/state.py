from __future__ import annotations

from pathlib import Path

import streamlit as st

from ragbench.domain.models import DatasetBundle, PipelineConfig
from ragbench.storage.sqlite import SQLiteStore

DEFAULT_DB_PATH = str(Path(__file__).resolve().parents[1] / "artifacts" / "ragbench.db")


@st.cache_resource
def get_store(db_path: str = DEFAULT_DB_PATH) -> SQLiteStore:
    """Return a cached SQLiteStore instance and recover any stale interrupted runs."""
    store = SQLiteStore(db_path)
    store.mark_stale_running_as_failed()
    return store


def init_session_state() -> None:
    if "datasets" not in st.session_state:
        st.session_state["datasets"] = {}
    if "active_dataset_id" not in st.session_state:
        st.session_state["active_dataset_id"] = None
    if "pending_config" not in st.session_state:
        st.session_state["pending_config"] = PipelineConfig()
    if "is_running" not in st.session_state:
        st.session_state["is_running"] = False
    if "last_run_result" not in st.session_state:
        st.session_state["last_run_result"] = None


def register_dataset(bundle: DatasetBundle) -> None:
    init_session_state()
    st.session_state["datasets"][bundle.dataset_id] = bundle
    st.session_state["active_dataset_id"] = bundle.dataset_id
    get_store().upsert_dataset(bundle)


def get_active_dataset() -> DatasetBundle | None:
    init_session_state()
    ds_id = st.session_state.get("active_dataset_id")
    if ds_id and ds_id in st.session_state["datasets"]:
        return st.session_state["datasets"][ds_id]
    return None
