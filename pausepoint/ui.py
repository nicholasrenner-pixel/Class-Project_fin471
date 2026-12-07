"""Small shared Streamlit helpers: cached loading, shared sidebar cutoffs, page header.

WHY caching: the first load replays 90 days of payments into the graph (~2 s);
st.cache_resource keeps that in memory so every click after is instant.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from pausepoint import config, scoring

DISCLAIMER = ("Prototype on synthetic data for FIN 471. An alert is not a finding of wrongdoing; "
              "every hold is decided by a human, and any SAR filing is a separate compliance judgment.")


def ensure_built() -> None:
    """Build data + models on first run if they are missing (e.g. fresh Streamlit Cloud deploy)."""
    if not (config.MODELS_DIR / "pausepoint_models.joblib").exists() or not config.RESULTS_JSON.exists():
        with st.spinner("First run: generating synthetic data and training models (~1 minute)..."):
            from scripts.build_all import main
            main()


@st.cache_resource(show_spinner="Loading PausePoint engine...")
def engine() -> scoring.Engine:
    """Models + history + graph state, loaded once per server process."""
    ensure_built()
    return scoring.load_engine()


@st.cache_data
def results() -> dict:
    """exports/results.json from the last build."""
    ensure_built()
    return json.loads(config.RESULTS_JSON.read_text())


@st.cache_data
def scored() -> pd.DataFrame:
    """Every payment with detector scores and default tier."""
    ensure_built()
    return pd.read_parquet(config.DATA_DIR / "scored.parquet")


@st.cache_data
def features() -> pd.DataFrame:
    """Feature table for every payment."""
    ensure_built()
    return pd.read_parquet(config.DATA_DIR / "features.parquet")


def cutoffs() -> tuple[int, int]:
    """Tier cutoffs from the sidebar, shared by every page via session_state."""
    # plain keys (not widget keys): Streamlit drops widget state when you switch pages
    st.session_state.setdefault("confirm_cutoff", config.CONFIRM_CUTOFF)
    st.session_state.setdefault("hold_cutoff", config.HOLD_CUTOFF)
    with st.sidebar:
        st.markdown("**Tier cutoffs**")
        c = st.slider("CONFIRM at score >=", 0, 100, value=st.session_state.confirm_cutoff)
        h = st.slider("HOLD at score >=", 0, 100, value=st.session_state.hold_cutoff)
        st.session_state.confirm_cutoff, st.session_state.hold_cutoff = c, h
        if h < c:
            st.warning("HOLD cutoff is below CONFIRM; using CONFIRM for both.")
            h = c
        st.caption(f"Defaults from config.py: {config.CONFIRM_CUTOFF} / {config.HOLD_CUTOFF}")
    return c, h


def header(title: str, subtitle: str) -> None:
    """Consistent page title + one-line purpose + disclaimer."""
    st.set_page_config(page_title=f"PausePoint - {title}", page_icon=":material/pause_circle:", layout="wide")
    st.title(title)
    st.caption(subtitle)


def footer() -> None:
    """Disclaimer at the bottom of every page."""
    st.divider()
    st.caption(DISCLAIMER)
