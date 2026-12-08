# ============================================================================
# FILE: pausepoint/ui.py
#
# WHAT IT IS: Shared helpers for the app pages (not a page itself).
# Loads and caches the data and models, draws the sidebar cutoff sliders, page headers,
# cards and SEND / CONFIRM / HOLD badges, so every page looks the same.
# ============================================================================
"""Small shared Streamlit helpers: cached loading, sidebar cutoffs, page header, cards, tier badges, motion.

WHY caching: the first load replays 90 days of payments into the graph (~2 s);
st.cache_resource keeps that in memory so every click after is instant.

Look and feel: colors, fonts and radii live in .streamlit/config.toml (theme). The only CSS is the
small animation layer in MOTION_CSS (the team asked for subtle motion); it targets the `.st-key-pp-*`
classes that Streamlit generates for keyed containers, never Streamlit's private class names.
"""
from __future__ import annotations

import json
from collections.abc import Sequence

import pandas as pd
import streamlit as st

from pausepoint import config, scoring

DISCLAIMER = ("Prototype on synthetic data for FIN 471. An alert is not a finding of wrongdoing; "
              "every hold is decided by a human, and any SAR filing is a separate compliance judgment.")

# tier -> (st.badge color, Material icon); colors match viz.TIER_COLORS (good / warning / critical)
TIER_STYLE = {"SEND": ("green", ":material/check_circle:"), "CONFIRM": ("orange", ":material/warning:"),
              "HOLD": ("red", ":material/pause_circle:")}

MOTION_CSS = """
<style>
@keyframes pp-fade-up { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
@keyframes pp-gradient { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; }
                         100% { background-position: 0% 50%; } }
@keyframes pp-pulse { 0% { box-shadow: 0 0 0 0 rgba(220, 60, 61, .45); }
                      70% { box-shadow: 0 0 0 16px rgba(220, 60, 61, 0); }
                      100% { box-shadow: 0 0 0 0 rgba(220, 60, 61, 0); } }
@keyframes pp-glow { 0%, 100% { box-shadow: 0 0 0 0 rgba(251, 179, 21, 0); }
                     50% { box-shadow: 0 0 0 8px rgba(251, 179, 21, .18); } }

/* page content slides in when a page opens; cards follow a beat later */
[class*="st-key-pp-page"] { animation: pp-fade-up .45s ease-out both; }
[class*="st-key-pp-card"] { animation: pp-fade-up .55s ease-out .08s both;
                            transition: transform .18s ease, box-shadow .18s ease; }
[class*="st-key-pp-card"]:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(15, 27, 51, .10); }

/* home banner: slow-moving brand gradient, white text */
.st-key-pp-hero { background: linear-gradient(120deg, #0e3d7e, #1b64be, #257de0, #0f8a7a);
                  background-size: 300% 300%; border-radius: 1rem; padding: 1.75rem 2rem;
                  animation: pp-gradient 16s ease infinite, pp-fade-up .6s ease-out both; }
.st-key-pp-hero, .st-key-pp-hero * { color: #ffffff !important; }

/* live result cards: HOLD pulses three times, CONFIRM glows softly, then both stay still */
[class*="st-key-pp-tier-hold"] { animation: pp-fade-up .4s ease-out both, pp-pulse 1.6s ease-out .4s 3; }
[class*="st-key-pp-tier-confirm"] { animation: pp-fade-up .4s ease-out both, pp-glow 2.4s ease-in-out .4s 2; }
[class*="st-key-pp-tier-send"] { animation: pp-fade-up .4s ease-out both; }

@media (prefers-reduced-motion: reduce) {
  [class*="st-key-pp-"] { animation: none !important; transition: none !important; transform: none !important; }
}
</style>
"""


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


def motion() -> None:
    """Inject the animation CSS (call once per run, from the app entry point)."""
    st.html(MOTION_CSS)


def cutoffs() -> tuple[int, int]:
    """Tier cutoffs from the sidebar, shared by every page via session_state."""
    # plain keys (not widget keys): Streamlit drops widget state when you switch pages
    st.session_state.setdefault("confirm_cutoff", config.CONFIRM_CUTOFF)
    st.session_state.setdefault("hold_cutoff", config.HOLD_CUTOFF)
    with st.sidebar:
        st.subheader("Tier cutoffs", icon=":material/tune:")
        st.caption("Each payment gets a risk score from 0 to 100. These two cutoffs decide which scores get a "
                   "warning (CONFIRM) and which get paused for an analyst (HOLD).")
        c = st.slider("CONFIRM at score ≥", 0, 100, value=st.session_state.confirm_cutoff,
                      help="Scores from here up to the HOLD cutoff show the customer a scam warning they must "
                           "confirm. Lower it: more payments get a warning, so more scams are interrupted but more "
                           "honest customers are bothered. Raise it: fewer warnings, more payments go straight "
                           "through.")
        h = st.slider("HOLD at score ≥", 0, 100, value=st.session_state.hold_cutoff,
                      help="Scores at or above this are paused until an analyst decides. Lower it: more payments "
                           f"are held, which stops more fraud but costs more analyst reviews "
                           f"(${config.ANALYST_REVIEW_COST:,.0f} each) and delays "
                           "more honest payments. Raise it: fewer holds, cheaper, but more fraud only gets a "
                           "warning or goes straight through.")
        st.session_state.confirm_cutoff, st.session_state.hold_cutoff = c, h
        if h < c:
            st.warning("HOLD cutoff is below CONFIRM; using CONFIRM for both.", icon=":material/warning:")
            h = c
        st.caption(":material/arrow_downward: **Lower** = stricter: catches more fraud, bothers more honest "
                   "customers, more analyst work.  \n:material/arrow_upward: **Higher** = looser: fewer "
                   "interruptions, more fraud slips through.")
        st.caption(f"Defaults from config.py: {config.CONFIRM_CUTOFF} / {config.HOLD_CUTOFF}")
    return c, h


def header(title: str, subtitle: str, icon: str | None = None) -> None:
    """Consistent page title + one-line purpose. (Page config is set once in app.py.)"""
    st.title(title, icon=icon)
    st.caption(subtitle)


def card(name: str, **kwargs) -> st.delta_generator.DeltaGenerator:
    """Bordered container that fades in and lifts on hover. `name` must be unique on the page."""
    return st.container(border=True, key=f"pp-card-{name}", **kwargs)


def kpis(name: str, items: Sequence[dict], columns: int | None = None) -> None:
    """A row of bordered metric cards. items: dicts of st.metric keyword arguments (label, value, delta, help...)."""
    with st.container(key=f"pp-card-{name}"):
        grid = st.grid(columns or len(items), gap="small")
        for item in items:
            grid.metric(border=True, height="stretch", **item)


def tier_badge(tier: str, label: str | None = None) -> None:
    """Colored tier badge with icon (never color alone: the tier name is always in the label)."""
    color, icon = TIER_STYLE.get(tier, ("gray", ":material/help:"))
    st.badge(label or tier, icon=icon, color=color)


def tier_md(tier: str) -> str:
    """Inline markdown badge for a tier, for use inside text and tables."""
    color, _ = TIER_STYLE.get(tier, ("gray", None))
    return f":{color}-badge[{tier}]"


def footer() -> None:
    """Disclaimer at the bottom of every page."""
    st.space("medium")
    st.caption(f":material/info: {DISCLAIMER}")
