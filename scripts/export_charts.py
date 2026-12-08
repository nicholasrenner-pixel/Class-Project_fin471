# ============================================================================
# FILE: scripts/export_charts.py
#
# WHAT IT IS: Saves the app's charts as PNG pictures in exports/ for the slides.
# Run with `python -m scripts.export_charts` after build_all.
# ============================================================================
"""Write slide-ready PNG charts into exports/, using the SAME pausepoint.viz figures the app shows.

Usage (from the repo root, after `python -m scripts.build_all`):
    python -m scripts.export_charts

WHY the same functions: slides and the live demo can never disagree. PNG export uses
kaleido, which needs a local Chrome install; if it is missing, the script says so and stops.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from pausepoint import config, viz


def main() -> None:
    """Build every chart from results.json / scored.parquet and save it as a PNG."""
    results = json.loads(config.RESULTS_JSON.read_text())
    scored = pd.read_parquet(config.DATA_DIR / "scored.parquet")
    test = scored[scored.day > config.TRAIN_END_DAY]  # every reported number is from the test period
    sweep = results["threshold"]["sweep"]
    best = results["threshold"]["cost_optimal_single_cutoff"]["cutoff"]

    charts = {
        "detector_pr_auc.png": viz.detector_pr_auc_bars(results),
        "pr_curves.png": viz.pr_curves(test),
        "recall_heatmap.png": viz.recall_heatmap(results),
        "tier_dollars.png": viz.tier_dollars(results),
        "threshold_metrics.png": viz.threshold_metrics(sweep, config.HOLD_CUTOFF),
        "threshold_net_benefit.png": viz.threshold_net_benefit(sweep, best, config.HOLD_CUTOFF, "default HOLD cutoff"),
        "lookalike_friction.png": viz.lookalike_friction(results),
        "fairness_age_band.png": viz.fairness_bars(results, "age_band"),
        "fairness_segment.png": viz.fairness_bars(results, "segment"),
    }
    config.EXPORTS_DIR.mkdir(exist_ok=True)
    for name, fig in charts.items():
        path = config.EXPORTS_DIR / name
        if not viz.save_png(fig, path):
            sys.exit(f"Could not write {name}: kaleido needs Google Chrome. Install Chrome "
                     "(or run `plotly_get_chrome`) and try again.")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
