# ============================================================================
# FILE: scripts/build_all.py
#
# WHAT IT IS: The one command that builds everything: `python -m scripts.build_all`.
# Makes the fake data, computes features, trains the models, scores every payment,
# runs validation and writes the results. Run it before starting the app or the tests.
# ============================================================================
"""One command builds everything: generate -> features -> train -> score -> evaluate -> export.

Run from the repo root:  python -m scripts.build_all            (~1 minute)
                         python -m scripts.build_all --seeds    (+ seed-robustness check, ~4 more minutes)
"""
from __future__ import annotations

import sys
import time

from pausepoint import config, evaluate, features, generate, models


def build(seed: int = config.SEED, save: bool = True) -> dict:
    """Run the pipeline once. Returns tables, features, model bundle and scores."""
    tables = generate.generate(seed)
    X = features.build_features(tables)
    bundle = models.train_all(X)
    scores = models.score_frame(bundle, X)
    if save:
        generate.save(tables)
        X.to_parquet(config.DATA_DIR / "features.parquet", index=False)
        scored = X[["payment_id", "timestamp", "day", "customer_id", "payee_id", "amount", "label",
                    "scenario_type", "event_id"]].join(scores)
        scored.to_parquet(config.DATA_DIR / "scored.parquet", index=False)
        models.save_bundle(bundle)
    return {"tables": tables, "X": X, "bundle": bundle, "scores": scores}


def main() -> None:
    """Build, evaluate, write results.json + results_summary.md."""
    t0 = time.time()
    out = build()
    print(f"[build] data + features + models in {time.time() - t0:.1f}s "
          f"({len(out['X']):,} payments, fraud rate {out['X'].label.mean():.2%})")
    results = evaluate.run_all(out["tables"], out["X"], out["bundle"], out["scores"],
                               with_seeds="--seeds" in sys.argv)
    evaluate.save_results(results)
    print(f"[done] {time.time() - t0:.1f}s total -> {config.RESULTS_JSON.name}, {config.RESULTS_MD.name}")


if __name__ == "__main__":
    main()
