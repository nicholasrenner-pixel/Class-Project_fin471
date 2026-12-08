# models/ — the trained models

**This is a saved model file, not code.** GitHub can't preview `.joblib` files (it says the
file is binary or can't be displayed). That is normal: it is the trained detectors saved with
Python's `joblib` so the app doesn't have to retrain them every time it starts.

| File | What's in it | Made by |
|---|---|---|
| `pausepoint_models.joblib` | The trained detectors (Isolation Forest + the supervised model) and their settings | `pausepoint/models.py`, run by `scripts/build_all.py` |

The code that trains and uses these models is in `pausepoint/models.py`.

To rebuild: `python -m scripts.build_all`
