# data/ — the generated (fake) bank data

**These are data files, not code.** GitHub can't preview `.parquet` files (it says the file
is binary or can't be displayed). That is normal: Parquet is a compressed table format, like a
spreadsheet saved in a form only programs read.

All of it is synthetic. Nothing here is about real people or accounts.

| File | What's in it | Made by |
|---|---|---|
| `customers.parquet` | ~2,000 customers of the fictional Prairie Digital Bank | `pausepoint/generate.py` |
| `payees.parquet` | The people and accounts those customers pay | `pausepoint/generate.py` |
| `payments.parquet` | 90 days of instant payments, with fraud labeled | `pausepoint/generate.py` |
| `transfers.parquet` | Money moving onward between payee accounts (mule rings) | `pausepoint/generate.py` |
| `features.parquet` | Each payment's measurements the models look at | `scripts/build_all.py` (via `pausepoint/features.py`) |
| `scored.parquet` | Each payment's scores and its SEND / CONFIRM / HOLD decision | `scripts/build_all.py` |

To rebuild everything: `python -m scripts.build_all`

To look inside a file in Python:

```python
import pandas as pd
pd.read_parquet("data/payments.parquet").head()
```
