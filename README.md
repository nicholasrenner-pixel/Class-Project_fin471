# PausePoint: pre-send risk scoring for instant payments

FIN 471 (FinTech & AI Applications in Finance), North Dakota State University. A working prototype for the
fictional community bank **Prairie Digital Bank**. All data is synthetic; no real personal data is used anywhere.

**The problem.** Instant payment rails (RTP from The Clearing House, the Federal Reserve's FedNow) settle in seconds,
24/7, and payments are generally final. When a customer is tricked into sending money (authorized push payment
scams: romance, investment, impersonation) or an attacker takes over an account, there is almost no window to
recover the money, and mule networks move it on within hours. Holding good payments is expensive too
(about $25 per analyst review, plus frustrated customers).

**The solution.** Every outgoing instant payment is scored *before* it is sent and routed to one of three tiers:

| Tier | When | What happens |
|---|---|---|
| SEND | low risk | goes straight through, no friction |
| CONFIRM | medium risk | the customer sees a calm, scam-specific warning and must actively confirm |
| HOLD | high risk | paused; an analyst reviews it with an AI-drafted, validated case summary and decides |

Three detectors are blended: readable **rules** (the status quo), an unsupervised **Isolation Forest**, and a
**supervised model** (logistic regression or gradient boosting, chosen by validation PR-AUC). Behavioral features are
combined with **network (graph) features** that catch mule rings where each payment looks normal on its own.
A human makes every final decision, and every event goes to a **hash-chained audit log**.
An alert is not a finding of wrongdoing; filing a SAR is a separate human compliance judgment.

Results: see [`results_summary.md`](results_summary.md) (every number, test period only, with interpretations).
Code study guide: [`CODE_WALKTHROUGH.md`](CODE_WALKTHROUGH.md). Live demo: [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md).

---

## Quick start (Windows PowerShell; macOS/Linux use `source .venv/bin/activate`)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.build_all          # generate data -> features -> train -> evaluate (~1 minute)
streamlit run app.py                 # open http://localhost:8501
python -m pytest                     # 61 tests (scoring, app and report tests need the build above)
```

Optional:

```powershell
python -m scripts.build_all --seeds  # + seed-robustness check on 5 independent datasets (~5 more minutes)
python -m scripts.export_charts      # slide-ready PNGs into exports/ (needs Google Chrome for kaleido)
```

**GenAI (optional).** Without an API key the analyst page shows a deterministic template summary
("Template (no API key)"), so the demo works offline. To enable Claude drafts, set `ANTHROPIC_API_KEY` in your
environment (or in `.streamlit/secrets.toml`, see `.streamlit/secrets.toml.example`). `ANTHROPIC_MODEL` overrides the
default model (`claude-sonnet-5-5`). The key is never hardcoded or committed.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (generated `data/`, `models/` and `exports/` are committed on purpose so the
   app starts in seconds instead of retraining).
2. On share.streamlit.io: **New app** -> this repo, branch `main`, main file `app.py`.
3. **Advanced settings** -> Python version **3.11**; optionally paste `ANTHROPIC_API_KEY = "..."` into Secrets.
4. Note: the audit log file lives on the app's local disk and resets whenever the app restarts or redeploys.

## Repository structure

```
app.py                         entry point: page setup, grouped sidebar navigation (st.navigation), motion layer
app_pages/                     home (Overview); Live demo: send_payment, analyst_queue;
                               Evidence: network_explorer, model_validation, cost_thresholds;
                               Oversight: governance, audit_log, downloads (PDF / Excel / CSV)
.streamlit/config.toml         theme: light + dark modes, navy sidebar, tier colors, chart palette
pausepoint/
  config.py                    seed, cost assumptions, cutoffs, paths: every tunable number
  generate.py                  synthetic customers, payees, payments, scenarios
  features.py                  behavioral + graph features with no future leakage
  memo_model.py                learned memo text score (how scam-like the memo reads)
  rules.py                     legacy rules baseline + hard override
  models.py                    isolation forest, logistic regression, gradient boosting, blend, tiers
  scoring.py                   score one payment end-to-end (powers the live demo)
  explain.py                   reason codes, customer warning text, GenAI evidence packet
  genai.py                     Claude case summary + validator + template fallback
  audit.py                     hash-chained append-only audit log
  costs.py                     dollar cost/benefit model
  evaluate.py                  every validation table -> exports/results.json + results_summary.md
  viz.py                       shared charts (plotly; the draggable network graph is ECharts)
  ui.py                        shared Streamlit helpers (cached loading, sidebar cutoffs)
  report.py                    downloadable results: PDF report, Excel workbook, CSV per table
scripts/build_all.py           one command: generate -> features -> train -> evaluate -> export
scripts/export_charts.py       PNGs for slides
tests/                         pytest: leakage proof, data sanity, scoring robustness, audit tamper, GenAI validator,
                               download files, every page opens
data/ models/ exports/         generated artifacts (reproducible from the seed)
```

Changes from the original plan, and why: pages use Streamlit's `st.navigation` with grouped sections (`app_pages/`)
instead of the older `pages/` folder, so the sidebar reads Live demo / Evidence / Oversight; `ui.py` was added so seven pages don't repeat loading/sidebar code;
data is stored as Parquet (smaller, keeps types); scripts run as modules (`python -m scripts.build_all`) so imports
work without path hacks; `data/transfers.parquet` holds onward money movement between accounts (see below).

---

## Data Design

Everything is generated by `pausepoint/generate.py` from one seed (`config.SEED = 471`); the same seed gives
byte-identical data (tested). All tunable numbers are in `pausepoint/config.py`.

### Customers (2,000)

| Field | How it is generated |
|---|---|
| segment | personal ~86%, small business ~14% |
| age_band | 18-34 / 35-64 / 65+ (~32/48/21%). **Used only for the fairness analysis; never a model input** (enforced by `tests/test_features.py`) |
| account_age_days | lognormal around ~4 years; ~6% are young accounts (10-90 days) |
| home_state | ND ~61%, MN ~30%, a few SD/IA/MT/WI |
| typical_payment_amount | lognormal: median ~$85 personal, ~$700 business |
| payments_per_week | lognormal: median ~1.9 personal, ~5 business |
| usual payees | 3-15 per customer: shared utilities/insurers, friends & family, a landlord (55% of personal customers, monthly rent), suppliers for businesses |
| devices | 1-2 usual devices; ~3% of customers share a device with another (households: benign shared devices) |
| active hours | a personal window, e.g. 7am-10pm |

### Payees (~10,400)

Registered name, account-open day and a hidden true type (individual, business, landlord, supplier, mule, scammer).
The true type is never shown to models or analysts; it only creates labels. The sender types a payee name, and we
compare it with the registered name (difflib similarity, 0-1) as a **Confirmation-of-Payee**-style check; even
legit payments are noisy ("J Olson", dropping "LLC").

**Account age overlaps on purpose:** ~5-25% of legit recipients are young accounts (students, people switching
banks, new LLCs) and 30-70% of scam/mule accounts are aged (purchased or compromised accounts). Without this overlap
account age alone separated fraud perfectly in our first version, and every metric was meaningless.

### Payments (63,670 over 90 days, 2026-09-01 to 2026-11-29, fictional)

Normal behavior: customers pay usual payees at usual amounts and hours; ~3% of payments go to a one-off new payee,
~3% are 2-4x larger than usual, ~1% come from a new browser/laptop, businesses mostly pay on weekdays, rent is paid
on the 1st-3rd of each month. Memos include benign words that overlap scam keywords ("birthday gift", "hockey fees").
Balances: income every 14 days (7 for businesses) at ~1.25x spending; if a payment exceeds the balance we assume the
customer moved money in from savings first (instant payments cannot overdraw).

### Fraud scenarios (label 1): 1.31% of all payments

| Scenario | How it is generated | Payments (train / test) |
|---|---|---|
| account_takeover | new device (from a pool of 15 attacker devices reused across victims), password reset (85%), login-to-send 15-90 s, new payee (30 reused exit accounts), 3-10x usual amount or 40-90% of balance, 70% between midnight and 5am, sometimes a second quick payment | 105 / 54 |
| romance_investment_scam | 55 victims; on their OWN device at normal hours, a new payee, 3-8 escalating payments (x1.15-1.6 each) over 1-4 weeks; memos "investment", "crypto fees", "gift" about half the time; 40% of the time the typed name differs from the registered account | 185 / 92 |
| impersonation_scam | one payment of 50-95% of the balance to a new payee during business hours; typed name like "IRS Payment Center" vs a person's registered name (75%); memos "security transfer", "verification" or blank | 75 / 55 |
| mule_ring | 4 rings (start days 12, 34, 63, 79), each 4-8 young-ish mule accounts receiving one normal-sized payment from 3-7 victims each; each mule forwards 80-95% within 1-8 hours to a hub, which forwards to an exit account. Victim -> mule payments are labeled | 106 / 84 |
| marketplace_overpayment_scam (**drift**) | **test period only**, never in training (flag `INCLUDE_DRIFT_SCENARIO`): small-to-medium payments to brand-new payees whose names match, at normal hours, on the usual device | 0 / 77 |

**When labels become known.** A fraud label is only usable by graph features after the victim reports it
(`fraud_reported_at`): account takeover 0.5-3 days after the event, scams 1-7 days after the scam's *last* payment.
Romance victims don't know they are being scammed until it ends, so earlier payments in the series cannot be
"known fraud" yet.

### Benign look-alikes (label 0): realistic false positives

| Behavior | Why it looks risky | Payments (train / test) |
|---|---|---|
| first_rent_new_landlord | new payee, large amount; 25% typed "Oak Street Apartments" vs registered "... Property Mgmt LLC" | 85 / 35 |
| new_supplier_business | business pays a new supplier 2-6x its usual amount | 58 / 32 |
| car_purchase_private | $4,000-18,000 to a new individual, often most of the balance | 42 / 18 |
| tuition_payment | $1,500-7,000 to a university many customers pay | 55 / 25 |
| first_time_contractor | new trades business, $250-3,500, sometimes "Mike's Plumbing" vs the LLC name | 99 / 41 |
| new_phone_usual_payee | new device (40% with a password reset), usual payee and amount; the phone becomes the usual device afterwards | 101 / 43 |

### Transfers (1,455)

Onward money movement between payee accounts: mule -> hub -> exit, plus **benign forwarding** (12% of individual
payees sometimes pass money on: splitting rent, family support) so pass-through alone doesn't mean "mule".
**Assumption:** mule accounts are held at Prairie Digital Bank (locally recruited mules), so the bank can see their
outflows. For accounts at other banks this would need consortium or network-level data.

### Time split

Days 1-7 burn-in (history only), days 8-60 training (days 46-60 also serve as the validation window for model
selection), days 61-90 test. Every reported number is from the test period. Every scenario except the drift scenario
appears in both periods (tested).

---

## Features, models, governance (short version)

- **Features** (`features.py`, 26 total): amount vs the customer's own history (shrunk toward a segment average for new
  customers), share of balance, first-time payee, payee account age, name match, new device, password reset, login
  speed, unusual hour, 1h/24h velocity, new payees in 7 days, escalation, memo keywords, a learned memo-model score (`memo_model.py`: letter-chunk TF-IDF + logistic
  regression trained on example memos, so it also scores unseen words like "scammer"), and six graph features
  (recipient's distinct senders, share of new senders, pass-through within 24h, forwarding to a hub, shared device,
  2-hop distance to a reported-fraud account). No feature uses information from after the payment (proved by a test).
- **Models** (`models.py`): rules 0-100; Isolation Forest percentile 0-100; supervised probability x100 (gradient
  boosting has monotonic constraints so more money never lowers risk); blend weights 0.2 / 0.2 / 0.6; tiers
  SEND < 40 <= CONFIRM < 75 <= HOLD (adjustable in the sidebar); hard override: new device + password reset + new
  payee + over 50% of balance -> always HOLD.
- **GenAI** (`genai.py`): sees only the evidence packet; must return JSON citing a packet field for every claim;
  a validator rejects unknown fields, numbers not in the packet and "fraud is confirmed" language, falling back to a
  template; pass/fail is logged. 20-second timeout.
- **Governance**: NIST AI RMF mapping, fairness by age band, drift monitoring (PSI), vendor risk, OFAC kept separate,
  Reg E / BSA / UDAAP / model-risk notes: see the Governance & Limitations page.

## Limitations

Synthetic data designed by the team (real performance will be lower); labels assumed correct; one 30-day test
window; mule accounts assumed visible at our bank; dollar figures depend on the assumptions in `config.py`; a new scam
type is mostly missed until it is labeled; the audit log is tamper-evident, not tamper-proof. Regulatory statements
are general and would require legal review.
