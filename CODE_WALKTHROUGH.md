# PausePoint: Code Walkthrough (study guide)

This guide is for the three of us presenting PausePoint in FIN 471. It explains what every file does, why we built it that way, and how to answer questions about the code. References look like `features.py:behavioral_features`, meaning that function in that file (all modules live in `pausepoint/` unless a folder is given).

Numbers change when the build is re-run, so for results we say "see results_summary.md". Any number quoted here is labelled **(current build)**: it comes from seed 471 at the time of writing.

---

## 1. The 60-second version

PausePoint scores every instant payment (RTP/FedNow) **before** it is sent and routes it to one of three tiers:

- **SEND**: low risk, goes straight through.
- **CONFIRM**: medium risk, the customer sees a warning about a specific scam and must confirm.
- **HOLD**: high risk, the payment is paused and an analyst decides.

```text
generate.py           synthetic bank: customers, payees, ~60k payments, mule transfers, labels
    |
features.py           26 features per payment, using only data from BEFORE that payment
  (memo_model.py)     learned text score for how scam-like the memo reads (one of the 26)
    |
    +--> rules.py      Detector A: 7 readable rules -> 0-100 points (+ hard override)
    +--> models.py     Detector B: Isolation Forest (no labels) -> 0-100 percentile
    +--> models.py     Detector C: supervised model (GB or LR, picked on validation) -> 0-100
    |
models.blend          0.2 x rules + 0.2 x anomaly + 0.6 x supervised  (weights in config.py)
    |
models.tier_for       SEND < 40 <= CONFIRM < 75 <= HOLD; hard override forces HOLD
    |
explain.py            reason codes (fired rules + top LR contributions), warning text, evidence packet
    |
genai.py              AI drafts a case summary from the evidence packet -> validator -> template if it fails
    |
human decision        customer confirms/cancels (CONFIRM); analyst approves/rejects with a note (HOLD)
    |
audit.py              every event appended to a hash-chained log (audit_log.jsonl)
```

Commands (run from the repo root):

| Command | What it does |
|---|---|
| `python -m scripts.build_all` | Generate data, build features, train, score, validate; writes `data/`, `models/`, `exports/results.json`, `results_summary.md` (~1 min). Add `--seeds` for the seed-robustness check. |
| `streamlit run app.py` | The app: `app.py` sets up navigation; the overview plus 7 pages live in `app_pages/`. |
| `python -m pytest` | All tests in `tests/` (61 tests pass in the current build). |
| `python -m scripts.export_charts` | Saves slide PNGs to `exports/` using the same chart functions as the app. |

---

## 2. File-by-file tour (in pipeline order)

### config.py: every assumption in one place

It holds the seed, data sizes, train/test days, fraud volumes, feature settings, blend weights, tier cutoffs and every dollar assumption. Nothing else in the code hard-codes these.

Key settings: `SEED = 471`, `BURN_IN_DAYS = 7`, `VALID_START_DAY = 46`, `TRAIN_END_DAY = 60`, `BLEND_WEIGHTS`, `CONFIRM_CUTOFF = 40`, `HOLD_CUTOFF = 75`, `ANALYST_REVIEW_COST = 25.0`, `WARNING_EFFECTIVENESS`, `REPORT_DELAY_DAYS`.

**Design decisions to defend**
- **One seed.** The same seed gives identical data, models and results on every run (`tests/test_data.py` checks this).
- **One file for assumptions.** If the professor asks "where did that number come from?", the answer is a line in config.py. Change it, re-run the build, and the change carries through data, models, validation and the app.
- **Time split.** Days 1-7 are burn-in (they build customer history and are never trained on). Days 8-60 are training, of which 46-60 is the validation window used to pick a model. Days 61-90 are the test period, and every reported number comes from it.

### generate.py: the synthetic bank

It builds four tables for the fictional "Prairie Digital Bank": customers, payees, payments (the rows we score, each with `label` and `scenario_type`) and transfers (money moving onward between payee accounts, used for mule detection).

- `generate.py:generate` runs everything in order and returns the tables. Same seed, same output.
- `generate.py:_account_takeover`, `_romance_investment`, `_impersonation`, `_mule_rings` create the four known fraud types, each in both the training and test periods (`_event_days` forces this). `_marketplace_drift` creates a fifth scam **only in the test period**.
- `generate.py:_lookalikes` creates honest behaviour that looks risky (label 0): first rent to a new landlord, a new supplier, a private car purchase, tuition, a first-time contractor, a new phone paying a usual payee.
- `generate.py:_report_times` sets `fraud_reported_at`, the moment the bank *learns* a payment was fraud.

**Design decisions to defend**
- **Benign look-alikes make precision meaningful.** Without them every large payment to a new payee would be fraud and the model would look perfect. With them, false positives are realistic.
- **Payee account age overlaps on purpose** (`_open_day`). Real honest recipients often have new accounts, and scammers often use old or bought ones. Without the overlap, account age alone would separate fraud perfectly and every metric would be fake.
- **Noisy name matching for honest payees too** (`_entered_variant`). People type "J Olson" or leave out "LLC", so a name-match score below 1.0 is normal and not proof of fraud.
- **Labels are "known" only when reported.** ATO victims notice within 0.5-3 days. Scam victims report 1-7 days after the scam's **last** payment, because they don't know they are being scammed until it ends (a romance victim keeps paying for weeks).
- **Benign forwarding** (`_benign_forwarding`): some honest people pass money on (rent splits, family), so "forwards money" does not automatically mean "mule".
- **Mules are assumed to bank with us**, so we can see their outflows. This is a stated limitation.

### features.py: 26 features with no peeking at the future

`FEATURE_COLUMNS` is the exact list the models see (it is built from `FEATURE_DESCRIPTIONS`). There are 20 behavioral features (amount vs the customer's own history, new payee, new device, login speed, velocity, memo keywords, the memo model score) and 6 graph features (`GRAPH_FEATURES`).

- `features.py:behavioral_features` computes per-payment features from the customer's **earlier** payments only.
- `features.py:GraphState` keeps a running picture of who paid whom. `query_payment` reads it, and `add_payment` / `add_transfer` update it. `flush_day` publishes yesterday's edges to the daily graph snapshot and refreshes the set of known-bad accounts.
- `features.py:run_graph` replays every payment and transfer in time order: **query first, then add**.
- `features.py:name_match_score` is our Confirmation-of-Payee stand-in: how similar the typed name is to the registered name (0 to 1).

**Design decisions to defend (the no-leakage guarantee)**
- **Running totals exclude the current payment.** Each cumulative sum subtracts the current row.
- **Velocity windows use `closed='left'`**, so "payments in the last hour" means strictly *earlier* payments.
- **Query-then-add.** A payment's graph features are read before that payment is added to the graph.
- **Same-timestamp batching.** All payments at the exact same second are queried before any of them is added (`run_graph`'s inner `process`).
- **Daily graph snapshot.** Structural features (forwarding to a hub, two-hop distance to fraud) use the graph as of midnight. That is leakage-free by construction and is how a bank would batch it.
- **Known-bad accounts use `fraud_reported_at`, not the label.** The graph only "knows" a payee was involved in fraud after the victim reports it.
- **Usual-payee pairs are seeded into the graph** (`usual_pairs`). Without them, every sender looked "new" to every payee in the first weeks. The PSI drift check caught this artifact (fan-in PSI 0.95).
- **Shrinkage toward the segment average** (`HISTORY_SHRINKAGE_K = 5`). New customers have little history, so their "usual amount" blends their own history with their segment's average, weighted n/(n+5). The segment prior comes from the burn-in week only (`segment_stats`).
- **age_band is never a feature.** It is stored only for the fairness analysis.

### memo_model.py: the memo model

A small learned text classifier that gives every memo a 0-1 "how scam-like does this read" score (`memo_scam_score`, one of the 26 features).

- `memo_model.model` fits TF-IDF on 3-5 letter chunks (`char_wb`) plus logistic regression on two hand-written lists: `SCAM_EXAMPLES` (label 1: "scam", "irs penalty", "bitcoin wallet", "gift cards", "safe account"...) and `NORMAL_EXAMPLES` (label 0: "rent", "groceries", "tuition"...). It trains in milliseconds, once per process.
- `memo_model.scam_score` scores each distinct memo once and maps the result back. A blank memo scores 0.

**Design decisions to defend**
- **Letter chunks, not whole words.** A keyword list only matches exact words. Chunks like "scam" and "gift" let the model score words it never saw: "scammer", "Scam!!", "giftcards", "bitcoins" all score above 0.6 (`tests/test_memo_model.py`).
- **Trained on example memos, not on the bank's fraud labels.** If a feature learned from the same labels the supervised model trains on, the answer would leak into the training data. Our examples were written by hand and deliberately not copied from `generate.py`'s memo lists, so scoring the synthetic memos is a fair test on unseen text.
- **The rules keep the keyword list (R7).** The keyword list is today's status quo; the memo model is the improvement we measure against it (results section 5, "Without memo model").
- **Honest limits.** It only knows the kinds of wording in its examples, and some everyday memos ("birthday gift", "hockey fees") land near 0.5. The supervised model learns from the data how much to trust the score. For the default demo customer, typing "this is a scam" on a normal payment to a usual recipient raises the score from about 1 to about 29, below the CONFIRM cutoff of 40; together with other risk signals it does. A bank would retrain it on real reported-fraud memos.

### rules.py: Detector A, the status quo

There are seven plain threshold rules (R1-R7), each worth points. The points are added up and capped at 100.

- `rules.py:evaluate_rules` returns which rules fired and the rules score.
- `rules.py:hard_override` flags new device **and** recent password reset **and** first-time recipient **and** more than 50% of the balance.

**Design decisions to defend**
- **We keep the rules.** They are what a bank has today (our baseline to beat), and analysts and examiners can read them instantly.
- **The hard override is a bright-line control.** Models can be wrong or drift. This account-takeover signature always goes to HOLD, whatever the score.

### models.py: Detectors B and C, the blend, and the tiers

- `models.py:train_all` trains both supervised models on days 8-45 and compares them on days 46-60 (PR-AUC). It keeps the winner as `chosen_supervised`, refits both on days 8-60, and trains the Isolation Forest.
- `models.py:make_supervised` builds logistic regression (scaled, `class_weight='balanced'`) or histogram gradient boosting (`class_weight='balanced'`, monotonic constraints).
- `models.py:anomaly_score` converts the Isolation Forest's raw output into a 0-100 percentile of the training data.
- `models.py:blend`, `tier_for` and `score_frame` produce the final score and tier for any feature table.

**Design decisions to defend**
- **Time-ordered validation split.** We choose the model on a *later* window (46-60) than it was fit on, the way it would work in production. The test period is never used for any choice.
- **`class_weight='balanced'`.** Fraud is about 1% of rows. Without reweighting, a model can score well by ignoring fraud.
- **Isolation Forest trains without labels.** Labels arrive late and new scams have none, so an anomaly detector is a hedge against the unknown. It is noisy on its own (car purchases and tuition look unusual too).
- **Monotonic constraints on gradient boosting** for amount and session signals. Risk may only rise as amount, % of balance, new payee, new device, password reset, memo keyword or memo model score rise. Without the constraints the trees learned quirks like "8x the usual amount is safer than 5x." The results' "9b. monotonicity" section measures this: with the constraints, the GB score never drops when the amount rises 60%. The code comment says constraining *more* features cost PR-AUC (0.842 to 0.824), so the constraints stop at these nine (amount, session and memo signals).
- **LR is always kept, for reason codes.** Even when GB is the scoring model, LR's coefficient times value gives exact, explainable contributions.

### scoring.py: score one payment, never crash

This is the live path used by the Send a Payment page and the analyst queue.

- `scoring.py:load_engine` loads the data and models once and replays all history into a `GraphState` (cached).
- `scoring.py:_validate` cleans the raw input: unknown customer, non-numeric/negative/NaN/too-large amounts and insufficient funds are rejected with a message. A brand-new payee gets an ID `NEW-xxxxxx`.
- `scoring.py:score_payment` validates, builds features, scores, explains and assembles the evidence packet.
- `scoring.py:score_features` and `case_for_existing` hold the shared scoring core and rebuild a historical case for the analyst queue.

**Design decisions to defend**
- **Two-layer error handling.** Bad input returns `{"ok": False, "error": ...}`, never an exception.
- **Fail-safe HOLD.** If anything crashes *after* validation, the payment goes to HOLD with reason code `ERROR`. If we cannot score it, a human looks at it.
- **No overdrafts.** Instant payments cannot overdraw, so amount > balance is rejected.

### explain.py: reason codes, warnings, evidence packet

- `explain.py:lr_contributions` gives each feature's push on the LR log-odds (coefficient x standardized value).
- `explain.py:reason_codes` lists fired rules first, then the largest positive LR contributions above 0.25, at most 5, as plain sentences with the real values.
- `explain.py:likely_pattern` and `customer_warning` guess the scam pattern **only to pick the warning wording** (ATO / mule / impersonation / romance / general). Each warning is calm and asks one question.
- `explain.py:evidence_packet` is a flat dict of facts, and the **only** data the AI may see. It contains no name, age or address.

### genai.py: the AI drafts, it never decides

The workflow is: evidence packet, then draft, then validate, then human decision, then audit.

- `genai.py:generate_summary` is the entry point. With no API key it returns the template at once. Otherwise it calls Claude (`_call_claude`) with a JSON schema, validates the result, and falls back to the template on any error.
- `genai.py:validate` rejects a draft that is missing fields, cites a field not in the packet, uses a number not in the packet (`_number_ok` allows rounding, percentages and a few time constants like 24 and 7), or says fraud is "confirmed".
- `genai.py:template_summary` is a deterministic summary from the same packet, so the demo works offline.

**Design decisions to defend**
- **Every claim cites a field**, which makes hallucination checkable.
- **The validator is cheap and strict.** It can't prove a sentence is *true*, but it catches invented fields and numbers.
- **Both outcomes are audited.** Pass is logged as `genai_summary_generated`, failure as `genai_validation_failed`. API timeout is 20 s, no retries.
- **SAR filing stays human.** The prompt says so and the template repeats it.

### audit.py: hash-chained log

- `audit.py:append_event` adds one JSON line. Its `record_hash` is SHA-256 of the record's fields plus the previous record's hash. Unknown event types are rejected.
- `audit.py:verify_chain` recomputes every hash and reports the first broken record.

**Design decision to defend:** editing, deleting or reordering any record breaks the chain at that point. This is tamper-**evident**, not tamper-proof: someone with file access could rewrite the whole chain. Production would anchor hashes in WORM storage or an external timestamp service. The module says this itself.

### costs.py: dollars

- `costs.py:payment_dollars` computes dollars per payment. HOLD stops 90% of a fraud's dollars (analyst catch rate) and costs $25 per review. CONFIRM stops `WARNING_EFFECTIVENESS[scenario]` of the dollars. Legit customers who get friction cost support time plus a chance they leave.
- `costs.py:summarize` gives totals and `net_benefit = fraud stopped - review cost - friction cost`, split into bank losses and customer losses.

**Design decisions to defend**
- **Warning effectiveness is 0 for account takeover.** The *attacker* is the one looking at the screen, so they click "confirm". Only a HOLD stops ATO.
- **Reg E split.** ATO is an *unauthorized* transfer, so the bank generally reimburses (`BANK_LOSS_SCENARIOS`). APP scams are *authorized* by the customer, so today the customer generally bears the loss. Part of the value is customer protection, not just the bank's own money.

### evaluate.py: validation (feeds results_summary.md)

Every number comes from the test period. `run_all` calls every section, and `save_results` writes `exports/results.json` and `results_summary.md`. Section 4 of this guide maps each function to what it proves.

**Design decision to defend: PR-AUC is the headline metric.** With about 1-2% fraud, a model that flags nothing is about 98% "accurate". ROC-AUC also flatters, because it rewards correctly ignoring the huge pile of legit payments. In results section 1 almost every detector has ROC-AUC above 0.9 while their PR-AUC varies widely. PR-AUC asks "when we alert, how often is it real, across all cutoffs?"

### viz.py, ui.py, scripts, app pages

- `viz.py` holds every chart, shared by the app and `scripts/export_charts.py`, so slides and the demo always match. The network graph is the one ECharts chart (`network_option`), because its nodes can be dragged; its lines are colored by PausePoint's tier for those payments.
- `ui.py` handles cached loading (`engine`, `results`, `scored`, `features`), auto-build on first run (`ensure_built`), the shared sidebar cutoffs (`cutoffs`) and the disclaimer. It also draws the pieces shared by Send a payment and the analyst case file: the detector score tiles (`detector_scores`) and the reason codes (`reasons`; each tagged Rule, or Model with how much it raised the log-odds).
- `scripts/build_all.py`: `build` runs generate, features, train and score, then saves. `main` adds evaluation and writes the results.
- Pages (`app_pages/`, wired up in `app.py` with `st.navigation`): `home` (problem, headline results, daily alerts and fraud dollars at your cutoffs via `evaluate.daily_outcomes`, and a decision-flow diagram), `send_payment` (live demo, six presets), `analyst_queue` (case file with score gauge, reasons and a case timeline read from the audit log; AI draft, approve/reject with a required note, optional SAR referral flag), `network_explorer` (mule rings, never coloured by hidden truth), `model_validation`, `cost_thresholds` (re-scores live with your cutoffs and dollar assumptions), `governance`, `audit_log` (verify the chain; the tamper demo edits a temporary *copy*; download as JSONL or CSV), `downloads` (the results as a PDF report, an Excel workbook or one table as CSV).
- `report.py` builds those files from `exports/results.json`, the same source as Model validation, so a download always matches the app. `tables` turns each results section into a table; `to_excel` writes one sheet per table (xlsxwriter); `to_pdf` writes a landscape report with each table and its slide chart (fpdf2). Tables longer than 25 rows (the 0-100 cutoff sweep) go only to Excel and CSV.

---

## 3. Trace one payment: the "Account takeover" preset

1. **Page fills the form.** `app_pages/send_payment.py:preset("Account takeover")` builds a payment for the selected customer: new payee "Quick Cash Holdings LLC" with a 12-day-old account, amount = 70% of the balance (attackers drain the account), 3 a.m., new device, password reset, sent 35 seconds after login.
2. **Submit.** The page calls `scoring.score_payment(payment, engine=eng, confirm_cutoff, hold_cutoff)`. The engine comes from `ui.engine()` and `scoring.load_engine()`, cached so the 90-day graph replay happens once.
3. **Validate.** `scoring._validate` checks the customer exists, the amount is positive, finite, under the cap and within the balance, and the recipient name is present. The payee is unknown, so it gets `NEW-xxxxxx` plus the typed registered name and account age. A new device gets ID `D-<customer>-demo-new`.
4. **Behavioral features.** `score_payment` timestamps the payment on day 91 at the chosen hour, appends it to the customer's history, and runs `features.behavioral_features`. Only the last row (our payment) is kept. Because history comes first and windows are `closed='left'`, the payment is compared only with the past.
5. **Graph features.** `GraphState.query_payment(day_number(ts), customer, payee, device)` reads the graph. For a brand-new payee they are all zero: nobody has paid it and it has forwarded nothing. Demo payments are **not** added back into the graph.
6. **Detectors.** `scoring.score_features` calls `models.score_frame`, which runs:
   - `rules.evaluate_rules`: the rules score.
   - `models.anomaly_score`: the Isolation Forest percentile.
   - LR and GB probabilities, with the chosen one (GB in the current build) as the supervised score.
   - `models.blend`: the final score.
   - `rules.hard_override`, then `models.tier_for`: the tier.
7. **Explain.** `explain.lr_contributions` and `explain.reason_codes` produce the "why" list. `explain.likely_pattern` and `customer_warning` run only for CONFIRM. `explain.evidence_packet` collects the facts for the AI.
8. **Audit.** Back on the page, `audit.append_event("scored", ...)` records it, then `append_event("held", ...)`. The result is added to `st.session_state["live_holds"]`, so it shows at the top of the Analyst Queue.
9. **Analyst.** On page 2, "Draft case summary" calls `genai.generate_summary(packet)`, which logs pass or fail. Approve or Reject calls `audit.append_event("analyst_approved"/"analyst_rejected", ..., note=...)`. A note is required.

**What actually happens (current build, default customer C0008):**
- Rules R4 (new device + password reset + new payee, 45 points) and R6 (within 60 seconds of login, 15 points) fire, plus amount rules depending on the customer.
- The anomaly and supervised scores are both near 99, so the final score is about 95: **HOLD** on the score alone.
- The **hard override also fires** (new device + reset + new payee + 70% > 50% of the balance), so this payment would be held even if the models scored it low. Say this in the demo: two independent reasons to hold.

---

## 4. How do we know it works?

**Validation sections in `evaluate.py`** (all on the test period, days 61-90; numbers in results_summary.md)

| Question | Function | What to say |
|---|---|---|
| Which detector ranks fraud best? | `detector_comparison`, `alerts`, `binary_metrics` | PR-AUC, precision, recall, FPR, alerts/day per detector. |
| What happens in each tier? | `tier_outcomes` | Payments, fraud and dollars stopped/missed per tier. |
| Which scams are caught? | `recall_by_scenario` | Rules miss mule rings and romance scams entirely; the blend catches most known scams. |
| Who gets false alarms? | `false_positives_by_lookalike` | Car purchases and first rent get the most friction; ordinary payments very little. |
| Do new features earn their place? | `ablation` | Retrains without graph features / without name match. Graph features matter for mule rings. |
| Where should the cutoff be? | `threshold_sweep` | Net benefit for every cutoff 0-100 plus a CONFIRM/HOLD grid. |
| Better than today? | `status_quo` | Rules-only (every alert held) vs PausePoint tiers, in dollars and recall. |
| New scam / data shift? | `drift`, `psi` | Recall on the unseen marketplace scam; PSI per feature. |
| Fair? | `fairness` | Friction and recall by age band and segment (age is not a model input). |
| Sensible? | `monotonicity_check` | Raise the amount 60%: how often does the score drop? |
| Lucky seed? | `seed_robustness` | Rebuild with 5 seeds (only with `--seeds`; not in the current results file). |

**Tests in `tests/`** (`python -m pytest`)

- **`test_data.py`**: the data is reproducible and realistic.
  - Same seed gives identical payments.
  - Overall fraud rate is between 1.0% and 1.5%.
  - Every fraud and look-alike scenario appears in both periods, and the drift scam appears only in the test period.
  - Labels match scenarios, and every fraud has a report time *after* the payment.
  - No balance goes negative.
- **`test_features.py`**: the **leakage proof**, on a tiny hand-made example where we know the right answers.
  - `test_hand_computed_values`: velocity, first-time payee, escalation, in-degree, pass-through and shared device all equal hand calculations.
  - `test_future_payments_do_not_change_past_features`: adding a later $99,999 payment and a later transfer leaves every earlier feature **exactly** unchanged. This is the core no-leakage proof.
  - `test_same_timestamp_payments_cannot_see_each_other`: two payments in the same second don't see each other.
  - `test_graph_queries_do_not_change_state`: reading the live graph never changes it.
  - `test_age_band_is_never_a_model_feature`: age_band is not in `FEATURE_COLUMNS`.
- **`test_audit_genai.py`**: audit and AI controls.
  - `test_verify_chain_detects_edit_and_delete`: editing a score or deleting a record is detected at the right index (the **tamper test**).
  - Unknown event types are rejected.
  - **Validator tests:** the template passes its own validator; non-JSON and missing fields are rejected; a grounded draft passes; an invented field (`sar_history`) and an invented number ($5,000) are rejected; "Fraud is confirmed" is rejected.
  - With a fake API client: a good draft is used and logged as generated; a hallucinated number falls back to the template and is logged as failed. No API key means the template.
- **`test_scoring.py`**: **robustness and latency** (needs the build first).
  - A normal payment to a usual payee is SENT. The ATO example is HELD by the override with R4 fired.
  - Nine kinds of bad input (None, a string, an empty dict, unknown customer, negative, "abc", NaN, 1e12, hour "noon") return an error instead of crashing.
  - Average scoring time is under 1 second. One call took about 0.35 s on our laptop in the current build.
  - Insufficient funds is rejected.
  - The evidence packet contains no age_band.
- **`test_app.py`**: the app itself (needs the build first).
  - `evaluate.daily_outcomes` (the Overview charts) adds up: one row per test day, warning and hold counts match the tiers, and held + warned + slipped-through fraud dollars equal all test-period fraud dollars.
  - Every page opens without an error (Streamlit's `AppTest` runs `app.py` and switches to each page, no browser needed).
- **`test_report.py`**: the download files.
  - Every table is filled and has a valid Excel sheet name; the workbook has one sheet per table.
  - The PDF is a real multi-page PDF, even when the text has a character its built-in font lacks.
  - Numbers print in the right format: shares as %, dollars as $, per-day counts with one decimal.

Not covered by a test: the fail-safe HOLD branch in `score_payment` (it is in the code, but no test forces a crash).

---

## 5. Likely professor questions

**1. Why not accuracy?**
Fraud is under 2% of test payments, so "flag nothing" is about 98% accurate. We use PR-AUC as the headline and also report precision (how many alerts are real) and recall (how much fraud we catch). See `evaluate.py` docstring and results section 1.

**2. Why synthetic data, and what does that limit?**
No real bank data is available to students, and real data would raise privacy issues. Because we designed the patterns, the models partly learn our own assumptions, so real performance will be lower and must be re-validated. We tried to make it hard on purpose: look-alikes, overlapping account ages, noisy name matches and an unseen scam. Other limits are listed in results_summary.md.

**3. How do you avoid data leakage?**
- Features only use earlier data: `closed='left'` windows, query-then-add, same-second batching and daily graph snapshots.
- Fraud is "known" to the graph only after it is reported.
- Model selection uses days 46-60, never the test period.
- `test_future_payments_do_not_change_past_features` proves it on a hand-built example.

**4. The blend's PR-AUC is below gradient boosting alone. Why keep the blend?**
Honest answer: on this data the blend ranks worse (see results section 1). We keep the rules for bright-line, readable alerts that examiners understand. We keep the Isolation Forest as a hedge for patterns with no labels yet. We report the cost rather than hide it, and the Governance page states it. The weights live in `config.BLEND_WEIGHTS`, so a bank could justify re-weighting toward the supervised model and re-run the validation.

**5. Why does LR catch the unseen scam better than GB?**
In the current build, LR flags far more of the marketplace scam than GB (see results section 8). GB fits the known scam patterns very tightly. LR learns broad linear signals like "first-time payee" and "young payee account", which the new scam shares. It is a real performance-vs-robustness trade-off. GB won on validation because validation only contains known scams.

**6. Can the AI decide?**
No. It only drafts a summary from the evidence packet. The validator rejects invented fields and numbers, and any failure shows a template. The analyst approves or rejects, and the decision note is required. The AI never sees name, age or address. SAR filing is a separate human compliance judgment.

**7. How is age used?**
Only to measure fairness after scoring (`evaluate.py:fairness`). It is never a model input (test enforced) and not in the evidence packet (test enforced). We still check it because proxies like amount or new payees can differ by age. We also look at protection: in the current build, fraud recall is lowest for 65+.

**8. What happens if the API is down?**
`genai.generate_summary` catches the timeout (20 s) or error and shows the template summary with badge "AI unavailable". The failure is logged in the audit log. Scoring does not use the AI at all, so payments are unaffected.

**9. Is the audit log tamper-proof?**
No, it is tamper-*evident*. Changing or deleting a record breaks the hash chain and `verify_chain` points to it. But someone with write access could recompute the whole chain. Production would store hashes in write-once (WORM) storage or with an external timestamp service.

**10. Why doesn't CONFIRM help against account takeover?**
In ATO the attacker is the one sending, so the attacker sees the warning and clicks through. `WARNING_EFFECTIVENESS["account_takeover"] = 0.0`. Only HOLD stops it, which is also why the hard override exists.

**11. Is OFAC sanctions screening part of this?**
No. OFAC screening is a separate legal compliance process. A low fraud score says nothing about sanctions (Governance page, section 6).

**12. How fast is scoring?**
The test requires an average under 1 second. About 0.35 s per call on our laptop (current build). Production would need a streaming feature store so velocity and network features are fresh at send time.

**13. What would you need for production?**
Real labelled data and re-validation; independent model validation (SR 11-7); a streaming feature store; consortium data for mules at other banks; an account-name verification vendor (the US has no mandatory Confirmation of Payee); WORM storage for the audit hashes; LLM vendor review; drift monitoring with retraining triggers. Scored payments would also need to feed back into history and the graph (demo payments don't today).

**14. How did you choose the cutoffs (40/75)?**
They are policy defaults in config.py. `threshold_sweep` shows the cost-optimal cutoffs under our dollar assumptions (results section 6). The default is close to the optimum but not identical. The Cost & Thresholds page shows the optimum moves when the assumptions change.

**15. Why monotonic constraints if they might cost accuracy?**
A model that gives a bigger payment *less* scrutiny can't be defended to an analyst or examiner. Results section 9b measures this. GB never drops in the current build. LR drops in about 5% of cases because its four amount features are correlated, which is one reason a human reviews reason codes.

---

## 6. Glossary

- **PR-AUC**: area under the precision-recall curve. It summarizes precision vs recall across every cutoff. Random guessing scores about the fraud rate (about 0.017 here).
- **Recall**: share of fraud payments we flagged (CONFIRM or HOLD).
- **Precision**: share of flagged payments that are really fraud.
- **FPR (false-positive rate)**: share of legit payments that got flagged.
- **PSI (Population Stability Index)**: how much a feature's distribution moved between training and test. Under 0.1 stable, 0.1-0.25 investigate, over 0.25 major.
- **APP scam (authorized push payment)**: the real customer is tricked into sending the money themselves (romance, impersonation, marketplace).
- **ATO (account takeover)**: a criminal gets into the account and sends money. Unauthorized.
- **Money mule**: an account that receives scam money and passes it on (to a "hub", then an exit) to hide the trail.
- **Confirmation of Payee**: checking that the name the sender typed matches the name on the receiving account. Mandatory in the UK; our `payee_name_match_score` simulates it.
- **SAR (Suspicious Activity Report)**: a filing under BSA/AML rules. Always a human compliance decision, never automatic from a score.
- **Reg E**: the US rule (under the EFTA) that generally makes banks reimburse *unauthorized* electronic transfers. APP scams are authorized, so they are generally not covered today.
- **Isolation Forest**: an unsupervised model that scores how easy a payment is to "isolate" from the rest. Unusual means high anomaly. It needs no labels.
- **Monotonic constraint**: a rule forced on the model that risk can only go up (or only down) as a feature increases, all else equal.
- **Hash chain**: each log record stores a fingerprint (SHA-256) of itself plus the previous record's fingerprint, so any edit breaks every link after it.
