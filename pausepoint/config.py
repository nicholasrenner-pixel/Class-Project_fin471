# ============================================================================
# FILE: pausepoint/config.py
#
# WHAT IT IS: Settings file: every adjustable number in one place.
# Random seed, dollar cost assumptions, CONFIRM / HOLD cutoffs, file paths. Change a
# number here and it flows through the data, models, validation and app.
# Used by almost every other file.
# ============================================================================
"""Every tunable number in PausePoint lives here.

WHY one file: the professor (and Q&A) will ask "where did that number come
from?". Keeping seed, cost assumptions, cutoffs and paths together means the
answer is always "config.py, line N", and changing an assumption re-flows
through data, models, validation and the app.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- reproducibility
SEED: int = 471  # one global seed -> identical data, models and results every run
ROBUSTNESS_SEEDS: list[int] = [471, 1, 2, 3, 4]  # for the seed-robustness check

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
EXPORTS_DIR = ROOT / "exports"
AUDIT_LOG_PATH = DATA_DIR / "audit_log.jsonl"
RESULTS_JSON = EXPORTS_DIR / "results.json"
RESULTS_MD = ROOT / "results_summary.md"

# ---------------------------------------------------------------- data size & time
START_DATE = "2026-09-01"  # day 1 of the simulation (fictional)
N_DAYS = 90
N_CUSTOMERS = 2_000
BURN_IN_DAYS = 7        # days 1-7 build customer history; excluded from training/eval
TRAIN_END_DAY = 60      # days 1-60 = training period
VALID_START_DAY = 46    # days 46-60 = inner validation for model selection
# days 61-90 = test period; every reported number comes from here

# ---------------------------------------------------------------- fraud injection
# Expected number of fraud EVENTS over 90 days (an event can be several payments).
# Chosen so the overall fraud rate lands near 1.2% of ~60k payments.
N_ATO_EVENTS = 110               # 1-2 payments each
N_ROMANCE_VICTIMS = 55           # 3-8 escalating payments each
N_IMPERSONATION_EVENTS = 130     # 1 payment each
MULE_RING_START_DAYS = [12, 34, 63, 79]   # 2 rings in train, 2 in test
MULES_PER_RING = (4, 8)
VICTIMS_PER_MULE = (3, 7)
INCLUDE_DRIFT_SCENARIO = True    # marketplace_overpayment_scam, test period only
N_DRIFT_VICTIMS = 60
ATTACKER_DEVICE_POOL = 15        # ATO crews reuse devices across victims

# Benign look-alikes (label 0): number of events over 90 days each
N_LOOKALIKES = {
    "first_rent_new_landlord": 120,
    "new_supplier_business": 90,
    "car_purchase_private": 60,
    "tuition_payment": 80,
    "first_time_contractor": 140,
    "new_phone_usual_payee": 150,
}

# ---------------------------------------------------------------- features
MEMO_RISK_KEYWORDS = [  # documented, deliberately small; "gift" also hits birthday gifts (realistic FP)
    "investment", "invest", "crypto", "bitcoin", "fee", "fees", "gift", "help",
    "irs", "security", "verification", "verify", "protect", "urgent", "customs",
]
# "Usual amount" = blend of the customer's own history and their segment average,
# weight on own history = n / (n + K). New customers lean on the segment; after
# ~15 payments it is mostly personal. Smoother than a hard "5 payments" cutoff.
HISTORY_SHRINKAGE_K = 5
UNUSUAL_HOUR_MIN_HISTORY = 10        # need this many past payments to judge "unusual hour" personally
HUB_MIN_IN_DEGREE = 4                # account with >= this many distinct senders counts as a hub
# A fraud label is only "known" once the victim reports it. Scam victims report
# after the LAST payment of the scam (they don't know until it ends); ATO victims
# notice the drained account within days. (min, max) days after the event ends.
REPORT_DELAY_DAYS = {"account_takeover": (0.5, 3.0), "default": (1.0, 7.0)}
NEW_PAYEE_WINDOW_DAYS = 30           # escalation_flag only applies to relationships this young

# ---------------------------------------------------------------- scoring
BLEND_WEIGHTS = {"rules": 0.2, "anomaly": 0.2, "supervised": 0.6}
CONFIRM_CUTOFF = 40   # SEND < 40 <= CONFIRM < 75 <= HOLD
HOLD_CUTOFF = 75
RULES_ALERT_SCORE = 40       # legacy status-quo system alerts at this rules score
ANOMALY_ALERT_SCORE = 98     # isolation forest "alert" = top 2% most unusual

# ---------------------------------------------------------------- dollars (course + team assumptions)
ANALYST_REVIEW_COST = 25.0          # $ per HOLD investigation (course figure)
CONFIRM_FRICTION_COST = 2.0         # $ per legit customer shown a warning (support calls, time)
CUSTOMER_LIFETIME_VALUE = 150.0     # $ lost if a frustrated legit customer leaves
CHURN_PROB_CONFIRM = 0.03           # legit customer leaves after a warning
CHURN_PROB_HOLD = 0.05              # legit customer leaves after a held payment
ANALYST_CATCH_RATE = 0.90           # share of held fraud an analyst correctly stops
# Share of fraud dollars a CONFIRM warning stops. ATO ~0: the ATTACKER sees the warning
# and clicks through. Scams: the real customer sees it and some stop.
WARNING_EFFECTIVENESS = {
    "account_takeover": 0.0,
    "romance_investment_scam": 0.30,
    "impersonation_scam": 0.45,
    "mule_ring": 0.40,
    "marketplace_overpayment_scam": 0.40,
}

# ---------------------------------------------------------------- GenAI
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
GENAI_TIMEOUT_SECONDS = 20
