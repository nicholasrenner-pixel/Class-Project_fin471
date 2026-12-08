# ============================================================================
# FILE: pausepoint/features.py
#
# WHAT IT IS: Turns raw payments into the measurements (features) the models look at.
# Examples: is this amount unusual for the customer, is the payee new, is the device new,
# how many new senders has this recipient had. Strict rule: a feature may only use
# information from BEFORE the payment, never the future.
# ============================================================================
"""Behavioral + graph features, computed with NO future leakage.

The one rule: a feature for payment P may only use information from BEFORE
P's timestamp. How that is guaranteed:

* Behavioral features: payments are sorted by time per customer; running
  totals are shifted by one row and time windows are "closed='left'", so the
  current payment and anything later are never included.
* Graph features: one pass over all money movements in time order
  (GraphState). For each payment we QUERY the state first, then ADD the
  payment. Payments with the exact same timestamp are all queried before any
  is added.
  - Window features (in-degree, fan-in, pass-through, shared device) are
    exact at the second.
  - Structural features (forwarding to a hub, 2-hop distance to a known-bad
    account) use a DAILY SNAPSHOT: the networkx graph of everything before
    midnight. WHY: rebuilding a graph per payment is slow; a daily batch is
    how a bank would run it, and it is leakage-free by construction.
  - A fraud label only becomes "known" at fraud_reported_at (when the victim
    reports it; scams report after their LAST payment), like real life.

tests/test_features.py proves this on a small hand-made example.
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from difflib import SequenceMatcher
from functools import lru_cache

import networkx as nx
import numpy as np
import pandas as pd

from pausepoint import config, memo_model

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "log_amount": "Payment size (log dollars); bigger payments carry more risk",
    "amount_zscore": "How unusual the amount is vs this customer's own history (std devs, log scale)",
    "amount_to_typical_ratio": "Amount divided by this customer's usual payment",
    "pct_of_balance": "Share of the account balance this payment would send",
    "is_first_time_payee": "First payment ever from this customer to this recipient",
    "payee_account_age_days": "How long the recipient's account has been open",
    "payee_name_match_score": "Confirmation of Payee: similarity of typed name vs registered name (1 = exact)",
    "is_new_device": "Sent from a device this customer has not used before",
    "recent_password_reset": "Password was reset shortly before this payment",
    "login_to_send_seconds": "Seconds between login and sending (fast = scripted / coached)",
    "is_unusual_hour": "Sent at an hour this customer rarely uses",
    "velocity_count_1h": "Customer's payments in the previous hour",
    "velocity_sum_1h": "Dollars the customer sent in the previous hour",
    "velocity_count_24h": "Customer's payments in the previous 24 hours",
    "velocity_sum_24h": "Dollars the customer sent in the previous 24 hours",
    "new_payees_last_7d": "New recipients this customer added in the last 7 days",
    "escalation_flag": "Larger than the last payment to the same recently-added recipient",
    "memo_risk_keyword": "Memo contains a scam keyword (investment, crypto, fees, IRS, verification...)",
    "memo_scam_score": "Memo model: learned 0-1 score for how scam-like the memo reads (0 = blank or everyday)",
    "customer_account_age_days": "How long the sending customer has banked with us",
    "payee_in_degree_7d": "Distinct senders who paid this recipient in the last 7 days",
    "payee_fan_in_new_senders": "Share of those senders who started paying it within the last 7 days",
    "payee_pass_through_ratio": "Share of money received that the recipient sent onward within 24 hours",
    "payee_out_degree_to_hub": "Number of collection 'hub' accounts this recipient forwards money to",
    "shared_device_across_customers": "Other customers previously seen on this device",
    "two_hop_risk": "Network closeness to an account from a reported fraud case (1 = is one, 0.66 = 1 hop, 0.33 = 2 hops)",
}
GRAPH_FEATURES = ["payee_in_degree_7d", "payee_fan_in_new_senders", "payee_pass_through_ratio",
                  "payee_out_degree_to_hub", "shared_device_across_customers", "two_hop_risk"]
FEATURE_COLUMNS = list(FEATURE_DESCRIPTIONS)  # exactly what models see; age_band is NOT here (test enforces)

_KEYWORD_RE = re.compile(r"\b(?:" + "|".join(config.MEMO_RISK_KEYWORDS) + r")\b", re.IGNORECASE)
_START = pd.Timestamp(config.START_DATE)


@lru_cache(maxsize=None)  # the same (typed, registered) pair repeats thousands of times
def name_match_score(entered: str | None, registered: str | None) -> float:
    """Confirmation-of-Payee style similarity, 0..1 (difflib ratio, case-insensitive)."""
    if not entered or not registered:
        return 0.0
    return round(SequenceMatcher(None, str(entered).lower().strip(), str(registered).lower().strip()).ratio(), 3)


def day_number(ts: pd.Series | pd.Timestamp) -> pd.Series | float:
    """Fractional simulation day: day 1 starts at 1.0 (matches generate.py's day numbering)."""
    return (ts - _START) / pd.Timedelta(days=1) + 1


def segment_stats(payments: pd.DataFrame, customers: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Segment-average amount stats from the BURN-IN week only (days 1-7).

    WHY burn-in only: these days are never trained on or evaluated, so using
    them as the 'prior' for new customers cannot leak anything.
    """
    p = payments[payments.day <= config.BURN_IN_DAYS].merge(customers[["customer_id", "segment"]], on="customer_id")
    out = {}
    for seg, grp in p.groupby("segment"):
        la = np.log1p(grp.amount)
        out[seg] = {"log_mean": float(la.mean()), "log_std": float(la.std()), "amt_mean": float(grp.amount.mean())}
    return out


# ============================================================ behavioral

def behavioral_features(pay: pd.DataFrame, customers: pd.DataFrame, payees: pd.DataFrame,
                        seg_stats: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Per-payment behavioral features using only each customer's EARLIER payments.

    `pay` must contain payment columns from generate.py. Returns a frame with
    the same index as `pay`.
    """
    cust = customers.set_index("customer_id")
    pye = payees.set_index("payee_id")
    df = pay.sort_values(["customer_id", "timestamp"]).copy()
    t_day = day_number(df.timestamp)
    seg = df.customer_id.map(cust.segment)
    out = pd.DataFrame(index=df.index)

    # --- amount vs the customer's own past (shrunk toward the segment average)
    g = df.groupby("customer_id")
    n_prev = g.cumcount()
    la = np.log1p(df.amount)
    sum_prev = g.amount.cumsum() - df.amount
    lsum_prev = la.groupby(df.customer_id).cumsum() - la
    lsq_prev = (la ** 2).groupby(df.customer_id).cumsum() - la ** 2
    w = n_prev / (n_prev + config.HISTORY_SHRINKAGE_K)
    safe_n = n_prev.replace(0, 1)
    seg_lmean, seg_lstd = seg.map(lambda s: seg_stats[s]["log_mean"]), seg.map(lambda s: seg_stats[s]["log_std"])
    seg_amean = seg.map(lambda s: seg_stats[s]["amt_mean"])
    own_lmean = lsum_prev / safe_n
    own_lstd = np.sqrt(np.maximum(lsq_prev / safe_n - own_lmean ** 2, 0))
    lmean = w * own_lmean + (1 - w) * seg_lmean
    lstd = np.maximum(w * own_lstd + (1 - w) * seg_lstd, 0.3)  # floor: avoid huge z on very regular payers
    typical = w * (sum_prev / safe_n) + (1 - w) * seg_amean
    out["log_amount"] = la
    out["amount_zscore"] = (la - lmean) / lstd
    out["amount_to_typical_ratio"] = df.amount / typical
    out["pct_of_balance"] = (df.amount / df.balance_before.clip(lower=1)).clip(upper=1.5)

    # --- recipient: first time? (usual payees pre-date the data, so they are never "first time")
    usual = df.customer_id.map(cust.usual_payees).map(lambda x: set(x) if x is not None else set())
    in_usual = pd.Series([p in u for p, u in zip(df.payee_id, usual)], index=df.index)
    first_in_data = df.groupby(["customer_id", "payee_id"]).cumcount() == 0
    out["is_first_time_payee"] = (first_in_data & ~in_usual).astype(int)
    opened = df.payee_id.map(pye.opened_day)
    out["payee_account_age_days"] = (t_day - opened).fillna(0).clip(lower=0)
    registered = df.payee_id.map(pye.payee_name)
    if "payee_registered_name" in df:  # live demo: brand-new payee not in the payees table
        registered = registered.fillna(df.payee_registered_name)
        out["payee_account_age_days"] = out.payee_account_age_days.where(
            opened.notna(), df.get("payee_account_age_days_input", 0))
    out["payee_name_match_score"] = [name_match_score(e, r) for e, r in zip(df.payee_name_entered, registered)]

    # --- session signals
    out["is_new_device"] = df.is_new_device.astype(int)
    out["recent_password_reset"] = df.recent_password_reset.astype(int)
    out["login_to_send_seconds"] = ((df.timestamp - df.login_timestamp).dt.total_seconds()).clip(0, 1800)

    # --- unusual hour vs the customer's own past hours (needs a loop: running 24-bin histogram)
    hours = df.timestamp.dt.hour.to_numpy()
    unusual = np.zeros(len(df), dtype=int)
    for idx in g.indices.values():
        counts = np.zeros(24)
        for k, i in enumerate(idx):
            h = hours[i]
            if k >= config.UNUSUAL_HOUR_MIN_HISTORY:
                near = counts[h] + counts[(h - 1) % 24] + counts[(h + 1) % 24]
                unusual[i] = int(near / k < 0.05)
            else:
                unusual[i] = int(h < 6)  # not enough history: night-time counts as unusual
            counts[h] += 1
    out["is_unusual_hour"] = unusual

    # --- velocity: closed='left' window = strictly earlier payments only
    ts_idx = df.set_index("timestamp")
    for win, tag in (("1h", "1h"), ("24h", "24h")):
        r = ts_idx.groupby("customer_id").amount.rolling(win, closed="left")
        out[f"velocity_count_{tag}"] = r.count().fillna(0).to_numpy()
        out[f"velocity_sum_{tag}"] = r.sum().fillna(0).to_numpy()
    ts_idx = ts_idx.assign(first=out.is_first_time_payee.to_numpy())
    out["new_payees_last_7d"] = (ts_idx.groupby("customer_id")["first"].rolling("7D", closed="left")
                                 .sum().fillna(0).to_numpy())

    # --- escalation: bigger than the previous payment to the same NEW recipient
    gp = df.groupby(["customer_id", "payee_id"])
    prev_amt = gp.amount.shift(1)
    rel_age = (df.timestamp - gp.timestamp.transform("min")).dt.days
    out["escalation_flag"] = ((prev_amt.notna()) & (df.amount > prev_amt * 1.05) & ~in_usual
                              & (rel_age <= config.NEW_PAYEE_WINDOW_DAYS)).astype(int)

    out["memo_risk_keyword"] = df.memo.fillna("").str.contains(_KEYWORD_RE).astype(int)
    out["memo_scam_score"] = memo_model.scam_score(df.memo)
    out["customer_account_age_days"] = df.customer_id.map(cust.account_age_days) + t_day
    return out.loc[pay.index]


# ============================================================ graph

class GraphState:
    """Running picture of who paid whom, updated strictly in time order.

    query_payment() reads the state; add_payment()/add_transfer() update it.
    The same object powers batch feature building AND the live demo
    (where it is built from all history and then queried once).
    """

    # Times are float "simulation days" (day 1 starts at 1.0): fast to compare, easy to read.
    WINDOW = 7.0   # days
    FAST = 1.0     # 24 hours

    def __init__(self, known_pairs: set[tuple[str, str]] | None = None) -> None:
        """known_pairs = (customer, payee) relationships that pre-date the data (usual payees)."""
        self.incoming: dict[str, deque] = defaultdict(deque)   # node -> (t, sender, amount), last 7d
        self.fast_out: dict[str, deque] = defaultdict(deque)   # node -> (t, amount) forwarded within 24h of an inflow
        # (receiver, sender) -> first time paid; usual relationships count as "long ago"
        self.first_paid: dict[tuple[str, str], float] = {(p, c): -np.inf for c, p in known_pairs or ()}
        self.last_in: dict[str, float] = {}
        self.device_customers: dict[str, set] = defaultdict(set)
        self.G = nx.DiGraph()        # all money movements (daily snapshot)
        self.T = nx.Graph()          # account-to-account transfers only (for 2-hop risk)
        self._pending_g: list[tuple[str, str]] = []
        self._pending_t: list[tuple[str, str]] = []
        self._frauds: list[tuple[float, str]] = []   # (reported time, payee) of fraud payments seen
        self.known_bad: set[str] = set()
        self._hop: dict[str, int] = {}

    # ---------------- updates
    def add_payment(self, t: float, customer: str, payee: str, amount: float, device: str,
                    reported_at: float | None = None) -> None:
        """Record a customer payment (after it has been scored). reported_at = when it was reported as fraud."""
        self._add_inflow(t, customer, payee, amount)
        self.device_customers[device].add(customer)
        self._pending_g.append((customer, payee))
        if reported_at is not None and not np.isnan(reported_at):
            self._frauds.append((reported_at, payee))

    def add_transfer(self, t: float, sender: str, receiver: str, amount: float) -> None:
        """Record onward money movement between accounts (mule forwarding, benign forwarding)."""
        last = self.last_in.get(sender)
        if last is not None and t - last <= self.FAST:
            self._prune(self.fast_out[sender], t).append((t, amount))
        self._add_inflow(t, sender, receiver, amount)
        self._pending_g.append((sender, receiver))
        self._pending_t.append((sender, receiver))

    def _prune(self, dq: deque, t: float) -> deque:
        """Drop entries older than the 7-day window (only when ADDING, so queries never change state)."""
        while dq and dq[0][0] < t - self.WINDOW:
            dq.popleft()
        return dq

    def _add_inflow(self, t: float, sender: str, receiver: str, amount: float) -> None:
        self._prune(self.incoming[receiver], t).append((t, sender, amount))
        self.first_paid.setdefault((receiver, sender), t)
        self.last_in[receiver] = t

    def flush_day(self, day_start: float) -> None:
        """Start a new day: publish yesterday's edges to the graph snapshot and refresh known-bad accounts."""
        self.G.add_edges_from(self._pending_g)
        self.T.add_edges_from(self._pending_t)
        self._pending_g, self._pending_t = [], []
        self.known_bad = {p for reported, p in self._frauds if reported < day_start}
        sources = [n for n in self.known_bad if n in self.T]
        self._hop = nx.multi_source_dijkstra_path_length(self.T, sources, cutoff=2) if sources else {}

    # ---------------- read
    def query_payment(self, t: float, customer: str, payee: str, device: str) -> dict[str, float]:
        """Graph features for a payment at time t (uses only what was added before t)."""
        # read-only: filter to the window instead of popping (the live engine is shared across pages)
        inc = [e for e in self.incoming.get(payee, ()) if e[0] >= t - self.WINDOW]
        fo = [e for e in self.fast_out.get(payee, ()) if e[0] >= t - self.WINDOW]
        senders = {s for _, s, _ in inc}
        in_sum = sum(a for _, _, a in inc)
        new_share = (np.mean([self.first_paid[(payee, s)] >= t - self.WINDOW for s in senders]) if senders else 0.0)
        hubs = (sum(1 for s in self.G.successors(payee) if self.G.in_degree(s) >= config.HUB_MIN_IN_DEGREE)
                if payee in self.G else 0)
        if payee in self.known_bad:
            hop_risk = 1.0
        else:
            hop_risk = {1: 0.66, 2: 0.33}.get(self._hop.get(payee, 9), 0.0)
        return {
            "payee_in_degree_7d": len(senders),
            "payee_fan_in_new_senders": float(new_share),
            "payee_pass_through_ratio": min(1.0, sum(a for _, a in fo) / in_sum) if in_sum > 0 else 0.0,
            "payee_out_degree_to_hub": hubs,
            "shared_device_across_customers": len(self.device_customers.get(device, set()) - {customer}),
            "two_hop_risk": hop_risk,
        }


def usual_pairs(customers: pd.DataFrame) -> set[tuple[str, str]]:
    """(customer, payee) pairs that existed before the data starts.

    WHY: without this, every sender looks "new" to every payee in the first
    weeks of data, an artifact the PSI drift check caught (fan-in PSI 0.95).
    """
    return {(c, p) for c, ps in zip(customers.customer_id, customers.usual_payees) for p in ps}


def run_graph(payments: pd.DataFrame, transfers: pd.DataFrame, known_pairs: set[tuple[str, str]] | None = None,
              collect: bool = True) -> tuple[pd.DataFrame | None, GraphState]:
    """Replay all money movement in time order. Returns (graph features per payment, final state)."""
    ev_p = payments[["timestamp", "payment_id", "customer_id", "payee_id", "amount", "device_id", "fraud_reported_at"]].assign(kind=0)
    ev_t = transfers.rename(columns={"sender_id": "customer_id", "receiver_id": "payee_id"}).assign(kind=1)
    ev_t["timestamp"] = ev_t.timestamp.astype(ev_p.timestamp.dtype)
    ev = pd.concat([ev_p, ev_t], ignore_index=True).sort_values(["timestamp", "kind"], kind="stable")
    ev["t"] = day_number(ev.timestamp)
    ev["rep"] = day_number(ev.fraud_reported_at).astype(float)  # NaN = never reported / not fraud

    state = GraphState(known_pairs)
    rows: list[dict] = []
    current_day = None
    cols = ["t", "payment_id", "customer_id", "payee_id", "amount", "device_id", "rep", "kind"]
    batch: list[tuple] = []

    def process(batch: list[tuple]) -> None:
        # all events at one timestamp: query first, then add (no same-second leakage)
        if collect:
            for t, pid, c, p, a, d, rep, kind in batch:
                if kind == 0:
                    rows.append({"payment_id": pid, **state.query_payment(t, c, p, d)})
        for t, pid, c, p, a, d, rep, kind in batch:
            if kind == 0:
                state.add_payment(t, c, p, a, d, rep)
            else:
                state.add_transfer(t, c, p, a)

    for rec in ev[cols].itertuples(index=False, name=None):
        t = rec[0]
        if batch and t != batch[0][0]:
            process(batch)
            batch = []
        if np.floor(t) != current_day:
            current_day = np.floor(t)
            state.flush_day(current_day)
        batch.append(rec)
    if batch:
        process(batch)
    feats = pd.DataFrame(rows).set_index("payment_id") if collect else None
    return feats, state


def build_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Full feature table for every payment, sorted by time.

    Columns: identifiers + label/scenario (for evaluation only) + FEATURE_COLUMNS.
    """
    pay = tables["payments"].sort_values("timestamp").reset_index(drop=True)
    stats = segment_stats(pay, tables["customers"])
    beh = behavioral_features(pay, tables["customers"], tables["payees"], stats)
    graph, _ = run_graph(pay, tables["transfers"], usual_pairs(tables["customers"]))
    meta = pay[["payment_id", "timestamp", "day", "customer_id", "payee_id", "amount", "label",
                "scenario_type", "event_id"]]
    feats = pd.concat([meta, beh], axis=1).join(graph, on="payment_id")
    return feats[list(meta.columns) + FEATURE_COLUMNS]
