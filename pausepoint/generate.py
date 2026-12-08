# ============================================================================
# FILE: pausepoint/generate.py
#
# WHAT IT IS: Makes the fake (synthetic) bank data. No real people or accounts.
# Creates ~2,000 customers of the fictional Prairie Digital Bank, their payees, and 90
# days of instant payments, with fraud scenarios (scams, account takeover, mule rings)
# mixed in and labeled. Run by scripts/build_all.py.
# ============================================================================
"""Synthetic data for Prairie Digital Bank (all fictional, no real personal data).

What gets made (see README "Data Design" for the same list in plain English):

* customers  (~2,000): segment, age_band, account age, state, typical amount,
  payment frequency, usual payees, usual devices, usual active hours.
* payees: registered name, account-open day, true type (hidden from models;
  used only to create labels).
* payments (~60k over 90 days): the table we score. Each row is one outgoing
  instant payment from a customer, with label (1 = fraud) and scenario_type.
* transfers: onward money movement between payee accounts (mule -> hub -> exit,
  plus benign forwarding). WHY separate: we assume mule accounts are also held
  at Prairie Digital Bank (locally recruited mules), so the bank sees their
  outflows for graph features, but those transfers are not customer payments
  we score.

Key assumptions (all numbers are in config.py):
* Normal customers pay their usual payees at usual amounts/hours; ~3% of
  payments go to a brand-new payee and ~3% are 2-4x larger than usual.
* Fraud scenarios: account_takeover, romance_investment_scam,
  impersonation_scam, mule_ring. Each appears in BOTH the training (1-60) and
  test (61-90) periods. marketplace_overpayment_scam appears ONLY in the test
  period, to show how the model handles a pattern it never saw.
* Benign look-alikes (label 0) copy the surface features of fraud (new payee,
  large amount, new device) so false positives are realistic.
* Balances: income arrives every 14 days (7 for businesses) at ~1.25x the
  customer's spending; if a payment exceeds the balance we assume the customer
  moved money in from savings first (instant payments cannot overdraw).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from pausepoint import config

FIRST = ["James", "Mary", "Robert", "Linda", "Michael", "Sarah", "David", "Karen", "Daniel", "Emily",
         "Joseph", "Megan", "Thomas", "Hannah", "Kyle", "Olivia", "Ryan", "Grace", "Tyler", "Anna",
         "Brandon", "Kayla", "Eric", "Rachel", "Nathan", "Laura", "Derek", "Amber", "Logan", "Jenna",
         "Cody", "Brooke", "Austin", "Paige", "Travis", "Holly", "Dustin", "Tara", "Jared", "Lacey"]
LAST = ["Olson", "Johnson", "Anderson", "Peterson", "Larson", "Nelson", "Hanson", "Schmidt", "Miller",
        "Erickson", "Berg", "Lund", "Halvorson", "Kraft", "Wagner", "Becker", "Thorson", "Dahl",
        "Kowalski", "Brandt", "Sorensen", "Hoffman", "Fischer", "Klein", "Novak", "Lindgren", "Moe",
        "Strand", "Bakken", "Rustad"]
PLACES = ["Red River", "Prairie", "Dakota", "Bison", "Northern Plains", "Sheyenne", "Fargo Moorhead",
          "Cass County", "Lakeside", "Valley"]
BIZ_KIND = ["Supply", "Wholesale", "Feed & Seed", "Equipment", "Packaging", "Print Shop", "Auto Parts",
            "Office Goods", "Lumber", "Logistics"]
SHARED_BIZ = ["Power Co-op", "Telephone Co-op", "Water Utility", "Mutual Insurance", "Grocers",
              "Fitness Club", "Broadband", "Credit Card Services", "Pharmacy", "Auto Loan Services"]
TRADES = ["Plumbing & Heating", "Electric", "Roofing", "Concrete", "Lawn & Snow", "Appliance Repair"]
NORMAL_MEMOS = ["", "", "", "", "rent", "dinner", "thanks!", "groceries", "utilities", "invoice",
                "concert tix", "gas money", "babysitting", "birthday gift", "lunch", "hockey fees"]


def _person(rng: np.random.Generator) -> str:
    """Random fictional person name."""
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _entered_variant(rng: np.random.Generator, registered: str, p_exact: float = 0.7) -> str:
    """Name a sender types for a payee they really know.

    WHY: Confirmation-of-Payee scores are rarely a perfect 1.0 even for legit
    payees ("J Olson", "Red River Plumbing" without "LLC"), so the name-match
    feature must be noisy for normal payments too.
    """
    if rng.random() < p_exact:
        return registered
    parts = registered.split()
    r = rng.random()
    if r < 0.4 and len(parts) >= 2:
        return f"{parts[0][0]} {parts[-1]}"                       # initial + last
    if r < 0.7 and len(parts) >= 2:
        return " ".join(p for p in parts if p not in ("LLC", "Inc.", "Co."))  # drop suffix
    return registered.lower()


@dataclass
class _Builder:
    """Holds the tables while they are being built (keeps function signatures short)."""

    rng: np.random.Generator
    payees: list[dict] = field(default_factory=list)
    payments: list[dict] = field(default_factory=list)
    transfers: list[dict] = field(default_factory=list)

    def new_payee(self, name: str, ptype: str, opened_day: float) -> str:
        """Create a payee account and return its id."""
        pid = f"P{len(self.payees):05d}"
        self.payees.append({"payee_id": pid, "payee_name": name, "payee_type": ptype,
                            "opened_day": float(opened_day)})
        return pid


_START = datetime.fromisoformat(config.START_DATE)


def _ts(day: int, hour: float, rng: np.random.Generator) -> datetime:
    """Timestamp for (day 1..90, hour) with a random minute/second (stdlib datetime: fast)."""
    return _START + timedelta(days=int(day) - 1, hours=float(hour) % 24, seconds=int(rng.integers(0, 3600)))


def _open_day(rng: np.random.Generator, ref_day: float, young_share: float) -> float:
    """Account-open day for a payee: young_share chance it opened 3-90 days before ref_day, else 90-4000.

    WHY overlap on purpose: real legit recipients often have new accounts
    (students, people switching banks, new LLCs) and scammers often use aged,
    purchased or compromised accounts. Without overlap, account age alone
    would separate fraud perfectly and every metric would be fake.
    """
    if rng.random() < young_share:
        return float(ref_day - rng.uniform(3, 90))
    return float(ref_day - rng.uniform(90, 4000))


def _login_seconds(rng: np.random.Generator) -> float:
    """Normal login-to-send time: median ~3 minutes, people browse before paying."""
    return float(np.clip(rng.lognormal(np.log(180), 0.7), 25, 3600))


# ============================================================ customers & payees

def _make_customers(b: _Builder) -> pd.DataFrame:
    """Create customers and their usual payees/devices/hours.

    age_band is stored here ONLY for the fairness analysis; it never enters
    features.py (enforced by a test).
    """
    rng = b.rng
    # Shared payees many customers pay (utilities etc.) -> naturally high in-degree.
    shared = [b.new_payee(f"{rng.choice(PLACES)} {k}", "business", -rng.uniform(800, 5000))
              for k in SHARED_BIZ for _ in range(6)]
    landlords = [b.new_payee(f"{rng.choice(PLACES)} Property Mgmt LLC", "landlord", -rng.uniform(400, 5000))
                 for _ in range(150)]
    suppliers = [b.new_payee(f"{rng.choice(PLACES)} {rng.choice(BIZ_KIND)} Inc.", "supplier",
                             -rng.uniform(300, 5000)) for _ in range(200)]

    rows = []
    for i in range(config.N_CUSTOMERS):
        cid = f"C{i:04d}"
        is_biz = rng.random() < 0.15
        seg = "small_business" if is_biz else "personal"
        age_band = rng.choice(["18-34", "35-64", "65+"], p=[0.32, 0.48, 0.20])
        typical = float(rng.lognormal(np.log(700 if is_biz else 85), 0.5))
        ppw = float(rng.lognormal(np.log(5.0 if is_biz else 1.9), 0.35))
        usual: dict[str, float] = {}  # payee_id -> amount scale for that relationship
        rent = 0.0
        if is_biz:
            for p in rng.choice(suppliers, rng.integers(2, 9), replace=False):
                usual[p] = rng.lognormal(0, 0.5)
            for p in rng.choice(shared, rng.integers(1, 4), replace=False):
                usual[p] = rng.lognormal(-0.5, 0.4)
        else:
            for p in rng.choice(shared, rng.integers(2, 6), replace=False):
                usual[p] = rng.lognormal(0, 0.4)
            for _ in range(rng.integers(1, 9)):  # friends & family, private to this customer
                usual[b.new_payee(_person(rng), "individual", _open_day(rng, 0, 0.05))] = rng.lognormal(-0.2, 0.6)
            if rng.random() < 0.55:
                rent = float(rng.uniform(650, 1600))
                usual[str(rng.choice(landlords))] = 0.0  # rent handled separately
        usual = dict(list(usual.items())[:15])
        start_h = int(rng.integers(6, 11))
        rows.append({
            "customer_id": cid, "segment": seg, "age_band": age_band,
            "account_age_days": int(rng.lognormal(np.log(1500), 0.9)) if rng.random() > 0.06
            else int(rng.integers(10, 90)),
            "home_state": rng.choice(["ND", "MN", "SD", "MT", "WI", "IA"], p=[0.6, 0.3, 0.04, 0.02, 0.02, 0.02]),
            "typical_payment_amount": round(typical, 2), "payments_per_week": round(ppw, 2),
            "usual_payees": list(usual.keys()), "scales": list(usual.values()), "rent": round(rent, 2),
            "usual_devices": [f"D-{cid}-{k}" for k in range(1 + (rng.random() < 0.4))],
            "active_start_hour": start_h, "active_end_hour": int(rng.integers(18, 24)),
        })
    cust = pd.DataFrame(rows)
    # ~3% of customers share a device with another customer (households) -> benign shared devices.
    for a, c in rng.choice(len(cust), (30, 2), replace=False):
        cust.at[c, "usual_devices"] = cust.at[c, "usual_devices"] + [cust.at[a, "usual_devices"][0]]
    return cust


# ============================================================ normal behaviour

def _payment(b: _Builder, c: pd.Series, payee: str, day: int, hour: float, amount: float, *,
             label: int = 0, scenario: str = "normal", event: str = "", memo: str | None = None,
             device: str | None = None, new_device: bool = False, reset: bool = False,
             login_s: float | None = None, entered: str | None = None, pct_target: float = np.nan) -> dict:
    """Append one payment row (defaults = ordinary behaviour) and return it."""
    rng = b.rng
    ts = _ts(day, hour, rng)
    login_s = _login_seconds(rng) if login_s is None else login_s
    row = {
        "timestamp": ts, "day": int(day), "customer_id": c.customer_id, "payee_id": payee,
        "amount": round(max(float(amount), 1.0), 2),
        "memo": rng.choice(NORMAL_MEMOS) if memo is None else memo,
        "device_id": device or c.usual_devices[int(rng.integers(0, len(c.usual_devices)))],
        "is_new_device": bool(new_device),
        "login_timestamp": ts - timedelta(seconds=float(login_s)),
        "recent_password_reset": bool(reset or rng.random() < 0.004),
        "payee_name_entered": entered, "rail": rng.choice(["RTP", "FedNow"]),
        "label": int(label), "scenario_type": scenario, "event_id": event, "_pct_target": pct_target,
    }
    b.payments.append(row)
    return row


def _usual_hour(c: pd.Series, rng: np.random.Generator) -> float:
    """An hour inside the customer's usual active window (3% outside it)."""
    if rng.random() < 0.03:
        return float(rng.uniform(0, 24))
    return float(rng.uniform(c.active_start_hour, c.active_end_hour))


def _normal_payments(b: _Builder, cust: pd.DataFrame) -> None:
    """Everyday payments: usual payees, usual amounts, weekly + monthly rhythm."""
    rng = b.rng
    start_dow = pd.Timestamp(config.START_DATE).day_of_week
    for c in cust.itertuples():
        payees = [p for p, s in zip(c.usual_payees, c.scales) if s > 0]
        weights = rng.dirichlet(np.ones(len(payees)) * 0.8)
        n = rng.poisson(c.payments_per_week * config.N_DAYS / 7)
        for _ in range(n):
            day = int(rng.integers(1, config.N_DAYS + 1))
            weekend = (start_dow + day - 1) % 7 >= 5
            if c.segment == "small_business" and weekend and rng.random() < 0.7:
                continue  # businesses mostly pay on weekdays
            if rng.random() < 0.03:  # occasional one-off new payee (benign noise)
                payee = b.new_payee(_person(rng), "individual", _open_day(rng, day, 0.15))
                amount = c.typical_payment_amount * rng.lognormal(0, 0.6)
            else:
                k = rng.choice(len(payees), p=weights)
                payee = payees[k]
                amount = c.typical_payment_amount * c.scales[c.usual_payees.index(payee)] * rng.lognormal(0, 0.35)
            if rng.random() < 0.03:
                amount *= rng.uniform(2, 4)  # occasional bigger payment
            web = rng.random() < 0.01  # legit: logging in from a new laptop/browser
            _payment(b, c, payee, day, _usual_hour(c, rng), amount, new_device=web,
                     device=f"D-{c.customer_id}-web{int(rng.integers(0, 10**6))}" if web else None,
                     entered=_entered_variant(rng, b.payees[int(payee[1:])]["payee_name"]))
        if c.rent > 0:  # monthly rent spike: 1st-3rd of each month
            landlord = c.usual_payees[-1]
            for month_start in (1, 31, 62):
                _payment(b, c, landlord, month_start + int(rng.integers(0, 3)), _usual_hour(c, rng), c.rent,
                         memo="rent", entered=_entered_variant(rng, b.payees[int(landlord[1:])]["payee_name"]))


# ============================================================ fraud scenarios

def _pick_victims(rng: np.random.Generator, cust: pd.DataFrame, n: int, personal_only: bool = True) -> list:
    """Random victim customers (scams mostly target personal accounts)."""
    pool = cust[cust.segment == "personal"] if personal_only else cust
    return [pool.iloc[i] for i in rng.integers(0, len(pool), n)]


def _event_days(rng: np.random.Generator, n: int, lo: int = 1, hi: int = config.N_DAYS) -> np.ndarray:
    """Event start days spread over the period; first two forced into train and test.

    WHY forced: the brief requires every scenario in both periods.
    """
    days = rng.integers(lo, hi + 1, n)
    if n >= 2 and lo <= config.TRAIN_END_DAY < hi:
        days[0] = rng.integers(max(lo, config.BURN_IN_DAYS + 1), config.TRAIN_END_DAY + 1)
        days[1] = rng.integers(config.TRAIN_END_DAY + 1, hi + 1)
    return days


def _account_takeover(b: _Builder, cust: pd.DataFrame) -> None:
    """Attacker logs in on a new device right after a password reset and drains funds fast."""
    rng = b.rng
    exits = [b.new_payee(_person(rng), "scammer", _open_day(rng, rng.uniform(0, 90), 0.6)) for _ in range(30)]
    attacker_devices = [f"ATK-{k:02d}" for k in range(config.ATTACKER_DEVICE_POOL)]
    for e, (c, day) in enumerate(zip(_pick_victims(rng, cust, config.N_ATO_EVENTS, False),
                                     _event_days(rng, config.N_ATO_EVENTS))):
        payee = str(rng.choice(exits))
        hour = rng.uniform(0, 5) if rng.random() < 0.7 else rng.uniform(0, 24)
        dev = str(rng.choice(attacker_devices))
        for k in range(1 + (rng.random() < 0.4)):  # sometimes a quick second payment
            pct = rng.uniform(0.4, 0.9) if rng.random() < 0.6 else np.nan
            _payment(b, c, payee, day, hour + k * rng.uniform(0.03, 0.3),
                     c.typical_payment_amount * rng.uniform(3, 10), label=1, scenario="account_takeover",
                     event=f"ATO{e:03d}", memo=rng.choice(["", "", "payment", "transfer"]), device=dev,
                     new_device=True, reset=rng.random() < 0.85, login_s=rng.uniform(15, 90),
                     entered=b.payees[int(payee[1:])]["payee_name"], pct_target=pct)


def _romance_investment(b: _Builder, cust: pd.DataFrame) -> None:
    """Victim (on their OWN device, at normal hours) sends 3-8 escalating payments over 1-4 weeks.

    WHY hard to catch: device, login and hours all look normal, because the
    real customer is the one sending.
    """
    rng = b.rng
    shared_scammers = [b.new_payee(f"{rng.choice(PLACES)} Asset Partners LLC", "scammer", _open_day(rng, 0, 0.3))
                       for _ in range(8)]
    memos = ["investment", "crypto fees", "gift", "help with customs", "for the platform",
             "withdrawal fee", "", "", "", "love you", "plane ticket"]
    for e, (c, d0) in enumerate(zip(_pick_victims(rng, cust, config.N_ROMANCE_VICTIMS),
                                    _event_days(rng, config.N_ROMANCE_VICTIMS, 1, config.N_DAYS - 10))):
        payee = (str(rng.choice(shared_scammers)) if rng.random() < 0.3
                 else b.new_payee(_person(rng), "scammer", _open_day(rng, d0, 0.4)))
        persona = _person(rng)  # name the scammer told the victim
        entered = b.payees[int(payee[1:])]["payee_name"] if rng.random() < 0.6 else persona
        n = int(rng.integers(3, 9))
        span = rng.uniform(7, 28)
        base, growth = c.typical_payment_amount * rng.uniform(0.8, 2.5), rng.uniform(1.15, 1.6)
        for k in range(n):
            day = int(min(d0 + span * k / max(n - 1, 1), config.N_DAYS))
            _payment(b, c, payee, day, _usual_hour(c, rng), base * growth ** k * rng.uniform(0.9, 1.1),
                     label=1, scenario="romance_investment_scam", event=f"ROM{e:03d}",
                     memo=str(rng.choice(memos)), entered=entered)


def _impersonation(b: _Builder, cust: pd.DataFrame) -> None:
    """'Your account is compromised, move your money to this safe account.' One big payment."""
    rng = b.rng
    fake_names = ["US Treasury", "IRS Payment Center", "Prairie Digital Fraud Dept", "Social Security Admin",
                  "Federal Reserve Safe Acct", "Bank Security Team"]
    memos = ["security transfer", "IRS", "verification", "", "", "account protection", "safe account"]
    for e, (c, day) in enumerate(zip(_pick_victims(rng, cust, config.N_IMPERSONATION_EVENTS),
                                     _event_days(rng, config.N_IMPERSONATION_EVENTS))):
        payee = b.new_payee(_person(rng), "scammer", _open_day(rng, day, 0.5))
        entered = str(rng.choice(fake_names)) if rng.random() < 0.75 else b.payees[int(payee[1:])]["payee_name"]
        _payment(b, c, payee, day, rng.uniform(9, 17), 0.0, label=1, scenario="impersonation_scam",
                 event=f"IMP{e:03d}", memo=str(rng.choice(memos)), entered=entered,
                 login_s=rng.uniform(40, 120) if rng.random() < 0.5 else None,
                 pct_target=rng.uniform(0.5, 0.95))


def _mule_rings(b: _Builder, cust: pd.DataFrame) -> None:
    """Victims pay young mule accounts; mules forward 80-95% to a hub within hours; hub pays an exit.

    Each victim payment looks ordinary on its own (normal amount, own device),
    which is why only network features can see the ring.
    """
    rng = b.rng
    memos = ["job deposit return", "rent deposit", "", "", "item purchase", "reimbursement"]
    for r, start in enumerate(config.MULE_RING_START_DAYS):
        hub = b.new_payee(_person(rng), "mule", start - rng.uniform(10, 60))
        exit_acct = b.new_payee(f"{rng.choice(PLACES)} Trading LLC", "scammer", start - rng.uniform(30, 200))
        for m in range(int(rng.integers(*config.MULES_PER_RING) + 1)):
            mule = b.new_payee(_person(rng), "mule", _open_day(rng, start, 0.7))
            for c in _pick_victims(rng, cust, int(rng.integers(*config.VICTIMS_PER_MULE) + 1)):
                day = int(min(start + rng.integers(0, 12), config.N_DAYS))
                for _ in range(1 + (rng.random() < 0.2)):
                    row = _payment(b, c, mule, day, _usual_hour(c, rng),
                                   min(c.typical_payment_amount * rng.uniform(1, 4), 2500) + 50,
                                   label=1, scenario="mule_ring", event=f"MULE{r}", memo=str(rng.choice(memos)),
                                   entered=b.payees[int(mule[1:])]["payee_name"])
                    t1 = row["timestamp"] + timedelta(hours=rng.uniform(1, 8))
                    fwd = row["amount"] * rng.uniform(0.80, 0.95)
                    b.transfers.append({"timestamp": t1, "sender_id": mule, "receiver_id": hub, "amount": round(fwd, 2)})
                    b.transfers.append({"timestamp": t1 + timedelta(hours=rng.uniform(1, 6)), "sender_id": hub,
                                        "receiver_id": exit_acct, "amount": round(fwd * rng.uniform(0.9, 0.98), 2)})


def _marketplace_drift(b: _Builder, cust: pd.DataFrame) -> None:
    """NEW scam only in the test period: small/medium payments to brand-new payees whose names MATCH.

    WHY: the 'unknown unknowns' test. Nothing like it exists in training data.
    """
    rng = b.rng
    for e, (c, day) in enumerate(zip(_pick_victims(rng, cust, config.N_DRIFT_VICTIMS),
                                     rng.integers(config.TRAIN_END_DAY + 1, config.N_DAYS + 1, config.N_DRIFT_VICTIMS))):
        for _ in range(1 + (rng.random() < 0.3)):
            payee = b.new_payee(_person(rng), "scammer", _open_day(rng, day, 0.5))
            _payment(b, c, payee, int(day), _usual_hour(c, rng), c.typical_payment_amount * rng.uniform(0.3, 1.5),
                     label=1, scenario="marketplace_overpayment_scam", event=f"MKT{e:03d}",
                     memo=str(rng.choice(["deposit for item", "marketplace", "for the couch", ""])),
                     entered=b.payees[int(payee[1:])]["payee_name"])


# ============================================================ benign look-alikes

def _lookalikes(b: _Builder, cust: pd.DataFrame) -> dict[str, tuple[str, pd.Timestamp]]:
    """Legit behaviour that LOOKS risky (label 0). Returns new-phone events for device rewrite."""
    rng = b.rng
    personal, business = cust[cust.segment == "personal"], cust[cust.segment == "small_business"]
    universities = [b.new_payee(f"{p} State University", "business", -5000) for p in ("Prairie", "Dakota", "Red River")]
    new_phones: dict[str, tuple[str, pd.Timestamp]] = {}

    def pick(df: pd.DataFrame) -> pd.Series:
        return df.iloc[int(rng.integers(0, len(df)))]

    for name, n in config.N_LOOKALIKES.items():
        for e, day in enumerate(_event_days(rng, n)):
            ev = f"{name[:6].upper()}{e:03d}"
            if name == "first_rent_new_landlord":
                c = pick(personal)
                reg = f"{rng.choice(PLACES)} Property Mgmt LLC"
                p = b.new_payee(reg, "landlord", _open_day(rng, day, 0.10))
                entered = f"{rng.choice(['Oak Street', 'Maple Ridge', 'Riverview', 'Elm Court'])} Apartments" \
                    if rng.random() < 0.25 else _entered_variant(rng, reg)
                rent = rng.uniform(800, 1900)
                _payment(b, c, p, day, _usual_hour(c, rng), rent, scenario=name, event=ev, memo="first month rent",
                         entered=entered)
                for later in (day + 30, day + 60):  # it becomes a usual payee afterwards
                    if later <= config.N_DAYS:
                        _payment(b, c, p, later, _usual_hour(c, rng), rent, memo="rent", entered=entered)
            elif name == "new_supplier_business":
                c = pick(business)
                reg = f"{rng.choice(PLACES)} {rng.choice(BIZ_KIND)} Inc."
                p = b.new_payee(reg, "supplier", _open_day(rng, day, 0.20))
                _payment(b, c, p, day, _usual_hour(c, rng), c.typical_payment_amount * rng.uniform(2, 6),
                         scenario=name, event=ev, memo="invoice", entered=_entered_variant(rng, reg, 0.3))
            elif name == "car_purchase_private":
                c = pick(personal)
                reg = _person(rng)
                p = b.new_payee(reg, "individual", _open_day(rng, day, 0.10))
                entered = reg if rng.random() < 0.6 else reg.split()[0]
                _payment(b, c, p, day, _usual_hour(c, rng), rng.uniform(4000, 18000), scenario=name, event=ev,
                         memo=str(rng.choice(["car", "truck purchase", "2015 Silverado", ""])), entered=entered)
            elif name == "tuition_payment":
                c = pick(personal)
                p = str(rng.choice(universities))
                _payment(b, c, p, day, _usual_hour(c, rng), rng.uniform(1500, 7000), scenario=name, event=ev,
                         memo="tuition", entered=_entered_variant(rng, b.payees[int(p[1:])]["payee_name"]))
            elif name == "first_time_contractor":
                c = pick(cust)
                reg = f"{rng.choice(PLACES)} {rng.choice(TRADES)} LLC"
                p = b.new_payee(reg, "business", _open_day(rng, day, 0.25))
                entered = f"{rng.choice(FIRST)}'s {reg.split()[-2]}" if rng.random() < 0.3 else _entered_variant(rng, reg)
                _payment(b, c, p, day, _usual_hour(c, rng), rng.uniform(250, 3500), scenario=name, event=ev,
                         memo=str(rng.choice(["invoice", "water heater", "repair", ""])), entered=entered)
            elif name == "new_phone_usual_payee":
                c = pick(cust)
                if c.customer_id in new_phones:
                    continue
                payee = c.usual_payees[int(rng.integers(0, len(c.usual_payees)))]
                dev = f"D-{c.customer_id}-new"
                row = _payment(b, c, payee, day, _usual_hour(c, rng), c.typical_payment_amount * rng.lognormal(0, 0.35),
                               scenario=name, event=ev, device=dev, new_device=True, reset=rng.random() < 0.4,
                               login_s=rng.uniform(30, 200),
                               entered=_entered_variant(rng, b.payees[int(payee[1:])]["payee_name"]))
                new_phones[c.customer_id] = (dev, row["timestamp"])
    return new_phones


def _benign_forwarding(b: _Builder, payments: pd.DataFrame) -> None:
    """Some legit individuals pass money on (splitting rent, family support).

    WHY: without this, ANY pass-through would mean 'mule' and graph features
    would look unrealistically perfect.
    """
    rng = b.rng
    ptypes = {p["payee_id"]: p["payee_type"] for p in b.payees}
    indiv = [p for p, t in ptypes.items() if t == "individual"]
    forwarders = set(rng.choice(indiv, int(0.12 * len(indiv)), replace=False))
    landlords = [p for p, t in ptypes.items() if t == "landlord"]
    for row in payments[payments.payee_id.isin(forwarders)].itertuples():
        if rng.random() < 0.35:
            to = str(rng.choice(landlords)) if rng.random() < 0.5 else str(rng.choice(indiv))
            b.transfers.append({"timestamp": row.timestamp + pd.Timedelta(hours=rng.uniform(1, 48)),
                                "sender_id": row.payee_id, "receiver_id": to,
                                "amount": round(row.amount * rng.uniform(0.3, 1.0), 2)})


# ============================================================ balances & assembly

def _apply_balances(pay: pd.DataFrame, cust: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Walk each customer's payments in time order to fill balance_before.

    Payments with _pct_target (impersonation, some ATO) take that share of the
    balance at that moment, which is how those scams actually work.
    """
    pay = pay.sort_values("timestamp").reset_index(drop=True)
    balance_before = np.zeros(len(pay))
    # plain numpy arrays: row-by-row pandas access is ~100x slower
    amounts = pay.amount.to_numpy(dtype=float).copy()
    days = ((pay.timestamp - pd.Timestamp(config.START_DATE)).dt.total_seconds() / 86400).to_numpy()
    pct_target = pay._pct_target.to_numpy(dtype=float)
    labels = pay.label.to_numpy()
    seg = cust.set_index("customer_id").segment
    for cid, idx in pay.groupby("customer_id").indices.items():
        daily_spend = amounts[idx][labels[idx] == 0].sum() / config.N_DAYS
        every = 7 if seg[cid] == "small_business" else 14
        income = 1.25 * daily_spend * every
        bal = daily_spend * rng.uniform(20, 60) + 200
        next_pay = float(rng.integers(0, every))
        for i in idx:
            while next_pay <= days[i]:
                bal += income
                next_pay += every
            pct = pct_target[i]
            if not np.isnan(pct):
                amounts[i] = max(round(pct * bal, 2), 50.0)
            if amounts[i] > bal:  # moved money in from savings first (no overdraft on instant rails)
                bal += amounts[i] - bal + rng.uniform(100, 1000)
            balance_before[i] = bal
            bal -= amounts[i]
    pay["amount"], pay["balance_before"] = amounts, np.round(balance_before, 2)
    return pay


def _report_times(pay: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """When the bank LEARNS each fraud payment was fraud (NaT for legit payments).

    Scams (one victim, several payments) are reported after the scam's last
    payment; mule-ring and marketplace victims report their own payment.
    Graph features may only use a label after this time.
    """
    fraud = pay[pay.label == 1]
    per_event = fraud.scenario_type.isin(["account_takeover", "romance_investment_scam", "impersonation_scam"])
    key = fraud.event_id.where(per_event, fraud.payment_id)  # report unit: whole event or single payment
    end = fraud.groupby(key).timestamp.transform("max")
    lo_hi = [config.REPORT_DELAY_DAYS.get(s, config.REPORT_DELAY_DAYS["default"]) for s in fraud.scenario_type]
    delay_by_key = {k: rng.uniform(*lh) for k, lh in zip(key, lo_hi)}  # one delay per report unit
    delay = pd.to_timedelta([delay_by_key[k] for k in key], unit="D")
    return (end + delay).reindex(pay.index)


def generate(seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Build all tables. Same seed -> identical output (a test checks this)."""
    b = _Builder(np.random.default_rng(seed))
    cust = _make_customers(b)
    _normal_payments(b, cust)
    _account_takeover(b, cust)
    _romance_investment(b, cust)
    _impersonation(b, cust)
    _mule_rings(b, cust)
    if config.INCLUDE_DRIFT_SCENARIO:
        _marketplace_drift(b, cust)
    new_phones = _lookalikes(b, cust)

    pay = pd.DataFrame(b.payments)
    pay = pay[pay.day.between(1, config.N_DAYS)]
    # After a legit new phone, the customer keeps using that phone for normal payments.
    for cid, (dev, t) in new_phones.items():
        later = (pay.customer_id == cid) & (pay.timestamp > t) & (pay.label == 0) & (~pay.is_new_device)
        pay.loc[later, "device_id"] = dev
    pay = _apply_balances(pay, cust, b.rng)
    _benign_forwarding(b, pay)
    pay = pay.drop(columns="_pct_target")
    pay.insert(0, "payment_id", [f"PMT{i:06d}" for i in range(len(pay))])
    pay["fraud_reported_at"] = _report_times(pay, b.rng)

    payees = pd.DataFrame(b.payees)
    end = pd.Timestamp(config.START_DATE) + pd.Timedelta(days=config.N_DAYS)
    transfers = pd.DataFrame(b.transfers)
    transfers = transfers[transfers.timestamp < end].sort_values("timestamp").reset_index(drop=True)
    return {"customers": cust.drop(columns="scales"), "payees": payees, "payments": pay, "transfers": transfers}


def save(tables: dict[str, pd.DataFrame]) -> None:
    """Write each table to data/<name>.parquet."""
    config.DATA_DIR.mkdir(exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(config.DATA_DIR / f"{name}.parquet", index=False)


def load() -> dict[str, pd.DataFrame]:
    """Read the tables written by save()."""
    return {n: pd.read_parquet(config.DATA_DIR / f"{n}.parquet")
            for n in ("customers", "payees", "payments", "transfers")}
