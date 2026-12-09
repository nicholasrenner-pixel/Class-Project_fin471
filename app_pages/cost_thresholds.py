# ============================================================================
# FILE: app_pages/cost_thresholds.py
#
# WHAT IT IS: App page: "Cost & thresholds".
# Lets you move the CONFIRM / HOLD cutoffs and the dollar assumptions (cost of a review,
# cost of missed fraud) and see the total cost and fraud caught change live.
# ============================================================================
"""Cost & Thresholds: where should we draw the line?

Every alert costs money (an analyst's time, an annoyed customer) and every
miss costs money (fraud that gets through). This page re-scores the 30-day
TEST period live with the sidebar cutoffs and the user's own dollar
assumptions, so the audience can see how the "best" cutoff depends on them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from pausepoint import config, costs, evaluate, models, ui, viz

ui.header("Cost and thresholds", "Where should we draw the line between SEND, CONFIRM and HOLD?",
          icon=":material/payments:")
confirm_cut, hold_cut = ui.cutoffs()  # shared sidebar sliders

TEST_DAYS = config.N_DAYS - config.TRAIN_END_DAY  # 30-day test window
scored = ui.scored()
T = scored[scored.day > config.TRAIN_END_DAY]  # test period only


def assumption_inputs() -> dict:
    """Sidebar inputs for every dollar assumption, starting from config.py's values."""
    a = costs.default_assumptions()
    keep = {"persist_state": "session"}  # your assumptions survive a visit to another page
    with st.sidebar.expander("Cost assumptions", expanded=False):
        a["analyst_review_cost"] = st.number_input("Analyst review per HOLD ($)", 0.0, 500.0,
                                                   a["analyst_review_cost"], 5.0, key="a_review", **keep)
        a["confirm_friction_cost"] = st.number_input("Support cost per legit warning ($)", 0.0, 100.0,
                                                     a["confirm_friction_cost"], 1.0, key="a_friction", **keep)
        a["customer_lifetime_value"] = st.number_input("Customer lifetime value ($)", 0.0, 5000.0,
                                                       a["customer_lifetime_value"], 25.0, key="a_clv", **keep)
        a["churn_prob_confirm"] = st.slider("Chance a warned legit customer leaves", 0.0, 0.5,
                                            a["churn_prob_confirm"], 0.01, key="a_churn_confirm", **keep)
        a["churn_prob_hold"] = st.slider("Chance a held legit customer leaves", 0.0, 0.5, a["churn_prob_hold"], 0.01,
                                         key="a_churn_hold", **keep)
        a["analyst_catch_rate"] = st.slider("Share of held fraud the analyst stops", 0.0, 1.0,
                                            a["analyst_catch_rate"], 0.05, key="a_catch", **keep)
        st.markdown("**Share of fraud $ a CONFIRM warning stops**")
        for scenario, value in a["warning_effectiveness"].items():
            a["warning_effectiveness"][scenario] = st.slider(scenario.replace("_", " "), 0.0, 1.0, value, 0.05,
                                                             key=f"a_warn_{scenario}", **keep)
    return a


def policy_stats(tier: np.ndarray, a: dict) -> dict[str, float]:
    """Dollars (costs.summarize) plus alert volumes and accuracy for one routing of the test period."""
    d = costs.summarize(T, tier, a)
    m = evaluate.binary_metrics(T.label, tier != "SEND")  # "alert" = any friction (CONFIRM or HOLD)
    legit = T.label.to_numpy() == 0
    return {**d, "precision": m["precision"], "recall": m["recall"], "false_positive_rate": m["false_positive_rate"],
            "holds_per_day": (tier == "HOLD").sum() / TEST_DAYS,
            "confirms_per_day": (tier == "CONFIRM").sum() / TEST_DAYS,
            "legit_friction_per_day": (legit & (tier != "SEND")).sum() / TEST_DAYS,
            "net_benefit_annual": d["net_benefit"] * 365 / TEST_DAYS}


@st.cache_data(show_spinner="Sweeping cutoffs 0-100...")
def sweep(a: dict) -> list[dict]:
    """Single cutoff c (score >= c -> HOLD) for c = 0..100 under assumptions `a`.

    Cached on the assumptions, so it only re-runs when the user changes a dollar input.
    """
    rows = []
    for c in range(101):
        tier = models.tier_for(T.final_score, T.hard_override, c, c)
        s = policy_stats(tier, a)
        rows.append({"cutoff": c, "precision": s["precision"], "recall": s["recall"],
                     "false_positive_rate": s["false_positive_rate"],
                     "alerts_per_day": s["holds_per_day"], "net_benefit": s["net_benefit"]})
    return rows


def money(v: float) -> str:
    """$1,234 / -$1,234 (minus sign first, so st.metric colors the delta correctly)."""
    return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"


def per_day(v: float) -> str:
    """Daily volume with one decimal."""
    return f"{v:.1f}"


def percent(v: float) -> str:
    """0.1234 -> 12.3%."""
    return f"{v:.1%}"


def tile(label: str, key: str, fmt, help_text: str, color: str = "normal", icon: str | None = None) -> dict:
    """One metric tile: value at the user's cutoffs (`now`), delta vs the default cutoffs (`base`)."""
    diff = now[key] - base[key]
    return {"label": label, "value": fmt(now[key]), "delta": fmt(diff) if abs(diff) > 1e-9 else None,
            "delta_color": color, "help": help_text, "icon": icon}


a = assumption_inputs()
now = policy_stats(models.tier_for(T.final_score, T.hard_override, confirm_cut, hold_cut), a)
base = policy_stats(models.tier_for(T.final_score, T.hard_override, config.CONFIRM_CUTOFF, config.HOLD_CUTOFF), a)

# ---------------------------------------------------------------- your policy
st.subheader(f"Your policy: CONFIRM at {confirm_cut}, HOLD at {hold_cut}", icon=":material/tune:")
st.caption(f"Test period, {TEST_DAYS} days. Deltas compare with the default policy "
           f"({config.CONFIRM_CUTOFF}/{config.HOLD_CUTOFF}) under the same cost assumptions. "
           "Change cutoffs and assumptions in the sidebar.")
ui.kpis("dollars", [
    tile("Net benefit (30 days)", "net_benefit", money, "Fraud $ stopped minus review and friction costs",
         icon=":material/savings:"),
    tile("Net benefit (per year)", "net_benefit_annual", money, f"30-day figure x 365 / {TEST_DAYS}",
         icon=":material/calendar_month:"),
    tile("Fraud $ stopped", "fraud_stopped", money,
         "Held fraud x analyst catch rate + confirmed fraud x warning effectiveness", icon=":material/shield:"),
    tile("Analyst review cost", "review_cost", money, "Every HOLD is reviewed by a person", "inverse",
         ":material/support_agent:"),
    tile("Customer friction cost", "friction_cost", money, "Support cost + chance legit customers leave", "inverse",
         ":material/person_alert:"),
], columns=5)
ui.kpis("volume", [
    tile("Holds / day", "holds_per_day", per_day, "Payments held for an analyst", "off", ":material/pause_circle:"),
    tile("Confirms / day", "confirms_per_day", per_day, "Payments that show the customer a warning", "off",
         ":material/warning:"),
    tile("Precision", "precision", percent, "Share of alerts (CONFIRM or HOLD) that are fraud",
         icon=":material/verified_user:"),
    tile("Fraud recall", "recall", percent, "Share of fraud payments that got CONFIRM or HOLD",
         icon=":material/radar:"),
    tile("Legit friction / day", "legit_friction_per_day", per_day, "Honest customers warned or held each day",
         "inverse", ":material/groups:"),
], columns=5)
change = now["net_benefit"] - base["net_benefit"]
st.markdown(f"At these cutoffs PausePoint would stop **{money(now['fraud_stopped'])}** of fraud in 30 days for "
            f"**{money(now['review_cost'] + now['friction_cost'])}** in review and friction costs, "
            f"{'the same as' if abs(change) < 1 else money(abs(change)) + (' more than' if change > 0 else ' less than')}"
            " the default policy.")

# ---------------------------------------------------------------- who bears the loss
with ui.card("loss"):
    st.subheader("Who would have borne the loss?", icon=":material/account_balance:")
    c1, c2 = st.columns(2)
    c1.metric("Stopped: bank's losses (account takeover)", money(now["fraud_stopped_bank_losses"]), border=True,
              help="Unauthorized transfers: under Reg E the bank generally reimburses the customer.")
    c2.metric("Stopped: customers' losses (authorized scams)", money(now["fraud_stopped_customer_losses"]),
              border=True, help="Authorized push-payment scams: today generally the customer's loss.")
    st.markdown(f"Of the fraud stopped, {money(now['fraud_stopped_bank_losses'])} would have been the **bank's** loss "
                "(account takeover is unauthorized, so Reg E generally makes the bank reimburse) and "
                f"{money(now['fraud_stopped_customer_losses'])} the **customer's** (scam victims authorized the "
                "payment themselves, so today they generally absorb it). Part of the business case is customer "
                "protection, not just the bank's own losses.")
    st.caption("Why CONFIRM barely helps against account takeover: the warning appears on the attacker's screen, not "
               "the real customer's, so the attacker just clicks through (warning effectiveness for account takeover "
               f"is set to {a['warning_effectiveness']['account_takeover']:.0%}). Only a HOLD stops it.")

# ---------------------------------------------------------------- threshold sweep
rows = sweep(a)
best = max(rows, key=lambda r: r["net_benefit"])
yours = rows[hold_cut]
with ui.card("sweep"):
    st.subheader("Single-cutoff sweep", icon=":material/stacked_line_chart:")
    st.caption("Every payment scoring at or above the cutoff is HELD. The dashed line is your HOLD cutoff.")
    s1, s2 = st.columns(2)
    s1.plotly_chart(viz.threshold_metrics(rows, cutoff=hold_cut), width="stretch",
                    alt="Raising the cutoff raises precision and lowers recall")
    s2.plotly_chart(viz.threshold_net_benefit(rows, best["cutoff"], cutoff=hold_cut), width="stretch",
                    alt=f"Net benefit by cutoff, best single cutoff is {best['cutoff']}")
    st.caption("Raising the cutoff raises precision (fewer false alarms) and lowers recall (more fraud missed).")
    st.markdown(f"Under your assumptions the cost-optimal single cutoff is **{best['cutoff']}** "
                f"({money(best['net_benefit'])} over 30 days, {best['precision']:.0%} precision, "
                f"{best['recall']:.0%} recall). Holding everything at or above your HOLD cutoff ({hold_cut}) would "
                f"earn {money(yours['net_benefit'])}. The sweep uses one cutoff for simplicity; your two-tier policy "
                "above adds a CONFIRM band below it.")

# ---------------------------------------------------------------- status quo
with ui.card("status-quo"):
    st.subheader("Status quo (rules only) vs PausePoint", icon=":material/compare_arrows:")
    legacy = policy_stats(np.where(T.rules_score >= config.RULES_ALERT_SCORE, "HOLD", "SEND"), a)
    compare = pd.DataFrame([{"system": f"Status quo: rules (hold if rules score >= {config.RULES_ALERT_SCORE})",
                             **legacy},
                            {"system": f"PausePoint ({confirm_cut}/{hold_cut})", **now}])
    compare["analyst_cost_per_day"] = compare.review_cost / TEST_DAYS
    st.dataframe(compare[["system", "holds_per_day", "confirms_per_day", "analyst_cost_per_day", "recall",
                          "fraud_stopped", "net_benefit"]], hide_index=True, width="stretch",
                 alt="PausePoint compared with the rules-only status quo on holds, recall and net benefit",
                 column_config={
        "system": "System", "holds_per_day": st.column_config.NumberColumn("Holds / day", format="%.1f"),
        "confirms_per_day": st.column_config.NumberColumn("Confirms / day", format="%.1f"),
        "analyst_cost_per_day": st.column_config.NumberColumn("Analyst cost / day", format="dollar"),
        "recall": st.column_config.NumberColumn("Fraud recall", format="percent"),
        "fraud_stopped": st.column_config.NumberColumn("Fraud $ stopped (30 d)", format="dollar"),
        "net_benefit": st.column_config.NumberColumn("Net benefit (30 d)", format="dollar")})
    st.markdown(f"Versus the legacy rules, PausePoint changes holds/day from {legacy['holds_per_day']:.1f} to "
                f"{now['holds_per_day']:.1f}, fraud recall from {legacy['recall']:.0%} to {now['recall']:.0%}, and "
                f"30-day net benefit from {money(legacy['net_benefit'])} to {money(now['net_benefit'])} "
                f"(about {money(now['net_benefit_annual'] - legacy['net_benefit_annual'])} a year difference).")

ui.footer()
