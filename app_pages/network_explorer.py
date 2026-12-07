"""Network Explorer: why graph features catch mule rings.

A mule ring's payments look ordinary one at a time (normal amounts, normal
memos). The pattern only appears in the NETWORK: many new senders pay one young
account, which forwards most of the money within hours to a collection hub.
This page lets the audience look at that network around any recipient.

Honesty rule: payees.payee_type is the hidden ground truth from the simulator.
An analyst would not know it, so this page never shows it or colors by it.
"""
from __future__ import annotations

import networkx as nx
import pandas as pd
import streamlit as st

from pausepoint import config, generate, ui, viz
from pausepoint.features import FEATURE_DESCRIPTIONS, GRAPH_FEATURES, day_number

ui.header("Network explorer", "Why graph features catch mule rings that rules cannot see", icon=":material/hub:")
confirm_cut, hold_cut = ui.cutoffs()  # shared sidebar sliders (not used here, kept for consistency)

MAX_NODES = 60  # beyond ~60 nodes the picture becomes a hairball nobody can read


@st.cache_data
def transfers() -> pd.DataFrame:
    """Account-to-account onward transfers (mule -> hub etc.), loaded once."""
    return generate.load()["transfers"]


def suggested_recipients(feats: pd.DataFrame, n: int = 15) -> list[str]:
    """Recipients that LOOK like mules using only signals an analyst would have.

    Ranks test-period recipients by (share forwarded within 24h) x (distinct
    senders in 7 days): a mule both receives from many people and passes the
    money on. No ground-truth labels are used.
    """
    test = feats[feats.day > config.TRAIN_END_DAY]
    per_payee = test.groupby("payee_id")[["payee_pass_through_ratio", "payee_in_degree_7d"]].max()
    rank = per_payee.payee_pass_through_ratio * per_payee.payee_in_degree_7d
    return rank.sort_values(ascending=False).head(n).index.tolist()


def neighborhood(G: nx.DiGraph, focus: str, max_nodes: int = MAX_NODES) -> nx.DiGraph:
    """2-hop neighborhood of `focus`, ignoring edge direction, capped at max_nodes.

    WHY undirected: money flows both into the account (victims) and out of it
    (to the hub); we want both sides. Nodes are kept nearest first, then by
    degree (busiest accounts first), so the hub and the senders survive the cap.
    """
    dist = nx.single_source_shortest_path_length(G.to_undirected(as_view=True), focus, cutoff=2)
    keep = sorted(dist, key=lambda n: (dist[n], -G.degree(n)))[:max_nodes]
    return G.subgraph(keep)


def money_table(focus: str, payments: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    """Every dollar into and out of `focus`, in time order."""
    paid_in = payments.loc[payments.payee_id == focus, ["timestamp", "customer_id", "amount"]]
    paid_in = paid_in.rename(columns={"customer_id": "counterparty"}).assign(direction="In (customer payment)")
    moved_in = moves.loc[moves.receiver_id == focus, ["timestamp", "sender_id", "amount"]]
    moved_in = moved_in.rename(columns={"sender_id": "counterparty"}).assign(direction="In (account transfer)")
    moved_out = moves.loc[moves.sender_id == focus, ["timestamp", "receiver_id", "amount"]]
    moved_out = moved_out.rename(columns={"receiver_id": "counterparty"}).assign(direction="Out (forwarded)")
    table = pd.concat([paid_in, moved_in, moved_out], ignore_index=True)
    table["timestamp"] = pd.to_datetime(table.timestamp)  # payments and transfers use different time units
    return table.sort_values("timestamp").reset_index(drop=True)[["timestamp", "direction", "counterparty", "amount"]]


with st.expander("What is a mule ring?", icon=":material/info:", expanded=True):
    st.markdown(
        "A **mule ring** recruits accounts to receive scam money and pass it on. Each victim's payment looks "
        "normal on its own, so rules that look at one payment miss it. The giveaway is the **network**: many "
        "*new* senders pay a *young* account, which forwards most of the money **within 24 hours** to a hub.")

eng = ui.engine()
G = eng.graph.G

# ---------------------------------------------------------------- pick a recipient
suggestions = suggested_recipients(ui.features())
with ui.card("picker"):
    left, right = st.columns(2)
    picked = left.selectbox("Suggested recipients (high pass-through x many senders, test period)", suggestions,
                            help="Ranked only on network signals an analyst could see; no fraud labels used.")
    typed = right.text_input("...or type any recipient id (e.g. P00042)", "").strip().upper()
focus = typed or picked

if focus not in G:
    st.warning(f"'{focus}' has no money movements in the data. Pick a suggested recipient or check the id.",
               icon=":material/search_off:")
    ui.footer()
    st.stop()

# ---------------------------------------------------------------- graph signals the model saw
# WHY not "as of today": the 7-day window features fall back to 0 once a ring goes quiet, so the
# demo day would hide the pattern. The features table holds what the model saw (leakage-free) on
# each payment; we show the latest one, and fall back to today's state for accounts never paid.
all_features = ui.features()
to_focus = all_features[all_features.payee_id == focus]
if len(to_focus):
    last = to_focus.sort_values("timestamp").iloc[-1]
    stats = {name: float(last[name]) for name in GRAPH_FEATURES}
    when = last.timestamp
else:
    stats = eng.graph.query_payment(day_number(eng.now), "", focus, "")
    when = eng.now
st.subheader(f"Network signals for {focus}", icon=":material/monitoring:")
st.caption(f"What the model saw on {when:%b %d, %Y %H:%M}")
labels = {"payee_in_degree_7d": "Senders, last 7 days", "payee_fan_in_new_senders": "Share of senders who are new",
          "payee_pass_through_ratio": "Forwarded within 24h", "payee_out_degree_to_hub": "Hubs it pays",
          "shared_device_across_customers": "Sender's device shared", "two_hop_risk": "Closeness to known fraud"}
percent_features = {"payee_fan_in_new_senders", "payee_pass_through_ratio"}
icons = {"payee_in_degree_7d": ":material/group:", "payee_fan_in_new_senders": ":material/person_add:",
         "payee_pass_through_ratio": ":material/swap_horiz:", "payee_out_degree_to_hub": ":material/hub:",
         "shared_device_across_customers": ":material/devices:", "two_hop_risk": ":material/warning:"}
ui.kpis("signals", [{"label": labels[name],
                     "value": f"{stats[name]:.0%}" if name in percent_features else f"{stats[name]:g}",
                     "help": FEATURE_DESCRIPTIONS[name], "icon": icons[name]} for name in GRAPH_FEATURES])
st.caption(f"{stats['payee_in_degree_7d']:g} senders in a week, {stats['payee_fan_in_new_senders']:.0%} of them "
           f"new, and {stats['payee_pass_through_ratio']:.0%} of the money forwarded within 24 hours. A normal "
           "account receives from a few long-standing payers and keeps its money. (Shared device describes the "
           "*sender's* device, so it says little about the recipient.)")

payee = eng.payees.set_index("payee_id")
if focus in payee.index:
    age = day_number(eng.now) - payee.loc[focus, "opened_day"]
    st.caption(f"Registered name: **{payee.loc[focus, 'payee_name']}**; account open for **{age:,.0f} days**.")

# ---------------------------------------------------------------- the picture
sub = neighborhood(G, focus)
kind = {n: "Customer (sender)" if n.startswith("C") else "Recipient account" for n in sub}
flagged = set(sub) & eng.graph.known_bad
n_customers = sum(1 for n in sub if n.startswith("C"))
with ui.card("graph"):
    st.subheader("Neighborhood", icon=":material/account_tree:")
    st.plotly_chart(viz.network_figure(sub, focus, kind, flagged), width="stretch",
                    alt=f"Network of accounts within 2 hops of {focus}: who pays it and where the money goes next")
    st.caption(f"Showing {len(sub)} accounts within 2 hops ({n_customers} customers, {len(sub) - n_customers} "
               f"recipient accounts). {len(flagged)} of them (dark outline) appeared in an earlier reported fraud "
               "case. Colors show only who is a customer vs a recipient, never the hidden truth.")

# ---------------------------------------------------------------- follow the money
money = money_table(focus, eng.payments, transfers())
money_in = money[money.direction.str.startswith("In")]
money_out = money[money.direction.str.startswith("Out")]
in_total, out_total = money_in.amount.sum(), money_out.amount.sum()
summary = (f"{focus} received **${in_total:,.0f}** from **{money_in.counterparty.nunique()}** different "
           f"senders and sent **${out_total:,.0f}** onward ({out_total / in_total:.0%} of what came in).")
if len(money_in) and len(money_out):
    # for each outflow, find the most recent inflow before it: how long did the money sit?
    gaps = pd.merge_asof(money_out[["timestamp"]], money_in[["timestamp"]].rename(columns={"timestamp": "t_in"}),
                         left_on="timestamp", right_on="t_in", direction="backward").dropna()
    hours = (gaps.timestamp - gaps.t_in).dt.total_seconds() / 3600
    if len(hours):
        summary += f" Typical time between money arriving and leaving: **{hours.median():.1f} hours**."
with ui.card("money"):
    st.subheader("Follow the money", icon=":material/account_balance:")
    st.markdown(summary if in_total > 0 else f"{focus} has not received any money in the data.")
    st.dataframe(money, width="stretch", hide_index=True, alt=f"Every dollar into and out of {focus}, in time order",
                 column_config={
                     "timestamp": st.column_config.DatetimeColumn("When", format="MMM D, h:mm a"),
                     "direction": "Direction", "counterparty": "From / to",
                     "amount": st.column_config.NumberColumn("Amount", format="dollar")})

# ---------------------------------------------------------------- does it matter? (ablation)
ablation = pd.DataFrame(ui.results()["ablation"])
ablation = ablation[ablation.variant.isin(["Full model", "Without graph features"])]
full = ablation.set_index("variant").loc["Full model"]
no_graph = ablation.set_index("variant").loc["Without graph features"]
with ui.card("evidence"):
    st.subheader("Evidence: what graph features add to the model", icon=":material/science:")
    st.markdown(f"Retraining without the six graph features drops mule-ring recall from **{full.mule_ring_recall:.0%}** "
                f"to **{no_graph.mule_ring_recall:.0%}** and blend PR-AUC from **{full.blend_pr_auc:.3f}** to "
                f"**{no_graph.blend_pr_auc:.3f}** (test period, days 61-90). The network is where mule rings show up.")
    st.dataframe(ablation[["variant", "mule_ring_recall", "overall_recall", "blend_pr_auc"]], width="stretch",
                 hide_index=True, alt="Mule-ring recall falls sharply when graph features are removed", column_config={
                     "variant": "Model",
                     "mule_ring_recall": st.column_config.ProgressColumn("Mule-ring recall", min_value=0, max_value=1, format="percent"),
                     "overall_recall": st.column_config.ProgressColumn("All-fraud recall", min_value=0, max_value=1, format="percent"),
                     "blend_pr_auc": st.column_config.NumberColumn("Blend PR-AUC", format="%.3f")})

ui.footer()
