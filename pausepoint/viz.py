# ============================================================================
# FILE: pausepoint/viz.py
#
# WHAT IT IS: All the charts.
# Builds the graphs shown in the app and saved for the slides, so both always match.
# Also the draggable network picture on the Network explorer page.
# ============================================================================
"""Shared plotly charts (used by the app pages AND scripts/export_charts.py, so slides match the demo).
The one exception is network_option(): an ECharts graph, because its nodes can be dragged.

Design rules followed (so charts stay readable and colorblind-safe):
* each detector keeps the SAME color on every chart (color follows the entity);
* tiers use status colors and are always labeled with their name (never color alone);
* one y-axis per chart: two measures of different scale -> two charts;
* thin marks, light gridlines, legend whenever there are 2+ series.
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve

# validated categorical order (fixed; never cycled)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DETECTOR_COLORS = {
    "Rules (status quo)": SERIES[1], "Isolation Forest": SERIES[2], "Logistic Regression": SERIES[3],
    "Gradient Boosting": SERIES[6], "PausePoint blend": SERIES[0],
}
TIER_COLORS = {"SEND": "#0aac23", "CONFIRM": "#fbb315", "HOLD": "#dc3c3d"}  # status: good / warning / critical
# In the app, text follows the Streamlit theme (light or dark): INK=None means "inherit".
# Lines use semi-transparent gray so they read on both surfaces. save_png() re-applies print colors.
INK, INK_2, GRID, AXIS = None, "rgba(128,128,128,0.95)", "rgba(128,128,128,0.18)", "rgba(128,128,128,0.45)"
PRINT_INK, PRINT_INK_2 = "#191919", "#666666"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

SCORE_COLUMNS = {"Rules (status quo)": "rules_score", "Isolation Forest": "anomaly_score",
                 "Logistic Regression": "lr_prob", "Gradient Boosting": "gb_prob", "PausePoint blend": "final_score"}


def _style(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """House style: transparent surface (follows the app theme), recessive grid and axes."""
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 16}}, height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 60, "r": 30, "t": 60, "b": 50}, transition={"duration": 500, "easing": "cubic-in-out"},
        legend={"orientation": "h", "y": -0.18, "x": 0},
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS)
    return fig


def detector_pr_auc_bars(results: dict) -> go.Figure:
    """Headline metric per detector (PR-AUC), sorted, with direct labels."""
    rows = sorted(results["detector_comparison"], key=lambda r: r["pr_auc"])
    fig = go.Figure(go.Bar(
        y=[r["detector"] for r in rows], x=[r["pr_auc"] for r in rows], orientation="h",
        marker={"color": [DETECTOR_COLORS[r["detector"]] for r in rows], "cornerradius": 4},
        text=[f"{r['pr_auc']:.2f}" for r in rows], textposition="outside", textfont={"color": INK},
        hovertemplate="%{y}<br>PR-AUC %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.08], title="PR-AUC (test period; higher is better)")
    return _style(fig, "Which detector ranks fraud best? (PR-AUC)", 360)


def pr_curves(T: pd.DataFrame) -> go.Figure:
    """Precision-recall curve per detector on the test period."""
    fig = go.Figure()
    for name, col in SCORE_COLUMNS.items():
        p, r, _ = precision_recall_curve(T.label, T[col])
        fig.add_trace(go.Scatter(x=r, y=p, mode="lines", name=name, line={"width": 2, "color": DETECTOR_COLORS[name]},
                                 hovertemplate=f"{name}<br>recall %{{x:.2f}}<br>precision %{{y:.2f}}<extra></extra>"))
    base = T.label.mean()
    fig.add_hline(y=base, line={"dash": "dot", "color": AXIS, "width": 1},
                  annotation_text=f"random guessing ({base:.1%})", annotation_font_color=INK_2)
    fig.update_xaxes(title="Recall (share of fraud caught)", range=[0, 1.01])
    fig.update_yaxes(title="Precision (share of alerts that are fraud)", range=[0, 1.02])
    return _style(fig, "Precision-recall curves (test period)", 460)


def recall_heatmap(results: dict) -> go.Figure:
    """Recall by scam scenario x detector."""
    rows = results["recall_by_scenario"]
    dets = list(DETECTOR_COLORS)
    z = [[r[d] for d in dets] for r in rows]
    ylab = [r["scenario"].replace("_", " ") + (" (never seen in training)" if r["scenario"].startswith("marketplace") else "")
            for r in rows]
    fig = go.Figure(go.Heatmap(z=z, x=dets, y=ylab, zmin=0, zmax=1, xgap=2, ygap=2,
                               colorscale=[[i / 5, c] for i, c in enumerate(SEQ_BLUE)],
                               text=[[f"{v:.0%}" for v in row] for row in z], texttemplate="%{text}",
                               colorbar={"title": "recall"},
                               hovertemplate="%{y}<br>%{x}: %{text} flagged<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return _style(fig, "Which scams does each detector catch? (share of scam payments flagged)", 420)


def tier_dollars(results: dict) -> go.Figure:
    """Fraud dollars stopped vs missed in each tier (default cutoffs)."""
    rows = results["tier_outcomes"]
    tiers = [r["tier"] for r in rows]
    fig = go.Figure([
        go.Bar(x=tiers, y=[r["fraud_dollars_stopped"] for r in rows], name="Fraud $ stopped",
               marker={"color": SERIES[0], "cornerradius": 4}, hovertemplate="%{x}: $%{y:,.0f} stopped<extra></extra>"),
        go.Bar(x=tiers, y=[r["fraud_dollars_missed"] for r in rows], name="Fraud $ that still got through",
               marker={"color": SERIES[1], "cornerradius": 4}, hovertemplate="%{x}: $%{y:,.0f} missed<extra></extra>"),
    ])
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_yaxes(title="Dollars (30-day test period)", tickprefix="$", tickformat=",.0f")
    return _style(fig, "Where the fraud dollars go, by tier", 380)


def threshold_metrics(sweep: list[dict], cutoff: float | None = None) -> go.Figure:
    """Precision / recall / FPR vs single HOLD cutoff (all on a 0-1 scale)."""
    df = pd.DataFrame(sweep)
    fig = go.Figure()
    for col, name, color in (("precision", "Precision", SERIES[0]), ("recall", "Recall", SERIES[1]),
                             ("false_positive_rate", "False-positive rate", SERIES[2])):
        fig.add_trace(go.Scatter(x=df.cutoff, y=df[col], name=name, mode="lines", line={"width": 2, "color": color},
                                 hovertemplate=f"cutoff %{{x}}<br>{name} %{{y:.3f}}<extra></extra>"))
    if cutoff is not None:
        fig.add_vline(x=cutoff, line={"color": INK_2, "dash": "dash", "width": 1})
    fig.update_xaxes(title="Score cutoff (score >= cutoff is flagged)")
    fig.update_yaxes(title="Rate", range=[0, 1.02])
    return _style(fig, "Trade-off: precision vs recall as the cutoff moves", 380)


def threshold_net_benefit(sweep: list[dict], best_cutoff: float, cutoff: float | None = None,
                          cutoff_label: str = "your cutoff") -> go.Figure:
    """Net dollar benefit vs cutoff (its own chart: different scale from rates)."""
    df = pd.DataFrame(sweep)
    fig = go.Figure(go.Scatter(x=df.cutoff, y=df.net_benefit, mode="lines", name="Net benefit", showlegend=False,
                               line={"width": 2, "color": SERIES[0]},
                               hovertemplate="cutoff %{x}<br>net benefit $%{y:,.0f}<extra></extra>"))
    best = df.loc[df.cutoff == best_cutoff].iloc[0]
    fig.add_trace(go.Scatter(x=[best.cutoff], y=[best.net_benefit], mode="markers+text", name="Cost-optimal",
                             marker={"size": 10, "color": SERIES[0], "line": {"color": "white", "width": 2}},
                             text=[f"best: {int(best.cutoff)} (${best.net_benefit:,.0f})"], textposition="top center",
                             textfont={"color": INK}, showlegend=False))
    if cutoff is not None:
        fig.add_vline(x=cutoff, line={"color": INK_2, "dash": "dash", "width": 1},
                      annotation_text=cutoff_label, annotation_font_color=INK_2)
    fig.add_hline(y=0, line={"color": AXIS, "width": 1})
    fig.update_xaxes(title="Score cutoff")
    fig.update_yaxes(title="Net benefit over 30 days", tickprefix="$", tickformat=",.0f")
    return _style(fig, "Dollars: fraud stopped minus review and friction costs", 380)


def lookalike_friction(results: dict) -> go.Figure:
    """Share of each benign look-alike that got friction: rules vs PausePoint."""
    rows = [r for r in results["false_positives_by_lookalike"]]
    names = [r["behaviour"].replace("_", " ") for r in rows]
    fig = go.Figure([
        go.Bar(y=names, x=[r["rules_alert_rate"] for r in rows], name="Rules (status quo)", orientation="h",
               marker={"color": DETECTOR_COLORS["Rules (status quo)"], "cornerradius": 4},
               hovertemplate="%{y}<br>rules alert %{x:.0%}<extra></extra>"),
        go.Bar(y=names, x=[r["any_friction_rate"] for r in rows], name="PausePoint blend", orientation="h",
               marker={"color": DETECTOR_COLORS["PausePoint blend"], "cornerradius": 4},
               hovertemplate="%{y}<br>PausePoint friction %{x:.0%}<extra></extra>"),
    ])
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_xaxes(title="Share of these LEGIT payments that were flagged", tickformat=".0%", range=[0, 1.05])
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return _style(fig, "False alarms on legitimate look-alike payments", 430)


def fairness_bars(results: dict, group: str = "age_band") -> go.Figure:
    """Friction rate on legit payments by group, with the overall rate as a reference line."""
    rows = results["fairness"][group]
    fig = go.Figure(go.Bar(x=[str(r[group]) for r in rows], y=[r["friction_rate"] for r in rows],
                           marker={"color": SERIES[0], "cornerradius": 4}, name="friction rate",
                           text=[f"{r['friction_rate']:.2%}" for r in rows], textposition="outside",
                           textfont={"color": INK}, hovertemplate="%{x}: %{y:.2%} of legit payments<extra></extra>"))
    legit = sum(r["legit_payments"] for r in rows)
    overall = sum(r["friction_rate"] * r["legit_payments"] for r in rows) / legit if legit else 0
    fig.add_hline(y=overall, line={"dash": "dot", "color": INK_2, "width": 1},
                  annotation_text=f"overall {overall:.2%}", annotation_font_color=INK_2)
    fig.update_yaxes(title="Legit payments given friction", tickformat=".1%",
                     range=[0, max([r["friction_rate"] for r in rows] + [overall]) * 1.35 + 1e-6])
    fig.update_xaxes(title=group.replace("_", " "))
    return _style(fig, f"Friction on legitimate customers by {group.replace('_', ' ')}", 360)


def score_gauge(score: float, confirm_cutoff: float, hold_cutoff: float, tier: str) -> go.Figure:
    """0-100 risk gauge with the three tier bands."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"font": {"size": 46}, "valueformat": ".0f"},
        title={"text": "Risk score (0-100)", "font": {"size": 14}},
        gauge={"axis": {"range": [0, 100], "tickcolor": AXIS},
               "bar": {"color": TIER_COLORS.get(tier, AXIS), "thickness": 0.3},
               "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
               # translucent tier bands read on light and dark surfaces
               "steps": [{"range": [0, confirm_cutoff], "color": "rgba(10,172,35,0.16)"},
                         {"range": [confirm_cutoff, hold_cutoff], "color": "rgba(251,179,21,0.20)"},
                         {"range": [hold_cutoff, 100], "color": "rgba(220,60,61,0.18)"}]}))
    fig.update_layout(height=240, margin={"l": 30, "r": 30, "t": 50, "b": 10}, paper_bgcolor="rgba(0,0,0,0)")
    return fig


# Line style per outcome. Width and dashes differ too, so the meaning never rests on color alone.
EDGE_STYLE = {"SEND": {"color": TIER_COLORS["SEND"], "width": 1.5},
              "CONFIRM": {"color": TIER_COLORS["CONFIRM"], "width": 3},
              "HOLD": {"color": TIER_COLORS["HOLD"], "width": 3.5},
              "TRANSFER": {"color": AXIS, "width": 1.5, "type": "dashed"}}


def network_option(G: nx.Graph, focus: str, node_kind: dict[str, str], flagged: set[str],
                   edges: dict[tuple[str, str], dict]) -> dict:
    """ECharts option for the draggable money-flow graph around `focus` (for st.echarts_chart).

    node_kind: id -> "Customer (sender)" / "Recipient account" (display only, never the hidden truth).
    edges: (from, to) -> {"tier": SEND/CONFIRM/HOLD/TRANSFER, "text": tooltip}. WHY ECharts, not Plotly:
    Plotly can't drag nodes. A force layout lets you pull an account out and watch its links follow.
    Nodes are listed in `list(G)` order and links in `list(G.edges())` order: click selections index them.
    """
    kinds = sorted({node_kind.get(n, "account") for n in G})
    nodes = [{"name": n, "category": kinds.index(node_kind.get(n, "account")),
              "symbolSize": 30 if n == focus else 14, "label": {"show": n == focus, "position": "right"},
              "itemStyle": {"borderColor": TIER_COLORS["HOLD"], "borderWidth": 3} if n in flagged else {},
              "tooltip": {"formatter": f"{n}<br/>{node_kind.get(n, 'account')}"
                                       + ("<br/>In an earlier reported fraud case" if n in flagged else "")}}
             for n in G]
    links = [{"source": u, "target": v, "lineStyle": EDGE_STYLE[edges[(u, v)]["tier"]],
              "tooltip": {"formatter": edges[(u, v)]["text"]}} for u, v in G.edges()]
    return {
        "tooltip": {},
        "legend": {"data": kinds, "top": 0},
        "series": [{
            "type": "graph", "layout": "force", "draggable": True, "roam": True,
            "force": {"repulsion": 120, "edgeLength": [30, 100], "gravity": 0.1},
            "top": 40, "bottom": 20, "left": 20, "right": 20,  # keep clear of the legend
            "categories": [{"name": k, "itemStyle": {"color": SERIES[[0, 6][i % 2]]}} for i, k in enumerate(kinds)],
            "data": nodes, "links": links,
            "edgeSymbol": ["none", "arrow"], "edgeSymbolSize": 8,
            "lineStyle": {"opacity": 0.85, "curveness": 0.05},
            # click an account or a line to select it; the page lists its transactions (on_select="rerun")
            "selectedMode": "single",
            "select": {"label": {"show": True}, "itemStyle": {"borderColor": INK_2, "borderWidth": 5},
                       "lineStyle": {"width": 6}},
        }],
    }


def save_png(fig: go.Figure, path: Path, width: int = 1200, height: int | None = None) -> bool:
    """Export a chart for slides. Returns False if kaleido/Chrome is unavailable."""
    fig = go.Figure(fig)  # copy: slides always get a white surface and dark ink, whatever the app theme is
    fig.update_layout(template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                      font={"color": PRINT_INK_2}, title_font_color=PRINT_INK)
    try:
        fig.write_image(str(path), width=width, height=height or fig.layout.height or 500, scale=2)
        return True
    except Exception:  # noqa: BLE001 - kaleido needs a local Chrome; the app works without it
        return False
