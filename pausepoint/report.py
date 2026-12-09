# ============================================================================
# FILE: pausepoint/report.py
#
# WHAT IT IS: The downloadable report (used by the "Download report" page).
# Turns the saved validation results into files people can keep: a PDF to read or hand
# in, an Excel workbook with one sheet per table, or any single table as a CSV.
# ============================================================================
"""Downloadable report: the validation results as a PDF, an Excel workbook, or one CSV per table.

WHY from results.json: it is the same source the Model validation page and results_summary.md read,
so a downloaded file always matches what the app shows (test period, default cutoffs, last build).
"""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from fpdf import FPDF

from pausepoint import config

DETECTORS = ["Rules (status quo)", "Isolation Forest", "Logistic Regression", "Gradient Boosting", "PausePoint blend"]

# PDF: one line on what each table shows, and the slide charts (exports/*.png) that belong with it
SECTIONS = {
    "Summary": ("The data, the settings and the model the results below come from.", []),
    "Rules vs PausePoint": ("Today's rules (every alert held) against PausePoint's three tiers, in recall and "
                            "dollars over the 30-day test period.", []),
    "Detectors": ("Each detector at its alert rule. PR-AUC is the headline metric because fraud is rare.",
                  ["detector_pr_auc.png", "pr_curves.png"]),
    "Tiers": ("What happens to payments, fraud and fraud dollars in each tier.", ["tier_dollars.png"]),
    "Scams caught": ("Share of each scam type flagged, by detector.", ["recall_heatmap.png"]),
    "False alarms": ("Honest but unusual payments: how often each gets a warning or a hold.",
                     ["lookalike_friction.png"]),
    "Ablation": ("The model retrained without a feature group: what each group adds.", []),
    "Unseen scam (drift)": ("Recall on known scams versus a scam that never appears in training.", []),
    "Feature drift (PSI)": ("How far each input moved between training and test (< 0.1 stable, > 0.25 major).", []),
    "Fairness by age": ("Friction on honest payments and fraud recall by age band (age is never a model input).",
                        ["fairness_age_band.png"]),
    "Fairness by segment": ("The same check by customer segment.", ["fairness_segment.png"]),
    "Threshold sweep": ("Every single cutoff from 0 to 100 (full table in the Excel file).",
                        ["threshold_metrics.png", "threshold_net_benefit.png"]),
    "Seed robustness": ("The whole build repeated on independently generated datasets.", []),
}
PDF_ROWS_MAX = 25  # longer tables (the 101-row sweep) stay in Excel/CSV; the PDF shows the charts instead


def tables(r: dict) -> dict[str, pd.DataFrame]:
    """Every results table, keyed by a short name that is also its Excel sheet name (31 characters at most)."""
    d, c = r["dataset"], r["config"]
    summary = pd.DataFrame([  # all strings, so the mixed column displays and exports cleanly
        ("Payments (90 days)", f"{d['payments']:,}"), ("Customers", f"{d['customers']:,}"),
        ("Test payments (days 61-90)", f"{d['test_payments']:,}"),
        ("Fraud payments in the test period", f"{d['test_fraud_payments']:,}"),
        ("Fraud rate (all payments)", f"{d['fraud_rate']:.2%}"),
        ("CONFIRM cutoff (score >=)", str(c["confirm_cutoff"])), ("HOLD cutoff (score >=)", str(c["hold_cutoff"])),
        ("Analyst review cost", f"${c['analyst_review_cost']:,.0f}"),
        ("Blend weights", ", ".join(f"{k} {v:.0%}" for k, v in c["blend_weights"].items())),
        ("Supervised model in the blend", r["model_selection"]["chosen"].replace("_", " ")),
        ("Random seed", str(c["seed"])),
    ], columns=["item", "value"])
    out = {
        "Summary": summary,
        "Rules vs PausePoint": pd.DataFrame(r["status_quo"]),
        "Detectors": pd.DataFrame(r["detector_comparison"]),
        "Tiers": pd.DataFrame(r["tier_outcomes"]),
        # the detector columns hold recall; say so in the header
        "Scams caught": pd.DataFrame(r["recall_by_scenario"]).rename(columns={n: f"{n} recall" for n in DETECTORS}),
        "False alarms": pd.DataFrame(r["false_positives_by_lookalike"]),
        "Ablation": pd.DataFrame(r["ablation"]),
        "Unseen scam (drift)": pd.DataFrame(r["drift"]["recall"]),
        "Feature drift (PSI)": pd.DataFrame(r["drift"]["feature_psi"]),
        "Fairness by age": pd.DataFrame(r["fairness"]["age_band"]),
        "Fairness by segment": pd.DataFrame(r["fairness"]["segment"]),
        "Threshold sweep": pd.DataFrame(r["threshold"]["sweep"]),
    }
    if r.get("seed_robustness"):  # only after `build_all --seeds`
        out["Seed robustness"] = pd.DataFrame(r["seed_robustness"])
    return out


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    """One sheet per table, columns sized to fit."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as xl:
        for name, df in sheets.items():
            df.to_excel(xl, sheet_name=name, index=False)
            xl.sheets[name].autofit()
    return buf.getvalue()


def header(col: str) -> str:
    """Readable column header: fraud_recall -> Fraud recall (keeps 'PausePoint' capitalized)."""
    h = str(col).replace("_", " ")
    return h[:1].upper() + h[1:]


def fmt(col: str, v) -> str:
    """Display text for one PDF cell, chosen from the column name (money, per-day counts, shares, numbers)."""
    if isinstance(v, str):
        return v
    if v is None or pd.isna(v):
        return ""
    c = str(col).lower()
    if any(k in c for k in ("dollars", "cost", "net_benefit", "losses")):
        return f"${v:,.0f}"
    if "per_day" in c or "per_1000" in c:
        return f"{v:,.1f}"
    if any(k in c for k in ("rate", "recall", "precision", "share", "fpr", "held")):
        return f"{v:.1%}"
    if float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:.3f}"


def _latin1(text: str) -> str:
    """The PDF's built-in Helvetica only has Latin-1 characters; replace anything else instead of crashing."""
    return text.encode("latin-1", "replace").decode("latin-1")


def to_pdf(r: dict, sheets: dict[str, pd.DataFrame], disclaimer: str) -> bytes:
    """A landscape report: headline results, then each table with its charts."""
    pdf = FPDF(orientation="landscape", format="letter")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.set_title("PausePoint validation report")
    pdf.add_page()

    def text(s: str, size: float = 9, style: str = "", h: float = 5) -> None:
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, h, _latin1(s), new_x="LMARGIN", new_y="NEXT")

    text("PausePoint validation report", 20, "B", 10)
    text(f"Prairie Digital Bank (fictional), synthetic data. Generated {datetime.now():%B %d, %Y %H:%M}. Test "
         f"period days {config.TRAIN_END_DAY + 1}-{config.N_DAYS}, default cutoffs "
         f"{r['config']['confirm_cutoff']} / {r['config']['hold_cutoff']}.", 9)
    sq = {row["system"]: row for row in r["status_quo"]}
    old, new = sq["Status quo: rules only"], sq["PausePoint (default tiers)"]
    pdf.ln(2)
    text(f"Headline: PausePoint catches {new['fraud_recall']:.0%} of fraud payments versus {old['fraud_recall']:.0%} "
         f"for today's rules, for a 30-day net benefit of ${new['net_benefit_30d']:,.0f} versus "
         f"${old['net_benefit_30d']:,.0f}.", 11, "B", 6)
    text(disclaimer, 8)

    for name, df in sheets.items():
        about, charts = SECTIONS.get(name, ("", []))
        pdf.ln(4)
        if pdf.get_y() > pdf.page_break_trigger - 40:  # keep a heading with the start of its table
            pdf.add_page()
        text(name, 13, "B", 7)
        if about:
            text(about, 9)
        if len(df) <= PDF_ROWS_MAX:
            pdf.set_font("Helvetica", "", 7)
            with pdf.table(text_align="LEFT", line_height=4, padding=1) as t:
                row = t.row()
                for col in df.columns:
                    row.cell(_latin1(header(col)))
                for rec in df.itertuples(index=False):
                    row = t.row()
                    for col, v in zip(df.columns, rec):
                        row.cell(_latin1(fmt(col, v)))
        for png in charts:
            path = config.EXPORTS_DIR / png
            if path.exists():  # charts come from scripts/export_charts.py; skip any that are missing
                pdf.ln(2)
                pdf.image(str(path), w=pdf.epw * 0.85)
    return bytes(pdf.output())
