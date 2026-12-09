# ============================================================================
# FILE: app_pages/downloads.py
#
# WHAT IT IS: App page: "Download report".
# Lets you take the results with you: a PDF report, an Excel workbook with one sheet per
# table, or any single table as a CSV. The files are built in pausepoint/report.py.
# ============================================================================
"""Download report: the validation results (and the audit log) as PDF, Excel or CSV."""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from pausepoint import audit, config, report, ui

ui.header("Download report", "Take the results with you: a PDF to read, an Excel workbook to analyze, or a CSV "
          "for any tool", icon=":material/download:")
ui.cutoffs()  # shared sidebar; the files report the saved default-cutoff results
R = ui.results()
T = report.tables(R)


def audit_table() -> pd.DataFrame:
    """The audit log as it is right now (it grows with every scored payment and decision)."""
    return pd.DataFrame(audit.read_log())


st.caption(f"Every number comes from the last build: test period days {config.TRAIN_END_DAY + 1}-{config.N_DAYS} at "
           f"the default cutoffs {config.CONFIRM_CUTOFF} / {config.HOLD_CUTOFF}, the same source as Model validation "
           "and results_summary.md. Tip: every table in the app also has its own download icon (hover over the "
           "table, top right).")

# data=<function>: the file is built only when the button is clicked; on_click="ignore" skips the rerun
pdf_col, excel_col = st.columns(2)
with pdf_col, ui.card("pdf", height="stretch"):
    st.subheader("PDF report", icon=":material/picture_as_pdf:")
    st.caption("Headline results, every validation table and the charts, ready to read, print or hand in.")
    st.download_button("Download PDF", data=lambda: report.to_pdf(R, T, ui.DISCLAIMER),
                       file_name="pausepoint_report.pdf", mime="application/pdf", on_click="ignore",
                       type="primary", icon=":material/download:", width="stretch")
with excel_col, ui.card("excel", height="stretch"):
    st.subheader("Excel workbook", icon=":material/table_view:")
    st.caption(f"{len(T) + 1} sheets: every table above, the full cutoff sweep (0-100) and the audit log.")
    st.download_button("Download Excel", data=lambda: report.to_excel(T | {"Audit log": audit_table()}),
                       file_name="pausepoint_results.xlsx", on_click="ignore", icon=":material/download:",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")

with ui.card("csv"):
    st.subheader("One table as CSV", icon=":material/csv:")
    name = st.selectbox("Table", [*T, "Audit log"], key="csv_table")
    df = audit_table() if name == "Audit log" else T[name]
    st.dataframe(df, hide_index=True, width="stretch", height=260, alt=f"Preview of the {name} table")
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")  # "Feature drift (PSI)" -> feature_drift_psi
    st.download_button(f"Download {name} as CSV", data=df.to_csv(index=False), on_click="ignore",
                       file_name=f"pausepoint_{slug}.csv", mime="text/csv", icon=":material/download:")

ui.footer()
