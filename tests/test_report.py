# ============================================================================
# FILE: tests/test_report.py
#
# WHAT IT IS: Automated test (run with `pytest`; needs build_all first).
# Checks the downloadable files: the PDF opens as a PDF, the Excel workbook has one sheet
# per table, and numbers are printed in the right format ($, %, counts).
# ============================================================================
"""The download files are real files with the right contents. Needs `python -m scripts.build_all` run first."""
import io
import json
import zipfile

import pytest

from pausepoint import config, report

pytestmark = pytest.mark.skipif(not config.RESULTS_JSON.exists(), reason="run python -m scripts.build_all first")


@pytest.fixture(scope="module")
def results():
    return json.loads(config.RESULTS_JSON.read_text())


def test_every_table_is_filled_and_has_a_valid_sheet_name(results):
    for name, df in report.tables(results).items():
        assert len(df) > 0, name
        assert len(name) <= 31 and not set(name) & set(r"[]:*?/\\"), name  # Excel's sheet-name rules


def test_excel_has_one_sheet_per_table(results):
    T = report.tables(results)
    workbook = zipfile.ZipFile(io.BytesIO(report.to_excel(T))).read("xl/workbook.xml").decode()
    assert all(f'name="{name}"' in workbook for name in T)


def test_pdf_is_a_multi_page_pdf(results):
    pdf = report.to_pdf(results, report.tables(results), "Disclaimer with a non-Latin-1 character: →")
    assert pdf.startswith(b"%PDF") and pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") > 1


@pytest.mark.parametrize("col, value, shown", [
    ("fraud_recall", 0.7712, "77.1%"), ("net_benefit_30d", 342958.27, "$342,958"),
    ("analyst_cost_per_day", 225.83, "$226"), ("alerts_per_day", 11.2333, "11.2"),
    ("payments", 21195, "21,195"), ("pr_auc", 0.81234, "0.812"), ("detector", "Isolation Forest", "Isolation Forest"),
])
def test_pdf_number_formats(col, value, shown):
    assert report.fmt(col, value) == shown
