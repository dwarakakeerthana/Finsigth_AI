from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_dashboard_orders_research_brief_after_evaluation_audit():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not app.exception
    content = [item.value for item in app.markdown if isinstance(item.value, str)]
    evaluation_section = content.index("### 2. Evaluation matrix & audit log")
    audit_table_heading = content.index("#### Query-level evaluation audit")
    research_brief = content.index("### 3. FinSight research brief")
    assert evaluation_section < audit_table_heading < research_brief
    assert [metric.label for metric in app.metric] == ["Audited items", "Latest query latency"]


def test_dashboard_styles_metric_labels_and_values():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()

    stylesheet = next(
        item.value for item in app.markdown if isinstance(item.value, str) and "<style>" in item.value
    )
    assert '[data-testid="stMetricLabel"]' in stylesheet
    assert "color: #000000 !important" in stylesheet
    assert '[data-testid="stMetricValue"]' in stylesheet
    assert "color: #059669 !important" in stylesheet
