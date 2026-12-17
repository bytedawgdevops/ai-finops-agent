"""Morning dashboard: figures come from the tools, data text is escaped, edge cases render."""

from datetime import date

from finops import dashboard
from finops import tools as t


def test_report_builds_with_tool_figures(tmp_path):
    out = dashboard.build(date(2026, 11, 30), tmp_path / "r.html")
    page = out.read_text()
    total = t.get_spend("2026-11-30", "2026-11-30")["data"]["total"]
    assert f"AUD {total:,.2f}" in page  # headline tile matches the tool exactly
    assert "Daily spend by team" in page and "<svg" in page
    assert "aoai-prod/search-ptu" in page  # capacity panel
    assert "Unallocated" in page


def test_anomaly_shows_in_summary_and_table(tmp_path):
    page = dashboard.build(date(2026, 11, 22), tmp_path / "r.html").read_text()
    assert "1 cost anomaly in the last 7 days" in page
    assert "intake-classifier on 2026-11-20" in page


def test_data_text_is_html_escaped():
    report = dashboard.collect(date(2026, 11, 30))
    evil = "<script>alert(1)</script>"
    report["apps7"] = [{"dimension": evil, "cost": 1.0, "share_pct": 100.0}]
    report["trend"] = [{"date": "2026-11-30", "dimension": evil, "cost": 1.0}]
    page = dashboard.render(report)
    assert evil not in page and "&lt;script&gt;" in page


def test_daily_spend_rejects_unknown_grouping():
    assert t.daily_spend("2026-11-01", "2026-11-30", group_by="team; DROP TABLE x")["status"] == "error"


def test_nice_ticks():
    assert dashboard.nice_step(230) == 100  # 230 / 4 = 57.5 -> step 100
    assert dashboard.nice_step(80) == 20
    assert dashboard.nice_step(0) == 1.0
