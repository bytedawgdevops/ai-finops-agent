"""Morning dashboard: figures come from the tools, data text is escaped, edge cases render."""

from datetime import date

from finops import dashboard
from finops import tools as t


def test_report_builds_with_tool_figures(tmp_path):
    out = dashboard.build(date(2026, 11, 30), tmp_path / "r.html")
    page = out.read_text()
    total = t.get_spend("2026-11-30", "2026-11-30")["data"]["total"]
    currency = t.get_spend("2026-11-30", "2026-11-30")["data"]["currency"]
    assert f"{currency} {total:,.2f}" in page  # headline tile matches the tool exactly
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


# ---- regression tests for bugs found in review ----
def _rows(values: dict[str, float]) -> list[dict]:
    return [{"date": f"2026-11-0{k}", "dimension": n, "cost": v} for n, v in values.items() for k in (1, 2)]


def test_all_zero_spend_renders():
    assert "<svg" in dashboard.line_chart(_rows({"a": 0.0}))


def test_negative_credit_stays_inside_plot():
    import re

    svg = dashboard.line_chart([*_rows({"a": 10.0})[:1], {"date": "2026-11-02", "dimension": "a", "cost": -5.0}])
    ys = [float(y) for y in re.findall(r"L[\d.]+,([\d.]+)", svg)]
    assert all(16 <= y <= 248 for y in ys)  # plot top 16, bottom 248


def test_end_labels_stay_inside_chart():
    import re

    svg = dashboard.line_chart(_rows({"big": 100.0, "a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5}))
    ys = [float(y) for y in re.findall(r"y='([\d.]+)' class='label'", svg)]
    assert max(ys) <= 280 and min(ys) >= 0


def test_more_than_eight_series_fold_into_other_without_reusing_colours():
    svg = dashboard.line_chart(_rows({f"team{i:02d}": float(i + 1) for i in range(10)}))
    assert "Other" in svg and "team00" not in svg  # two smallest folded
    used = __import__("re").findall(r"class='line (s\d)'", svg)
    assert len(used) == len(set(used)) == 7  # 7 named series, each its own colour; "Other" is neutral grey


def test_unchanged_wording_and_missing_day_flagged():
    r = dashboard.collect(date(2026, 11, 30))
    r["last_week_total"] = r["yesterday_total"]
    assert "unchanged" in dashboard.headline(r)[0]
    before = dashboard.collect(date(2026, 9, 15))
    assert before["status"] == "no data" and "No billing rows" in before["note"]


def test_missing_store_gives_clear_error(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(t, "DB", tmp_path / "missing.duckdb")
    with pytest.raises(SystemExit, match="No curated store"):
        dashboard.build(date(2026, 11, 30), tmp_path / "r.html")
