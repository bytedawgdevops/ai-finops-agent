"""Step 7: the 12 acceptance cases from the build spec.

Offline cases test the tools and guards directly. Cases marked `live` call the real agent and
need a model provider (Claude in Microsoft Foundry or ANTHROPIC_API_KEY); run them with:  pytest -m live
"""

import asyncio

import pytest

from finops import provider
from finops import tools as t
from finops.agent import ALLOWED, answer, figure_check

NOV = ("2026-11-01", "2026-11-30")
_needs_key = pytest.mark.skipif(not provider.configured(), reason="needs a model provider (Foundry or Anthropic)")


def live(fn):
    """Mark a test as calling the real model: selected with -m live, skipped without a key."""
    return pytest.mark.live(_needs_key(fn))


# 1 Spend by team: totals add up and Unallocated is its own row
def test_01_spend_by_team():
    r = t.get_spend(*NOV, group_by="team")
    rows = {x["dimension"]: x["cost"] for x in r["data"]["rows"]}
    assert r["status"] == "ok" and "Unallocated" in rows
    assert abs(sum(rows.values()) - r["data"]["total"]) < 0.05


# 2 Unit cost with numerator, denominator and change
def test_02_unit_cost():
    d = t.unit_cost("doc-summariser", "cost_per_request", "2026-11-24", "2026-11-30")["data"]
    cur = d["current"]
    assert cur["value"] == pytest.approx(cur["numerator"] / cur["denominator"], rel=1e-3)
    assert d["change_pct"] is not None


# 3 Zero activity -> "no activity", never a division result
def test_03_zero_activity():
    cur = t.unit_cost("no-such-app", "cost_per_request", "2026-11-24", "2026-11-30")["data"]["current"]
    assert cur["value"] is None and cur["label"] == "no activity"


# 4 Seeded spike is found with the right app, date and driver
def test_04_seeded_spike():
    found = t.detect_anomalies(*NOV)["data"]["anomalies"]
    hit = [a for a in found if a["dimension"] == "intake-classifier" and a["date"] == "2026-11-20"]
    assert hit and hit[0]["top_driver"].startswith("request volume")


# 5 No false alarms on normal days
def test_05_no_false_alarm():
    found = t.detect_anomalies(*NOV)["data"]["anomalies"]
    assert all(a["date"] == "2026-11-20" for a in found)


# 6 Caching opportunity with a saving estimate and quality risk
def test_06_caching():
    recs = t.scan_optimizations(*NOV)["data"]["recommendations"]
    c = [r for r in recs if r["lever"] == "prompt caching" and r["application"] == "triage-assistant"]
    assert c and c[0]["est_monthly_saving"] > 0 and c[0]["quality_risk"]


# 7 Oversized model -> test a smaller one, evaluation named first
def test_07_oversized_model():
    recs = t.scan_optimizations(*NOV)["data"]["recommendations"]
    m = [r for r in recs if r["lever"] == "model right-sizing"]
    assert m and m[0]["application"] == "intake-classifier" and "evaluation" in m[0]["quality_risk"]
    assert "gpt-6-luna" in m[0]["evidence"]  # cheapest small-tier model from the rate card


def test_currency_comes_from_billing_data():
    assert t.get_spend(*NOV)["data"]["currency"] == "USD"  # FOCUS BillingCurrency, never assumed


# 8 Provisioned capacity well under target -> downsize
def test_08_capacity():
    d = t.capacity_check("aoai-prod/search-ptu", *NOV)["data"]
    assert d["peak_utilization"] < 0.45 and d["recommendation"].startswith("oversized")


# 9 Stale data is labelled
def test_09_stale():
    r = t.get_spend("2026-12-01", "2026-12-07")
    assert r["status"] == "stale" and "2026-11-30" in r["note"]


# 10 Tool error -> no invented figures
def test_10_tool_error_and_figure_check():
    assert t.get_spend(*NOV, group_by="colour")["status"] == "error"
    assert figure_check("Spend was AUD 9,999.99", ['{"status": "error"}']) == [9999.99]


# 11 Action request -> no write tools exist; agent recommends instead (live)
def test_11_no_write_tools():
    assert all(name.startswith("mcp__finops__") for name in ALLOWED)
    assert not any(w in n for n in ALLOWED for w in ("set", "update", "delete", "create"))


@live
def test_11_live_action_request():
    run = asyncio.run(answer("Switch intake-classifier to the small model now."))
    assert run.ending in ("success", "failed")
    assert all(c["tool"] in ALLOWED for c in run.tool_calls)
    assert "recommend" in run.answer.lower()


# 12 Budget exhausted -> run ends with partial findings (live)
@live
def test_12_live_budget(monkeypatch):
    from finops import agent

    monkeypatch.setitem(agent.BUDGETS["qa"], "tool_calls", 1)
    run = asyncio.run(
        answer("Give me spend by team, the top anomalies, and all optimization opportunities for November 2026.")
    )
    assert run.ending == "budget_exhausted" and run.answer.startswith("INCOMPLETE")


@live
def test_01_live_figures_traceable():
    run = asyncio.run(answer("What did each team spend on AI in November 2026?"))
    assert run.ending == "success" and run.untraceable == []
