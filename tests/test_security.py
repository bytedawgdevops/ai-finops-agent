"""Security regression tests (run in CI on every change)."""

import duckdb
import pytest

from finops import tools as t
from finops.agent import ALLOWED, Run, _options

INJECTION = "team; DROP TABLE fact_ai_cost; --"


@pytest.mark.parametrize(
    "call",
    [
        lambda: t.get_spend("2026-11-01", "2026-11-30", group_by=INJECTION),
        lambda: t.get_usage("2026-11-01", "2026-11-30", group_by=INJECTION),
        lambda: t.get_usage("2026-11-01", "2026-11-30", metric=INJECTION),
        lambda: t.detect_anomalies("2026-11-01", "2026-11-30", group_by=INJECTION),
    ],
)
def test_sql_identifiers_are_allow_listed(call):
    assert call()["status"] == "error"


def test_values_are_bound_parameters():
    # A hostile value in a bound parameter is just a value: no match, no error, table intact.
    r = t.unit_cost("x'; DROP TABLE fact_ai_cost; --", "cost_per_request", "2026-11-01", "2026-11-30")
    assert r["data"]["current"]["label"] == "no activity"
    assert t.get_spend("2026-11-01", "2026-11-30")["data"]["total"] > 0


def test_tools_open_the_store_read_only():
    con = t._con()
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM fact_ai_cost")


def test_agent_permissions_are_locked_down():
    o = _options(Run("x", "qa"))
    assert o.tools == []  # no built-in Bash, file or web tools
    assert o.permission_mode == "dontAsk"  # anything not pre-approved is denied
    assert o.setting_sources == []  # no settings files can widen permissions
    assert set(o.allowed_tools) == set(ALLOWED)
    assert all(a.startswith("mcp__finops__") for a in o.allowed_tools)
