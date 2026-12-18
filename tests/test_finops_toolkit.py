"""FinOps toolkit integration: open-data AI scoping and the FinOps hub source."""

import csv
from datetime import UTC, date, datetime
from types import SimpleNamespace

import duckdb
import pytest

from finops import pipeline
from finops import tools as t
from finops.sources import finops_hub as hub


def _con():
    return duckdb.connect(str(t.DB), read_only=True)


def test_open_data_services_file_is_present_and_maps_azure_openai():
    rows = list(csv.DictReader((pipeline.OPEN_DATA / "Services.csv").open(encoding="utf-8")))
    aoai = [r for r in rows if r["ResourceType"].lower() == "microsoft.cognitiveservices/accounts"]
    assert aoai and aoai[0]["ServiceCategory"] == "AI and Machine Learning"


def test_untagged_non_ai_spend_is_excluded():
    scope = dict(_con().execute("SELECT service_category, in_ai_scope FROM scope_summary").fetchall())
    assert scope["Compute"] is False
    ids = {r[0] for r in _con().execute("SELECT DISTINCT resource_id FROM fact_ai_cost").fetchall()}
    assert "vm-intranet-01" not in ids


def test_tagged_supporting_infra_is_included_and_allocated():
    team = _con().execute("SELECT DISTINCT team FROM fact_ai_cost WHERE resource_id='aisearch-triage'").fetchall()
    assert team == [("clinical-ops",)]  # AI Search is 'Analytics', but tagged to an AI app


def test_missing_category_is_classified_from_open_data():
    cat = _con().execute("SELECT DISTINCT service_category FROM fact_ai_cost WHERE resource_id='aoai-dev/sandbox'")
    assert cat.fetchall() == [("AI and Machine Learning",)]


# ---- FinOps hub source (no live cluster: a fake Kusto client records what would be sent) ----
class FakeKusto:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def execute(self, database, query, props):
        self.calls.append((database, query, props))
        result_rows = [SimpleNamespace(to_dict=lambda r=r: r) for r in self.rows]
        return SimpleNamespace(primary_results=[SimpleNamespace(rows=result_rows)])


def _hub_row():
    return {
        "ChargePeriodStart": datetime(2026, 11, 3, tzinfo=UTC),
        "ChargePeriodEnd": datetime(2026, 11, 4, tzinfo=UTC),
        "ServiceName": "Azure AI Services",
        "ServiceCategory": "AI and Machine Learning",
        "x_ResourceType": "microsoft.cognitiveservices/accounts",
        "ResourceId": "/subscriptions/x/resourceGroups/rg/providers/Microsoft.CognitiveServices/accounts/aoai",
        "BilledCost": 12.5,
        "EffectiveCost": 11.0,
        "BillingCurrency": "AUD",
        "ChargeCategory": "Usage",
        "Tags": {"app": "triage-assistant"},
    }


def test_hub_query_uses_versioned_function_and_bound_parameters():
    pytest.importorskip("azure.kusto.data")
    fake = FakeKusto([_hub_row()])
    hub.fetch(fake, date(2026, 11, 1), date(2026, 12, 1))
    database, query, props = fake.calls[0]
    assert database == "Hub" and "Costs_v1_2()" in query
    assert "2026-11-01" not in query  # dates are parameters, not pasted into KQL
    assert "declare query_parameters" in query


def test_hub_rows_are_written_in_pipeline_focus_format(tmp_path):
    pytest.importorskip("azure.kusto.data")
    out = tmp_path / "focus_billing.csv"
    assert hub.write_csv(hub.fetch(FakeKusto([_hub_row()]), date(2026, 11, 1), date(2026, 12, 1)), out) == 1
    row = next(csv.DictReader(out.open(encoding="utf-8")))
    assert list(row) == hub.COLUMNS
    assert row["ChargePeriodStart"] == "2026-11-03T00:00:00Z"
    assert row["Tags"] == '{"app": "triage-assistant"}'
