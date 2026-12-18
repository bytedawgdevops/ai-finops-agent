"""Pull FOCUS cost data from a Microsoft FinOps toolkit **FinOps hub** (Azure Data Explorer).

Writes `focus_billing.csv` in the same FOCUS columns the pipeline already reads, so nothing
downstream changes. Queries the Hub database's versioned `Costs_v1_2()` function (stable across
hub upgrades) rather than the Ingestion tables, as the FinOps hubs data model recommends.

  python -m finops.sources.finops_hub --cluster https://<name>.<region>.kusto.windows.net \
      --start 2026-11-01 --end 2026-12-01

Authentication uses DefaultAzureCredential (managed identity in Azure, your `az login` locally).
The identity needs only the "Viewer" role on the Hub database: read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import date
from pathlib import Path

DATA = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parents[2] / "data"))
AI_CATEGORY = "AI and Machine Learning"
COLUMNS = [
    "ChargePeriodStart",
    "ChargePeriodEnd",
    "ServiceName",
    "ServiceCategory",
    "x_ResourceType",
    "ResourceId",
    "BilledCost",
    "EffectiveCost",
    "BillingCurrency",
    "ChargeCategory",
    "Tags",
]

# Dates arrive as declared query parameters, never pasted into the query text (no KQL injection).
# Scope matches pipeline.py: AI service category, or anything tagged with an app (supporting infra).
QUERY = """
declare query_parameters(start_date:datetime, end_date:datetime, ai_category:string);
Costs_v1_2()
| where ChargePeriodStart >= start_date and ChargePeriodStart < end_date
| where ServiceCategory == ai_category or isnotempty(tostring(Tags["app"]))
| summarize BilledCost = sum(BilledCost), EffectiveCost = sum(EffectiveCost)
    by ChargePeriodStart = startofday(ChargePeriodStart), ServiceName, ServiceCategory,
       x_ResourceType = tolower(x_ResourceType), ResourceId, BillingCurrency, ChargeCategory,
       Tags = tostring(Tags)
| extend ChargePeriodEnd = ChargePeriodStart + 1d
"""


def connect(cluster: str):
    """Kusto client with Entra ID auth. Imported lazily so tests and CSV-only setups don't need it."""
    from azure.identity import DefaultAzureCredential
    from azure.kusto.data import KustoClient, KustoConnectionStringBuilder

    kcsb = KustoConnectionStringBuilder.with_azure_token_credential(cluster, DefaultAzureCredential())
    return KustoClient(kcsb)


def fetch(client, start: date, end: date, database: str = "Hub") -> list[dict]:
    """Run the parameterised query and return FOCUS rows as dicts."""
    from azure.kusto.data import ClientRequestProperties

    props = ClientRequestProperties()
    props.set_parameter("start_date", f"datetime({start.isoformat()})")
    props.set_parameter("end_date", f"datetime({end.isoformat()})")
    props.set_parameter("ai_category", AI_CATEGORY)
    props.application = "ai-finops-agent"
    result = client.execute(database, QUERY, props)
    return [row.to_dict() for row in result.primary_results[0].rows]


def write_csv(rows: list[dict], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            row = {k: r.get(k) for k in COLUMNS}
            for k in ("ChargePeriodStart", "ChargePeriodEnd"):
                v = row[k]
                row[k] = v.strftime("%Y-%m-%dT%H:%M:%SZ") if hasattr(v, "strftime") else v
            if not isinstance(row["Tags"], str):
                row["Tags"] = json.dumps(row["Tags"] or {})
            w.writerow(row)
    return len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Export AI-scoped FOCUS costs from a FinOps hub.")
    p.add_argument("--cluster", default=os.getenv("FINOPS_HUB_CLUSTER"), help="Data Explorer cluster URI")
    p.add_argument("--database", default=os.getenv("FINOPS_HUB_DATABASE", "Hub"))
    p.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    p.add_argument("--end", required=True, help="day after the last day, YYYY-MM-DD")
    p.add_argument("--out", default=str(DATA / "focus_billing.csv"))
    a = p.parse_args()
    if not a.cluster or not a.cluster.startswith("https://"):
        raise SystemExit("Set --cluster (or FINOPS_HUB_CLUSTER) to the hub's https:// Data Explorer URI.")
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    if end <= start:
        raise SystemExit("--end must be after --start")
    n = write_csv(fetch(connect(a.cluster), start, end, a.database), Path(a.out))
    print(f"wrote {n} FOCUS rows from {a.cluster} ({a.database}) to {a.out}")


if __name__ == "__main__":
    main()
