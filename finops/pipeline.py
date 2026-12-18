"""Step 3: load raw files into the curated DuckDB store, allocate cost, reconcile tokens vs billing."""

import os
from pathlib import Path

import duckdb

DATA = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data"))
DB = DATA / "finops.duckdb"
RECONCILE_TOLERANCE = 0.05  # 5% - agree this with your finance partner


def build(db_path: Path | None = None) -> None:
    db_path = db_path or DB
    con = duckdb.connect(str(db_path))
    f = {
        name: str(DATA / name)
        for name in ("rate_card.csv", "allocation_map.csv", "capacity.csv", "llm_requests.csv", "focus_billing.csv")
    }

    # File paths are passed as bound parameters, never pasted into SQL text.
    con.execute("CREATE OR REPLACE TABLE dim_rate_card AS SELECT * FROM read_csv_auto(?)", [f["rate_card.csv"]])
    con.execute("CREATE OR REPLACE TABLE dim_allocation AS SELECT * FROM read_csv_auto(?)", [f["allocation_map.csv"]])
    con.execute("CREATE OR REPLACE TABLE dim_capacity AS SELECT * FROM read_csv_auto(?)", [f["capacity.csv"]])
    con.execute(
        """CREATE OR REPLACE TABLE fact_llm_request AS
                   SELECT CAST(ts AS TIMESTAMP) AS ts, * EXCLUDE (ts) FROM read_csv_auto(?)""",
        [f["llm_requests.csv"]],
    )

    # Allocate each FOCUS charge line by its 'app' tag. Untagged spend stays 'Unallocated'.
    con.execute(
        """
        CREATE OR REPLACE TABLE fact_ai_cost AS
        WITH raw AS (
            SELECT CAST(ChargePeriodStart AS DATE) AS charge_date, ServiceName AS service,
                   ResourceId AS resource_id, BilledCost AS billed_cost,
                   EffectiveCost AS effective_cost, BillingCurrency AS currency,
                   json_extract_string(Tags, '$.app') AS tag_app
            FROM read_csv_auto(?)
        )
        SELECT r.charge_date, r.service, r.resource_id, r.billed_cost, r.effective_cost, r.currency,
               COALESCE(a.team, 'Unallocated') AS team,
               COALESCE(a.application, 'Unallocated') AS application,
               a.team IS NOT NULL AS allocated
        FROM raw r LEFT JOIN dim_allocation a ON r.tag_app = a.tag_app""",
        [f["focus_billing.csv"]],
    )

    # Reconciliation: token-priced cost vs billed cost, per pay-as-you-go resource per day.
    con.execute("""
        CREATE OR REPLACE TABLE recon_daily AS
        WITH priced AS (
            SELECT CAST(q.ts AS DATE) AS charge_date, q.resource_id,
                   SUM(((q.input_tokens - q.cached_input_tokens - q.cache_write_tokens) * r.price_input_per_1m
                        + q.cached_input_tokens * r.price_cached_per_1m
                        + q.cache_write_tokens * r.price_cache_write_per_1m
                        + q.output_tokens * r.price_output_per_1m) / 1e6) AS token_cost
            FROM fact_llm_request q
            JOIN dim_rate_card r USING (model, deployment_type)
            WHERE q.deployment_type <> 'provisioned'
            GROUP BY 1, 2
        )
        SELECT p.charge_date, p.resource_id, p.token_cost, c.billed_cost,
               ABS(p.token_cost - c.billed_cost) / NULLIF(c.billed_cost, 0) AS abs_pct_diff
        FROM priced p JOIN fact_ai_cost c USING (charge_date, resource_id)""")
    con.execute(
        """
        CREATE OR REPLACE TABLE data_quality AS
        SELECT charge_date, MAX(abs_pct_diff) AS worst_diff,
               CASE WHEN MAX(abs_pct_diff) > ? THEN 'unreconciled' ELSE 'ok' END AS status
        FROM recon_daily GROUP BY 1""",
        [RECONCILE_TOLERANCE],
    )
    con.execute("""
        CREATE OR REPLACE TABLE meta AS
        SELECT MAX(charge_date) AS billing_as_of, (SELECT MAX(ts) FROM fact_llm_request) AS usage_as_of,
               ANY_VALUE(currency) AS currency
        FROM fact_ai_cost""")
    bad = con.execute("SELECT COUNT(*) FROM data_quality WHERE status <> 'ok'").fetchone()[0]
    days = con.execute("SELECT COUNT(*) FROM data_quality").fetchone()[0]
    print(f"store built at {db_path}; {days - bad}/{days} days reconcile within {RECONCILE_TOLERANCE:.0%}")
    con.close()


if __name__ == "__main__":
    build()
