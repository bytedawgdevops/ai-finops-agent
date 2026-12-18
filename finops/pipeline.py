"""Step 3: load raw files into the curated DuckDB store, allocate cost, reconcile tokens vs billing."""

import os
from pathlib import Path

import duckdb

DATA = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data"))
# Microsoft FinOps toolkit open data (Services.csv): maps resource types to FOCUS service categories.
OPEN_DATA = Path(os.getenv("FINOPS_OPEN_DATA", Path(__file__).resolve().parent.parent / "data-ref" / "finops-toolkit"))
AI_CATEGORY = "AI and Machine Learning"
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

    # Service categories from the FinOps toolkit open data, one row per resource type.
    con.execute(
        """CREATE OR REPLACE TABLE dim_services AS
           SELECT lower(ResourceType) AS resource_type, ANY_VALUE(ServiceCategory) AS service_category,
                  ANY_VALUE(ServiceName) AS service_name
           FROM read_csv_auto(?) WHERE ResourceType IS NOT NULL GROUP BY 1""",
        [str(OPEN_DATA / "Services.csv")],
    )

    # Classify every FOCUS charge line, then keep the AI scope:
    #   in scope = ServiceCategory is AI (from the row, else from open data by x_ResourceType)
    #              OR the line is tagged to a known AI application (supporting infra such as AI Search).
    # Allocate in-scope lines by their 'app' tag. Untagged AI spend stays 'Unallocated'.
    con.execute(
        """
        CREATE OR REPLACE TABLE all_costs AS
        WITH raw AS (
            SELECT CAST(ChargePeriodStart AS DATE) AS charge_date, ServiceName AS service,
                   NULLIF(TRIM(CAST(ServiceCategory AS VARCHAR)), '') AS row_category,
                   lower(CAST(x_ResourceType AS VARCHAR)) AS resource_type,
                   ResourceId AS resource_id, BilledCost AS billed_cost,
                   EffectiveCost AS effective_cost, BillingCurrency AS currency,
                   json_extract_string(Tags, '$.app') AS tag_app
            FROM read_csv_auto(?)
        )
        SELECT r.*, COALESCE(r.row_category, s.service_category, 'Unknown') AS service_category,
               a.team, a.application
        FROM raw r
        LEFT JOIN dim_services s ON r.resource_type = s.resource_type
        LEFT JOIN dim_allocation a ON r.tag_app = a.tag_app""",
        [f["focus_billing.csv"]],
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE fact_ai_cost AS
        SELECT charge_date, service, service_category, resource_id, billed_cost, effective_cost, currency,
               COALESCE(team, 'Unallocated') AS team, COALESCE(application, 'Unallocated') AS application,
               team IS NOT NULL AS allocated
        FROM all_costs WHERE service_category = ? OR application IS NOT NULL""",
        [AI_CATEGORY],
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE scope_summary AS
        SELECT service_category, (service_category = ? OR application IS NOT NULL) AS in_ai_scope,
               COUNT(*) AS charge_lines, SUM(effective_cost) AS effective_cost
        FROM all_costs GROUP BY 1, 2""",
        [AI_CATEGORY],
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
