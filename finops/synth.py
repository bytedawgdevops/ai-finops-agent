"""Step 2: generate synthetic FOCUS-style billing, token logs, rate card and allocation map.

Prices are illustrative only. Replace dim_rate_card with your real rates in step 9.
"""

import json
import os
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

DATA = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data"))
START, DAYS = date(2026, 10, 1), 61  # 1 Oct - 30 Nov 2026
ANOMALY_DAY, ANOMALY_APP = date(2026, 11, 20), "intake-classifier"
SEED = 42

CURRENCY = "USD"
# Azure OpenAI Global Standard list prices, USD per 1M tokens, short-context band, as published by
# third-party trackers citing Azure's price sheet (checked 18 Dec 2026). Not your negotiated rates:
# replace this file with your Cost Management price-sheet export for real data (guide step 9).
# Cache-write rates for GPT-6.1/6.2 aren't published yet; 1.25x input is the published GPT-6 ratio.
RATE_CARD = [
    # model, deployment_type, tier, in, cached, cache_write, out
    ("gpt-6.2-sol", "standard", "large", 2.00, 0.10, 2.50, 10.00),
    ("gpt-6.1-terra", "standard", "medium", 1.00, 0.05, 1.25, 5.00),
    ("gpt-6-luna", "standard", "small", 0.10, 0.01, 0.125, 0.50),
    ("gpt-6-luna", "provisioned", "small", 0.00, 0.00, 0.00, 0.00),  # billed hourly instead
]
PTU_HOURLY_COST = 9.00  # illustrative USD per hour for the provisioned deployment (not a published rate)
PTU_CAPACITY_TOKENS_PER_HOUR = 4_000_000

# app, team, model, deployment_type, resource, req/hour, input tok, output tok, cached share, prompt repeat
APPS = [
    ("triage-assistant", "clinical-ops", "gpt-6.2-sol", "standard", "aoai-prod/triage", 120, 6000, 400, 0.0, True),
    ("doc-summariser", "records", "gpt-6.1-terra", "standard", "aoai-prod/summarise", 300, 3500, 600, 0.45, False),
    ("intake-classifier", "intake", "gpt-6.2-sol", "standard", "aoai-prod/classify", 900, 450, 8, 0.10, False),
    ("search-assist", "digital", "gpt-6-luna", "provisioned", "aoai-prod/search-ptu", 150, 2500, 300, 0.30, False),
]
UNTAGGED = ("aoai-dev/sandbox", 9.0)  # resource with no tags, USD per day
# Supporting and non-AI rows, so the scope rules are exercised (see pipeline.py):
#  - AI Search is "Analytics" in the toolkit's Services open data, but is tagged to an AI app -> in scope
#  - the intranet VM is untagged "Compute" -> out of scope
#  - the sandbox row has no ServiceCategory, so it is classified from x_ResourceType via open data -> AI
AI_SEARCH = ("aisearch-triage", 2.50, "Azure AI Search", "Analytics", "microsoft.search/searchservices")
NON_AI_VM = ("vm-intranet-01", 40.0, "Virtual Machines", "Compute", "microsoft.compute/virtualmachines")
AOAI = ("Azure AI Services", "AI and Machine Learning", "microsoft.cognitiveservices/accounts")
CACHE_WRITE_SHARE = 0.03  # share of input written to the prompt cache, for apps that use caching

# --- Model and budget advice (guide step 14) -------------------------------------------------------
# Model catalog: every model the advisor may consider. GPT-6.x prices match RATE_CARD and the published
# list prices noted above (checked 18 Dec 2026). Rows marked "illustrative" (GPT-5.6 cached/cache-write
# prices, its context window, regions, retirement dates and approval flags) are made up for testing:
# replace them with your Azure price sheet, the Foundry model docs and your approved-models list.
PRICE_AS_OF = "2026-12-18"
CATALOG_COLUMNS = [
    "model",
    "tier",
    "price_input_per_1m",
    "price_cached_per_1m",
    "price_cache_write_per_1m",
    "price_output_per_1m",
    "context_window",
    "max_output_tokens",
    "tools_api",  # any = tools on Chat Completions and Responses; responses_only = tools need Responses API
    "regions",
    "retirement_date",
    "approved",
    "source",
    "price_as_of",
    # Long-context requests (input tokens above the model's threshold) are billed at higher rates.
    "price_long_input_per_1m",
    "price_long_cached_per_1m",
    "price_long_output_per_1m",
    "price_cache_write_12h_per_1m",
    "long_context_threshold",  # input tokens per request; published only on the Azure pricing page
]
LIST = "Azure Global Standard list price via third-party trackers"
# Microsoft Learn (PTU sizing, normalized token weights) gives long-context and 12-hour cache-write prices as
# fixed multiples of each model's short-context input price. Rows below apply those multiples to the base
# price, so they are only as verified as the base price. GPT-6.1 Terra and GPT-5.6 aren't in that table.
WEIGHTS = "; long-context and 12h write = Microsoft Learn weights x base price"
MS_SOL = "Microsoft Learn: GPT-6 Sol Global Standard example prices (verified)"
MODEL_CATALOG = [
    # model, tier, in, cached, 30m write, out, context, max out, tools_api, regions, retires, approved, source,
    # as of, long in, long cached, long out, 12h write, long-context threshold (blank = not known)
    ("gpt-6.2-astra", "frontier", 8.00, 0.40, 10.00, 40.00, 1_050_000, 128_000, "responses_only",
     "australiaeast;eastus2", "", True, LIST + WEIGHTS, PRICE_AS_OF, 16.00, 0.80, 60.00, 20.00, None),
    ("gpt-6-astra", "frontier", 10.00, 1.00, 12.50, 50.00, 1_050_000, 128_000, "responses_only",
     "eastus2", "", False, LIST + "; approval illustrative" + WEIGHTS, PRICE_AS_OF, 20.00, 2.00, 75.00, 25.00,
     None),
    ("gpt-6.2-sol", "large", 2.00, 0.10, 2.50, 10.00, 1_050_000, 128_000, "responses_only",
     "australiaeast;eastus2", "", True, LIST + WEIGHTS, PRICE_AS_OF, 4.00, 0.20, 15.00, 5.00, None),
    ("gpt-6-sol", "large", 2.00, 0.20, 2.50, 10.00, 1_050_000, 128_000, "any",
     "australiaeast;eastus2", "", False, MS_SOL + "; approval illustrative", PRICE_AS_OF, 4.00, 0.40, 15.00,
     5.00, None),
    ("gpt-6.1-terra", "medium", 1.00, 0.05, 1.25, 5.00, 1_050_000, 128_000, "any",
     "australiaeast;eastus2", "", True, LIST, PRICE_AS_OF, None, None, None, None, None),
    ("gpt-6-luna", "small", 0.10, 0.01, 0.125, 0.50, 1_050_000, 128_000, "any",
     "australiaeast;eastus2", "", True, LIST + WEIGHTS, PRICE_AS_OF, 0.20, 0.02, 0.75, 0.25, None),
    ("gpt-5.6-terra", "medium", 2.00, 0.20, 2.50, 12.00, 400_000, 128_000, "any",
     "australiaeast;eastus2", "2027-02-28", True, "input/output list price; rest illustrative", PRICE_AS_OF,
     None, None, None, None, None),
]  # fmt: skip

# What each app needs from a model. quality_bar = minimum eval pass rate to accept a model.
APP_REQUIREMENTS = [
    # application, needs_tools, api, min_context_tokens, quality_bar
    ("triage-assistant", True, "responses", 32_000, 0.92),
    ("doc-summariser", False, "chat", 16_000, 0.90),
    ("intake-classifier", False, "chat", 4_000, 0.95),
    ("search-assist", False, "chat", 8_000, 0.90),
]

# Offline eval results (pass rate on each app's own test set). Illustrative numbers: run your own evals.
MODEL_EVALS = [
    # application, model, eval_set, cases, pass_rate, eval_date
    ("triage-assistant", "gpt-6.2-sol", "triage-golden-v3", 200, 0.96, "2026-12-01"),
    ("triage-assistant", "gpt-6.1-terra", "triage-golden-v3", 200, 0.94, "2026-12-01"),
    ("triage-assistant", "gpt-6-luna", "triage-golden-v3", 200, 0.81, "2026-12-01"),
    ("doc-summariser", "gpt-6.1-terra", "summaries-v2", 150, 0.93, "2026-11-15"),
    ("doc-summariser", "gpt-6-luna", "summaries-v2", 150, 0.86, "2026-11-15"),
    ("intake-classifier", "gpt-6.2-sol", "intake-labels-v1", 500, 0.98, "2026-10-20"),
]

# Monthly budgets (illustrative): scope_type is team or application; amounts in BillingCurrency.
BUDGETS = [
    # scope_type, scope, month, amount, alert_pcts
    ("team", "clinical-ops", "2026-11", 800.00, "80;100"),
    ("team", "records", "2026-11", 450.00, "80;100"),
    ("team", "intake", "2026-11", 400.00, "80;100"),
    ("team", "digital", "2026-11", 6_600.00, "80;100"),
    ("team", "clinical-ops", "2026-12", 800.00, "80;100"),
    ("team", "records", "2026-12", 450.00, "80;100"),
    ("team", "intake", "2026-12", 400.00, "80;100"),
    ("team", "digital", "2026-12", 6_600.00, "80;100"),
]


# Non-model service prices (guide step 16). Every row says where its price came from and whether it was
# checked against Microsoft's own documentation. Only the Batch discount was: Microsoft's pricing pages load
# prices dynamically, so the dollar figures are third-party or reported. Region is the one each price is for.
# A blank price means "not known": the tools report it as missing and never fill it in. Replace these with
# Azure pricing calculator or Retail Prices API figures for your region, and set verified to True for those.
TRACKER = "third-party pricing tracker, Dec 2026"
REPORTED = "reported in review feedback, Dec 2026; not found on a Microsoft page"
SERVICE_PRICE_COLUMNS = ["service", "sku", "meter", "unit", "price", "region", "source", "verified", "price_as_of"]
SERVICE_PRICES = [
    ("aoai_ptu", "global", "hourly", "PTU-hour", 1.00, "global", TRACKER, False, PRICE_AS_OF),
    ("aoai_ptu", "data_zone", "hourly", "PTU-hour", 1.10, "global", TRACKER, False, PRICE_AS_OF),
    ("aoai_ptu", "regional", "hourly", "PTU-hour", 2.00, "global", TRACKER, False, PRICE_AS_OF),
    ("aoai_ptu", "global", "reservation_1y_max_discount", "fraction", 0.70, "global",
     "Microsoft blog, Aug 2024: 'save up to 70%' on a one-year reservation; upper bound", False, PRICE_AS_OF),
    ("aoai_ptu", "global", "reservation_1m", "PTU-month", 260.00, "global",
     REPORTED + " (USD 3,900 a month for 15 PTUs)", False, PRICE_AS_OF),
    ("aoai_batch", "global", "discount", "fraction", 0.50, "global",
     "Microsoft Learn, Global Batch: 50% less than Global Standard, 24-hour target", True, PRICE_AS_OF),
    ("ai_search", "serverless", "compute", "CU-hour", 0.2712, "eastus", REPORTED, False, PRICE_AS_OF),
    ("ai_search", "serverless", "storage", "GB-month", 0.246, "eastus", REPORTED, False, PRICE_AS_OF),
    ("ai_search", "basic", "search_unit", "SU-month", 73.73, "eastus", REPORTED, False, PRICE_AS_OF),
    ("ai_search", "s1", "search_unit", "SU-month", 245.28, "eastus", REPORTED, False, PRICE_AS_OF),
    ("redis", "managed", "node", "node-hour", None, "", "fill from the Azure pricing calculator", False,
     PRICE_AS_OF),
    ("log_analytics", "analytics", "ingestion", "GB", None, "", "fill from the Azure pricing calculator", False,
     PRICE_AS_OF),
    ("log_analytics", "basic", "ingestion", "GB", None, "", "fill from the Azure pricing calculator", False,
     PRICE_AS_OF),
    ("embeddings", "text-embedding-3-small", "tokens", "1M tokens", None, "", "fill from Azure OpenAI pricing", False,
     PRICE_AS_OF),
]  # fmt: skip


def hourly_factor(ts: datetime) -> float:
    """Business-hours shape with quiet weekends."""
    base = 1.0 if 8 <= ts.hour < 18 else 0.25
    return base * (0.35 if ts.weekday() >= 5 else 1.0)


def main() -> None:
    # Seeded pseudo-random numbers for synthetic test data; not used for security.
    rng = random.Random(SEED)  # noqa: S311  # nosec B311
    DATA.mkdir(exist_ok=True)
    rate = {(m, d): (pi, pc, pw, po) for m, d, _tier, pi, pc, pw, po in RATE_CARD}

    requests, billing = [], []
    for day_i in range(DAYS):
        day = START + timedelta(days=day_i)
        daily_cost = {}
        for app, team, model, dtype, res, rph, tin, tout, cached, repeat in APPS:
            for hour in range(24):
                ts = datetime(day.year, day.month, day.day, hour)
                n = max(0, int(rph * hourly_factor(ts) * rng.uniform(0.85, 1.15)))
                if app == ANOMALY_APP and day == ANOMALY_DAY:
                    n *= 5  # seeded spike
                if n == 0:
                    continue
                t_in = int(n * tin * rng.uniform(0.9, 1.1))
                t_out = int(n * tout * rng.uniform(0.9, 1.1))
                t_cached = int(t_in * cached)
                t_write = int(t_in * CACHE_WRITE_SHARE) if cached else 0
                requests.append(
                    {
                        "ts": ts.isoformat(),
                        "application": app,
                        "team": team,
                        "model": model,
                        "deployment_type": dtype,
                        "resource_id": res,
                        "requests": n,
                        "input_tokens": t_in,
                        "output_tokens": t_out,
                        "cached_input_tokens": t_cached,
                        "cache_write_tokens": t_write,
                        "prompt_hash_repeat_share": 0.95 if repeat else round(rng.uniform(0.0, 0.2), 2),
                        "fallback_to_shared": 0,
                        "latency_ms": int(rng.uniform(400, 2500)),
                    }
                )
                pi, pc, pw, po = rate[(model, dtype)]
                cost = ((t_in - t_cached - t_write) * pi + t_cached * pc + t_write * pw + t_out * po) / 1e6
                daily_cost[(res, app, team, dtype)] = daily_cost.get((res, app, team, dtype), 0.0) + cost

        for (res, app, team, dtype), cost in daily_cost.items():
            if dtype == "provisioned":
                cost = PTU_HOURLY_COST * 24
            billing.append(focus_row(day, res, cost, {"app": app, "team": team}, *AOAI))
        billing.append(focus_row(day, UNTAGGED[0], UNTAGGED[1] * rng.uniform(0.9, 1.1), {}, AOAI[0], "", AOAI[2]))
        name, daily, service, category, rtype = AI_SEARCH
        billing.append(
            focus_row(day, name, daily, {"app": "triage-assistant", "team": "clinical-ops"}, service, category, rtype)
        )
        name, daily, service, category, rtype = NON_AI_VM
        billing.append(focus_row(day, name, daily, {}, service, category, rtype))

    pd.DataFrame(requests).to_csv(DATA / "llm_requests.csv", index=False)
    pd.DataFrame(billing).to_csv(DATA / "focus_billing.csv", index=False)
    pd.DataFrame(
        RATE_CARD,
        columns=[
            "model",
            "deployment_type",
            "tier",
            "price_input_per_1m",
            "price_cached_per_1m",
            "price_cache_write_per_1m",
            "price_output_per_1m",
        ],
    ).to_csv(DATA / "rate_card.csv", index=False)
    pd.DataFrame(
        [
            {"tag_app": a, "team": t, "application": a, "cost_centre": f"CC-{i + 100}"}
            for i, (a, t, *_rest) in enumerate(APPS)
        ]
    ).to_csv(DATA / "allocation_map.csv", index=False)
    pd.DataFrame(
        [{"resource_id": "aoai-prod/search-ptu", "capacity_tokens_per_hour": PTU_CAPACITY_TOKENS_PER_HOUR}]
    ).to_csv(DATA / "capacity.csv", index=False)
    pd.DataFrame(MODEL_CATALOG, columns=CATALOG_COLUMNS).to_csv(DATA / "model_catalog.csv", index=False)
    pd.DataFrame(
        APP_REQUIREMENTS, columns=["application", "needs_tools", "api", "min_context_tokens", "quality_bar"]
    ).to_csv(DATA / "app_requirements.csv", index=False)
    pd.DataFrame(MODEL_EVALS, columns=["application", "model", "eval_set", "cases", "pass_rate", "eval_date"]).to_csv(
        DATA / "model_evals.csv", index=False
    )
    pd.DataFrame(BUDGETS, columns=["scope_type", "scope", "month", "amount", "alert_pcts"]).to_csv(
        DATA / "budgets.csv", index=False
    )
    pd.DataFrame(SERVICE_PRICES, columns=SERVICE_PRICE_COLUMNS).to_csv(DATA / "service_prices.csv", index=False)
    print(f"wrote {len(requests)} request rows and {len(billing)} billing rows to {DATA}")


def focus_row(
    day: date, resource: str, cost: float, tags: dict, service: str, category: str, resource_type: str
) -> dict:
    """A subset of FOCUS columns, named as in the FOCUS spec."""
    return {
        "ChargePeriodStart": f"{day.isoformat()}T00:00:00Z",
        "ChargePeriodEnd": f"{(day + timedelta(days=1)).isoformat()}T00:00:00Z",
        "ServiceName": service,
        "ServiceCategory": category,
        "x_ResourceType": resource_type,
        "ResourceId": resource,
        "BilledCost": round(cost, 4),
        "EffectiveCost": round(cost, 4),
        "BillingCurrency": CURRENCY,
        "ChargeCategory": "Usage",
        "Tags": json.dumps(tags),
    }


if __name__ == "__main__":
    main()
