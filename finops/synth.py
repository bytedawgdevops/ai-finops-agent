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
