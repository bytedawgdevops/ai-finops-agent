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

# Illustrative prices in AUD per 1M tokens (not real prices).
RATE_CARD = [
    # model, deployment_type, in, cached, cache_write, out
    ("large-model", "standard", 3.00, 0.75, 0.00, 12.00),
    ("small-model", "standard", 0.60, 0.15, 0.00, 2.40),
    ("small-model", "provisioned", 0.00, 0.00, 0.00, 0.00),  # billed hourly instead
]
PTU_HOURLY_COST = 9.00  # illustrative AUD per hour for the provisioned deployment
PTU_CAPACITY_TOKENS_PER_HOUR = 4_000_000

# app, team, model, deployment_type, resource, req/hour, input tok, output tok, cached share, prompt repeat
APPS = [
    ("triage-assistant", "clinical-ops", "large-model", "standard", "aoai-prod/triage", 120, 6000, 400, 0.0, True),
    ("doc-summariser", "records", "small-model", "standard", "aoai-prod/summarise", 300, 3500, 600, 0.45, False),
    ("intake-classifier", "intake", "large-model", "standard", "aoai-prod/classify", 900, 450, 8, 0.10, False),
    ("search-assist", "digital", "small-model", "provisioned", "aoai-prod/search-ptu", 150, 2500, 300, 0.30, False),
]
UNTAGGED = ("aoai-dev/sandbox", 14.0)  # resource with no tags, AUD per day


def hourly_factor(ts: datetime) -> float:
    """Business-hours shape with quiet weekends."""
    base = 1.0 if 8 <= ts.hour < 18 else 0.25
    return base * (0.35 if ts.weekday() >= 5 else 1.0)


def main() -> None:
    # Seeded pseudo-random numbers for synthetic test data; not used for security.
    rng = random.Random(SEED)  # noqa: S311  # nosec B311
    DATA.mkdir(exist_ok=True)
    rate = {(m, d): (pi, pc, pw, po) for m, d, pi, pc, pw, po in RATE_CARD}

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
                        "cache_write_tokens": 0,
                        "prompt_hash_repeat_share": 0.95 if repeat else round(rng.uniform(0.0, 0.2), 2),
                        "fallback_to_shared": 0,
                        "latency_ms": int(rng.uniform(400, 2500)),
                    }
                )
                pi, pc, pw, po = rate[(model, dtype)]
                cost = ((t_in - t_cached) * pi + t_cached * pc + t_out * po) / 1e6
                daily_cost[(res, app, team, dtype)] = daily_cost.get((res, app, team, dtype), 0.0) + cost

        for (res, app, team, dtype), cost in daily_cost.items():
            if dtype == "provisioned":
                cost = PTU_HOURLY_COST * 24
            billing.append(focus_row(day, res, cost, {"app": app, "team": team}))
        billing.append(focus_row(day, UNTAGGED[0], UNTAGGED[1] * rng.uniform(0.9, 1.1), {}))

    pd.DataFrame(requests).to_csv(DATA / "llm_requests.csv", index=False)
    pd.DataFrame(billing).to_csv(DATA / "focus_billing.csv", index=False)
    pd.DataFrame(
        RATE_CARD,
        columns=[
            "model",
            "deployment_type",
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


def focus_row(day: date, resource: str, cost: float, tags: dict) -> dict:
    """A subset of FOCUS columns, named as in the FOCUS spec."""
    return {
        "ChargePeriodStart": f"{day.isoformat()}T00:00:00Z",
        "ChargePeriodEnd": f"{(day + timedelta(days=1)).isoformat()}T00:00:00Z",
        "ServiceName": "Azure OpenAI",
        "ResourceId": resource,
        "BilledCost": round(cost, 4),
        "EffectiveCost": round(cost, 4),
        "BillingCurrency": "AUD",
        "ChargeCategory": "Usage",
        "Tags": json.dumps(tags),
    }


if __name__ == "__main__":
    main()
