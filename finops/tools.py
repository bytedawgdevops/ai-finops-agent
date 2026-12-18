"""Step 4: deterministic, read-only tools. The LLM calls these; it never computes figures itself."""

from __future__ import annotations

import math
import os
import re
import statistics as st
from datetime import date, timedelta
from pathlib import Path

import duckdb

DB = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data")) / "finops.duckdb"
GROUPS = {"team", "application", "model", "deployment_type", "resource_id"}
UTIL_TARGET = 0.75  # FinOps Foundation example target for dedicated capacity peak


def _con(db: Path | None = None):
    return duckdb.connect(str(db or DB), read_only=True)


def _envelope(con, start, end, data, status="ok", note=None) -> dict:
    as_of = con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    if end and date.fromisoformat(str(end)) > as_of:
        status, note = "stale", f"billing data only runs to {as_of}"
    dq = (
        con.execute(
            "SELECT COUNT(*) FROM data_quality WHERE status <> 'ok' AND charge_date BETWEEN ? AND ?", [start, end]
        ).fetchone()[0]
        if start and end
        else 0
    )
    if dq and status == "ok":
        status, note = "partial", f"{dq} day(s) in the window are unreconciled"
    out = {"status": status, "data_as_of": str(as_of), "query_window": [str(start), str(end)], "data": data}
    if note:
        out["note"] = note
    return out


def _currency(con) -> str:
    """Billing currency from the data (FOCUS BillingCurrency), never assumed."""
    return con.execute("SELECT currency FROM meta").fetchone()[0] or "unknown"


def _error(reason: str) -> dict:
    return {"status": "error", "reason": reason, "data": None}


def get_spend(start: str, end: str, group_by: str = "team", db: Path | None = None) -> dict:
    """Effective cost by one dimension, with Unallocated kept as its own row."""
    if group_by not in {"team", "application", "resource_id"}:
        return _error(f"group_by must be team, application or resource_id, not {group_by!r}")
    con = _con(db)
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    sql = f"SELECT {group_by}, SUM(effective_cost) FROM fact_ai_cost WHERE charge_date BETWEEN ? AND ? GROUP BY 1"  # noqa: S608  # nosec B608
    rows = con.execute(sql + " ORDER BY 2 DESC", [start, end]).fetchall()
    total = sum(r[1] for r in rows)
    data = {
        "currency": _currency(con),
        "total": round(total, 2),
        "rows": [
            {"dimension": d, "cost": round(c, 2), "share_pct": round(100 * c / total, 1) if total else None}
            for d, c in rows
        ],
    }
    return _envelope(con, start, end, data)


def get_usage(
    start: str, end: str, group_by: str = "application", metric: str = "input_tokens", db: Path | None = None
) -> dict:
    metrics = {"input_tokens", "output_tokens", "cached_input_tokens", "requests"}
    if group_by not in GROUPS or metric not in metrics:
        return _error(f"group_by must be one of {sorted(GROUPS)}, metric one of {sorted(metrics)}")
    con = _con(db)
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    sql = f"SELECT {group_by}, SUM({metric}) FROM fact_llm_request WHERE CAST(ts AS DATE) BETWEEN ? AND ?"  # noqa: S608  # nosec B608
    rows = con.execute(sql + " GROUP BY 1 ORDER BY 2 DESC", [start, end]).fetchall()
    return _envelope(con, start, end, {"metric": metric, "rows": [{"dimension": d, "value": int(v)} for d, v in rows]})


def unit_cost(application: str, metric: str, start: str, end: str, db: Path | None = None) -> dict:
    """cost_per_request, cost_per_1k_tokens or tokens_per_request, with the prior period of equal length."""
    if metric not in {"cost_per_request", "cost_per_1k_tokens", "tokens_per_request"}:
        return _error(f"unknown metric {metric!r}")
    con = _con(db)
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    span = (e - s).days + 1
    periods = {"current": (s, e), "prior": (s - timedelta(days=span), s - timedelta(days=1))}
    out = {}
    for name, (ps, pe) in periods.items():
        cost = con.execute(
            "SELECT COALESCE(SUM(effective_cost),0) FROM fact_ai_cost "
            "WHERE application=? AND charge_date BETWEEN ? AND ?",
            [application, ps, pe],
        ).fetchone()[0]
        req, tok = con.execute(
            "SELECT COALESCE(SUM(requests),0), COALESCE(SUM(input_tokens+output_tokens),0) "
            "FROM fact_llm_request WHERE application=? AND CAST(ts AS DATE) BETWEEN ? AND ?",
            [application, ps, pe],
        ).fetchone()
        num, den = {
            "cost_per_request": (cost, req),
            "cost_per_1k_tokens": (cost * 1000, tok),
            "tokens_per_request": (tok, req),
        }[metric]
        out[name] = {
            "window": [str(ps), str(pe)],
            "numerator": round(num, 4),
            "denominator": int(den),
            "value": round(num / den, 6) if den else None,
            "label": None if den else "no activity",
        }
    cur, pri = out["current"]["value"], out["prior"]["value"]
    out["change_pct"] = round(100 * (cur - pri) / pri, 1) if cur is not None and pri else None
    out["metric"], out["application"] = metric, application
    return _envelope(con, start, end, out)


def daily_spend(start: str, end: str, group_by: str = "team", db: Path | None = None) -> dict:
    """Effective cost per day, split by team, application or resource_id (for trend charts)."""
    if group_by not in {"team", "application", "resource_id"}:
        return _error("group_by must be team, application or resource_id")
    con = _con(db)
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    sql = f"SELECT charge_date, {group_by}, SUM(effective_cost) FROM fact_ai_cost WHERE charge_date BETWEEN ? AND ?"  # noqa: S608  # nosec B608
    rows = con.execute(sql + " GROUP BY 1, 2 ORDER BY 1, 2", [start, end]).fetchall()
    data = {
        "currency": _currency(con),
        "group_by": group_by,
        "rows": [{"date": str(d), "dimension": g, "cost": round(c, 2)} for d, g, c in rows],
    }
    return _envelope(con, start, end, data)


def detect_anomalies(
    start: str,
    end: str,
    group_by: str = "application",
    weeks: int = 8,
    threshold: float = 4.0,
    min_cost: float = 25.0,
    db: Path | None = None,
) -> dict:
    """Robust z-score (median/MAD) against the same weekday over the trailing `weeks`."""
    if group_by not in {"team", "application", "resource_id"}:
        return _error("group_by must be team, application or resource_id")
    con = _con(db)
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    sql = f"SELECT {group_by}, charge_date, SUM(effective_cost) FROM fact_ai_cost GROUP BY 1, 2"  # noqa: S608  # nosec B608
    daily = con.execute(sql).fetchall()
    series: dict[str, dict[date, float]] = {}
    for g, d, c in daily:
        series.setdefault(g, {})[d] = c
    found = []
    d = date.fromisoformat(start)
    while d <= date.fromisoformat(end):
        for g, s in series.items():
            x = s.get(d)
            hist = [s[d - timedelta(weeks=w)] for w in range(1, weeks + 1) if d - timedelta(weeks=w) in s]
            if x is None or len(hist) < 4 or x < min_cost:
                continue
            med = st.median(hist)
            mad = st.median([abs(h - med) for h in hist])
            scale = max(1.4826 * mad, 0.05 * med, 1e-9)
            z = (x - med) / scale
            if z > threshold:
                found.append(
                    {
                        "dimension": g,
                        "date": str(d),
                        "actual": round(x, 2),
                        "expected": round(med, 2),
                        "robust_z": round(z, 1),
                        "history_points": len(hist),
                        "top_driver": _driver(con, group_by, g, d, weeks),
                    }
                )
        d += timedelta(days=1)
    return _envelope(
        con,
        start,
        end,
        {"anomalies": found, "method": f"robust z > {threshold}, same weekday, {weeks} weeks, min cost {min_cost}"},
    )


def _driver(con, group_by, g, d, weeks):
    if group_by not in GROUPS:
        return None
    q = "SELECT SUM(requests), SUM(input_tokens+output_tokens) FROM fact_llm_request"
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    q += f" WHERE {group_by}=? AND CAST(ts AS DATE)=?"  # noqa: S608
    req, tok = con.execute(q, [g, d]).fetchone()
    base = [con.execute(q, [g, d - timedelta(weeks=w)]).fetchone() for w in range(1, weeks + 1)]
    base = [b for b in base if b[0]]
    if not req or not base:
        return "no usage data (possible price or non-token charge change)"
    b_req = st.median(b[0] for b in base)
    b_tpr = st.median(b[1] / b[0] for b in base)
    req_ratio, tpr_ratio = req / b_req, (tok / req) / b_tpr
    return f"request volume x{req_ratio:.1f}" if req_ratio >= tpr_ratio else f"tokens per request x{tpr_ratio:.1f}"


def capacity_check(resource_id: str, start: str, end: str, db: Path | None = None) -> dict:
    con = _con(db)
    cap = con.execute("SELECT capacity_tokens_per_hour FROM dim_capacity WHERE resource_id=?", [resource_id]).fetchone()
    if not cap:
        return _error(f"no provisioned capacity recorded for {resource_id}")
    peak, fb, req = con.execute(
        """
        SELECT MAX(tok), SUM(fb), SUM(req) FROM (
          SELECT date_trunc('hour', ts) h, SUM(input_tokens - cached_input_tokens + output_tokens) tok,
                 SUM(fallback_to_shared) fb, SUM(requests) req
          FROM fact_llm_request WHERE resource_id=? AND CAST(ts AS DATE) BETWEEN ? AND ? GROUP BY 1)""",
        [resource_id, start, end],
    ).fetchone()
    util = peak / cap[0] if peak else 0.0
    fb_share = fb / req if req else None
    if util < UTIL_TARGET * 0.6 and (fb_share or 0) == 0:
        rec = "oversized: consider reducing provisioned capacity toward the ~75% peak target"
    elif util >= 0.95 or (fb_share or 0) > 0.05:
        rec = "undersized or spiky: review capacity or spillover settings"
    else:
        rec = "within range"
    return _envelope(
        con,
        start,
        end,
        {
            "resource_id": resource_id,
            "peak_utilization": round(util, 3),
            "target_peak_utilization": UTIL_TARGET,
            "fallback_share": round(fb_share, 4) if fb_share is not None else None,
            "recommendation": rec,
            "note": "peak = busiest hour's uncached tokens / capacity tokens per hour",
        },
    )


def scan_optimizations(start: str, end: str, db: Path | None = None) -> dict:
    """Rule-based optimization scan. Savings are estimates for the window, scaled to 30 days."""
    con = _con(db)
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    rows = con.execute(
        """
        SELECT q.application, q.model, q.deployment_type, SUM(q.requests), SUM(q.input_tokens),
               SUM(q.output_tokens), SUM(q.cached_input_tokens), AVG(q.prompt_hash_repeat_share),
               ANY_VALUE(r.price_input_per_1m), ANY_VALUE(r.price_cached_per_1m), ANY_VALUE(r.price_output_per_1m)
        FROM fact_llm_request q JOIN dim_rate_card r USING (model, deployment_type)
        WHERE CAST(q.ts AS DATE) BETWEEN ? AND ? GROUP BY 1, 2, 3""",
        [start, end],
    ).fetchall()
    # Right-sizing target: the cheapest small-tier standard model in the rate card.
    small = con.execute(
        "SELECT model, price_input_per_1m, price_output_per_1m FROM dim_rate_card "
        "WHERE tier='small' AND deployment_type='standard' ORDER BY price_input_per_1m LIMIT 1"
    ).fetchone()
    tiers = dict(con.execute("SELECT model, ANY_VALUE(tier) FROM dim_rate_card GROUP BY 1").fetchall())
    per_month = 30 / days
    recs = []
    for app, model, dtype, req, tin, tout, tc, repeat, pin, pc, pout in rows:
        if dtype == "provisioned":
            continue  # handled by capacity_check
        if repeat > 0.5 and tc / tin < 0.2:
            cacheable = tin * repeat - tc
            recs.append(
                {
                    "application": app,
                    "lever": "prompt caching",
                    "evidence": f"{repeat:.0%} of prompts share a prefix; cached share is {tc / tin:.0%}",
                    "est_monthly_saving": round(cacheable * (pin - pc) / 1e6 * per_month, 2),
                    "quality_risk": "none expected (same prompt, same output); saving is before cache-write charges",
                    "confidence": "medium",
                }
            )
        if small and tiers.get(model) == "large" and tout / req <= 20 and tin / req <= 1000:
            now = ((tin - tc) * pin + tc * pc + tout * pout) / 1e6
            alt = (tin * small[1] + tout * small[2]) / 1e6
            recs.append(
                {
                    "application": app,
                    "lever": "model right-sizing",
                    "evidence": f"avg {tin / req:.0f} input / {tout / req:.0f} output tokens per request "
                    f"on {model}, a large-tier model (short, structured task); compare {small[0]}",
                    "est_monthly_saving": round((now - alt) * per_month, 2),
                    "quality_risk": "run an accuracy evaluation on the smaller model before switching",
                    "confidence": "medium",
                }
            )
        if tin / req > 4000 and tin / max(tout, 1) > 10:
            recs.append(
                {
                    "application": app,
                    "lever": "token reduction",
                    "evidence": f"avg {tin / req:.0f} input tokens per request, {tin / max(tout, 1):.0f}x the output",
                    "est_monthly_saving": None,
                    "quality_risk": "trimming context can drop needed facts; test answers before rollout",
                    "confidence": "low (saving depends on how much context can be cut)",
                }
            )
    recs.sort(key=lambda r: r["est_monthly_saving"] or 0, reverse=True)
    return _envelope(con, start, end, {"currency": _currency(con), "recommendations": recs})


def forecast(
    application: str,
    horizon_months: int = 3,
    saving_pct: float = 0.0,
    price_change_pct: float = 0.0,
    as_of: str | None = None,
    db: Path | None = None,
) -> dict:
    """cost_m = V * T * P * (1 - s) + C_infra, from the trailing 28 days. Band = +/- 2 sd of daily cost x sqrt(30)."""
    con = _con(db)
    end = date.fromisoformat(as_of) if as_of else con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    start = end - timedelta(days=27)
    daily = [
        r[0]
        for r in con.execute(
            "SELECT SUM(effective_cost) FROM fact_ai_cost WHERE application=? "
            "AND charge_date BETWEEN ? AND ? GROUP BY charge_date",
            [application, start, end],
        ).fetchall()
    ]
    if not daily:
        return _error(f"no cost history for {application}")
    mean, sd = st.mean(daily), (st.stdev(daily) if len(daily) > 1 else 0.0)
    month = mean * 30.4 * (1 + price_change_pct / 100) * (1 - saving_pct / 100)
    band = 2 * sd * (30.4**0.5)
    points = [
        {
            "month_offset": m,
            "cost": round(month, 2),
            "low": round(max(month - band, 0), 2),
            "high": round(month + band, 2),
        }
        for m in range(1, horizon_months + 1)
    ]
    return _envelope(
        con,
        str(start),
        str(end),
        {
            "application": application,
            "currency": _currency(con),
            "points": points,
            "assumptions": {
                "baseline_daily_cost": round(mean, 2),
                "saving_pct": saving_pct,
                "price_change_pct": price_change_pct,
                "note": "flat volume; add growth and component inventory (step 9) for real forecasts",
            },
        },
    )


# --- Model and budget advice (guide step 14) -------------------------------------------------------
# Proposed settings: change them to match your organisation's policy.
PRICE_MAX_AGE_DAYS = 30  # catalog prices older than this make results "stale"
RETIRE_WINDOW_DAYS = 90  # never recommend a model retiring within this many days
CACHE_WRITE_SHARE = 0.03  # share of input written to the cache when a what-if turns caching on
P90_Z = 1.2816  # one-sided 90% normal quantile; assumes independent days
BUDGET_SCOPES = {"total", "team", "application"}
MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _window(con, start, end):
    """The given window, or the last 30 days of billing data."""
    if start and end:
        return date.fromisoformat(start), date.fromisoformat(end)
    e = con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    return e - timedelta(days=29), e


def _catalog(con) -> dict:
    cols = [
        "model",
        "tier",
        "pi",
        "pc",
        "pw",
        "po",
        "context_window",
        "tools_api",
        "regions",
        "retirement_date",
        "approved",
        "price_as_of",
    ]
    rows = con.execute(
        "SELECT model, tier, price_input_per_1m, price_cached_per_1m, price_cache_write_per_1m, "
        "price_output_per_1m, context_window, tools_api, regions, retirement_date, approved, price_as_of "
        "FROM dim_model_catalog"
    ).fetchall()
    return {r[0]: dict(zip(cols, r, strict=True)) for r in rows}


def _cost(m: dict, tin, tc, tw, tout) -> float:
    """Same formula as the pipeline's reconciliation: uncached input, cached input, cache writes, output."""
    return ((tin - tc - tw) * m["pi"] + tc * m["pc"] + tw * m["pw"] + tout * m["po"]) / 1e6


def _mix(con, application, s, e):
    """The app's token mix in the window, or None if it had no requests."""
    row = con.execute(
        "SELECT ANY_VALUE(model), ANY_VALUE(deployment_type), SUM(requests), SUM(input_tokens), "
        "SUM(cached_input_tokens), SUM(cache_write_tokens), SUM(output_tokens) "
        "FROM fact_llm_request WHERE application=? AND CAST(ts AS DATE) BETWEEN ? AND ?",
        [application, s, e],
    ).fetchone()
    return None if not row[2] else row


def _latest_eval(con, application, model):
    return con.execute(
        "SELECT pass_rate, eval_set, cases, eval_date FROM dim_model_eval WHERE application=? AND model=? "
        "ORDER BY eval_date DESC LIMIT 1",
        [application, model],
    ).fetchone()


def _price_check(out: dict, catalog: dict, today: date) -> dict:
    oldest = min(m["price_as_of"] for m in catalog.values())
    if (today - oldest).days > PRICE_MAX_AGE_DAYS:
        out["status"] = "stale"
        out["note"] = f"model prices are from {oldest}, older than {PRICE_MAX_AGE_DAYS} days: refresh the catalog"
    return out


def _exclusions(m: dict, req, region, today: date) -> list[str]:
    reasons = []
    if not m["approved"]:
        reasons.append("not on the approved-models list")
    if m["retirement_date"] and (m["retirement_date"] - today).days <= RETIRE_WINDOW_DAYS:
        reasons.append(f"retires {m['retirement_date']}")
    if region and region not in (m["regions"] or "").split(";"):
        reasons.append(f"not available in {region}")
    if req:
        needs_tools, api, min_ctx = req
        if m["context_window"] < min_ctx:
            reasons.append(f"context window {m['context_window']} < {min_ctx} needed")
        if needs_tools and m["tools_api"] == "responses_only" and api != "responses":
            reasons.append("tool calling needs the Responses API; this app uses Chat Completions")
    return reasons


def recommend_model(
    application: str,
    start: str | None = None,
    end: str | None = None,
    region: str | None = None,
    today: str | None = None,
    db: Path | None = None,
) -> dict:
    """Cheapest approved model that meets the app's needs and passes its quality bar, priced on the
    app's real token mix. Never recommends a model without an eval result for that app."""
    con = _con(db)
    catalog = _catalog(con)
    if not catalog:
        return _error("no model catalog loaded (model_catalog.csv)")
    req_row = con.execute(
        "SELECT needs_tools, api, min_context_tokens, quality_bar FROM dim_app_requirements WHERE application=?",
        [application],
    ).fetchone()
    if not req_row:
        return _error(f"no requirements recorded for {application} (app_requirements.csv)")
    s, e = _window(con, start, end)
    mix = _mix(con, application, s, e)
    if not mix:
        return _error(f"no usage for {application} between {s} and {e}")
    model, dtype, _req, tin, tc, tw, tout = mix
    today_d = date.fromisoformat(today) if today else date.today()
    per_month = 30 / ((e - s).days + 1)
    bar = req_row[3]
    if dtype == "provisioned":
        data = {
            "application": application,
            "status": "not_applicable",
            "reason": "runs on provisioned capacity billed hourly; use capacity_check to size it",
        }
        return _price_check(_envelope(con, str(s), str(e), data), catalog, today_d)
    if model not in catalog:
        return _error(f"current model {model} is not in the model catalog")

    current_cost = _cost(catalog[model], tin, tc, tw, tout) * per_month
    cur_eval = _latest_eval(con, application, model)
    candidates, excluded = [], []
    for name, m in catalog.items():
        reasons = _exclusions(m, req_row[:3], region, today_d)
        if reasons:
            excluded.append({"model": name, "reasons": reasons})
            continue
        ev = _latest_eval(con, application, name)
        candidates.append(
            {
                "model": name,
                "monthly_cost": round(_cost(m, tin, tc, tw, tout) * per_month, 2),
                "pass_rate": ev[0] if ev else None,
                "meets_quality_bar": (ev[0] >= bar) if ev else None,
                "eval": f"{ev[1]}, {ev[2]} cases, {ev[3]}" if ev else "no eval for this app",
            }
        )
    candidates.sort(key=lambda c: c["monthly_cost"])
    current_ok = cur_eval is not None and cur_eval[0] >= bar
    passing = [c for c in candidates if c["meets_quality_bar"]]
    cheaper_pass = [c for c in passing if c["monthly_cost"] < current_cost and c["model"] != model]
    best = cheaper_pass[0] if cheaper_pass else None
    if not current_ok and passing and not best:
        best = passing[0]  # quality first: the cheapest model that passes, even if it costs more
    limit = best["monthly_cost"] if best else current_cost
    untested = [c["model"] for c in candidates if c["pass_rate"] is None and c["monthly_cost"] < limit]

    if best and best["monthly_cost"] < current_cost:
        status, next_step = "recommended", f"canary {best['model']} on a share of traffic, then switch"
    elif best:
        status, next_step = "upgrade_for_quality", f"current model is below the {bar:.0%} bar; move to {best['model']}"
    elif untested:
        status, next_step = "candidate_needs_eval", f"run the {application} eval set on: {', '.join(untested)}"
    else:
        status, next_step = "keep_current", "no cheaper model passes the quality bar"

    data = {
        "application": application,
        "currency": _currency(con),
        "status": status,
        "current": {
            "model": model,
            "monthly_cost": round(current_cost, 2),
            "pass_rate": cur_eval[0] if cur_eval else None,
        },
        "quality_bar": bar,
        "recommendation": (
            {**best, "est_monthly_saving": round(current_cost - best["monthly_cost"], 2)} if best else None
        ),
        "needs_eval": untested,
        "candidates": candidates,
        "excluded": excluded,
        "next_step": next_step,
        "assumptions": "same token mix and cached share as the window, scaled to 30 days; catalog list prices",
    }
    return _price_check(_envelope(con, str(s), str(e), data), catalog, today_d)


def what_if(
    application: str,
    model: str | None = None,
    cache_rate: float | None = None,
    volume_change_pct: float = 0.0,
    start: str | None = None,
    end: str | None = None,
    today: str | None = None,
    db: Path | None = None,
) -> dict:
    """Monthly cost of one app now vs a scenario: another model, a cached share of input, a volume change."""
    if cache_rate is not None and not 0 <= cache_rate <= 0.95:
        return _error("cache_rate is the cached share of input tokens, between 0 and 0.95")
    if volume_change_pct <= -100:
        return _error("volume_change_pct must be greater than -100")
    con = _con(db)
    catalog = _catalog(con)
    if not catalog:
        return _error("no model catalog loaded (model_catalog.csv)")
    s, e = _window(con, start, end)
    mix = _mix(con, application, s, e)
    if not mix:
        return _error(f"no usage for {application} between {s} and {e}")
    cur_model, dtype, _req, tin, tc, tw, tout = mix
    if dtype == "provisioned":
        return _error(f"{application} runs on provisioned capacity billed hourly; use capacity_check")
    new_model = model or cur_model
    for mdl in {cur_model, new_model}:
        if mdl not in catalog:
            return _error(f"model {mdl} is not in the model catalog")
    today_d = date.fromisoformat(today) if today else date.today()
    per_month = 30 / ((e - s).days + 1)
    f = 1 + volume_change_pct / 100
    n_in, n_out = tin * f, tout * f
    if cache_rate is None:
        n_c, n_w = tc * f, tw * f
    else:
        n_c, n_w = n_in * cache_rate, (n_in * CACHE_WRITE_SHARE if cache_rate > 0 else 0)
    now = _cost(catalog[cur_model], tin, tc, tw, tout) * per_month
    then = _cost(catalog[new_model], n_in, n_c, n_w, n_out) * per_month
    warnings = _exclusions(catalog[new_model], None, None, today_d)
    bar = con.execute("SELECT quality_bar FROM dim_app_requirements WHERE application=?", [application]).fetchone()
    ev = _latest_eval(con, application, new_model)
    if new_model != cur_model and not ev:
        warnings.append(f"no eval result for {new_model} on {application}")
    elif new_model != cur_model and bar and ev[0] < bar[0]:
        warnings.append(f"{new_model} scored {ev[0]:.0%}, below the {bar[0]:.0%} quality bar")
    data = {
        "application": application,
        "currency": _currency(con),
        "current": {"model": cur_model, "cached_share": round(tc / tin, 3), "monthly_cost": round(now, 2)},
        "scenario": {
            "model": new_model,
            "cached_share": round(n_c / n_in, 3),
            "volume_change_pct": volume_change_pct,
            "monthly_cost": round(then, 2),
        },
        "change": round(then - now, 2),
        "change_pct": round(100 * (then - now) / now, 1) if now else None,
        "warnings": warnings,
        "assumptions": f"token mix from the window scaled to 30 days; turning caching on adds cache writes "
        f"of {CACHE_WRITE_SHARE:.0%} of input",
    }
    return _price_check(_envelope(con, str(s), str(e), data), catalog, today_d)


def _scope_filter(scope_type: str) -> str:
    # Column names come only from BUDGET_SCOPES, checked by the callers.
    return "" if scope_type == "total" else f" AND {scope_type} = ?"


def _scope_daily(con, scope_type, scope, s, e) -> dict:
    params = [s, e] + ([] if scope_type == "total" else [scope])
    sql = "SELECT charge_date, SUM(effective_cost) FROM fact_ai_cost WHERE charge_date BETWEEN ? AND ?"
    sql += _scope_filter(scope_type) + " GROUP BY 1"
    return dict(con.execute(sql, params).fetchall())


def _month_bounds(month: str):
    y, m = int(month[:4]), int(month[5:])
    first = date(y, m, 1)
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return first, nxt - timedelta(days=1)


def budget_status(scope_type: str, scope: str, month: str, as_of: str | None = None, db: Path | None = None) -> dict:
    """Actual spend vs budget for a month, with alert thresholds crossed and a month-end projection."""
    if scope_type not in BUDGET_SCOPES:
        return _error(f"scope_type must be one of {sorted(BUDGET_SCOPES)}")
    if not MONTH.match(month):
        return _error("month must be YYYY-MM")
    con = _con(db)
    if scope_type == "total":
        row = con.execute(
            "SELECT SUM(amount), ANY_VALUE(alert_pcts) FROM dim_budget WHERE scope_type='team' AND month=?", [month]
        ).fetchone()
    else:
        row = con.execute(
            "SELECT SUM(amount), ANY_VALUE(alert_pcts) FROM dim_budget WHERE scope_type=? AND scope=? AND month=?",
            [scope_type, scope, month],
        ).fetchone()
    if not row or row[0] is None:
        return _error(f"no budget recorded for {scope_type} {scope} in {month} (budgets.csv)")
    budget, alerts = row[0], [int(a) for a in (row[1] or "80;100").split(";")]
    first, last = _month_bounds(month)
    billing_as_of = con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    through = min(last, billing_as_of, date.fromisoformat(as_of) if as_of else last)
    if through < first:
        data = {"scope": scope, "month": month, "budget": round(budget, 2), "actual": 0.0}
        return _envelope(con, str(first), str(first), data, status="partial", note="no billing data for this month yet")
    daily = _scope_daily(con, scope_type, scope, first, through)
    days_elapsed, days_in_month = (through - first).days + 1, (last - first).days + 1
    cum, crossed, d = 0.0, {}, first
    while d <= through:
        cum += daily.get(d, 0.0)
        for a in alerts:
            if a not in crossed and cum >= budget * a / 100:
                crossed[a] = str(d)
        d += timedelta(days=1)
    actual = cum
    complete = through == last
    run_rate = actual / days_elapsed
    projected = actual if complete else run_rate * days_in_month
    overrun_date = None
    if not complete and projected > budget and run_rate > 0 and 100 not in crossed:
        overrun_date = str(first + timedelta(days=math.ceil(budget / run_rate) - 1))
    pct = 100 * actual / budget if budget else None
    state = "over" if actual > budget else ("warning" if pct and pct >= min(alerts) else "ok")
    data = {
        "scope_type": scope_type,
        "scope": scope,
        "month": month,
        "currency": _currency(con),
        "budget": round(budget, 2),
        "actual": round(actual, 2),
        "used_pct": round(pct, 1) if pct is not None else None,
        "state": state,
        "alerts_crossed": [{"threshold_pct": a, "date": dt} for a, dt in sorted(crossed.items())],
        "month_complete": complete,
        "projected_month_end": round(projected, 2),
        "projected_overrun_date": overrun_date,
        "method": "projection = month-to-date spend / days elapsed x days in month",
    }
    return _envelope(con, str(first), str(through), data)


def budget_plan(
    scope_type: str,
    scope: str,
    month: str,
    growth_pct: float = 0.0,
    planned_saving_monthly: float = 0.0,
    apply_recommendations: bool = False,
    as_of: str | None = None,
    db: Path | None = None,
) -> dict:
    """Suggested budget for a month: trailing 28-day run rate, adjusted for growth and planned savings,
    with a P50 and P90. The suggested budget is the P90 (proposed rule)."""
    if scope_type not in BUDGET_SCOPES:
        return _error(f"scope_type must be one of {sorted(BUDGET_SCOPES)}")
    if not MONTH.match(month):
        return _error("month must be YYYY-MM")
    con = _con(db)
    end = date.fromisoformat(as_of) if as_of else con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    start = end - timedelta(days=27)
    daily = _scope_daily(con, scope_type, scope, start, end)
    if not daily:
        return _error(f"no cost history for {scope_type} {scope}")
    series = [daily.get(start + timedelta(days=i), 0.0) for i in range(28)]
    mean, sd = st.mean(series), st.stdev(series)
    first, last = _month_bounds(month)
    days = (last - first).days + 1

    rec_savings = []
    if apply_recommendations:
        params = [] if scope_type == "total" else [scope]
        sql = "SELECT DISTINCT application FROM fact_ai_cost WHERE application <> 'Unallocated'"
        sql += _scope_filter(scope_type)
        for (app,) in con.execute(sql, params).fetchall():
            r = recommend_model(app, today=str(end), db=db)
            rec = (r.get("data") or {}).get("recommendation")
            if r["status"] != "error" and r["data"]["status"] == "recommended":
                rec_savings.append({"application": app, "model": rec["model"], "saving": rec["est_monthly_saving"]})
    saving = planned_saving_monthly + sum(x["saving"] for x in rec_savings)
    p50 = max(mean * days * (1 + growth_pct / 100) - saving, 0.0)
    p90 = p50 + P90_Z * sd * days**0.5
    if scope_type == "total":
        cur_sql, params = "SELECT SUM(amount) FROM dim_budget WHERE month=? AND scope_type='team'", [month]
    else:
        cur_sql = "SELECT SUM(amount) FROM dim_budget WHERE month=? AND scope_type=? AND scope=?"
        params = [month, scope_type, scope]
    cur = con.execute(cur_sql, params).fetchone()[0]
    data = {
        "scope_type": scope_type,
        "scope": scope,
        "month": month,
        "currency": _currency(con),
        "baseline_daily_cost": round(mean, 2),
        "p50": round(p50, 2),
        "p90": round(p90, 2),
        "suggested_budget": round(p90, 2),
        "current_budget": round(cur, 2) if cur is not None else None,
        "savings_applied": round(saving, 2),
        "recommendations_applied": rec_savings,
        "assumptions": {
            "history": f"28 days to {end}",
            "growth_pct": growth_pct,
            "planned_saving_monthly": planned_saving_monthly,
            "rule": "suggested budget = P90; P90 = P50 + 1.28 x daily sd x sqrt(days), independent days",
        },
    }
    return _envelope(con, str(start), str(end), data)


TOOLS = [
    get_spend,
    get_usage,
    daily_spend,
    unit_cost,
    detect_anomalies,
    capacity_check,
    scan_optimizations,
    forecast,
    recommend_model,
    what_if,
    budget_status,
    budget_plan,
]
