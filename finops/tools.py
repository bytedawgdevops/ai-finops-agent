"""Step 4: deterministic, read-only tools. The LLM calls these; it never computes figures itself."""

from __future__ import annotations

import os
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


TOOLS = [get_spend, get_usage, daily_spend, unit_cost, detect_anomalies, capacity_check, scan_optimizations, forecast]
