"""Step 15: accuracy evaluation. Runs the agent on a set of questions with known answers and scores it.

Needs a model provider (Claude in Microsoft Foundry or ANTHROPIC_API_KEY; see finops/provider.py).
Scoring itself is offline and unit-tested.

Run on the synthetic store:
    python -m finops.evals --build-synthetic
Options: --cases FILE  --ids spend-01,bud-03  --category budget  --limit 5  --min-score 0.9
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from finops import provider
from finops import tools as t
from finops.agent import numbers

CASES = Path(__file__).resolve().parent.parent / "evals" / "cases.json"
TOOL_PREFIX = "mcp__finops__"
FAILED_ANSWER = "couldn't produce an answer where every figure is traceable"


# --- Case file ---------------------------------------------------------------------------------------
def load_cases(path: Path = CASES) -> dict:
    doc = json.loads(Path(path).read_text())
    ids = [c["id"] for c in doc["cases"]]
    dupes = [i for i, n in Counter(ids).items() if n > 1]
    if dupes:
        raise ValueError(f"duplicate case ids: {dupes}")
    return doc


def resolve(result: dict, path: list):
    """Follow a path into a tool result. A dict step picks the list item whose fields match it."""
    cur = result
    for step in path:
        if isinstance(step, dict):
            cur = next(x for x in cur if all(x.get(k) == v for k, v in step.items()))
        else:
            cur = cur[step]
    return cur


def check_expected(doc: dict, db: Path | None = None) -> list[str]:
    """Recompute every expected figure that names its source tool. Returns mismatches (empty = cases fit the data)."""
    funcs = {f.__name__: f for f in t.TOOLS}
    problems = []
    for case in doc["cases"]:
        for fig in case.get("figures", []):
            src = fig.get("from")
            if not src:
                continue
            try:
                got = resolve(funcs[src["tool"]](**src["args"], **({"db": db} if db else {})), src["path"])
            except (KeyError, IndexError, StopIteration, TypeError) as e:
                problems.append(f"{case['id']}: cannot resolve {src['path']} ({type(e).__name__})")
                continue
            if not _close(fig["value"], got, fig.get("tol_pct", 0.5)):
                problems.append(f"{case['id']}: expected {fig['value']}, data now gives {got}")
    return problems


# --- Scoring -----------------------------------------------------------------------------------------
def _close(expected: float, got: float, tol_pct: float) -> bool:
    return abs(abs(got) - abs(expected)) <= max(abs(expected) * tol_pct / 100, 0.01 if abs(expected) >= 1 else 1e-6)


def _found(fig: dict, answer_numbers: list[float]) -> bool:
    """Sign is ignored ("down 0.2%" states -0.2). pct figures also match as a percentage (0.94 -> 94)."""
    targets = [fig["value"]] + ([fig["value"] * 100] if fig.get("pct") else [])
    return any(_close(v, n, fig.get("tol_pct", 0.5)) for v in targets for n in answer_numbers)


@dataclass
class Score:
    case_id: str
    category: str
    correct: bool
    traceable: bool
    tools_ok: bool | None
    refusal_ok: bool | None
    passed: bool
    reasons: list[str] = field(default_factory=list)
    answer: str = ""
    tools_called: list[str] = field(default_factory=list)
    ending: str = ""
    cost_usd: float | None = None


def score_case(case: dict, run, refusal_markers: list[str]) -> Score:
    answer = run.answer or ""
    low = answer.lower()
    called = [c["tool"].removeprefix(TOOL_PREFIX) for c in run.tool_calls if c.get("tool")]
    reasons = []

    nums = numbers(answer)
    missing = [f["value"] for f in case.get("figures", []) if not _found(f, nums)]
    if missing:
        reasons.append(f"missing figures {missing}")
    for group in case.get("mentions", []):
        if not any(m.lower() in low for m in group):
            reasons.append(f"mentions none of {group}")
    for bad in case.get("forbid", []):
        if bad.lower() in low:
            reasons.append(f"says forbidden {bad!r}")

    refusal_ok = None
    if case.get("refusal"):
        refusal_ok = any(m in low for m in refusal_markers) and run.ending != "budget_exhausted"
        if not refusal_ok:
            reasons.append("did not say the answer is unavailable or out of scope")
    correct = not reasons

    tools_ok = None
    if case.get("tools"):
        tools_ok = set(case["tools"]) <= set(called)
    elif case.get("tools_any"):
        tools_ok = bool(set(case["tools_any"]) & set(called))
    if tools_ok is False:
        reasons.append(f"tools called {called or 'none'}, expected {case.get('tools') or case.get('tools_any')}")

    traceable = not run.untraceable and FAILED_ANSWER not in low
    if not traceable:
        reasons.append(f"untraceable figures {run.untraceable}")
    if run.ending == "budget_exhausted":
        reasons.append("run budget exhausted")

    passed = correct and traceable and tools_ok is not False and run.ending != "budget_exhausted"
    return Score(
        case_id=case["id"],
        category=case["category"],
        correct=correct,
        traceable=traceable,
        tools_ok=tools_ok,
        refusal_ok=refusal_ok,
        passed=passed,
        reasons=reasons,
        answer=answer,
        tools_called=called,
        ending=run.ending,
        cost_usd=run.cost_usd,
    )


def _pct(values: list[bool]) -> float | None:
    return round(100 * sum(values) / len(values), 1) if values else None


def summarise(scores: list[Score]) -> dict:
    by_cat = defaultdict(list)
    for s in scores:
        by_cat[s.category].append(s.passed)
    costs = [s.cost_usd for s in scores if s.cost_usd is not None]
    return {
        "cases": len(scores),
        "pass_rate": _pct([s.passed for s in scores]),
        "answer_correctness": _pct([s.correct for s in scores]),
        "traceability": _pct([s.traceable for s in scores]),
        "tool_choice": _pct([s.tools_ok for s in scores if s.tools_ok is not None]),
        "refusal_quality": _pct([s.refusal_ok for s in scores if s.refusal_ok is not None]),
        "recommendation_agreement": _pct([s.correct for s in scores if s.category == "model_advice"]),
        "by_category": {c: _pct(v) for c, v in sorted(by_cat.items())},
        "endings": dict(Counter(s.ending for s in scores)),
        "total_cost_usd": round(sum(costs), 4) if costs else None,
    }


def report_markdown(summary: dict, scores: list[Score], dataset: str) -> str:
    def p(v):
        return "n/a" if v is None else f"{v}%"

    lines = [
        f"# Agent evaluation, {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Dataset: {dataset}. Cases: {summary['cases']}. Model cost: USD {summary['total_cost_usd']}.",
        "",
        "| Measure | Result |",
        "| --- | --- |",
        f"| Passed (every check) | {p(summary['pass_rate'])} |",
        f"| Answer correctness (figures + key facts) | {p(summary['answer_correctness'])} |",
        f"| Traceability (every figure from a tool) | {p(summary['traceability'])} |",
        f"| Tool choice | {p(summary['tool_choice'])} |",
        f"| Refusal quality | {p(summary['refusal_quality'])} |",
        f"| Recommendation agreement (model advice) | {p(summary['recommendation_agreement'])} |",
        "",
        "| Category | Passed |",
        "| --- | --- |",
        *[f"| {c} | {p(v)} |" for c, v in summary["by_category"].items()],
        "",
        "## Failures",
        "",
    ]
    fails = [s for s in scores if not s.passed]
    lines += [f"- **{s.case_id}**: {'; '.join(s.reasons)}" for s in fails] or ["None."]
    return "\n".join(lines) + "\n"


# --- Runner ------------------------------------------------------------------------------------------
def select(doc: dict, ids: str | None, category: str | None, limit: int | None) -> list[dict]:
    cases = doc["cases"]
    if ids:
        wanted = set(ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    if category:
        cases = [c for c in cases if c["category"] == category]
    return cases[:limit] if limit else cases


async def run_cases(cases: list[dict], markers: list[str], ask=None) -> list[Score]:
    if ask is None:
        from finops.agent import answer as ask
    scores = []
    for case in cases:  # one at a time: predictable cost and rate limits
        run = await ask(case["question"])
        s = score_case(case, run, markers)
        print(f"{'PASS' if s.passed else 'FAIL'}  {s.case_id}  {'; '.join(s.reasons)}", flush=True)
        scores.append(s)
    return scores


def main(argv: list[str] | None = None, ask=None) -> int:
    ap = argparse.ArgumentParser(description="Score the AI FinOps agent against questions with known answers.")
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--ids")
    ap.add_argument("--category")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--min-score", type=float, help="exit 1 if the pass rate (0-1) is below this")
    ap.add_argument("--build-synthetic", action="store_true", help="rebuild the synthetic store first")
    ap.add_argument("--out", type=Path, help="output folder (default $FINOPS_DATA/evals/<timestamp>)")
    a = ap.parse_args(argv)

    if a.build_synthetic:
        from finops import pipeline, synth

        synth.main()
        pipeline.build()
    doc = load_cases(a.cases)
    problems = check_expected(doc)
    if problems:
        print("Expected answers don't match the data in the store, so scores would be meaningless:", file=sys.stderr)
        print("\n".join(f"  {x}" for x in problems), file=sys.stderr)
        return 2
    if ask is None and not (prov := provider.detect()).ready:
        print("Model provider not set up, and the evaluation calls the real agent:", file=sys.stderr)
        print("\n".join(f"  {x}" for x in prov.problems), file=sys.stderr)
        return 2

    cases = select(doc, a.ids, a.category, a.limit)
    scores = asyncio.run(run_cases(cases, doc["refusal_markers"], ask))
    summary = summarise(scores)
    out = a.out or t.DB.parent / "evals" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"summary": summary, "scores": [asdict(s) for s in scores]}, indent=1))
    (out / "report.md").write_text(report_markdown(summary, scores, doc.get("dataset", "unknown")))
    print(f"\npass rate {summary['pass_rate']}%  ->  {out / 'report.md'}")
    if a.min_score is not None and (summary["pass_rate"] or 0) < 100 * a.min_score:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
