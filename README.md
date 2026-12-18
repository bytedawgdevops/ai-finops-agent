# AI FinOps Agent (read-only v1)

Follow the "AI FinOps Agent build guide" doc. Quick start:

    python -m venv .venv && source .venv/bin/activate
    pip install --require-hashes -r requirements.txt -r requirements-dev.txt
    python -m finops.synth        # step 2: synthetic data
    python -m finops.pipeline     # step 3: curated store + reconciliation
    pytest -q                     # steps 4 and 7: offline acceptance + security tests
    export ANTHROPIC_API_KEY=...  # step 6
    python -m finops.agent "What did each team spend on AI in November 2026?"
    python -m finops.digest draft 2026-11-24 2026-11-30   # step 8
    scripts/ci-local.sh           # step 11: same checks as the GitHub pipeline

## Dependencies

Edit `requirements.in` / `requirements-dev.in`, then regenerate the hash-pinned locks:

    uv pip compile requirements.in --generate-hashes --python-version 3.11 \
        --python-platform x86_64-unknown-linux-gnu -o requirements.txt
    uv pip compile requirements-dev.in --generate-hashes --python-version 3.11 \
        --python-platform x86_64-unknown-linux-gnu -o requirements-dev.txt

## CI/CD (.github/workflows)

- `pipeline.yml`: lint, tests (3.11-3.13), Bandit, pip-audit, dependency review, Gitleaks,
  actionlint + zizmor, Hadolint, image scan (Grype) and SBOM on every PR. On main: push to
  GHCR, provenance attestation, keyless cosign signature, then deploy to staging (signature
  verified, smoke test, live tests) and production (manual approval).
- `codeql.yml`: CodeQL security-extended for Python and the workflows themselves.

The synthetic rate card uses Azure OpenAI Global Standard list prices in USD (GPT-6.2 Sol,
GPT-6.1 Terra, GPT-6 Luna; checked 18 Dec 2026). Replace it with your price-sheet export for real data.

## Model and budget advice (guide step 14)

Four read-only tools answer "which model should this app use?" and "what budget should we set?":
`recommend_model`, `what_if`, `budget_status` and `budget_plan`. They read four optional inputs in
`$FINOPS_DATA`: `model_catalog.csv` (prices, context, tool API, regions, retirement, approved flag),
`app_requirements.csv` (needs and quality bar per app), `model_evals.csv` (eval pass rates per app and
model) and `budgets.csv`. The synthetic versions are illustrative: replace them with your price sheet,
approved-models list, your own eval results and your Cost Management budgets. A model is only
recommended when it has passed that app's eval; cheaper untested models are listed as needing an eval.

## Accuracy evaluation (guide step 15)

`evals/cases.json` holds 28 questions with known answers on the synthetic store. `finops/evals.py` asks
the real agent each one and scores answer correctness, traceability, tool choice, refusal quality and
model-recommendation agreement, then writes `report.md` and `results.json` under `$FINOPS_DATA/evals/`.

    export ANTHROPIC_API_KEY=...
    python -m finops.evals --build-synthetic --min-score 0.9

Before any model call it recomputes every expected figure from the store and stops if they don't
match, so a score always refers to the data it was written for. For real data, copy the case file,
keep the questions your people ask, and set each expected value by hand from a reviewed source.

## Architecture costs (guide step 16)

`ptu_vs_paygo` compares a provisioned (PTU) deployment with pay-as-you-go for an existing app or given
token volumes, including the one-year reservation and Batch savings. `rag_cost` adds up a RAG app's full
monthly cost (model tokens, embeddings, AI Search, Redis semantic cache, Log Analytics), cost per
conversation, and whether the semantic cache pays for itself. Prices come from `service_prices.csv`,
where every row records its source and a `verified` flag. The synthetic file has no verified rows and
leaves unknown prices blank: tools name unverified prices and leave missing ones out of totals.
Replace it with figures from the Azure pricing calculator or Retail Prices API for your region.
