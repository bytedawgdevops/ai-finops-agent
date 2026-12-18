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
