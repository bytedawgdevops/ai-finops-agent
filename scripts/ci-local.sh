#!/usr/bin/env bash
# Run the same checks as the GitHub pipeline before you push (needs requirements-dev.txt installed).
set -euo pipefail
ruff check .
ruff format --check .
pytest -q -m "not live" --cov=finops --cov-fail-under=70
bandit -q -c pyproject.toml -r finops -ll
pip-audit --strict --disable-pip -r requirements.txt -r requirements-dev.txt
actionlint
zizmor --offline --min-severity medium .github/workflows
hadolint Dockerfile
echo "All local CI checks passed."
