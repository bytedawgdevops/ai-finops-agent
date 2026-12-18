#!/usr/bin/env bash
# Refresh the Microsoft FinOps toolkit open data used to scope AI spend, then review the diff in a PR.
set -euo pipefail
dest="$(dirname "$0")/../data-ref/finops-toolkit"
curl -fsSL -o "$dest/Services.csv" https://github.com/microsoft/finops-toolkit/releases/latest/download/Services.csv
sha256sum "$dest/Services.csv"
git -C "$dest" diff --stat -- Services.csv || true
