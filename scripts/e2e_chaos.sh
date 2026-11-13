#!/usr/bin/env bash
# Opt-in chaos run: four workers against the real crm-mock with CHAOS=1 (about 1-2 minutes).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." && docker compose run --rm tests pytest -m e2e_chaos --no-cov "$@"
