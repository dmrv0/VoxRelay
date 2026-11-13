#!/usr/bin/env bash
# The one-command gate run by `docker compose run --rm tests`: lint, format, types, tests, and
# the 100% coverage gate for security-critical modules. Stops at the first failing step.
# Extra arguments go to the test step (e.g. a subset of tests); the coverage gate only makes
# sense for a full run, so it is skipped when arguments are given.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ruff check .
ruff format --check .
mypy
pytest "$@"
if [ "$#" -eq 0 ]; then
    python scripts/check_coverage.py
else
    echo "coverage gate skipped (subset run)" >&2
fi
