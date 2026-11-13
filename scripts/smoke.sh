#!/usr/bin/env bash
# Smoke test from nothing: `down -v`, `up --build -d` with fake speech and LLM, wait until every
# job is terminal, check the outcome.
#
#   scripts/smoke.sh -p voxrelay-smoke [--keep]
#
# Pass: demo has one job per sample recording (7), all done but the truncated one (call_005),
# which failed at transcribe with permanent:audio_truncated, and acme has 3 done jobs. --keep leaves the stack up after a pass.
# Needs the default project's crm-mock and api stopped (`docker compose stop crm-mock api`,
# data stays), see scripts/drill-common.sh for every safety rule. No real provider is called.
set -euo pipefail
# shellcheck source=scripts/drill-common.sh
source "$(dirname "${BASH_SOURCE[0]}")/drill-common.sh"

usage() {
    printf 'usage: scripts/smoke.sh -p voxrelay-NAME [--keep]\n' >&2
    exit 2
}

KEEP=0
parse_args "$@"
for arg in ${REST[@]+"${REST[@]}"}; do
    if [ "$arg" = "--keep" ]; then
        KEEP=1
    else
        usage
    fi
done
check_project
preflight
prepare

start_stack fake fake 1
wait_terminal
say "status: $(status_summary)"
say "failed: $(failed_rows)"
acme_done=$(psql_q "SELECT count(*) FROM jobs WHERE tenant_id = 'acme' AND state = 'done'")
say "acme done jobs: $acme_done"

[ "$(job_count done)" = "$((EXPECTED_JOBS - 1))" ] || fail "expected $((EXPECTED_JOBS - 1)) done demo jobs"
[ "$(failed_rows)" = "$FAILED_OUTCOME" ] ||
    fail "expected exactly $TRUNCATED_ID to fail at transcribe with permanent:audio_truncated"
[ "$acme_done" = "$ACME_JOBS" ] || fail "expected $ACME_JOBS done acme jobs"
pass "smoke: $EXPECTED_JOBS jobs terminal, $((EXPECTED_JOBS - 1)) done, $TRUNCATED_ID audio_truncated, acme $ACME_JOBS done"
if [ "$KEEP" -eq 0 ]; then
    teardown
else
    say "kept: docker compose -p $PROJECT down -v removes it"
fi
