#!/usr/bin/env bash
# Compose-level drills on a throw-away project, fake speech recognition, no real provider:
#
#   scripts/drills.sh -p voxrelay-drill [kill|broken-key|scale|rerun|all]     (default: all)
#
#   kill        two workers; SIGKILL the container that holds a job at crm_sync; the job must be
#               reclaimed (lease_lost/lease_expired naming the killed worker) and finish `done`,
#               with no duplicate call_id in the CRM.
#   broken-key  STT_PROVIDER=groq with an empty key: every job but the truncated sample fails
#               permanent:auth and that one (call_005) fails permanent:audio_truncated;
#               then a fake-STT worker and `reprocess --all-failed` finish them.
#   scale       four workers against the chaotic CRM: every job terminal, no duplicate call_id, the
#               database agrees with the CRM id for id.
#   rerun       `scale`, then `reprocess --from-step crm_sync --all`: the CRM lists stay identical.
#   all         kill, broken-key, rerun (rerun includes scale).
#
# LLM_PROVIDER=demo (kill, scale, rerun) gives every call the same next-week window and a
# synthetic complaint, so the CRM is reached without a real model. Each drill starts with
# `down -v` on its own project. A pass tears the project down; a failure leaves it up.
# Needs the default project's crm-mock and api stopped (`docker compose stop crm-mock api`, data
# stays); see scripts/drill-common.sh for every safety rule.
set -euo pipefail
# shellcheck source=scripts/drill-common.sh
source "$(dirname "${BASH_SOURCE[0]}")/drill-common.sh"

usage() {
    printf 'usage: scripts/drills.sh -p voxrelay-NAME [kill|broken-key|scale|rerun|all]\n' >&2
    exit 2
}

CRM_PY=$(
    cat <<'PY'
import json, sys, urllib.request
kind = sys.argv[1]
url = "http://127.0.0.1:8080/" + kind
rows = json.load(urllib.request.urlopen(url, timeout=10))[kind]
print(len(rows), len({row["call_id"] for row in rows}))
for row in sorted(rows, key=lambda row: row["id"]):
    print(row["id"], row["call_id"])
PY
)

# crm_list bookings|complaints: first line "<records> <distinct call_ids>", then "id call_id" rows.
crm_list() {
    dc exec -T crm-mock python -c "$CRM_PY" "$1"
}

head_line() {
    printf '%s\n' "$1" | head -n 1
}

ids_of() {
    printf '%s\n' "$1" | tail -n +2 | cut -d ' ' -f 1 | sort
}

db_ids() {
    psql_q "SELECT $1 FROM $2 WHERE tenant_id = '$TENANT' AND $1 IS NOT NULL ORDER BY 1"
}

# check_crm: no duplicate call_id and the database holds exactly the CRM's ids.
check_crm() {
    local bookings complaints counts
    bookings=$(crm_list bookings)
    complaints=$(crm_list complaints)
    say "crm bookings (records distinct_call_ids): $(head_line "$bookings")"
    say "crm complaints (records distinct_call_ids): $(head_line "$complaints")"
    for counts in "$bookings" "$complaints"; do
        set -- $(head_line "$counts")
        [ "${1:-0}" -gt 0 ] || fail "the CRM holds no records: the drill proved nothing"
        [ "$1" = "${2:-}" ] || fail "duplicate call_id in the CRM"
    done
    [ "$(ids_of "$bookings")" = "$(db_ids crm_booking_id meetings)" ] ||
        fail "meetings.crm_booking_id differs from the CRM bookings"
    [ "$(ids_of "$complaints")" = "$(db_ids crm_complaint_id complaints)" ] ||
        fail "complaints.crm_complaint_id differs from the CRM complaints"
    say "database ids == crm ids (bookings and complaints)"
    CRM_BOOKINGS=$bookings
    CRM_COMPLAINTS=$complaints
}

report_jobs() {
    say "status: $(status_summary)"
    say "failed: $(failed_rows | tr '\n' ';')"
}

drill_kill() {
    local row job_id victim id events state
    start_stack fake demo 2
    wait_for "a job running at crm_sync" "SELECT j.id || ' ' || j.locked_by FROM jobs j WHERE j.tenant_id = '$TENANT' AND j.state = 'running' AND j.step = 'crm_sync' ORDER BY j.updated_at LIMIT 1"
    row=$WAIT_OUT
    job_id=${row% *}
    LOCKED_BY=${row#* }
    victim=""
    for id in $(dc ps -q worker); do
        case "$LOCKED_BY" in
            "${id:0:12}"-*) victim=$id ;;
        esac
    done
    [ -n "$victim" ] || fail "no worker container matches the lock holder $LOCKED_BY"
    docker kill "$victim" >/dev/null
    say "killed worker $LOCKED_BY while it held job $job_id at crm_sync"
    wait_terminal
    events=$(psql_q "SELECT count(*) FROM job_events WHERE tenant_id = '$TENANT' AND job_id = '$job_id' AND outcome = 'lease_lost' AND error_code = 'lease_expired' AND worker_id = '$LOCKED_BY'")
    state=$(psql_q "SELECT state FROM jobs WHERE tenant_id = '$TENANT' AND id = '$job_id'")
    say "lease_lost/lease_expired events naming the killed worker: $events"
    say "job $job_id final state: $state"
    say "killed container afterwards: $(docker inspect --format '{{.State.Status}} restarts={{.RestartCount}}' "$victim")"
    report_jobs
    [ "${events:-0}" -ge 1 ] || fail "no lease_lost event names the killed worker"
    [ "$state" = done ] || fail "the reclaimed job did not finish done"
    check_crm
    pass "kill: the killed worker's job was reclaimed and finished, no duplicate in the CRM"
}

drill_broken_key() {
    local key_len truncated reprocessed healthy=$((EXPECTED_JOBS - 1))
    start_stack groq fake 1
    wait_terminal
    say "status: $(status_summary)"
    key_len=$(dc exec -T worker sh -c 'printf %s "${#GROQ_API_KEY}"')
    say "GROQ_API_KEY length in the worker: $key_len (checked: it is 0)"
    [ "$key_len" = 0 ] || fail "the worker has a Groq key; the drill must run without one"
    [ "$(psql_q "SELECT count(*) FROM jobs WHERE tenant_id = '$TENANT' AND state = 'failed' AND step = 'transcribe' AND last_error_class = 'permanent' AND last_error_code = 'auth'")" = "$healthy" ] ||
        fail "expected $healthy jobs failed transcribe permanent:auth"
    truncated=$(failed_rows | grep -x "$TRUNCATED_ID .*" || true)
    say "$healthy jobs failed transcribe permanent:auth; $truncated"
    [ "$truncated" = "$FAILED_OUTCOME" ] ||
        fail "expected $TRUNCATED_ID to fail transcribe permanent:audio_truncated before the reprocess"
    export STT_PROVIDER=fake
    dc up -d --force-recreate --no-deps worker >"$SCRATCH/up.log" 2>&1 || die "worker recreate failed"
    reprocessed=$(cli_run reprocess "$TENANT" --all-failed | grep -c ' reprocessed ' || true)
    say "reprocess --all-failed: $reprocessed jobs back on the queue (worker now STT_PROVIDER=fake)"
    wait_terminal
    report_jobs
    [ "$(job_count done)" = "$healthy" ] || fail "expected $healthy done after the reprocess"
    [ "$(failed_rows)" = "$FAILED_OUTCOME" ] ||
        fail "expected $TRUNCATED_ID to fail again with permanent:audio_truncated"
    pass "broken-key: auth failures, then reprocess finished $healthy; $TRUNCATED_ID failed again audio_truncated"
}

drill_scale() {
    start_stack fake demo 4
    wait_terminal
    report_jobs
    check_crm
    pass "scale: four workers finished, no duplicate call_id, database == CRM"
}

crm_ok_events() {
    psql_q "SELECT count(*) FROM job_events WHERE tenant_id = '$TENANT' AND step = 'crm_sync' AND outcome = 'ok'"
}

drill_rerun() {
    local before_b before_c events_before events_after
    drill_scale
    before_b=$CRM_BOOKINGS
    before_c=$CRM_COMPLAINTS
    events_before=$(crm_ok_events)
    say "reprocess --from-step crm_sync --all: $(cli_run reprocess "$TENANT" --from-step crm_sync --all | grep -c ' reprocessed ' || true) jobs rewound"
    wait_terminal
    events_after=$(crm_ok_events)
    say "crm_sync ok events: $events_before -> $events_after (the CRM step ran again)"
    [ "${events_after:-0}" -gt "${events_before:-0}" ] || fail "crm_sync did not run again: the rerun proved nothing"
    check_crm
    [ "$CRM_BOOKINGS" = "$before_b" ] || fail "the booking list changed after the rerun"
    [ "$CRM_COMPLAINTS" = "$before_c" ] || fail "the complaint list changed after the rerun"
    pass "rerun: 0 new records, both CRM lists identical id for id"
}

ACTION=all
parse_args "$@"
case ${#REST[@]} in
    0) ;;
    1) ACTION=${REST[0]} ;;
    *) usage ;;
esac
case "$ACTION" in
    kill | broken-key | scale | rerun | all) ;;
    *) usage ;;
esac
check_project
preflight
prepare

case "$ACTION" in
    kill) drill_kill ;;
    broken-key) drill_broken_key ;;
    scale) drill_scale ;;
    rerun) drill_rerun ;;
    all)
        drill_kill
        drill_broken_key
        drill_rerun
        ;;
esac
teardown
say "drills ($ACTION) passed; project $PROJECT removed"
