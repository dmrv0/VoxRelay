#!/usr/bin/env bash
# Shared by scripts/drills.sh and scripts/smoke.sh (sourced, never run on its own).
#
# Safety rules (each one is tested in tests/unit/test_drill_scripts.py):
#   1. `-p NAME` is required, given once, matches ^voxrelay-[a-z0-9-]+$ and is not the default
#      compose project (the basename of the repo directory, lowercased).
#   2. Every compose call goes through dc(): `-p "$PROJECT" --env-file "$EMPTY_ENV"`, an empty file
#      in a temp dir, and GROQ_API_KEY / TRANSCRIPT_KEY are unset first: no real key reaches a
#      drill container.
#   3. If any container holds host port 8080 or 8000 (the default project's crm-mock or api),
#      stop with a message; the script never stops it. The operator runs `docker compose stop`
#      (that keeps the data) and `docker compose start` afterwards.
#   4. `down -v` only ever runs through dc(), i.e. on "$PROJECT".
# Reads: DRILL_TIMEOUT_S (every wait gives up after this many seconds, default 600) and
# DRILL_POLL_S (seconds between polls, default 2). Works with the bash 3.2 that macOS ships.
set -euo pipefail

export LC_ALL=C
LIB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(dirname "$LIB_DIR")
PROJECT=""
REST=()
SCRATCH=""
EMPTY_ENV=""
TENANT=demo
# The tracked sample set (scripts/make_samples.py): the drills always run on it, whatever
# MANIFEST_PATH the operator uses elsewhere. The job count is read from its manifest; exactly one
# recording, TRUNCATED_ID, is truncated on purpose and fails at transcribe as audio_truncated.
SAMPLE_MANIFEST=$REPO_ROOT/samples/manifest.json
TRUNCATED_ID=call_005
ACME_JOBS=3
EXPECTED_JOBS=0
FAILED_OUTCOME=""
PROJECT_RE='^voxrelay-[a-z0-9-]+$'
DB_USER=voxrelay_admin
DB_NAME=voxrelay

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

say() {
    printf '%s\n' "$*"
}

# Sets PROJECT (from the one -p) and REST (every other argument). No docker call.
parse_args() {
    local seen=0
    while [ "$#" -gt 0 ]; do
        if [ "$1" = "-p" ]; then
            [ "$seen" -eq 0 ] || die "-p given twice: one project per run"
            [ "$#" -ge 2 ] || die "-p needs a project name: -p voxrelay-NAME"
            PROJECT=$2
            seen=1
            shift 2
        else
            REST+=("$1")
            shift
        fi
    done
    [ "$seen" -eq 1 ] || die "-p NAME is required (a throw-away project, e.g. -p voxrelay-drill)"
    [ -n "$PROJECT" ] || die "-p needs a non-empty project name: -p voxrelay-NAME"
}

default_project() {
    basename "$REPO_ROOT" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9_-'
}

check_project() {
    local default
    [[ $PROJECT =~ $PROJECT_RE ]] ||
        die "project name must match $PROJECT_RE (the voxrelay- prefix keeps real projects out)"
    default=$(default_project)
    [ "$PROJECT" != "$default" ] ||
        die "$PROJECT is the default compose project of this directory: use a throw-away name"
}

# Prints how to free the ports, per holder: another voxrelay-* project (not the default one) is a
# throw-away stack of an earlier run, removed with its own `down -v`; anything else is stopped.
print_release_hints() {
    local held=$1 holder default seen=" " stop_hint=0
    default=$(default_project)
    while read -r holder _; do
        [ -n "$holder" ] || continue
        if [[ $holder =~ $PROJECT_RE ]] && [ "$holder" != "$default" ]; then
            case "$seen" in *" $holder "*) continue ;; esac
            seen="$seen$holder "
            # Text for the operator, never run here: the command is an argument so that no script
            # line holds a `down -v` outside dc().
            printf 'Project %s is another throw-away stack; remove it with: docker compose -p %s %s %s\n' \
                "$holder" "$holder" "down" "-v" >&2
        else
            stop_hint=1
        fi
    done <<<"$held"
    [ "$stop_hint" -eq 1 ] || return 0
    printf 'If that is the default project, stop it (its data stays): docker compose stop crm-mock api\n' >&2
    printf 'Start it again afterwards with: docker compose start crm-mock api\n' >&2
}

# Refuses if anything but this drill's own containers holds host port 8080 or 8000.
preflight() {
    local port lines held=""
    for port in 8080 8000; do
        lines=$(docker ps --filter "publish=$port" \
            --format '{{.Label "com.docker.compose.project"}} {{.Names}}') ||
            die "docker ps failed: is the Docker daemon running?"
        lines=$(printf '%s\n' "$lines" | grep -v -e "^$PROJECT " -e '^$' || true)
        if [ -n "$lines" ]; then
            held="$held$lines"$'\n'
        fi
    done
    [ -z "$held" ] && return 0
    printf 'error: host port 8080 or 8000 is held by:\n%s' "$held" >&2
    printf 'Every compose project publishes crm-mock and api there, so a drill cannot start.\n' >&2
    print_release_hints "$held"
    exit 1
}

cleanup() {
    if [ -n "$SCRATCH" ]; then
        rm -rf "$SCRATCH"
    fi
}

# Runs after the arguments are valid and the pre-flight passed; the first compose call comes after.
prepare() {
    SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/voxrelay-drill.XXXXXX")
    trap cleanup EXIT
    EMPTY_ENV=$SCRATCH/empty.env
    : >"$EMPTY_ENV"
    unset GROQ_API_KEY TRANSCRIPT_KEY TRANSCRIPT_KEY_ID POSTGRES_PASSWORD
    unset APP_DB_PASSWORD API_DB_PASSWORD COMPOSE_PROJECT_NAME COMPOSE_FILE
    unset COMPOSE_PROFILES CRM_BASE_URL MANIFEST_PATH RECORDINGS_DIR
    [ -f "$SAMPLE_MANIFEST" ] || die "samples/manifest.json is missing: run scripts/make_samples.py"
    EXPECTED_JOBS=$(grep -o '"recorded_at"' "$SAMPLE_MANIFEST" | wc -l | tr -d ' ')
    [ "$EXPECTED_JOBS" -gt 1 ] || die "samples/manifest.json lists fewer than two recordings"
    FAILED_OUTCOME="$TRUNCATED_ID transcribe permanent:audio_truncated"
    TIMEOUT_S=${DRILL_TIMEOUT_S:-600}
    POLL_S=${DRILL_POLL_S:-2}
    [[ $TIMEOUT_S =~ ^[0-9]+$ ]] || die "DRILL_TIMEOUT_S must be a whole number of seconds"
    cd "$REPO_ROOT"
}

dc() {
    docker compose -p "$PROJECT" --env-file "$EMPTY_ENV" "$@"
}

# One admin SELECT through the local socket (the postgres image trusts it); no output on error.
psql_q() {
    dc exec -T postgres psql -U "$DB_USER" -d "$DB_NAME" -At -c "$1" 2>/dev/null || true
}

cli_run() {
    dc run --rm -T --no-deps --quiet-build cli "$@" 2>/dev/null
}

start_stack() {
    local stt=$1 llm=$2 workers=$3
    export STT_PROVIDER=$stt LLM_PROVIDER=$llm
    dc down -v --remove-orphans >"$SCRATCH/down.log" 2>&1 || die "docker compose down -v failed"
    say "stack: project=$PROJECT STT_PROVIDER=$stt LLM_PROVIDER=$llm workers=$workers"
    dc up --build -d --scale worker="$workers" >"$SCRATCH/up.log" 2>&1 || {
        tail -n 30 "$SCRATCH/up.log" >&2
        die "docker compose up failed"
    }
}

# wait_for DESCRIPTION SQL: poll until the query prints something; the output is left in WAIT_OUT.
wait_for() {
    local what=$1 sql=$2 deadline
    deadline=$(($(date +%s) + TIMEOUT_S))
    while :; do
        WAIT_OUT=$(psql_q "$sql")
        [ -z "$WAIT_OUT" ] || return 0
        [ "$(date +%s)" -lt "$deadline" ] || die "timed out after ${TIMEOUT_S}s waiting for $what"
        sleep "$POLL_S"
    done
}

terminal_sql() {
    printf "SELECT 'terminal' FROM (SELECT count(*) AS total, count(*) FILTER (WHERE state NOT IN ('done','failed')) AS open FROM jobs WHERE tenant_id = '%s') s WHERE total = %s AND open = 0" "$TENANT" "$EXPECTED_JOBS"
}

wait_terminal() {
    wait_for "all $EXPECTED_JOBS jobs to be done or failed" "$(terminal_sql)"
}

job_count() {
    psql_q "SELECT count(*) FROM jobs WHERE tenant_id = '$TENANT' AND state = '$1'"
}

failed_rows() {
    psql_q "SELECT r.external_id || ' ' || j.step || ' ' || j.last_error_class || ':' || j.last_error_code FROM jobs j JOIN recordings r ON r.tenant_id = j.tenant_id AND r.id = j.recording_id WHERE j.tenant_id = '$TENANT' AND j.state = 'failed' ORDER BY r.external_id"
}

# The one-line job summary of the CLI (`total=7 failed=1 done=6` for the samples).
status_summary() {
    cli_run status "$TENANT" | tail -n 1
}

fail() {
    printf 'FAIL: %s\n' "$*" >&2
    printf 'Project %s is left running for inspection; the next run of a script removes it first.\n' "$PROJECT" >&2
    exit 1
}

pass() {
    say "PASS: $*"
}

# Tear the project down after a pass (a failed run leaves it up).
teardown() {
    dc down -v --remove-orphans >"$SCRATCH/down.log" 2>&1 || die "docker compose down -v failed"
}
