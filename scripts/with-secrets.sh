#!/bin/sh
# Entrypoint wrapper: fill the secrets a service declared but left empty, then exec the command.
#
#   sh /with-secrets.sh <command> [args...]
#
# For each of the four secrets: a value already in the environment (for example from `.env`) wins;
# a variable that is set but empty is filled from the runtime file written by the `secrets` compose
# service; a variable that is not set at all stays unset, so a service only ever sees the secrets
# its compose entry names. Never prints a secret value. POSIX sh: it also runs in the postgres image.
#
# VOXRELAY_SECRETS_FILE names the file: compose sets it per service (the app file for ingest, worker and
# cli; the admin file for postgres, migrate and tests; the api file, holding only API_DB_PASSWORD,
# for the read API). The default is the app file.
set -eu

SECRETS_FILE="${VOXRELAY_SECRETS_FILE:-/run/voxrelay-secrets-app/runtime.env}"
SECRET_KEYS="POSTGRES_PASSWORD APP_DB_PASSWORD API_DB_PASSWORD TRANSCRIPT_KEY"

if [ "$#" -eq 0 ]; then
  echo "usage: with-secrets.sh <command> [args...]" >&2
  exit 2
fi

# Print the stored value of one key (no trailing newline stripping issues: values have no spaces).
stored_value() {
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      "$1="*)
        printf '%s' "${line#*=}"
        return 0
        ;;
    esac
  done <"$SECRETS_FILE"
  return 1
}

fill() {
  if [ ! -r "$SECRETS_FILE" ]; then
    echo "with-secrets: $1 is empty and $SECRETS_FILE is not readable" >&2
    exit 1
  fi
  if ! value="$(stored_value "$1")" || [ -z "$value" ]; then
    echo "with-secrets: $1 is empty and not in $SECRETS_FILE" >&2
    exit 1
  fi
  export "$1=$value"
}

for key in $SECRET_KEYS; do
  eval "state=\${$key+set}:\${$key:-}"
  # state is "set:" when the variable exists and is empty; anything else needs no action.
  if [ "$state" = "set:" ]; then
    fill "$key"
  fi
done

exec "$@"
