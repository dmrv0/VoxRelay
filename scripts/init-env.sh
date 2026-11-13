#!/usr/bin/env bash
# Create a local .env from .env.example with freshly generated secrets.
#
#   scripts/init-env.sh
#
# Writes every key of .env.example, in the same order. Passwords are 48 hex characters, the
# transcript key is base64 of 32 random bytes, everything else gets its documented default.
# Refuses to overwrite an existing .env (file or symlink). Never prints a secret.
#
# Overridable for tests: ENV_FILE (default <repo>/.env), ENV_EXAMPLE (default <repo>/.env.example).
# Portable on purpose (bash 3.2 on macOS): only head, od, tr, base64, mv and rm besides builtins.
set -euo pipefail
umask 077

SCRIPT_PATH="${BASH_SOURCE[0]}"
case "$SCRIPT_PATH" in
  */*) SCRIPT_DIR="${SCRIPT_PATH%/*}" ;;
  *) SCRIPT_DIR="." ;;
esac
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="${ENV_FILE:-$ROOT_DIR/.env}"
ENV_EXAMPLE="${ENV_EXAMPLE:-$ROOT_DIR/.env.example}"

fail() {
  echo "$1" >&2
  exit 1
}

random_hex() {
  head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'
}

random_key() {
  head -c 32 /dev/urandom | base64 | tr -d '\n'
}

# Value for one key; unknown keys keep the (empty) value from .env.example.
value_for() {
  case "$1" in
    POSTGRES_PASSWORD | APP_DB_PASSWORD | API_DB_PASSWORD) random_hex ;;
    TRANSCRIPT_KEY) random_key ;;
    TRANSCRIPT_KEY_ID) echo "k1" ;;
    POSTGRES_HOST) echo "postgres" ;;
    POSTGRES_PORT) echo "5432" ;;
    POSTGRES_DB) echo "voxrelay" ;;
    POSTGRES_USER) echo "voxrelay_admin" ;;
    STT_PROVIDER) echo "groq" ;;
    STT_MODEL) echo "whisper-large-v3" ;;
    LOCAL_WHISPER_MODEL) echo "small" ;;
    LLM_PROVIDER) echo "groq" ;;
    LLM_MODEL) echo "openai/gpt-oss-120b" ;;
    LLM_NAME_MODEL) echo "openai/gpt-oss-20b" ;;
    CRM_BASE_URL) echo "http://crm-mock:8080" ;;
    LOG_LEVEL) echo "INFO" ;;
    *) echo "$2" ;;
  esac
}

refuse_if_present() {
  if [ -e "$ENV_FILE" ] || [ -L "$ENV_FILE" ]; then
    fail "${ENV_FILE##*/} already exists; not overwriting"
  fi
}

# Print "KEY=value" for a .env.example line that assigns a variable; nothing for comments/blanks.
render_line() {
  local line="$1" key
  case "$line" in
    [A-Z]*=*) key="${line%%=*}" ;;
    *) return 0 ;;
  esac
  case "$key" in
    *[!A-Z0-9_]*) return 0 ;;
  esac
  echo "$key=$(value_for "$key" "${line#*=}")"
}

[ -f "$ENV_EXAMPLE" ] || fail "${ENV_EXAMPLE##*/} not found; cannot create ${ENV_FILE##*/}"
refuse_if_present

TMP_FILE="$ENV_FILE.tmp.$$"
trap 'rm -f "$TMP_FILE"' EXIT

: >"$TMP_FILE"
while IFS= read -r example_line || [ -n "$example_line" ]; do
  render_line "$example_line" >>"$TMP_FILE"
done <"$ENV_EXAMPLE"

refuse_if_present
mv "$TMP_FILE" "$ENV_FILE"
echo "Wrote ${ENV_FILE##*/} (owner-only). Set GROQ_API_KEY there to use STT_PROVIDER=groq."
