# VoxRelay

Turn recorded phone calls into something your team can act on. VoxRelay transcribes each call,
masks the personal data, works out whether the caller wants a meeting or has a complaint, and
sends that to your CRM: a booked slot, or a complaint with a short summary.

```text
transcribe  →  mask  →  extract  →  crm_sync
(Whisper)     (PII out)  (meeting? complaint?)  (bookings, complaints)
```

It is built for Turkish and English calls (masking of Turkish ID numbers, IBANs, US/UK phone
numbers, cards, SSNs, UK National Insurance numbers and postcodes, spoken numbers and e-mail
addresses; dates like "haftaya salı saat dörtte" or "next Tuesday at 4 pm"), multi-tenant from
the start, and made so that no recording is ever lost: every call moves through a Postgres-backed
queue, each step's result is stored before the next starts, and a failed call can be reprocessed
from the step where it failed.

## Quick start (offline demo, no key needed)

You need Docker with a recent Compose (tested with Docker Compose 5.7). Nothing else on the host.

```bash
git clone https://github.com/dmrv0/VoxRelay.git && cd VoxRelay
STT_PROVIDER=fake LLM_PROVIDER=demo docker compose up
```

This starts Postgres, a bundled CRM mock, the migrations, the import of the sample calls in
`samples/` and one worker. The fake speech-to-text and the demo extractor return fixed text, so
no model runs; it shows the whole flow, CRM included. Watch it in a second terminal:

```bash
docker compose run --rm -T --quiet-build cli status demo
```

```text
# some columns left out
RECORDING  STEP        STATE   ATTEMPTS  LAST_ERROR
call_001   done        done    0         -
call_005   transcribe  failed  1         permanent:audio_truncated
...
total=7 failed=1 done=6
```

`call_005` is a deliberately truncated file: it is rejected before any upload, visibly, instead
of being skipped. What reached the CRM: `curl -s 127.0.0.1:8080/bookings`.

Database passwords and the transcript encryption key are generated on the first run and kept in
Docker volumes. Fake results are stored for good, so run `docker compose down -v` before
switching to real providers.

## Use it with your own calls

1. **A free Groq key** (<https://console.groq.com/keys>, no card) for Whisper and the language
   models. Put it in `.env` (append; never replace an existing `.env`, it may hold your
   transcript key):

   ```bash
   echo "GROQ_API_KEY=gsk_..." >> .env
   ```

   No Groq? `STT_PROVIDER=local` (build with `LOCAL_STT=1`) runs faster-whisper on your CPU for
   the transcription.

2. **Your recordings**: a folder with a `manifest.json` and a `recordings/` folder of WAV files
   (PCM; stereo with one speaker per channel works best). The manifest looks like
   [`samples/manifest.json`](samples/manifest.json):

   ```json
   {"tenants": [{"id": "demo", "name": "My Call Center"}],
    "recordings": [{"id": "call_001", "tenant_id": "demo", "file": "recordings/call_001.wav",
                    "language": "tr", "channel": "phone",
                    "recorded_at": "2027-03-01T09:12:10+03:00"}]}
   ```

   `language` picks the rules: `tr` or `en` (`en-US`, `en-GB` work too); any other language
   fails visibly instead of being masked with the wrong rules. `recorded_at` matters: "yarın" or
   "next Tuesday" is resolved against the time of the call, never against today. `tenant_id`
   must be a tenant that exists: `demo` or `acme` out of the box (there is no command to add one
   yet). Then point VoxRelay at it in `.env`:

   ```bash
   MANIFEST_PATH=/path/to/calls/manifest.json
   RECORDINGS_DIR=/path/to/calls/recordings
   ```

3. **Your CRM** (see below): keep the bundled mock to try things out, or set `CRM_BASE_URL` to
   an adapter for your own CRM.

4. `docker compose up`.

## The CRM and the mock calendar

A CRM (customer relationship management system, e.g. HubSpot or Salesforce) is where your team
keeps customers, meetings and complaints. VoxRelay talks to it through a small HTTP contract:
`GET /slots` (free meeting times), `POST /bookings`, `POST /complaints` (both with an
`Idempotency-Key`), and `GET /bookings` / `GET /complaints` for reconciliation. The details are in
[`crm-mock/README.md`](crm-mock/README.md); to connect a real CRM, write a thin adapter that
speaks this contract and point `CRM_BASE_URL` at it.

The bundled `crm-mock/` speaks the contract for demos and tests. It fails on purpose with
`CHAOS=1` (the default: errors, slow answers, dropped connections) so you can watch the retries.
Its slots come from `crm-mock/calendar.json`, which covers the dates of the sample calls. For
your own calls, generate a calendar that covers their dates, then rebuild:

```bash
python crm-mock/make_calendar.py --first 2027-04-05 --last 2027-04-23
docker compose up --build
```

A meeting request with no free slot in the calendar is stored as needing a follow-up, never
guessed.

## What it guarantees

- **Never lost, never twice:** jobs are claimed with `FOR UPDATE SKIP LOCKED` and a lease; a
  killed worker's job is taken over, and a frozen worker's late write is rejected. A stored
  transcript is never sent to Whisper again.
- **Exactly once in the CRM:** every request body is stored before the first send and resent byte
  for byte with the same idempotency key, so timeouts, lost responses and reruns never create a
  second booking or complaint. A taken slot (`409`) moves to the next free one; a request with no
  fitting slot is stored as needing a follow-up. All workers share one rate limit in Postgres.
- **Private by design:** raw transcripts are encrypted (AES-256-GCM); names, phone numbers,
  e-mails, ID, card and IBAN numbers are masked, and every later step reads only the masked
  text. Logs carry ids and error codes, never text or keys.
- **Tenants never see each other:** forced row-level security on every table, an API that takes
  the tenant from the key only, and a separate database role per job (the worker never holds the
  admin password).

## API

`docker compose up` also starts a read-only API on `127.0.0.1:8000`:

```bash
KEY=$(docker compose run --rm -T --quiet-build cli create-api-key demo)
curl -s -H "Authorization: Bearer $KEY" 127.0.0.1:8000/meetings
```

Routes (GET only): `/recordings`, `/recordings/{external_id}`,
`/recordings/{external_id}/transcript` (masked text only), `/meetings`, `/complaints`, `/health`.
No key is `401`; another tenant's id is `404`.

## Everyday commands

```bash
docker compose up -d --scale worker=4                                    # four parallel workers
docker compose logs -f worker                                            # JSON logs, ids and codes only
docker compose run --rm -T --quiet-build cli reprocess demo --all-failed # retry failed calls from their step
docker compose run --rm -T --quiet-build cli reprocess demo call_003     # or named ones
docker compose run --rm tests                                            # lint, types, tests, coverage gate
scripts/smoke.sh -p voxrelay-smoke                                       # end-to-end check on its own project
scripts/drills.sh -p voxrelay-drill all                                  # kill a worker, broken key, 4 workers, rerun
docker compose stop                                                      # stop, keep everything
docker compose down -v                                                   # wipe database, CRM state and keys
```

`down -v` deletes the stored transcripts, so a real run has to be transcribed again. The smoke
and drill scripts never touch your main project: they run under their own `-p voxrelay-*` name
with an empty env file (stop the main stack first so ports 8080 and 8000 are free).

## Configuration

Everything is an environment variable; [`.env.example`](.env.example) lists them all. The ones
you are likely to set: `GROQ_API_KEY`, `MANIFEST_PATH`, `RECORDINGS_DIR`, `CRM_BASE_URL`,
`STT_PROVIDER` (`groq`, `local`, `fake`), `LLM_PROVIDER` (`groq`, `fake`, `demo`; `demo` only
with `STT_PROVIDER=fake`), `LLM_MODEL` (default `openai/gpt-oss-120b`), `LOCAL_WHISPER_MODEL`
(default `small`; `medium` is more accurate but much slower on a CPU), `LOG_LEVEL`.

## Limits

- Turkish and English only. English was built and tested on synthetic calls (and fictional
  calls from `scripts/make_tts_calls.py`, macOS `say`), not on real recordings yet.
- English: "next Tuesday" is the coming Tuesday and "a week on Tuesday" the one a week after
  it. A name said in passing is caught by rule after a relation word ("my wife Jenny"); others
  are left to the name model. Times are in Europe/Istanbul.
- The Groq free tier is rate-limited: 429s are waited out without using up a retry, but a large
  batch takes time.
- Masking is rules plus a small model for names; it prefers over-masking to leaking, but no
  masker is perfect. Check it on your own calls before you rely on it.
- The API has no pagination yet, and API keys cannot be rotated or revoked from the CLI yet.

## Layout

| Path | What |
|---|---|
| `src/voxrelay/` | `queue/` (claim, lease, retry, worker), `steps/` (transcribe, mask, extract, crm_sync), `stt/`, `pii/`, `llm/`, `scheduling/`, `crm/`, `api/`, `db/`, `cli` |
| `migrations/` | numbered plain-SQL migrations |
| `crm-mock/` | the bundled, deliberately unreliable CRM |
| `samples/` | synthetic sample calls and their manifest (`scripts/make_samples.py` regenerates them) |
| `scripts/` | smoke and drill scripts, CI and secret helpers |
| `tests/` | unit, integration and opt-in end-to-end tests (fakes only, no real API calls) |

## License

[MIT](LICENSE)
