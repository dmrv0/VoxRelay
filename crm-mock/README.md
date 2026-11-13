# crm-mock

A small, deliberately unreliable CRM for trying the pipeline offline. Python standard library only.

| Request | Answer |
| --- | --- |
| `GET /health` | `{"status": "ok", "chaos": <bool>}` |
| `GET /slots` | `{"timezone", "slots": [{"start", "end", "available"}]}` |
| `GET /bookings`, `GET /complaints` | `{"bookings": [...]}` / `{"complaints": [...]}` |
| `POST /bookings` `{call_id, slot_start, requested_start\|null, note}` | `201` `bk_<10 hex>`, `409` slot taken, `422` `unknown_slot` / `invalid_request` |
| `POST /complaints` `{call_id, summary}` | `201` `cp_<10 hex>`, `422` `invalid_request` |

Every POST needs an `Idempotency-Key`: the same key and body replay the stored answer
(`Idempotent-Replayed: true`); the same key with another path or body is `422
idempotency_key_reused_with_different_request`. Only 200, 201 and 409 are stored.

**Chaos** (`CHAOS=1`, repeatable with `CHAOS_SEED=<int>`), on POSTs and `GET /slots`, before the
key lookup, so nothing is stored for it: over 2 requests/s server-wide gives `429` with
`Retry-After: 1`; 15% give `500`; 10% sleep 8 s (`CHAOS_SLOW_S`); 5% of successful writes commit and
then the connection is dropped without a response.

**State** goes to `STATE_FILE` (`/data/state.json`, a compose volume), written atomically after
every change. Delete the volume (`docker compose down -v`) to start empty.

**Calendar**: `calendar.json`, weekdays, hourly starts 09:00-16:00 `Europe/Istanbul`,
2027-03-01 to 2027-03-19 (120 slots). Prebooked (unavailable) slots: 2027-03-05 13:00, 2027-03-08
12:00 and 13:00, 2027-03-09 15:00 and 16:00, 2027-03-11 09:00. Regenerate or adapt it:

    python crm-mock/make_calendar.py --first 2027-04-05 --last 2027-04-16 --prebook 2027-04-07T10:00

then rebuild the image, or mount your file and set `CALENDAR_FILE`.

Run it alone: `python crm-mock/server.py` (needs `STATE_FILE`, e.g. `STATE_FILE=/tmp/crm.json`).
