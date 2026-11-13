-- Task 7.1: the read API (voxrelay_api) may read the columns it serves, and nothing else. Column-level
-- grants only: SELECT * fails for this role, so a new column is never exposed by accident.
-- Runs as voxrelay_owner. Row-level security still applies (the API sets the tenant per request).
-- Not granted: jobs lease columns and last_error_message, job_events, meetings.tried_slots,
-- extractions, pii_entities, crm_actions (request bodies, idempotency keys), rate_limits.

GRANT SELECT (tenant_id, recording_id, step, state, attempts, rate_limited_waits,
              last_error_class, last_error_code, next_run_at, updated_at) ON jobs TO voxrelay_api;
GRANT SELECT (tenant_id, recording_id, requested_kind, requested_start, requested_end,
              requested_phrase, note, status, booked_slot_start, crm_booking_id,
              follow_up_reason, updated_at) ON meetings TO voxrelay_api;
GRANT SELECT (tenant_id, recording_id, summary, status, crm_complaint_id, created_at,
              updated_at) ON complaints TO voxrelay_api;
