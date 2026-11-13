-- Task 6.1: one global row per throttled resource (PLAN s5). No tenant_id, no RLS by design:
-- the CRM's 2 req/s limit is server-wide. Holds a base URL and timestamps only, never PII.
CREATE TABLE rate_limits (
    resource    text PRIMARY KEY CHECK (resource ~ '^[a-z]+:[A-Za-z0-9._:/-]{1,200}$'),
    next_at     timestamptz NOT NULL,
    interval_ms integer NOT NULL CHECK (interval_ms BETWEEN 1 AND 60000),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

-- voxrelay_api: nothing. voxrelay_app never deletes rows.
GRANT SELECT, INSERT, UPDATE ON rate_limits TO voxrelay_app;
