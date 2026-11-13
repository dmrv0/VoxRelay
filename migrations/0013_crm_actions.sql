-- Task 6.2: the CRM outbox. One row per request body frozen before its first POST.
-- Runs as voxrelay_owner. request_json holds the exact bytes (already masked text) that every resend
-- uses; the key, the slot and the body are immutable for voxrelay_app by grant (column-level UPDATE).

CREATE TABLE crm_actions (
    id uuid NOT NULL DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL REFERENCES tenants (id),
    recording_id uuid NOT NULL,
    kind text NOT NULL CHECK (kind IN ('booking', 'complaint')),
    slot_start timestamptz,
    idempotency_key text NOT NULL CHECK (idempotency_key ~ '^vxr-[0-9a-f]{32}$'),
    request_json text NOT NULL,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'in_flight', 'succeeded', 'conflict', 'failed_permanent')),
    http_status integer,
    response jsonb,
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, id),
    UNIQUE (tenant_id, idempotency_key),
    FOREIGN KEY (tenant_id, recording_id) REFERENCES recordings (tenant_id, id),
    CHECK ((kind = 'booking') = (slot_start IS NOT NULL))
);

-- At most one live (not dead) action per recording and kind: a retry reuses it, a conflict or a
-- permanent failure frees the slot for the next one.
CREATE UNIQUE INDEX crm_actions_one_live ON crm_actions (tenant_id, recording_id, kind)
    WHERE status IN ('pending', 'in_flight', 'succeeded');

ALTER TABLE crm_actions ENABLE ROW LEVEL SECURITY;
ALTER TABLE crm_actions FORCE ROW LEVEL SECURITY;
CREATE POLICY crm_actions_tenant_isolation ON crm_actions
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

-- No DELETE. voxrelay_api gets nothing until Task 7.1.
GRANT SELECT, INSERT, UPDATE (status, http_status, response, attempts, updated_at)
    ON crm_actions TO voxrelay_app;
