-- Task 5.2: the requested meeting of a call, resolved to Istanbul time, with its frozen booking note.
-- Runs as voxrelay_owner. Phase 6 books from these stored values only.

CREATE TABLE meetings (
    tenant_id text NOT NULL REFERENCES tenants (id),
    recording_id uuid NOT NULL,
    requested_kind text CHECK (requested_kind IN ('exact', 'window', 'asap')),
    requested_start timestamptz,
    requested_end timestamptz,
    requested_phrase text,
    note text,
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'booked', 'needs_follow_up')),
    booked_slot_start timestamptz,
    crm_booking_id text,
    follow_up_reason text CHECK (follow_up_reason ~ '^[a-z0-9_]{1,64}$'),
    tried_slots timestamptz[] NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, recording_id),
    FOREIGN KEY (tenant_id, recording_id) REFERENCES extractions (tenant_id, recording_id),
    CONSTRAINT meetings_unresolved CHECK ((requested_kind IS NULL) =
        (status = 'needs_follow_up' AND follow_up_reason = 'invalid_date')),
    CONSTRAINT meetings_note_with_kind CHECK ((requested_kind IS NULL) = (note IS NULL)),
    CONSTRAINT meetings_booked CHECK ((status = 'booked') = (booked_slot_start IS NOT NULL)
        AND (status = 'booked') = (crm_booking_id IS NOT NULL)),
    CONSTRAINT meetings_window_range CHECK (requested_end IS NULL OR requested_end > requested_start)
);

ALTER TABLE meetings ENABLE ROW LEVEL SECURITY;
ALTER TABLE meetings FORCE ROW LEVEL SECURITY;
CREATE POLICY meetings_tenant_isolation ON meetings
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

-- The extract step replaces the row inside its fenced transaction; Phase 6 updates the outcome only.
-- voxrelay_api gets nothing until Task 7.1.
GRANT SELECT, INSERT, DELETE, UPDATE (status, booked_slot_start, crm_booking_id,
      follow_up_reason, tried_slots, updated_at) ON meetings TO voxrelay_app;
