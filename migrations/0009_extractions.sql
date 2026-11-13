-- Task 5.1: the frozen extraction of a call (meeting intent + complaint) and its complaint row.
-- Runs as voxrelay_owner. The summary and phrase stored here are already re-masked by the step.

CREATE TABLE extractions (
    tenant_id text NOT NULL REFERENCES tenants (id),
    recording_id uuid NOT NULL,
    provider text NOT NULL CHECK (provider ~ '^[a-z0-9_]{1,32}$'),
    model text NOT NULL CHECK (model ~ '^[A-Za-z0-9._:/-]{1,128}$'),
    extractor_version integer NOT NULL CHECK (extractor_version >= 1),
    masker_version integer NOT NULL,
    intent jsonb NOT NULL CHECK (jsonb_typeof(intent) = 'object'),
    has_meeting boolean NOT NULL,
    has_complaint boolean NOT NULL,
    complaint_summary text,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, recording_id),
    FOREIGN KEY (tenant_id, recording_id) REFERENCES transcripts (tenant_id, recording_id),
    CONSTRAINT extractions_summary_iff_complaint
        CHECK (has_complaint = (complaint_summary IS NOT NULL AND length(btrim(complaint_summary)) > 0))
);

CREATE TABLE complaints (
    tenant_id text NOT NULL REFERENCES tenants (id),
    recording_id uuid NOT NULL,
    summary text NOT NULL CHECK (length(btrim(summary)) > 0),
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'created')),
    crm_complaint_id text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, recording_id),
    FOREIGN KEY (tenant_id, recording_id) REFERENCES extractions (tenant_id, recording_id),
    CONSTRAINT complaints_created_has_id CHECK ((status = 'created') = (crm_complaint_id IS NOT NULL))
);

ALTER TABLE extractions ENABLE ROW LEVEL SECURITY;
ALTER TABLE extractions FORCE ROW LEVEL SECURITY;
CREATE POLICY extractions_tenant_isolation ON extractions
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

ALTER TABLE complaints ENABLE ROW LEVEL SECURITY;
ALTER TABLE complaints FORCE ROW LEVEL SECURITY;
CREATE POLICY complaints_tenant_isolation ON complaints
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

-- The step replaces both inside its fenced transaction; Phase 6 updates complaint status only.
-- voxrelay_api gets nothing until Task 7.1.
GRANT SELECT, INSERT, DELETE ON extractions TO voxrelay_app;
GRANT SELECT, INSERT, DELETE, UPDATE (status, crm_complaint_id, updated_at) ON complaints
    TO voxrelay_app;
