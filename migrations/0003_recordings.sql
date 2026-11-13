-- Recordings: one row per manifest entry. audio_sha256 / size_bytes are an integrity baseline
-- only (never a dedupe key); both are NULL together when the file was missing at ingest.

CREATE TABLE recordings (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL REFERENCES tenants (id),
    external_id text NOT NULL,
    file_path text NOT NULL,
    audio_sha256 text CHECK (audio_sha256 ~ '^[0-9a-f]{64}$'),
    size_bytes bigint CHECK (size_bytes >= 0),
    recorded_at timestamptz NOT NULL,
    language text NOT NULL,
    channel text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, external_id),
    UNIQUE (tenant_id, id),
    CHECK ((audio_sha256 IS NULL) = (size_bytes IS NULL))
);

ALTER TABLE recordings ENABLE ROW LEVEL SECURITY;
ALTER TABLE recordings FORCE ROW LEVEL SECURITY;

CREATE POLICY recordings_tenant_isolation ON recordings
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

GRANT SELECT, INSERT ON recordings TO voxrelay_app;
GRANT SELECT ON recordings TO voxrelay_api;
