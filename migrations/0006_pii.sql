-- PII entities and the masked-transcript columns (Task 4.2). Runs as voxrelay_owner.
-- pii_entities holds type + offsets + detector only: no column can carry a value. Offsets index
-- the cleaned source text (raw_*) and the masked text (masked_*).

CREATE TYPE pii_type AS ENUM ('NAME', 'PHONE', 'EMAIL', 'TCKN', 'CARD', 'IBAN', 'NUMBER');
CREATE TYPE pii_detector AS ENUM
    ('tckn_checksum', 'luhn', 'iban_mod97', 'regex', 'context', 'llm', 'pattern');

CREATE TABLE pii_entities (
    tenant_id text NOT NULL REFERENCES tenants (id),
    id bigint GENERATED ALWAYS AS IDENTITY,
    recording_id uuid NOT NULL,
    type pii_type NOT NULL,
    detector pii_detector NOT NULL,
    raw_start integer NOT NULL CHECK (raw_start >= 0),
    raw_end integer NOT NULL,
    masked_start integer NOT NULL CHECK (masked_start >= 0),
    masked_end integer NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, id),
    UNIQUE (tenant_id, recording_id, raw_start),
    FOREIGN KEY (tenant_id, recording_id) REFERENCES transcripts (tenant_id, recording_id),
    CONSTRAINT pii_entities_raw_range CHECK (raw_end > raw_start),
    CONSTRAINT pii_entities_masked_range CHECK (masked_end > masked_start)
);

ALTER TABLE pii_entities ENABLE ROW LEVEL SECURITY;
ALTER TABLE pii_entities FORCE ROW LEVEL SECURITY;
CREATE POLICY pii_entities_tenant_isolation ON pii_entities
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));
-- Insert-only for the worker; voxrelay_api gets nothing until the API serves entities (Task 7.1).
GRANT SELECT, INSERT ON pii_entities TO voxrelay_app;

ALTER TABLE transcripts
    ADD CONSTRAINT transcripts_segments_masked_with_text
        CHECK ((segments_masked IS NULL) = (masked_text IS NULL)),
    ADD CONSTRAINT transcripts_segments_masked_is_array
        CHECK (segments_masked IS NULL OR jsonb_typeof(segments_masked) = 'array');
-- The worker may fill the masked columns, never touch the raw ones.
GRANT UPDATE (masked_text, segments_masked, masked_at) ON transcripts TO voxrelay_app;
