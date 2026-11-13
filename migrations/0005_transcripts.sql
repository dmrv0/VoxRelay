-- Transcripts: one row per recording, the raw text only ever stored encrypted (Task 3.1).
-- Runs as voxrelay_owner (see voxrelay.db.migrate). raw_ciphertext is AES-256-GCM (tag included), sealed
-- with an AAD that binds it to the tenant and recording (voxrelay.crypto); the key is never in the
-- database. The masked columns stay NULL until Phase 4 fills them.

CREATE TABLE transcripts (
    tenant_id text NOT NULL REFERENCES tenants (id),
    recording_id uuid NOT NULL,
    provider text NOT NULL CHECK (provider ~ '^[a-z0-9_]{1,32}$'),
    model text NOT NULL CHECK (model ~ '^[A-Za-z0-9._:/-]{1,128}$'),
    language text NOT NULL CHECK (language ~ '^[A-Za-z-]{1,16}$'),
    -- Seconds of audio from the WAV header, not from the provider. `<= 86400` also rejects NaN
    -- and infinity (Postgres sorts NaN above every number).
    duration_s double precision NOT NULL CHECK (duration_s >= 0 AND duration_s <= 86400),
    raw_ciphertext bytea NOT NULL CHECK (octet_length(raw_ciphertext) >= 16),  -- the GCM tag
    raw_nonce bytea NOT NULL CHECK (octet_length(raw_nonce) = 12),
    key_id text NOT NULL CHECK (key_id ~ '^[A-Za-z0-9._-]{1,64}$'),
    masked_text text,                 -- Phase 4
    segments_masked jsonb,            -- Phase 4
    created_at timestamptz NOT NULL DEFAULT now(),
    masked_at timestamptz,            -- Phase 4
    PRIMARY KEY (tenant_id, recording_id),
    FOREIGN KEY (tenant_id, recording_id) REFERENCES recordings (tenant_id, id),
    CONSTRAINT transcripts_masked_together CHECK ((masked_text IS NULL) = (masked_at IS NULL))
);

ALTER TABLE transcripts ENABLE ROW LEVEL SECURITY;
ALTER TABLE transcripts FORCE ROW LEVEL SECURITY;
CREATE POLICY transcripts_tenant_isolation ON transcripts
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

-- The worker stores a transcript once and never rewrites it (Phase 4 adds a column-level UPDATE
-- for the masked columns only). The API role reads everything except the encrypted columns.
GRANT SELECT, INSERT ON transcripts TO voxrelay_app;
GRANT SELECT (tenant_id, recording_id, provider, model, language, duration_s,
              masked_text, segments_masked, created_at, masked_at) ON transcripts TO voxrelay_api;
