-- API keys: only the SHA-256 of a key is stored. Runtime roles cannot read this table; they
-- resolve a key through authenticate_api_key(), a tiny SECURITY DEFINER function.

CREATE TABLE api_keys (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL REFERENCES tenants (id),
    key_hash bytea NOT NULL UNIQUE CHECK (octet_length(key_hash) = 32),
    prefix text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    revoked_at timestamptz,
    UNIQUE (tenant_id, id)
);

ALTER TABLE api_keys ENABLE ROW LEVEL SECURITY;
ALTER TABLE api_keys FORCE ROW LEVEL SECURITY;

CREATE POLICY api_keys_tenant_isolation ON api_keys
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

GRANT INSERT ON api_keys TO voxrelay_app;
GRANT SELECT ON api_keys TO voxrelay_definer;

CREATE FUNCTION authenticate_api_key(key_hash bytea) RETURNS text
    LANGUAGE sql
    STABLE
    SECURITY DEFINER
    SET search_path = pg_catalog, public, pg_temp
AS $$
    SELECT tenant_id FROM public.api_keys WHERE key_hash = $1 AND revoked_at IS NULL
$$;

-- Privileges first, owner last: after the hand-over voxrelay_owner can no longer grant on it.
REVOKE EXECUTE ON FUNCTION authenticate_api_key(bytea) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION authenticate_api_key(bytea) TO voxrelay_app, voxrelay_api;
ALTER FUNCTION authenticate_api_key(bytea) OWNER TO voxrelay_definer;
