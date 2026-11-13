-- Tenants. Runs as voxrelay_owner (see voxrelay.db.migrate); roles already exist.
-- A tenant may only see its own row: forced RLS keyed on the transaction's tenant context.

CREATE TABLE tenants (
    id text PRIMARY KEY CHECK (id ~ '^[a-z][a-z0-9_-]{0,62}$'),
    name text NOT NULL,
    crm_base_url text,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Seed before RLS is enabled: afterwards no row is visible or writable without a tenant context.
INSERT INTO tenants (id, name) VALUES
    ('demo', 'VoxRelay Call Center'),
    ('acme', 'Acme Test Tenant')
ON CONFLICT DO NOTHING;

ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenants FORCE ROW LEVEL SECURITY;

-- NULLIF: once SET LOCAL ends, current_setting() reads '' (not NULL); '' must match nothing.
CREATE POLICY tenants_isolation ON tenants
    FOR ALL
    USING (id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (id = NULLIF(current_setting('app.tenant_id', true), ''));

GRANT SELECT ON tenants TO voxrelay_app, voxrelay_api;
