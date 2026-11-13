"""Catalog-introspection helpers behind the RLS meta-tests.

All helpers take a superuser connection (they read `pg_catalog`) and look at schema `public` only.
"""

from tests.integration.sqlutil import Conn, column

# Tables that carry a `tenant_id` column, in schema public.
_TENANT_TABLES_SQL = """
SELECT c.relname
FROM pg_class AS c
JOIN pg_namespace AS n ON n.oid = c.relnamespace
WHERE n.nspname = 'public'
  AND c.relkind IN ('r', 'p')
  AND EXISTS (
    SELECT 1 FROM pg_attribute AS a
    WHERE a.attrelid = c.oid AND a.attname = 'tenant_id'
      AND a.attnum > 0 AND NOT a.attisdropped
  )
ORDER BY c.relname
"""

# A table is protected when RLS is enabled AND forced, at least one permissive policy exists, and
# EVERY permissive policy is tenant-scoped, each expression checked on its own: USING
# (ALL/SELECT/UPDATE/DELETE) and WITH CHECK (ALL/INSERT/UPDATE) must both mention the tenant
# setting through NULLIF (after a SET LOCAL ends the setting reads '' rather than NULL).
# Permissive policies are OR-ed together, so one lax policy next to a good one would open the
# table; restrictive policies only narrow access. `tenants` is the tenant table itself (no
# tenant_id column) and is held to the same standard.
_UNPROTECTED_SQL = """
SELECT c.relname
FROM pg_class AS c
JOIN pg_namespace AS n ON n.oid = c.relnamespace
WHERE n.nspname = 'public'
  AND c.relkind IN ('r', 'p')
  AND (
    c.relname = 'tenants'
    OR EXISTS (
      SELECT 1 FROM pg_attribute AS a
      WHERE a.attrelid = c.oid AND a.attname = 'tenant_id'
        AND a.attnum > 0 AND NOT a.attisdropped
    )
  )
  AND NOT (
    c.relrowsecurity
    AND c.relforcerowsecurity
    AND EXISTS (
      SELECT 1 FROM pg_policies AS p
      WHERE p.schemaname = n.nspname AND p.tablename = c.relname
        AND p.permissive = 'PERMISSIVE'
    )
    AND NOT EXISTS (
      SELECT 1 FROM pg_policies AS p
      WHERE p.schemaname = n.nspname AND p.tablename = c.relname
        AND p.permissive = 'PERMISSIVE'
        AND (
          (
            p.cmd IN ('ALL', 'SELECT', 'UPDATE', 'DELETE')
            AND NOT (
              COALESCE(position('app.tenant_id' IN p.qual) > 0, false)
              AND COALESCE(position('nullif' IN lower(p.qual)) > 0, false)
            )
          )
          OR (
            p.cmd IN ('ALL', 'INSERT', 'UPDATE')
            AND NOT (
              COALESCE(position('app.tenant_id' IN p.with_check) > 0, false)
              AND COALESCE(position('nullif' IN lower(p.with_check)) > 0, false)
            )
          )
        )
    )
  )
ORDER BY c.relname
"""

# Foreign keys between two tenant tables must carry tenant_id on both the child and parent side.
_FKS_MISSING_TENANT_SQL = """
WITH tenant_tables AS (
  SELECT c.oid
  FROM pg_class AS c
  JOIN pg_namespace AS n ON n.oid = c.relnamespace
  WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p')
    AND EXISTS (
      SELECT 1 FROM pg_attribute AS a
      WHERE a.attrelid = c.oid AND a.attname = 'tenant_id'
        AND a.attnum > 0 AND NOT a.attisdropped
    )
)
SELECT con.conname
FROM pg_constraint AS con
WHERE con.contype = 'f'
  AND con.conrelid IN (SELECT oid FROM tenant_tables)
  AND con.confrelid IN (SELECT oid FROM tenant_tables)
  AND NOT (
    EXISTS (
      SELECT 1 FROM pg_attribute AS a
      WHERE a.attrelid = con.conrelid AND a.attnum = ANY (con.conkey)
        AND a.attname = 'tenant_id'
    )
    AND EXISTS (
      SELECT 1 FROM pg_attribute AS a
      WHERE a.attrelid = con.confrelid AND a.attnum = ANY (con.confkey)
        AND a.attname = 'tenant_id'
    )
  )
ORDER BY con.conname
"""

_PUBLIC_TABLES_SQL = """
SELECT table_name FROM information_schema.tables
WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
ORDER BY table_name
"""


def public_tables(conn: Conn) -> list[str]:
    """Every base table in schema public."""
    return [str(name) for name in column(conn, _PUBLIC_TABLES_SQL)]


def tenant_tables(conn: Conn) -> list[str]:
    """Every public table that has a `tenant_id` column."""
    return [str(name) for name in column(conn, _TENANT_TABLES_SQL)]


def find_unprotected_tables(conn: Conn) -> list[str]:
    """Tenant tables (and `tenants`) lacking enabled+forced RLS or a tenant-scoped policy."""
    return [str(name) for name in column(conn, _UNPROTECTED_SQL)]


def find_fks_missing_tenant_id(conn: Conn) -> list[str]:
    """Names of tenant-to-tenant foreign keys that do not include `tenant_id` on both sides."""
    return [str(name) for name in column(conn, _FKS_MISSING_TENANT_SQL)]
