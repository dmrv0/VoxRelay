-- Jobs and job events, plus claim_next_job(): the Postgres-backed queue (Task 2.1).
-- Worker ids are identifiers (letters, digits, . _ : -; at most 128): the same pattern guards the
-- claim argument and the locked_by / worker_id columns, so no free text can end up in them.
-- Runs as voxrelay_owner (see voxrelay.db.migrate). One job per recording; a worker owns a job only while
-- it holds an unexpired lease, and every completing write is fenced by the lease token.

CREATE TYPE job_step AS ENUM ('transcribe', 'mask', 'extract', 'crm_sync', 'done');
CREATE TYPE job_state AS ENUM ('queued', 'running', 'retry_wait', 'failed', 'done');
CREATE TYPE job_error_class AS ENUM ('transient', 'rate_limited', 'ambiguous', 'permanent');
CREATE TYPE job_outcome AS ENUM
    ('ok', 'transient', 'rate_limited', 'permanent', 'ambiguous', 'lease_lost', 'reprocess');

CREATE TABLE jobs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL REFERENCES tenants (id),
    recording_id uuid NOT NULL,
    step job_step NOT NULL DEFAULT 'transcribe',
    state job_state NOT NULL DEFAULT 'queued',
    -- Counted when a job is claimed (so a worker killed mid-step still uses one up); a
    -- rate-limited retry gives it back. Both counters restart with every step.
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    rate_limited_waits integer NOT NULL DEFAULT 0 CHECK (rate_limited_waits >= 0),
    next_run_at timestamptz NOT NULL DEFAULT now(),
    lease_token uuid,
    lease_until timestamptz,
    locked_by text CHECK (locked_by ~ '^[A-Za-z0-9._:-]{1,128}$'),
    -- Error codes are identifiers and messages are short constants: never free text from a step.
    last_error_class job_error_class,
    last_error_code text CHECK (last_error_code ~ '^[a-z0-9_]{1,64}$'),
    last_error_message text CHECK (length(last_error_message) <= 200),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),
    UNIQUE (tenant_id, recording_id),
    FOREIGN KEY (tenant_id, recording_id) REFERENCES recordings (tenant_id, id),
    CONSTRAINT jobs_running_has_lease CHECK (state <> 'running'
        OR (lease_token IS NOT NULL AND lease_until IS NOT NULL AND locked_by IS NOT NULL)),
    CONSTRAINT jobs_lease_only_while_running CHECK (state = 'running'
        OR (lease_token IS NULL AND lease_until IS NULL AND locked_by IS NULL)),
    CONSTRAINT jobs_done_iff_step_done CHECK ((state = 'done') = (step = 'done')),
    CONSTRAINT jobs_error_class_with_code CHECK
        ((last_error_class IS NULL) = (last_error_code IS NULL))
);
CREATE INDEX jobs_state_next_run_at ON jobs (state, next_run_at);

-- Append-only history. An identity column (not bigserial) needs no sequence grant for voxrelay_app.
CREATE TABLE job_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id text NOT NULL,
    job_id uuid NOT NULL,
    step job_step NOT NULL,
    attempt integer NOT NULL CHECK (attempt >= 0),
    outcome job_outcome NOT NULL,
    error_class job_error_class,
    error_code text CHECK (error_code ~ '^[a-z0-9_]{1,64}$'),
    message text CHECK (length(message) <= 200),
    duration_ms integer CHECK (duration_ms >= 0),
    worker_id text CHECK (worker_id ~ '^[A-Za-z0-9._:-]{1,128}$'),
    at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, job_id) REFERENCES jobs (tenant_id, id)
);
CREATE INDEX job_events_by_job ON job_events (tenant_id, job_id, id);

ALTER TABLE jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE jobs FORCE ROW LEVEL SECURITY;
CREATE POLICY jobs_tenant_isolation ON jobs
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

ALTER TABLE job_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE job_events FORCE ROW LEVEL SECURITY;
CREATE POLICY job_events_tenant_isolation ON job_events
    FOR ALL
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), ''));

-- No DELETE on jobs, no UPDATE or DELETE on job_events; voxrelay_api gets nothing yet.
GRANT SELECT, INSERT, UPDATE ON jobs TO voxrelay_app;
GRANT SELECT, INSERT ON job_events TO voxrelay_app;
-- What claim_next_job needs: it bypasses RLS (BYPASSRLS definer) because the tenant is not known
-- until a job is claimed.
GRANT SELECT, UPDATE ON jobs TO voxrelay_definer;
GRANT INSERT ON job_events TO voxrelay_definer;

-- Claim the oldest due job: queued/retry_wait whose next_run_at has passed, or running with an
-- expired lease (its worker is presumed dead). FOR UPDATE SKIP LOCKED keeps concurrent claimers
-- off each other's rows; a new random lease token fences the previous owner out. Taking over an
-- expired lease records a lease_lost event naming the old worker. Every column is qualified:
-- the OUT parameters of RETURNS TABLE share names with columns.
CREATE FUNCTION claim_next_job(p_worker_id text, p_lease_seconds integer)
    RETURNS TABLE (
        job_id uuid, tenant_id text, recording_id uuid, step job_step, attempt integer,
        rate_limited_waits integer, lease_token uuid, lease_until timestamptz
    )
    LANGUAGE plpgsql
    VOLATILE
    SECURITY DEFINER
    SET search_path = pg_catalog, public, pg_temp
AS $$
DECLARE
    v public.jobs%ROWTYPE;
BEGIN
    IF p_worker_id IS NULL OR p_worker_id !~ '^[A-Za-z0-9._:-]{1,128}$' THEN
        RAISE EXCEPTION 'invalid worker id' USING ERRCODE = '22023';
    END IF;
    IF p_lease_seconds IS NULL OR p_lease_seconds NOT BETWEEN 1 AND 3600 THEN
        RAISE EXCEPTION 'invalid lease' USING ERRCODE = '22023';
    END IF;

    SELECT j.* INTO v
      FROM public.jobs AS j
     WHERE (j.state IN ('queued', 'retry_wait') AND j.next_run_at <= now())
        OR (j.state = 'running' AND j.lease_until < now())
     ORDER BY j.next_run_at, j.id
     LIMIT 1
       FOR UPDATE SKIP LOCKED;
    IF NOT FOUND THEN
        RETURN;
    END IF;

    IF v.state = 'running' THEN
        INSERT INTO public.job_events (tenant_id, job_id, step, attempt, outcome, error_code,
                                       worker_id)
        VALUES (v.tenant_id, v.id, v.step, v.attempts, 'lease_lost', 'lease_expired',
                v.locked_by);
    END IF;

    UPDATE public.jobs AS j
       SET state = 'running',
           lease_token = gen_random_uuid(),
           lease_until = now() + make_interval(secs => p_lease_seconds),
           locked_by = p_worker_id,
           attempts = j.attempts + 1,
           updated_at = now()
     WHERE j.id = v.id
    RETURNING j.id, j.tenant_id, j.recording_id, j.step, j.attempts, j.rate_limited_waits,
              j.lease_token, j.lease_until
         INTO job_id, tenant_id, recording_id, step, attempt, rate_limited_waits,
              lease_token, lease_until;
    RETURN NEXT;
END;
$$;

-- Privileges first, owner last: after the hand-over voxrelay_owner can no longer grant on it.
-- voxrelay_api (the tenant-facing role) must never be able to claim jobs.
REVOKE EXECUTE ON FUNCTION claim_next_job(text, integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION claim_next_job(text, integer) TO voxrelay_app;
ALTER FUNCTION claim_next_job(text, integer) OWNER TO voxrelay_definer;
