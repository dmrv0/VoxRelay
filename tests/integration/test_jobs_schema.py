"""Task 2.1: `jobs` / `job_events` schema (constraints, RLS, privileges, enums) against Postgres."""

from enum import StrEnum
from typing import Any, LiteralString
from uuid import UUID

import pytest
from psycopg import errors

from tests.integration.meta import (
    find_fks_missing_tenant_id,
    find_unprotected_tables,
    tenant_tables,
)
from tests.integration.queue_fixtures import insert_job, job_row, seed_jobs
from tests.integration.sqlutil import Conn, column, insert_recording, scalar
from voxrelay.db.tenancy import tenant_tx
from voxrelay.queue.model import ErrorClass, JobState, Outcome, Step

pytestmark = pytest.mark.db

FIVE_ATTEMPTS = 5
LONG_MESSAGE = "m" * 201
LONG_CODE = "a" * 65
ENUM_TYPES: dict[str, type[StrEnum]] = {
    "job_step": Step,
    "job_state": JobState,
    "job_error_class": ErrorClass,
    "job_outcome": Outcome,
}

INSERT_JOB = (
    "INSERT INTO jobs (tenant_id, recording_id, step, state, attempts, lease_token, lease_until,"
    " locked_by, last_error_class, last_error_code, last_error_message)"
    " VALUES (%(tenant)s, %(rec)s, %(step)s, %(state)s, %(attempts)s, %(token)s, %(until)s,"
    " %(locked_by)s, %(err_class)s, %(err_code)s, %(err_message)s)"
)
INSERT_EVENT = (
    "INSERT INTO job_events (tenant_id, job_id, step, attempt, outcome, error_class, error_code,"
    " message, duration_ms)"
    " VALUES (%(tenant)s, %(job)s, 'transcribe', %(attempt)s, 'transient', %(err_class)s,"
    " %(err_code)s, %(message)s, %(duration)s)"
)

# The same dict feeds every INSERT; each bad case overrides only what makes it invalid.
GOOD_JOB: dict[str, Any] = {
    "step": "transcribe",
    "state": "queued",
    "attempts": 0,
    "token": None,
    "until": None,
    "locked_by": None,
    "err_class": None,
    "err_code": None,
    "err_message": None,
}
GOOD_EVENT: dict[str, Any] = {
    "attempt": 1,
    "err_class": "transient",
    "err_code": "http_500",
    "message": None,
    "duration": 5,
}
RUNNING_WITHOUT_TOKEN: dict[str, Any] = {
    "state": "running",
    "until": "2030-01-01T00:00:00+00:00",
    "locked_by": "w-1",
}
QUEUED_WITH_TOKEN: dict[str, Any] = {
    "token": "00000000-0000-4000-8000-000000000001",
    "until": "2030-01-01T00:00:00+00:00",
    "locked_by": "w-1",
}
BAD_JOBS: dict[str, dict[str, Any]] = {
    "running_without_token": RUNNING_WITHOUT_TOKEN,
    "queued_with_lease": QUEUED_WITH_TOKEN,
    "done_state_not_done_step": {"state": "done", "step": "transcribe"},
    "done_step_not_done_state": {"step": "done", "state": "queued"},
    "error_code_is_free_text": {"err_class": "transient", "err_code": "HTTP 500"},
    "error_code_too_long": {"err_class": "transient", "err_code": LONG_CODE},
    "error_class_without_code": {"err_class": "transient"},
    "error_code_without_class": {"err_code": "http_500"},
    "negative_attempts": {"attempts": -1},
    "message_over_200_chars": {
        "err_class": "transient",
        "err_code": "http_500",
        "err_message": LONG_MESSAGE,
    },
}
BAD_EVENTS: dict[str, dict[str, Any]] = {
    "error_code_is_free_text": {"err_code": "HTTP 500"},
    "negative_attempt": {"attempt": -1},
    "negative_duration": {"duration": -1},
    "message_over_200_chars": {"message": LONG_MESSAGE},
}


def _job_params(demo_recording: UUID, **override: Any) -> dict[str, Any]:
    return {"tenant": "demo", "rec": demo_recording, **GOOD_JOB, **override}


def _event_params(job_id: UUID, tenant: str = "demo", **override: Any) -> dict[str, Any]:
    return {"tenant": tenant, "job": job_id, **GOOD_EVENT, **override}


def test_jobs_tables_protected(admin_conn: Conn) -> None:
    assert {"jobs", "job_events"} <= set(tenant_tables(admin_conn))

    assert find_unprotected_tables(admin_conn) == []
    assert find_fks_missing_tenant_id(admin_conn) == []


@pytest.mark.parametrize("override", list(BAD_JOBS.values()), ids=list(BAD_JOBS))
def test_jobs_check_constraints(admin_conn: Conn, override: dict[str, Any]) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")

    with pytest.raises(errors.CheckViolation):
        admin_conn.execute(INSERT_JOB, _job_params(recording, **override))

    assert scalar(admin_conn, "SELECT count(*) FROM jobs") == 0


def test_jobs_accept_a_well_formed_row(admin_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")

    admin_conn.execute(INSERT_JOB, _job_params(recording))

    assert scalar(admin_conn, "SELECT count(*) FROM jobs") == 1


def test_one_job_per_recording(admin_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    admin_conn.execute(INSERT_JOB, _job_params(recording))

    with pytest.raises(errors.UniqueViolation):
        admin_conn.execute(INSERT_JOB, _job_params(recording))


@pytest.mark.parametrize("override", list(BAD_EVENTS.values()), ids=list(BAD_EVENTS))
def test_job_events_check_constraints(admin_conn: Conn, override: dict[str, Any]) -> None:
    job = seed_jobs(admin_conn, 1)[0]

    with pytest.raises(errors.CheckViolation):
        admin_conn.execute(INSERT_EVENT, _event_params(job.job_id, **override))

    assert scalar(admin_conn, "SELECT count(*) FROM job_events") == 0


def test_cross_tenant_fk_rejected_for_jobs(admin_conn: Conn) -> None:
    demo_recording = insert_recording(admin_conn, "demo", "call_001")
    demo_job = insert_job(admin_conn, "demo", demo_recording)

    with pytest.raises(errors.ForeignKeyViolation):
        admin_conn.execute(INSERT_JOB, {**_job_params(demo_recording), "tenant": "acme"})
    with pytest.raises(errors.ForeignKeyViolation):
        admin_conn.execute(INSERT_EVENT, _event_params(demo_job, tenant="acme"))


def test_tenant_cannot_update_other_tenants_job(admin_conn: Conn, app_conn: Conn) -> None:
    job = seed_jobs(admin_conn, 1)[0]

    with tenant_tx(app_conn, "acme") as scoped:
        result = scoped.execute(
            "UPDATE jobs SET attempts = %s WHERE id = %s", (FIVE_ATTEMPTS, job.job_id)
        )
        assert result.rowcount == 0
        assert scoped.execute("SELECT count(*) FROM jobs").fetchone() == (0,)

    assert job_row(admin_conn, job.job_id)["attempts"] == 0


def test_tenant_sees_only_its_own_jobs(admin_conn: Conn, app_conn: Conn) -> None:
    seed_jobs(admin_conn, 4, tenants=("demo", "acme"))

    with tenant_tx(app_conn, "demo") as scoped:
        tenants = column(scoped, "SELECT DISTINCT tenant_id FROM jobs")
    assert tenants == ["demo"]
    assert column(app_conn, "SELECT id FROM jobs") == []  # no tenant context: fail closed


def test_job_tables_privileges(admin_conn: Conn, app_conn: Conn, api_conn: Conn) -> None:
    seed_jobs(admin_conn, 1)

    for statement in (
        "DELETE FROM jobs",
        "UPDATE job_events SET attempt = 1",
        "DELETE FROM job_events",
    ):
        with pytest.raises(errors.InsufficientPrivilege):
            app_conn.execute(statement)
    # Task 7.1 (migration 0014): the API reads the status columns of jobs and nothing else.
    api_denied: tuple[LiteralString, ...] = (
        "SELECT count(*) FROM job_events",
        "SELECT * FROM claim_next_job('w', 30)",
        "SELECT * FROM jobs",
        "SELECT lease_token FROM jobs",
        "SELECT lease_until FROM jobs",
        "SELECT locked_by FROM jobs",
        "SELECT last_error_message FROM jobs",
        "SELECT id FROM jobs",
        "SELECT created_at FROM jobs",
        "UPDATE jobs SET attempts = 9",
        "DELETE FROM jobs",
        "INSERT INTO jobs (tenant_id, recording_id) VALUES ('demo', gen_random_uuid())",
    )
    for statement in api_denied:
        with pytest.raises(errors.InsufficientPrivilege):
            api_conn.execute(statement)
    with tenant_tx(api_conn, "demo") as scoped:
        status = scoped.execute(
            "SELECT tenant_id, recording_id, step, state, attempts, rate_limited_waits,"
            " last_error_class, last_error_code, next_run_at, updated_at FROM jobs"
        ).fetchall()
    assert len(status) == 1


def test_app_can_append_job_event(admin_conn: Conn, app_conn: Conn) -> None:
    job = seed_jobs(admin_conn, 1)[0]

    with tenant_tx(app_conn, "demo") as scoped:
        row = scoped.execute(
            "INSERT INTO job_events (tenant_id, job_id, step, attempt, outcome)"
            " VALUES ('demo', %s, 'transcribe', 1, 'ok') RETURNING id",
            (job.job_id,),
        ).fetchone()

    assert row is not None
    assert isinstance(row[0], int)
    assert scalar(admin_conn, "SELECT count(*) FROM job_events") == 1


def test_job_events_id_is_an_identity_column(admin_conn: Conn) -> None:
    row = admin_conn.execute(
        "SELECT is_identity, identity_generation FROM information_schema.columns"
        " WHERE table_name = 'job_events' AND column_name = 'id'"
    ).fetchone()

    assert row == ("YES", "ALWAYS")


@pytest.mark.parametrize("type_name", list(ENUM_TYPES))
def test_enum_labels_match_the_python_enums(admin_conn: Conn, type_name: str) -> None:
    labels = column(
        admin_conn,
        "SELECT e.enumlabel FROM pg_enum AS e JOIN pg_type AS t ON t.oid = e.enumtypid"
        " WHERE t.typname = %s ORDER BY e.enumsortorder",
        (type_name,),
    )

    assert labels == [member.value for member in ENUM_TYPES[type_name]]


def test_polling_index_exists(admin_conn: Conn) -> None:
    definition = scalar(
        admin_conn,
        "SELECT indexdef FROM pg_indexes WHERE schemaname = 'public'"
        " AND indexname = 'jobs_state_next_run_at'",
    )

    assert "(state, next_run_at)" in definition
