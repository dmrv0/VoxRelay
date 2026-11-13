"""Task 2.1 (builder): the database itself refuses worker ids outside the allowed alphabet."""

from typing import Any

import pytest
from psycopg import errors

from tests.integration.queue_fixtures import insert_job
from tests.integration.sqlutil import Conn, insert_recording, scalar

pytestmark = pytest.mark.db

SQLSTATE_INVALID_PARAMETER = "22023"
MAX_WORKER_ID = 128
BAD_WORKER_IDS = ["w 1", "w/1", "w\n1", "w-1\n", "w\u00e9", "a" * (MAX_WORKER_ID + 1), ""]
GOOD_WORKER_IDS = ["aZ09._:-", "a" * MAX_WORKER_ID, "host-01.x_y:z"]
INSERT_EVENT = (
    "INSERT INTO job_events (tenant_id, job_id, step, attempt, outcome, worker_id)"
    " VALUES ('demo', %s, 'transcribe', 1, 'ok', %s)"
)


@pytest.mark.parametrize("worker_id", BAD_WORKER_IDS)
def test_claim_function_rejects_worker_ids_outside_the_alphabet(
    app_conn: Conn, worker_id: str
) -> None:
    with pytest.raises(errors.InvalidParameterValue) as excinfo:
        app_conn.execute("SELECT * FROM claim_next_job(%s, 30)", (worker_id,))

    assert excinfo.value.sqlstate == SQLSTATE_INVALID_PARAMETER


@pytest.mark.parametrize("worker_id", GOOD_WORKER_IDS)
def test_claim_function_accepts_the_whole_alphabet(app_conn: Conn, worker_id: str) -> None:
    assert app_conn.execute("SELECT * FROM claim_next_job(%s, 30)", (worker_id,)).fetchall() == []


@pytest.mark.parametrize("worker_id", BAD_WORKER_IDS[:-1])  # '' is rejected by length elsewhere
def test_running_jobs_cannot_record_a_bad_worker_id(admin_conn: Conn, worker_id: str) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")

    with pytest.raises(errors.CheckViolation):
        insert_job(admin_conn, "demo", recording, state="running", locked_by=worker_id)

    assert scalar(admin_conn, "SELECT count(*) FROM jobs") == 0


@pytest.mark.parametrize("worker_id", BAD_WORKER_IDS)
def test_events_cannot_record_a_bad_worker_id(admin_conn: Conn, worker_id: str) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    job_id = insert_job(admin_conn, "demo", recording)
    params: tuple[Any, ...] = (job_id, worker_id)

    with pytest.raises(errors.CheckViolation):
        admin_conn.execute(INSERT_EVENT, params)

    assert scalar(admin_conn, "SELECT count(*) FROM job_events") == 0


@pytest.mark.parametrize("worker_id", GOOD_WORKER_IDS)
def test_events_and_running_jobs_accept_the_whole_alphabet(
    admin_conn: Conn, worker_id: str
) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    job_id = insert_job(admin_conn, "demo", recording, state="running", locked_by=worker_id)

    admin_conn.execute(INSERT_EVENT, (job_id, worker_id))

    assert scalar(admin_conn, "SELECT count(*) FROM job_events") == 1
