"""Task 2.4 (review finding, R10): a frozen client must not pin a job's row lock for ever.

A worker frozen (SIGSTOP, a paused VM, a network partition) between its heartbeat `UPDATE` and the
`COMMIT` leaves its backend idle in a transaction that holds the job's row lock. `claim_next_job`
uses `FOR UPDATE SKIP LOCKED`, so it skips that row until the server drops the session. The
runtime roles therefore get a role-level `idle_in_transaction_session_timeout` (set by `migrate`).
"""

from collections.abc import Callable
from datetime import timedelta
from uuid import UUID

import psycopg
import pytest

from tests.integration.pg_activity import claim_polls_seen, idle_in_transaction_count
from tests.integration.queue_fixtures import insert_job, job_events, wait_until
from tests.integration.sqlutil import Conn, insert_recording, scalar
from voxrelay.queue.claim import claim_next_job

pytestmark = pytest.mark.db

ROLE_DEFAULT = "30s"
ROLE_SETTING = f"idle_in_transaction_session_timeout={ROLE_DEFAULT}"
TEST_TIMEOUT = "2s"  # the same mechanism, shortened for this session so the test is fast
EXPIRED = timedelta(seconds=-5)
TERMINATED_S = 15.0
SETTLE_S = 5.0
LEASE_S = 30


def _backend_alive(admin: Conn, pid: int) -> bool:
    return bool(scalar(admin, "SELECT count(*) FROM pg_stat_activity WHERE pid = %s", (pid,)))


def _freeze_with_row_lock(conn: Conn, job_id: UUID) -> None:
    """Open a tenant transaction, lock the job's row and go idle without committing."""
    conn.execute("BEGIN")
    conn.execute("SELECT set_config('app.tenant_id', 'demo', true)")
    conn.execute("SELECT 1 FROM jobs WHERE id = %s FOR UPDATE", (job_id,))


@pytest.mark.parametrize("role", ["voxrelay_app", "voxrelay_api"])
def test_runtime_roles_have_a_bounded_idle_in_transaction_timeout(
    admin_conn: Conn, app_conn: Conn, api_conn: Conn, role: str
) -> None:
    connection = app_conn if role == "voxrelay_app" else api_conn

    assert scalar(connection, "SHOW idle_in_transaction_session_timeout") == ROLE_DEFAULT
    stored = scalar(
        admin_conn,
        "SELECT s.setconfig FROM pg_db_role_setting AS s JOIN pg_roles AS r ON r.oid = s.setrole"
        " WHERE r.rolname = %s AND s.setdatabase = 0",
        (role,),
    )
    assert ROLE_SETTING in stored


def test_privileged_roles_keep_the_server_default(admin_conn: Conn) -> None:
    assert scalar(admin_conn, "SHOW idle_in_transaction_session_timeout") == "0"


def test_frozen_transaction_is_terminated_and_the_job_becomes_claimable(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    job_id = insert_job(
        admin_conn, "demo", recording, state="running", lease_until=EXPIRED, locked_by="w-frozen"
    )
    frozen = connect_app()
    frozen.execute(f"SET idle_in_transaction_session_timeout = '{TEST_TIMEOUT}'")
    pid = frozen.info.backend_pid
    _freeze_with_row_lock(frozen, job_id)

    assert claim_next_job(app_conn, "w-probe", LEASE_S) is None  # SKIP LOCKED passes it by

    wait_until(
        lambda: not _backend_alive(admin_conn, pid),
        timeout_s=TERMINATED_S,
        what="the server to end the idle transaction",
    )
    lease = claim_next_job(app_conn, "w-probe", LEASE_S)

    assert lease is not None
    assert (lease.job_id, lease.worker_id) == (job_id, "w-probe")
    (event,) = job_events(admin_conn, job_id)
    assert (event["outcome"], event["error_code"], event["worker_id"]) == (
        "lease_lost",
        "lease_expired",
        "w-frozen",
    )
    with pytest.raises(psycopg.Error):
        frozen.execute("SELECT 1")


def test_activity_helpers_see_what_the_kill_tests_wait_for(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], test_database: str
) -> None:
    # Sessions of earlier tests may take a moment to disappear from pg_stat_activity.
    wait_until(
        lambda: (
            idle_in_transaction_count(admin_conn, test_database) == 0
            and claim_polls_seen(admin_conn, test_database) == 0
        ),
        timeout_s=SETTLE_S,
        what="earlier sessions to leave pg_stat_activity",
    )

    claim_next_job(app_conn, "w-probe", LEASE_S)  # an empty poll: the backend is left idle
    holder = connect_app()
    holder.execute("BEGIN")
    holder.execute("SELECT 1")

    assert claim_polls_seen(admin_conn, test_database) == 1
    assert idle_in_transaction_count(admin_conn, test_database) == 1
    holder.execute("ROLLBACK")
    assert idle_in_transaction_count(admin_conn, test_database) == 0
