"""Task 6.2: `require_lease` fences a mid-step write on the job's lease and locks the job row."""

import dataclasses
from collections.abc import Callable
from uuid import uuid4

import pytest
from psycopg import errors

from tests.integration.queue_fixtures import force_expire, job_row, seed_jobs, take_over
from tests.integration.sqlutil import Conn
from voxrelay.db.tenancy import tenant_tx
from voxrelay.queue.claim import LeaseLost, advance, claim_next_job, require_lease
from voxrelay.queue.model import Lease, Step

pytestmark = pytest.mark.db

LEASE_S = 30


def _claimed(admin: Conn, app: Conn, step: str = "crm_sync") -> Lease:
    seed_jobs(admin, 1, step=step)
    lease = claim_next_job(app, "w-1", LEASE_S)
    assert lease is not None
    return lease


def test_the_owner_passes(admin_conn: Conn, app_conn: Conn) -> None:
    lease = _claimed(admin_conn, app_conn)

    with tenant_tx(app_conn, lease.tenant_id) as tx:
        require_lease(tx, lease)  # raises LeaseLost for anyone but the owner


def test_a_wrong_token_is_lease_lost(admin_conn: Conn, app_conn: Conn) -> None:
    lease = _claimed(admin_conn, app_conn)
    forged = dataclasses.replace(lease, token=uuid4())

    with pytest.raises(LeaseLost) as excinfo, tenant_tx(app_conn, lease.tenant_id) as tx:
        require_lease(tx, forged)

    assert excinfo.value.job_id == lease.job_id
    assert str(lease.token) not in str(excinfo.value)


def test_a_takeover_fences_the_old_owner(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    lease = _claimed(admin_conn, app_conn)
    take_over(admin_conn, connect_app(), lease.job_id, "w-2")

    with pytest.raises(LeaseLost), tenant_tx(app_conn, lease.tenant_id) as tx:
        require_lease(tx, lease)


def test_a_lease_for_another_step_is_lease_lost(admin_conn: Conn, app_conn: Conn) -> None:
    lease = _claimed(admin_conn, app_conn)
    wrong_step = dataclasses.replace(lease, step=Step.EXTRACT)

    with pytest.raises(LeaseLost), tenant_tx(app_conn, lease.tenant_id) as tx:
        require_lease(tx, wrong_step)


def test_a_job_that_left_running_is_lease_lost(admin_conn: Conn, app_conn: Conn) -> None:
    lease = _claimed(admin_conn, app_conn)
    with tenant_tx(app_conn, lease.tenant_id) as tx:
        advance(tx, lease, duration_ms=1)

    with pytest.raises(LeaseLost), tenant_tx(app_conn, lease.tenant_id) as tx:
        require_lease(tx, lease)
    assert job_row(admin_conn, lease.job_id)["state"] == "done"


def test_another_tenant_context_cannot_see_the_job(admin_conn: Conn, app_conn: Conn) -> None:
    lease = _claimed(admin_conn, app_conn)

    with pytest.raises(LeaseLost), tenant_tx(app_conn, "acme") as tx:
        require_lease(tx, lease)


def test_the_job_row_is_locked_until_the_transaction_ends(admin_conn: Conn, app_conn: Conn) -> None:
    lease = _claimed(admin_conn, app_conn)
    force_expire(admin_conn, lease.job_id)  # leave the row alone afterwards

    with tenant_tx(app_conn, lease.tenant_id) as tx:
        require_lease(tx, lease)
        with pytest.raises(errors.LockNotAvailable):
            admin_conn.execute(
                "SELECT 1 FROM jobs WHERE id = %s FOR UPDATE NOWAIT", (lease.job_id,)
            )

    assert admin_conn.execute(
        "SELECT 1 FROM jobs WHERE id = %s FOR UPDATE NOWAIT", (lease.job_id,)
    ).fetchone() == (1,)
