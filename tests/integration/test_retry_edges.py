"""Task 2.2 (builder): edges of `apply_failure` that the acceptance tests do not pin."""

import pytest

from tests.integration.probes import LogProbe
from tests.integration.queue_fixtures import force_expire, job_events, job_row, logged, seed_jobs
from tests.integration.sqlutil import Conn
from voxrelay.queue.claim import LeaseLost, claim_next_job
from voxrelay.queue.errors import PermanentError, Retry, StepError, TransientError
from voxrelay.queue.model import Lease
from voxrelay.queue.retry import apply_failure

pytestmark = pytest.mark.db

LEASE_S = 30
FIRST_BACKOFF_CEILING_S = 4.0  # default policy, attempt 1: min(300, 2 * 2**1)


def _zero() -> float:
    return 0.0


def _claim(app: Conn, worker_id: str = "w-1") -> Lease:
    lease = claim_next_job(app, worker_id, LEASE_S)
    assert lease is not None, "expected a claimable job"
    return lease


@pytest.mark.parametrize(
    "error", [TransientError("http_500"), PermanentError("audio_truncated")], ids=["retry", "fail"]
)
def test_stale_lease_logs_neither_retry_nor_failure(
    admin_conn: Conn, app_conn: Conn, log_probe: LogProbe, error: StepError
) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id
    stale = _claim(app_conn, "w-a")
    force_expire(admin_conn, job_id)
    _claim(app_conn, "w-b")

    with pytest.raises(LeaseLost):
        apply_failure(app_conn, stale, error.error, rand=_zero)

    assert logged(log_probe, "job.retry_scheduled") == []
    assert logged(log_probe, "job.failed") == []


def test_default_policy_and_jitter_schedule_a_bounded_retry(
    admin_conn: Conn, app_conn: Conn
) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id

    result = apply_failure(app_conn, _claim(app_conn), TransientError("http_500").error)

    assert isinstance(result, Retry)
    assert 0.0 <= result.delay_s <= FIRST_BACKOFF_CEILING_S
    assert job_row(admin_conn, job_id)["state"] == "retry_wait"


def test_an_invalid_counter_state_writes_nothing(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id
    lease = _claim(app_conn)
    broken = Lease(
        job_id=lease.job_id,
        tenant_id=lease.tenant_id,
        recording_id=lease.recording_id,
        step=lease.step,
        attempt=0,
        rate_limited_waits=lease.rate_limited_waits,
        token=lease.token,
        until=lease.until,
        worker_id=lease.worker_id,
    )

    with pytest.raises(ValueError):
        apply_failure(app_conn, broken, TransientError("http_500").error)

    assert job_row(admin_conn, job_id)["state"] == "running"
    assert job_events(admin_conn, job_id) == []
