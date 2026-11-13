"""Task 2.2: failures applied through the fenced writes (counters, delays, give-up, stale leases).

`rand` is always zero so every backoff is 0 s: a retry is due at once and no test sleeps. Delays
that matter (`Retry-After`) come from the error itself.
"""

import pytest

from tests.integration.probes import LogProbe
from tests.integration.queue_fixtures import (
    force_expire,
    job_events,
    job_row,
    logged,
    seconds_from_now,
    seed_jobs,
)
from tests.integration.sqlutil import Conn
from voxrelay.queue.claim import LeaseLost, claim_next_job
from voxrelay.queue.errors import (
    AmbiguousError,
    GiveUp,
    PermanentError,
    RateLimitedError,
    Retry,
    RetryPolicy,
    StepError,
    TransientError,
)
from voxrelay.queue.model import Lease
from voxrelay.queue.retry import apply_failure

pytestmark = pytest.mark.db

LEASE_S = 30
MAX_ATTEMPTS = 6
RATE_LIMIT_BUDGET = 3
RETRY_AFTER_S = 120
RETRY_AFTER_LOW_S = 119
RETRY_AFTER_HIGH_S = 121
RATE_LIMITED_FIRST = 10
TRANSIENT_AFTER = 5
DURATION_MS = 7
MESSAGE_MARKER = "synthetic message marker"
LOG_FIELDS = ("job_id", "tenant_id", "recording_id", "step", "attempt", "error_class", "error_code")
DEFAULT_POLICY = RetryPolicy()


def _zero() -> float:
    return 0.0


def _claim(app: Conn, worker_id: str = "w-1") -> Lease:
    lease = claim_next_job(app, worker_id, LEASE_S)
    assert lease is not None, "expected a claimable job"
    return lease


def _fail(
    app: Conn,
    lease: Lease,
    error: StepError,
    policy: RetryPolicy = DEFAULT_POLICY,
    duration_ms: int | None = None,
) -> Retry | GiveUp:
    return apply_failure(
        app, lease, error.error, policy=policy, rand=_zero, duration_ms=duration_ms
    )


def test_exhausted_retries_mark_failed(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id

    results = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        lease = _claim(app_conn)
        assert lease.attempt == attempt
        results.append(_fail(app_conn, lease, TransientError("http_500", "http status=500")))
        row = job_row(admin_conn, job_id)
        if attempt < MAX_ATTEMPTS:
            assert (row["state"], row["attempts"]) == ("retry_wait", attempt)

    assert all(isinstance(result, Retry) for result in results[:-1])
    assert results[-1] == GiveUp()
    row = job_row(admin_conn, job_id)
    assert (row["state"], row["step"], row["attempts"]) == ("failed", "transcribe", MAX_ATTEMPTS)
    assert (row["last_error_class"], row["last_error_code"]) == ("transient", "http_500")
    assert row["last_error_message"] == "http status=500"
    events = job_events(admin_conn, job_id)
    assert [(e["outcome"], e["attempt"]) for e in events] == [
        ("transient", attempt) for attempt in range(1, MAX_ATTEMPTS + 1)
    ]
    assert claim_next_job(app_conn, "w-1", LEASE_S) is None


def test_rate_limited_waits_bounded_then_failed(admin_conn: Conn, app_conn: Conn) -> None:
    policy = RetryPolicy(max_rate_limit_waits=RATE_LIMIT_BUDGET)
    job_id = seed_jobs(admin_conn, 1)[0].job_id

    results = []
    for waits_before in range(RATE_LIMIT_BUDGET + 1):
        lease = _claim(app_conn)
        assert (lease.attempt, lease.rate_limited_waits) == (1, waits_before)
        results.append(_fail(app_conn, lease, RateLimitedError("http_429"), policy))
        row = job_row(admin_conn, job_id)
        if waits_before < RATE_LIMIT_BUDGET:
            assert (row["state"], row["attempts"]) == ("retry_wait", 0)
            assert row["rate_limited_waits"] == waits_before + 1

    assert all(isinstance(result, Retry) for result in results[:-1])
    assert results[-1] == GiveUp()
    row = job_row(admin_conn, job_id)
    assert row["state"] == "failed"
    assert row["last_error_class"] == "rate_limited"
    assert (row["attempts"], row["rate_limited_waits"]) == (1, RATE_LIMIT_BUDGET)
    assert [e["outcome"] for e in job_events(admin_conn, job_id)] == ["rate_limited"] * 4


def test_rate_limits_do_not_burn_attempts(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id

    for _ in range(RATE_LIMITED_FIRST):
        _fail(app_conn, _claim(app_conn), RateLimitedError("http_429"))
    for _ in range(TRANSIENT_AFTER):
        _fail(app_conn, _claim(app_conn), TransientError("http_503"))

    row = job_row(admin_conn, job_id)
    assert (row["state"], row["attempts"], row["rate_limited_waits"]) == (
        "retry_wait",
        TRANSIENT_AFTER,
        RATE_LIMITED_FIRST,
    )
    assert _fail(app_conn, _claim(app_conn), TransientError("http_503")) == GiveUp()
    assert job_row(admin_conn, job_id)["state"] == "failed"


def test_retry_after_is_honoured_in_next_run_at(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id
    lease = _claim(app_conn)

    result = _fail(app_conn, lease, RateLimitedError("http_429", retry_after_s=RETRY_AFTER_S))

    assert result == Retry(float(RETRY_AFTER_S), refund_attempt=True, count_rate_limit_wait=True)
    delay = seconds_from_now(admin_conn, job_id, "next_run_at")
    assert RETRY_AFTER_LOW_S <= delay <= RETRY_AFTER_HIGH_S
    assert claim_next_job(app_conn, "w-1", LEASE_S) is None


def test_ambiguous_failure_consumes_an_attempt(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id
    lease = _claim(app_conn)

    result = _fail(app_conn, lease, AmbiguousError("read_timeout"), duration_ms=DURATION_MS)

    assert result == Retry(0.0, refund_attempt=False, count_rate_limit_wait=False)
    row = job_row(admin_conn, job_id)
    assert (row["state"], row["attempts"], row["rate_limited_waits"]) == ("retry_wait", 1, 0)
    (event,) = job_events(admin_conn, job_id)
    assert (event["outcome"], event["error_code"]) == ("ambiguous", "read_timeout")
    assert event["duration_ms"] == DURATION_MS


def test_permanent_failure_fails_at_once(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id
    lease = _claim(app_conn)

    result = _fail(app_conn, lease, PermanentError("audio_truncated"))

    assert result == GiveUp()
    row = job_row(admin_conn, job_id)
    assert (row["state"], row["attempts"]) == ("failed", 1)
    assert (row["last_error_class"], row["last_error_code"]) == ("permanent", "audio_truncated")


@pytest.mark.parametrize(
    "error", [TransientError("http_500"), PermanentError("audio_truncated")], ids=["retry", "fail"]
)
def test_apply_failure_on_stale_lease_raises_lease_lost(
    admin_conn: Conn, app_conn: Conn, error: StepError
) -> None:
    job_id = seed_jobs(admin_conn, 1)[0].job_id
    stale = _claim(app_conn, "w-a")
    force_expire(admin_conn, job_id)
    _claim(app_conn, "w-b")
    row_before = job_row(admin_conn, job_id)
    events_before = job_events(admin_conn, job_id)

    with pytest.raises(LeaseLost):
        _fail(app_conn, stale, error)

    assert job_row(admin_conn, job_id) == row_before
    assert job_events(admin_conn, job_id) == events_before


def test_failure_logs_carry_codes_only(
    admin_conn: Conn, app_conn: Conn, log_probe: LogProbe
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    first = _claim(app_conn)
    _fail(app_conn, first, TransientError("http_500", MESSAGE_MARKER))
    second = _claim(app_conn)
    _fail(app_conn, second, PermanentError("audio_truncated", MESSAGE_MARKER))

    scheduled = logged(log_probe, "job.retry_scheduled")
    failed = logged(log_probe, "job.failed")

    assert len(scheduled) == 1
    assert len(failed) == 1
    for entry, lease, code, error_class in (
        (scheduled[0], first, "http_500", "transient"),
        (failed[0], second, "audio_truncated", "permanent"),
    ):
        assert all(field in entry for field in LOG_FIELDS), entry
        assert entry["job_id"] == str(job.job_id)
        assert entry["tenant_id"] == "demo"
        assert entry["recording_id"] == str(job.recording_id)
        assert entry["step"] == "transcribe"
        assert entry["attempt"] == lease.attempt
        assert (entry["error_class"], entry["error_code"]) == (error_class, code)
    dump = log_probe.dump()
    assert MESSAGE_MARKER not in dump
    assert "http status" not in dump
    assert str(first.token) not in dump
