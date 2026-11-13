"""Task 6.1: the shared Postgres rate limiter serialises callers across connections."""

import itertools
import threading
import time
import uuid
from collections.abc import Callable

import psycopg
import pytest

from tests.integration.sqlutil import Conn, column, scalar
from voxrelay.crm.limiter import PostgresRateLimiter

pytestmark = pytest.mark.db

Factory = Callable[[], Conn]
FAST_MS = 50
N_ACQUIRES = 30  # 3 threads x 10
INTERVAL_S = 0.6
MIN_GAP_S = 0.58
NO_WAIT_S = 0.05
TINY_WAIT_S = 0.02
WAIT_300_LOW_S, WAIT_300_HIGH_S = 0.2, 0.3
ODD_INTERVAL_MS = 120
PENALTY_FLOOR_S = 0.95
LONG_QUEUE_S = 4.0
PENALIZED_FLOOR_S = 0.9
UPDATED_INTERVAL_MS = 20


def _res(prefix: str = "crm") -> str:
    return f"{prefix}:http://t61-{uuid.uuid4().hex[:10]}"


def test_three_threads_ten_acquires_spaced_600ms(
    connect_app: Factory, connect_admin: Factory
) -> None:
    resource = _res()
    admin = connect_admin()
    started_db = scalar(admin, "SELECT clock_timestamp()")
    stamps: list[float] = []
    lock = threading.Lock()
    errors: list[BaseException] = []

    def work() -> None:
        try:
            limiter = PostgresRateLimiter(connect_app, resource)
            for _ in range(10):
                limiter.acquire()
                with lock:
                    stamps.append(time.monotonic())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors
    assert len(stamps) == N_ACQUIRES
    stamps.sort()
    gaps = [b - a for a, b in itertools.pairwise(stamps)]
    assert min(gaps) >= MIN_GAP_S, gaps
    assert stamps[-1] - stamps[0] >= (N_ACQUIRES - 1) * INTERVAL_S - TINY_WAIT_S
    # DB side: 30 reservations advanced next_at by exactly 30 * 600 ms from the first reservation.
    advanced = scalar(
        admin,
        "SELECT extract(epoch FROM (next_at - %s)) FROM rate_limits WHERE resource = %s",
        (started_db, resource),
    )
    assert advanced >= N_ACQUIRES * INTERVAL_S - 0.01


def test_first_acquire_does_not_sleep(connect_app: Factory) -> None:
    limiter = PostgresRateLimiter(connect_app, _res())
    assert limiter.acquire() < NO_WAIT_S


def test_idle_resource_does_not_accumulate_debt(connect_app: Factory) -> None:
    limiter = PostgresRateLimiter(connect_app, _res(), FAST_MS)
    limiter.acquire()
    time.sleep(2)
    assert limiter.acquire() < TINY_WAIT_S


def test_second_immediate_acquire_waits_one_interval(connect_app: Factory) -> None:
    slept: list[float] = []
    limiter = PostgresRateLimiter(connect_app, _res(), 300, sleep=slept.append)
    limiter.acquire()
    waited = limiter.acquire()
    assert WAIT_300_LOW_S < waited <= WAIT_300_HIGH_S
    assert slept[-1] == pytest.approx(waited)


def test_acquire_persists_interval_ms(connect_app: Factory, connect_admin: Factory) -> None:
    resource = _res()
    PostgresRateLimiter(connect_app, resource, ODD_INTERVAL_MS).acquire()
    value = scalar(
        connect_admin(), "SELECT interval_ms FROM rate_limits WHERE resource = %s", (resource,)
    )
    assert value == ODD_INTERVAL_MS


def test_penalize_pushes_every_caller(connect_app: Factory) -> None:
    resource = _res()
    first = PostgresRateLimiter(connect_app, resource, FAST_MS)
    other = PostgresRateLimiter(connect_app, resource, FAST_MS)
    first.acquire()
    first.penalize(1.0)
    assert other.acquire() >= PENALTY_FLOOR_S


def test_penalize_never_shortens_a_longer_queue(
    connect_app: Factory, connect_admin: Factory
) -> None:
    resource = _res()
    limiter = PostgresRateLimiter(connect_app, resource, FAST_MS)
    limiter.penalize(5.0)
    limiter.penalize(0.1)
    remaining = scalar(
        connect_admin(),
        "SELECT extract(epoch FROM (next_at - clock_timestamp())) FROM rate_limits"
        " WHERE resource = %s",
        (resource,),
    )
    assert remaining > LONG_QUEUE_S


def test_penalize_on_fresh_resource_is_not_lost(connect_app: Factory) -> None:
    resource = _res()
    PostgresRateLimiter(connect_app, resource, FAST_MS).penalize(1.0)
    assert PostgresRateLimiter(connect_app, resource, FAST_MS).acquire() >= PENALIZED_FLOOR_S


@pytest.mark.parametrize("seconds", [-1.0, float("nan"), float("inf"), 3601.0])
def test_penalize_rejects_bad_seconds(connect_app: Factory, seconds: float) -> None:
    limiter = PostgresRateLimiter(connect_app, _res(), FAST_MS)
    with pytest.raises(ValueError):
        limiter.penalize(seconds)


def test_resources_are_independent(connect_app: Factory) -> None:
    a = PostgresRateLimiter(connect_app, _res(), 2000)
    b = PostgresRateLimiter(connect_app, _res(), 2000)
    a.acquire()
    assert a.acquire() > 1.0
    assert b.acquire() < NO_WAIT_S


def test_no_transaction_left_open(connect_app: Factory, connect_admin: Factory) -> None:
    conns: list[Conn] = []

    def tracked() -> Conn:
        conn = connect_app()
        conns.append(conn)
        return conn

    limiter = PostgresRateLimiter(tracked, _res(), FAST_MS)
    limiter.acquire()
    limiter.acquire()
    limiter.penalize(0.01)
    assert conns
    for conn in conns:
        if not conn.closed:
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
    states = column(
        connect_admin(),
        "SELECT state FROM pg_stat_activity WHERE usename = 'voxrelay_app'"
        " AND datname = current_database()",
    )
    assert "idle in transaction" not in states


def test_acquire_does_not_hold_a_transaction_while_sleeping(
    connect_app: Factory, connect_admin: Factory
) -> None:
    resource = _res()
    seen: list[list[str]] = []
    admin = connect_admin()

    def probing_sleep(_seconds: float) -> None:
        seen.append(
            column(
                admin,
                "SELECT state FROM pg_stat_activity WHERE usename = 'voxrelay_app'"
                " AND datname = current_database()",
            )
        )

    limiter = PostgresRateLimiter(connect_app, resource, 300, sleep=probing_sleep)
    limiter.acquire()
    limiter.acquire()
    assert seen
    assert all("idle in transaction" not in states for states in seen)


def test_app_role_grants(app_conn: Conn, api_conn: Conn) -> None:
    resource = _res()
    app_conn.execute(
        "INSERT INTO rate_limits (resource, next_at, interval_ms) VALUES (%s, now(), 10)",
        (resource,),
    )
    app_conn.execute("UPDATE rate_limits SET interval_ms = 20 WHERE resource = %s", (resource,))
    stored = scalar(
        app_conn, "SELECT interval_ms FROM rate_limits WHERE resource = %s", (resource,)
    )
    assert stored == UPDATED_INTERVAL_MS
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM rate_limits WHERE resource = %s", (resource,))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        api_conn.execute("SELECT count(*) FROM rate_limits")


def test_table_has_no_tenant_id_and_no_rls(admin_conn: Conn) -> None:
    cols = column(
        admin_conn,
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'rate_limits'",
    )
    assert set(cols) == {"resource", "next_at", "interval_ms", "updated_at"}
    assert (
        scalar(admin_conn, "SELECT relrowsecurity FROM pg_class WHERE relname = 'rate_limits'")
        is False
    )


@pytest.mark.parametrize(
    ("resource", "interval"),
    [("nocolon", 10), ("CRM:x", 10), ("crm:has space", 10), ("crm:x", 0), ("crm:x", 60001)],
)
def test_check_constraints_reject_bad_rows(admin_conn: Conn, resource: str, interval: int) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        admin_conn.execute(
            "INSERT INTO rate_limits (resource, next_at, interval_ms) VALUES (%s, now(), %s)",
            (resource, interval),
        )
