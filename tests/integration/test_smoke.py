"""Task 1.1: the compose Postgres is reachable and is major version 16."""

import psycopg
import pytest

from voxrelay.config import load_settings

POSTGRES_MAJOR = 16
CONNECT_TIMEOUT_S = 15

pytestmark = pytest.mark.db


def test_postgres_reachable() -> None:
    settings = load_settings()

    with psycopg.connect(
        settings.admin_dsn("postgres"), autocommit=True, connect_timeout=CONNECT_TIMEOUT_S
    ) as conn:
        row = conn.execute("SELECT current_setting('server_version_num')::int / 10000").fetchone()

    assert row == (POSTGRES_MAJOR,)
