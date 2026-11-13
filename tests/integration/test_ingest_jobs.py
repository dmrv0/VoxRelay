"""Task 2.1: every ingested recording gets exactly one job, atomically (library + CLI)."""

from datetime import datetime
from pathlib import Path

import psycopg
import pytest

from tests.integration.queue_fixtures import count_jobs, job_row
from tests.integration.sqlutil import Conn, insert_recording, scalar
from tests.integration.transcribe_fixtures import TEST_KEY_B64, fixed_cipher
from tests.support import MANIFEST_PATH, SAMPLE_COUNT, manifest_entry, write_audio, write_manifest
from voxrelay import ingest as ingest_module
from voxrelay.cli import main
from voxrelay.db.tenancy import TenantContextError, tenant_tx
from voxrelay.ingest import FileFacts, ManifestRecording, upsert_recording
from voxrelay.queue.claim import claim_next_job
from voxrelay.queue.jobs import ensure_job
from voxrelay.queue.model import Step
from voxrelay.seed import seed_acme

pytestmark = pytest.mark.db


@pytest.fixture(autouse=True)
def _transcript_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ingest --seed-acme` seals the synthetic transcripts: it needs TRANSCRIPT_KEY (Task 4.2)."""
    monkeypatch.setenv("TRANSCRIPT_KEY", TEST_KEY_B64)


ACME_RECORDINGS = 3
RECORDED_AT = datetime.fromisoformat("2027-03-05T08:55:00+03:00")
LEASE_S = 30
EXIT_OK = 0
FAILED_ROW = (
    "UPDATE jobs SET state = 'failed', step = 'crm_sync', attempts = 3,"
    " last_error_class = 'permanent', last_error_code = 'http_422',"
    " last_error_message = 'synthetic' WHERE recording_id = %s"
)
JOB_FOR = "SELECT id FROM jobs WHERE tenant_id = %s AND recording_id = %s"


def _real_args(*extra: str) -> list[str]:
    return ["ingest", "--manifest", str(MANIFEST_PATH), *extra]


def _recording(external_id: str = "call_a", tenant_id: str = "demo") -> ManifestRecording:
    return ManifestRecording(
        id=external_id,
        tenant_id=tenant_id,
        file=f"recordings/{external_id}.wav",
        language="tr",
        channel="phone",
        recorded_at=RECORDED_AT,
    )


def _one_entry_manifest(tmp_path: Path, *, with_audio: bool) -> Path:
    if with_audio:
        write_audio(tmp_path / "recordings" / "call_a.wav")
    return write_manifest(tmp_path / "manifest.json", [manifest_entry("call_a")])


def test_ingest_enqueues_one_job_per_recording(admin_conn: Conn, cli_env: str) -> None:
    assert main(_real_args()) == EXIT_OK
    assert main(_real_args()) == EXIT_OK

    rows = admin_conn.execute(
        "SELECT tenant_id, step, state, attempts FROM jobs ORDER BY tenant_id"
    ).fetchall()
    assert rows == [("demo", "transcribe", "queued", 0)] * SAMPLE_COUNT
    assert (
        scalar(
            admin_conn,
            "SELECT count(*) FROM recordings AS r LEFT JOIN jobs AS j ON j.recording_id = r.id"
            " WHERE j.id IS NULL",
        )
        == 0
    )


def test_reingest_keeps_existing_job_state(admin_conn: Conn, cli_env: str) -> None:
    main(_real_args())
    recording_id = scalar(admin_conn, "SELECT id FROM recordings WHERE external_id = 'call_003'")
    admin_conn.execute(FAILED_ROW, (recording_id,))
    job_id = scalar(admin_conn, JOB_FOR, ("demo", recording_id))
    before = job_row(admin_conn, job_id)

    assert main(_real_args()) == EXIT_OK

    assert job_row(admin_conn, job_id) == before
    assert before["state"] == "failed"
    assert count_jobs(admin_conn) == SAMPLE_COUNT


def test_recording_and_job_are_atomic(
    admin_conn: Conn, app_conn: Conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> bool:
        raise RuntimeError("enqueue failed")

    monkeypatch.setattr(ingest_module, "ensure_job", boom)

    with pytest.raises(RuntimeError, match="enqueue failed"):
        upsert_recording(app_conn, "demo", _recording(), FileFacts(None, None))

    assert scalar(admin_conn, "SELECT count(*) FROM recordings") == 0
    assert count_jobs(admin_conn) == 0


def test_upsert_enqueues_a_job_for_an_existing_recording_without_one(
    admin_conn: Conn, app_conn: Conn
) -> None:
    existing = insert_recording(admin_conn, "demo", "call_a")

    recording_id, inserted = upsert_recording(app_conn, "demo", _recording(), FileFacts(None, None))

    assert (recording_id, inserted) == (existing, False)
    row = admin_conn.execute(
        "SELECT step, state, attempts FROM jobs WHERE recording_id = %s", (existing,)
    ).fetchone()
    assert row == ("transcribe", "queued", 0)


def test_upsert_with_initial_step_done_creates_a_done_job(admin_conn: Conn, app_conn: Conn) -> None:
    recording_id, _ = upsert_recording(
        app_conn, "demo", _recording(), FileFacts(None, None), initial_step=Step.DONE
    )

    row = admin_conn.execute(
        "SELECT step, state FROM jobs WHERE recording_id = %s", (recording_id,)
    ).fetchone()
    assert row == ("done", "done")


def test_missing_audio_recording_is_enqueued(
    admin_conn: Conn, cli_env: str, tmp_path: Path
) -> None:
    manifest = _one_entry_manifest(tmp_path, with_audio=False)

    assert main(["ingest", "--manifest", str(manifest)]) == EXIT_OK

    row = admin_conn.execute(
        "SELECT r.audio_sha256, j.step, j.state FROM recordings AS r"
        " JOIN jobs AS j ON j.recording_id = r.id"
    ).fetchone()
    assert row == (None, "transcribe", "queued")


def test_acme_seed_jobs_are_done(admin_conn: Conn, cli_env: str, tmp_path: Path) -> None:
    manifest = _one_entry_manifest(tmp_path, with_audio=True)

    assert main(["ingest", "--manifest", str(manifest), "--seed-acme"]) == EXIT_OK

    acme = admin_conn.execute(
        "SELECT step, state FROM jobs WHERE tenant_id = 'acme' ORDER BY recording_id"
    ).fetchall()
    assert acme == [("done", "done")] * ACME_RECORDINGS
    demo = admin_conn.execute("SELECT step, state FROM jobs WHERE tenant_id = 'demo'").fetchall()
    assert demo == [("transcribe", "queued")]


def test_acme_seed_alone_leaves_nothing_to_claim(admin_conn: Conn, app_conn: Conn) -> None:
    seed_acme(app_conn, fixed_cipher())
    seed_acme(app_conn, fixed_cipher())

    assert count_jobs(admin_conn) == ACME_RECORDINGS
    assert count_jobs(admin_conn, "done") == ACME_RECORDINGS
    assert claim_next_job(app_conn, "w-1", LEASE_S) is None


def test_ensure_job_is_idempotent_and_never_overwrites(admin_conn: Conn, app_conn: Conn) -> None:
    recording_id = insert_recording(admin_conn, "demo", "call_a")

    with tenant_tx(app_conn, "demo") as tx:
        first = ensure_job(tx, "demo", recording_id)
        second = ensure_job(tx, "demo", recording_id, step=Step.DONE)

    assert (first, second) == (True, False)
    row = admin_conn.execute(
        "SELECT step, state FROM jobs WHERE recording_id = %s", (recording_id,)
    ).fetchone()
    assert row == ("transcribe", "queued")


def test_ensure_job_state_is_done_exactly_when_the_step_is_done(
    admin_conn: Conn, app_conn: Conn
) -> None:
    mask = insert_recording(admin_conn, "demo", "call_a")
    done = insert_recording(admin_conn, "demo", "call_b")

    with tenant_tx(app_conn, "demo") as tx:
        ensure_job(tx, "demo", mask, step=Step.MASK)
        ensure_job(tx, "demo", done, step=Step.DONE)

    rows = {row[0]: row[1] for row in admin_conn.execute("SELECT recording_id, state FROM jobs")}
    assert rows == {mask: "queued", done: "done"}


def test_ensure_job_needs_an_open_transaction(admin_conn: Conn, app_conn: Conn) -> None:
    recording_id = insert_recording(admin_conn, "demo", "call_a")

    with pytest.raises(TenantContextError):
        ensure_job(app_conn, "demo", recording_id)

    assert count_jobs(admin_conn) == 0


def test_ensure_job_cannot_cross_tenants(admin_conn: Conn, app_conn: Conn) -> None:
    demo_recording = insert_recording(admin_conn, "demo", "call_a")

    with pytest.raises((psycopg.Error, ValueError)), tenant_tx(app_conn, "acme") as tx:
        ensure_job(tx, "demo", demo_recording)

    assert count_jobs(admin_conn) == 0
