"""`crm-mock/server.py` and `crm-mock/make_calendar.py`: the mock's own behaviour over real HTTP.

The mock runs in-process on a free port (no subprocess); `Chaos` is replaced by a scripted
subclass where a test needs a certain fault, and the dice are checked statistically on their own.
`test_fake_crm_conformance.py` compares the same server with `FakeCrm` request by request.
"""

import importlib.util
import json
import threading
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import httpx
import pytest

from tests.support import REPO_ROOT

MOCK_DIR: Final = REPO_ROOT / "crm-mock"
SLOT: Final = "2027-03-10T10:00:00+03:00"
BOOKING: Final = {"call_id": "c1", "slot_start": SLOT, "requested_start": None, "note": "n"}
KEY: Final = "vxr-" + "a" * 32
SLOT_COUNT: Final = 120
PREBOOKED: Final = 6

pytestmark = pytest.mark.skipif(
    not (MOCK_DIR / "server.py").is_file(), reason="crm-mock is not in the tree"
)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"crm_mock_{name}", MOCK_DIR / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mock() -> ModuleType:
    return _load("server")


class Scripted:
    """A `Chaos` stand-in: replays verdicts, then `ok`; `lose` says whether to drop writes."""

    enabled = True
    slow_s = 0.05

    def __init__(self, *verdicts: str, lose: bool = False) -> None:
        self._verdicts = list(verdicts)
        self._lose = lose

    def verdict(self) -> str:
        return self._verdicts.pop(0) if self._verdicts else "ok"

    def lose_response(self) -> bool:
        return self._lose


def _serve(mock: ModuleType, state: Path, chaos: Any) -> tuple[Any, str]:
    calendar = json.loads((MOCK_DIR / "calendar.json").read_text())
    server = mock.make_server(0, mock.Crm(calendar, state), chaos)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def start(mock: ModuleType, tmp_path: Path) -> Iterator[Any]:
    servers: list[Any] = []

    def factory(chaos: Any | None = None, state: Path | None = None) -> str:
        server, base = _serve(
            mock, state or tmp_path / "state.json", chaos or mock.Chaos(False, None, 0.0)
        )
        servers.append(server)
        return base

    yield factory
    for server in servers:
        server.shutdown()
        server.server_close()


def _post(
    base: str, body: Any = BOOKING, key: str = KEY, path: str = "/bookings"
) -> httpx.Response:
    return httpx.post(base + path, headers={"Idempotency-Key": key}, content=json.dumps(body))


def test_calendar_is_regenerable_and_matches_the_tracked_file() -> None:
    maker = _load("make_calendar")

    calendar = maker.build_calendar(date(2027, 3, 1), date(2027, 3, 19), maker.DEFAULT_PREBOOKED)

    assert calendar == json.loads((MOCK_DIR / "calendar.json").read_text())
    slots = calendar["slots"]
    assert len(slots) == SLOT_COUNT
    assert sum(1 for s in slots if not s["available"]) == PREBOOKED
    starts = [datetime.fromisoformat(s["start"]) for s in slots]
    assert all(s.weekday() < 5 for s in starts)  # noqa: PLR2004 - Monday..Friday
    assert {s.hour for s in starts} == set(range(9, 17))
    assert {s.utcoffset() for s in starts} == {timedelta(hours=3)}


def test_calendar_script_takes_dates_hours_and_prebooked_slots(tmp_path: Path) -> None:
    maker = _load("make_calendar")

    calendar = maker.build_calendar(date(2027, 4, 2), date(2027, 4, 5), ["2027-04-05T09:00"], 9, 10)

    assert [s["start"][:16] for s in calendar["slots"]] == [
        "2027-04-02T09:00",
        "2027-04-02T10:00",
        "2027-04-05T09:00",
        "2027-04-05T10:00",
    ]
    assert [s["available"] for s in calendar["slots"]] == [True, True, False, True]


def test_calendar_script_writes_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    maker = _load("make_calendar")
    out = tmp_path / "cal.json"
    monkeypatch.setattr("sys.argv", ["make_calendar.py", "--prebook", "none", "--out", str(out)])

    maker.main()

    slots = json.loads(out.read_text())["slots"]
    assert len(slots) == SLOT_COUNT
    assert all(s["available"] for s in slots)


def test_health_and_listings(start: Any) -> None:
    base = start()

    assert httpx.get(f"{base}/health").json() == {"status": "ok", "chaos": False}
    assert len(httpx.get(f"{base}/slots").json()["slots"]) == SLOT_COUNT
    assert httpx.get(f"{base}/bookings").json() == {"bookings": []}
    assert httpx.get(f"{base}/complaints").json() == {"complaints": []}


def test_a_booked_slot_stops_being_available(start: Any) -> None:
    base = start()

    created = _post(base)
    slots = {s["start"]: s["available"] for s in httpx.get(f"{base}/slots").json()["slots"]}

    assert created.status_code == 201  # noqa: PLR2004
    assert created.json()["id"].startswith("bk_")
    assert slots[SLOT] is False


def test_state_survives_a_restart_including_idempotency(start: Any, tmp_path: Path) -> None:
    state = tmp_path / "persist" / "state.json"
    first = _post(start(state=state))

    base = start(state=state)  # a second server on the same state file
    again = _post(base)

    assert again.headers["Idempotent-Replayed"] == "true"
    assert again.json() == first.json()
    assert len(httpx.get(f"{base}/bookings").json()["bookings"]) == 1
    assert not list(state.parent.glob("*.tmp")), "the atomic write leaves no temporary file"


def test_an_unreadable_state_file_starts_empty(start: Any, tmp_path: Path) -> None:
    state = tmp_path / "state.json"
    state.write_text("{not json")

    assert httpx.get(f"{start(state=state)}/bookings").json() == {"bookings": []}


def test_rate_limit_is_429_with_retry_after_and_stores_nothing(start: Any) -> None:
    base = start(Scripted("429"))

    limited = _post(base)
    retried = _post(base)

    assert (limited.status_code, limited.headers["Retry-After"]) == (429, "1")
    assert retried.status_code == 201  # noqa: PLR2004 - the key was never stored
    assert "Idempotent-Replayed" not in retried.headers


def test_500_is_answered_before_the_key_lookup(start: Any) -> None:
    base = start(Scripted("500"))

    assert _post(base).status_code == 500  # noqa: PLR2004
    assert len(httpx.get(f"{base}/bookings").json()["bookings"]) == 0


def test_slow_requests_are_handled_normally_after_the_sleep(start: Any) -> None:
    base = start(Scripted("slow", "slow"))

    assert _post(base).status_code == 201  # noqa: PLR2004
    assert httpx.get(f"{base}/slots").status_code == 200  # noqa: PLR2004


def test_slots_are_chaotic_but_the_record_lists_are_not(start: Any) -> None:
    base = start(Scripted("500", "500", "500"))

    assert httpx.get(f"{base}/slots").status_code == 500  # noqa: PLR2004
    assert httpx.get(f"{base}/bookings").status_code == 200  # noqa: PLR2004
    assert httpx.get(f"{base}/complaints").status_code == 200  # noqa: PLR2004
    assert httpx.get(f"{base}/health").status_code == 200  # noqa: PLR2004


def test_a_lost_response_commits_and_the_retry_replays_it(start: Any, mock: ModuleType) -> None:
    chaos = Scripted(lose=True)
    base = start(chaos)

    with pytest.raises(httpx.RemoteProtocolError):
        _post(base)
    chaos._lose = False
    retry = _post(base)

    assert retry.status_code == 201  # noqa: PLR2004
    assert retry.headers["Idempotent-Replayed"] == "true"
    assert len(httpx.get(f"{base}/bookings").json()["bookings"]) == 1


def test_a_lost_response_is_only_for_fresh_writes(start: Any) -> None:
    chaos = Scripted(lose=False)
    base = start(chaos)
    _post(base)
    chaos._lose = True

    assert _post(base).headers["Idempotent-Replayed"] == "true"  # a replay is always answered
    assert _post(base, {**BOOKING, "call_id": "c2"}, key="vxr-" + "b" * 32).status_code == 409  # noqa: PLR2004


def test_rate_limiter_allows_two_requests_per_second(
    mock: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(mock.time, "monotonic", lambda: now[0])
    chaos = mock.Chaos(True, "1", 0.0)
    chaos._rng.random = lambda: 0.99

    first_second = [chaos.verdict() for _ in range(3)]
    now[0] += 1.0
    next_second = chaos.verdict()

    assert first_second == ["ok", "ok", "429"]
    assert next_second == "ok"


def test_chaos_dice_are_seedable_and_roughly_15_10_5_percent(
    mock: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    monkeypatch.setattr(mock.time, "monotonic", lambda: now[0])

    def run(seed: str) -> list[str]:
        chaos = mock.Chaos(True, seed, 0.0)
        verdicts = []
        for _ in range(4000):
            now[0] += 1.0  # never rate limited
            verdicts.append(chaos.verdict())
        return verdicts

    verdicts = run("7")
    dice = mock.Chaos(True, "7", 0.0)
    lost = sum(dice.lose_response() for _ in range(4000))

    assert verdicts == run("7")
    assert verdicts != run("8")
    assert 0.12 < verdicts.count("500") / 4000 < 0.18  # noqa: PLR2004
    assert 0.07 < verdicts.count("slow") / 4000 < 0.13  # noqa: PLR2004
    assert 0.03 < lost / 4000 < 0.07  # noqa: PLR2004


def test_chaos_off_means_no_faults(mock: ModuleType) -> None:
    chaos = mock.Chaos(False, None, 8.0)

    assert {chaos.verdict() for _ in range(50)} == {"ok"}
    assert not any(chaos.lose_response() for _ in range(50))


def test_unknown_paths_and_bad_input(start: Any) -> None:
    base = start()

    assert httpx.get(f"{base}/nope").status_code == 404  # noqa: PLR2004
    assert _post(base, path="/nope").status_code == 404  # noqa: PLR2004
    assert httpx.post(f"{base}/bookings", content=b"{}").status_code == 400  # noqa: PLR2004
    bad = httpx.post(f"{base}/bookings", headers={"Idempotency-Key": KEY}, content=b"[1]")
    assert bad.json() == {"error": "invalid_json"}
    empty = httpx.post(f"{base}/complaints", headers={"Idempotency-Key": KEY})
    assert empty.json() == {"error": "invalid_request"}  # an empty body is an empty object
