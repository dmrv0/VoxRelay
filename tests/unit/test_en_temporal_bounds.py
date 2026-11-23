"""English pack: booking spans in bounded time on huge adversarial input (about 200k characters).

`voxrelay.pii.lang.en.temporal.protected_in` runs on every English transcript, before any masking
rule. Timed in a child interpreter without coverage tracing (CPU time, best of a few runs), with a
hard timeout, as in the other bounded-time tests: twice the text costs at most about twice the
time, and the full text stays under a generous limit. Synthetic text only (fictional numbers).
"""

import os
import subprocess
import sys
from typing import Final

import pytest

from tests.support import REPO_ROOT

SIZE: Final = 200_000
LIMIT_S: Final = 3.0
DOUBLING: Final = 3.0
FLOOR_S: Final = 0.1  # below this a ratio is noise
HARD_TIMEOUT_S: Final = 30.0
CHILD: Final = """
import sys, time
from voxrelay.pii.lang.en.temporal import protected_in

head, unit, repeat, tail = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]


def best(count, runs):
    text = head + unit * count + tail
    times = []
    for _ in range(runs):
        started = time.process_time()
        protected_in(text)
        times.append(time.process_time() - started)
    return min(times)


print(best(repeat // 2, 1), best(repeat, 2))
"""


def _case(unit: str, head: str = "", tail: str = "") -> tuple[str, str, int, str]:
    return (head, unit, SIZE // len(unit), tail)


CASES: Final = (
    _case("at 4 Main Street at four pm "),
    _case("March 5th at 4 pm, "),
    _case("two thirty "),
    _case("5/3/2027 "),
    _case("at at at 4 "),
    _case("at 4 "),
    _case("4 pm "),
    _case("Tuesday "),
    _case("sort code 20-01-15 "),
    _case("phone number 5/3/2027 "),
    _case("in 2 days "),
    _case("5551234567 booking at 4 12 34 56 tomorrow 7 pm "),
    _case("12 34 56 78 90 appointment on the 5th of March at 4 "),
    _case("1111 1111 11 pm "),
    _case(" ", head="at 4", tail="x at 5"),
    _case(" ", head="at 4 ,", tail="x at 5"),
    _case(" ", head="at 4", tail="1"),
    _case(" ", head="at 4", tail="Baker"),
    _case(" ", head="4", tail="x"),
    _case("at 4 \t"),
    _case("at 4 , "),
)


@pytest.mark.parametrize(("head", "unit", "repeat", "tail"), CASES)
def test_huge_input_is_processed_in_bounded_time(
    head: str, unit: str, repeat: int, tail: str
) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, own interpreter
            [sys.executable, "-c", CHILD, head, unit, str(repeat), tail],
            capture_output=True,
            text=True,
            timeout=HARD_TIMEOUT_S,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"protected_in on {repeat} x {unit!r} did not finish in {HARD_TIMEOUT_S} s")

    assert done.returncode == 0, done.stderr[-300:]
    half, full = (float(value) for value in done.stdout.split())
    assert full < LIMIT_S
    assert full < DOUBLING * max(half, FLOOR_S)  # twice the text, at most about twice the time
