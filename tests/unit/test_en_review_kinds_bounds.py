"""Leak review: the English kinds stay linear on huge adversarial input (about 200k characters).

`kind_spans` gets the booking spans precomputed (`voxrelay.pii.lang.en.temporal` is timed by its
own tests). Timed in a child interpreter without coverage tracing (CPU time, best of a few
runs): twice the text costs at most about twice the time, and the full text stays under a
generous limit.
"""

import os
import subprocess
import sys
from typing import Final

import pytest

from tests.support import REPO_ROOT
from voxrelay.pii.lang.en.kinds_index import Blockers
from voxrelay.pii.model import Detector, PiiType, Region, Span

LIMIT_S: Final = 2.0
DOUBLING: Final = 3.0
FLOOR_S: Final = 0.1  # below this a ratio is noise
HARD_TIMEOUT_S: Final = 20.0
CHILD: Final = """
import sys, time
from voxrelay.pii.lang.en.kinds import kind_spans
from voxrelay.pii.lang.en.temporal import protected_in

unit, repeat, tail = sys.argv[1], int(sys.argv[2]), sys.argv[3]


def best(count, runs):
    text = unit * count + tail
    protected = protected_in(text)  # the booking spans are not the kinds' work: not timed
    times = []
    for _ in range(runs):
        started = time.process_time()
        kind_spans(text, (), 2027, protected)
        times.append(time.process_time() - started)
    return min(times)


print(best(repeat // 2, 1), best(repeat, 2))
"""
CASES: Final = (
    ("born ", 40_000, ""),
    ("date of birth? ", 13_000, "1990"),
    ("1 ", 100_000, ""),
    ("yes ", 50_000, "1990"),
    ("NI number ", 20_000, "1 2 3 4 5 6"),
    ("QQ, ", 50_000, ""),
    ("alpha bravo ", 16_000, ""),
    ("postcode bee ", 15_000, ""),
    ("it's 7 privet ", 14_000, "drive"),
    ("my name is April Ab, ", 10_000, ""),
    ("I live at 22 baker street ", 8_000, ""),
    ("QQ 12 34 56 C at four ", 5_000, ""),
    ("postcode SW1A 1AA ", 11_000, ""),
    ("IL 62704 ", 22_000, ""),
    ("date of birth 5 March 1985 ", 7_500, ""),
    ("at 4 Main Street at four pm ", 3_500, ""),
)


@pytest.mark.parametrize(("unit", "repeat", "tail"), CASES)
def test_huge_input_is_processed_in_bounded_time(unit: str, repeat: int, tail: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, own interpreter
            [sys.executable, "-c", CHILD, unit, str(repeat), tail],
            capture_output=True,
            text=True,
            timeout=HARD_TIMEOUT_S,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"kind_spans on {repeat} x {unit!r} did not finish in {HARD_TIMEOUT_S} s")

    assert done.returncode == 0, done.stderr[-300:]
    half, full = (float(value) for value in done.stdout.split())
    assert full < LIMIT_S
    assert full < DOUBLING * max(half, FLOOR_S)  # twice the text, at most about twice the time


def test_the_index_finds_every_range_that_overlaps() -> None:
    fixed = [Region(0, 100), Region(10, 12), Region(40, 45), Region(200, 210)]
    blockers = Blockers(fixed)
    blockers.add(
        [Span(120, 130, PiiType.NINO, Detector.REGEX), Span(150, 160, PiiType.NINO, Detector.REGEX)]
    )

    for start, end in [(0, 5), (11, 50), (99, 125), (100, 120), (129, 151), (160, 200), (205, 300)]:
        expected = [
            item
            for item in [*fixed, Region(120, 130), Region(150, 160)]
            if item.start < end and start < item.end
        ]
        found = blockers.within(start, end)
        assert {(item.start, item.end) for item in expected} <= {
            (item.start, item.end) for item in found
        }
        assert blockers.overlaps(start, end) is bool(expected)
