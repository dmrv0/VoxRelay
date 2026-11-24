"""Turkish `name_spans`: bounded work in the number of occurrences (`voxrelay.pii.lang.tr.names`).

The timing cases run in a child interpreter with a hard timeout, as in the other `bounded_time`
tests: a quadratic loop holds the GIL. No real text: one fictional name or calendar word repeated.
"""

import os
import subprocess
import sys
from typing import Final

import pytest

from tests.support import REPO_ROOT

TOKEN: Final = 200_000
LIMIT_S: Final = 3.0
DOUBLING: Final = 3.0
FLOOR_S: Final = 0.1  # below this a ratio is noise
HARD_TIMEOUT_S: Final = 20.0
CHILD: Final = """
import sys, time
from voxrelay.pii.lang.tr.names import name_spans
from voxrelay.pii.model import Detector, PiiType, Span

names = ("Ab", "Pazar", "Ayşe Ab")
targets = {
    "name_spans": lambda t: name_spans(t, names, Detector.LLM, exclude=()),
    "excluded": lambda t: name_spans(
        t, names, Detector.LLM, exclude=tuple(
            Span(i, i + 1, PiiType.PHONE, Detector.PATTERN) for i in range(0, len(t), 7)
        )
    ),
}
unit, chars, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]


def best(count, runs):
    times = []
    for _ in range(runs):
        text = (unit * (count // len(unit) + 1))[:count]
        started = time.process_time()
        targets[name](text)
        times.append(time.process_time() - started)
    return min(times)


print(best(chars // 2, 2), best(chars, 3))
"""
CASES: Final = (
    ("name_spans", "Ab "),
    ("name_spans", "Ayşe Ab "),
    ("name_spans", "Pazar "),
    ("name_spans", "Ab Pazar "),
    ("name_spans", "Bey Pazar "),
    ("name_spans", "Ab      Pazar      "),
    ("excluded", "Ab, 1 "),
)


@pytest.mark.parametrize(("target", "unit"), CASES)
def test_name_spans_take_bounded_time(target: str, unit: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, own interpreter
            [sys.executable, "-c", CHILD, unit, str(TOKEN), target],
            capture_output=True,
            text=True,
            timeout=HARD_TIMEOUT_S,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{target} on {TOKEN} chars of {unit!r} did not finish in {HARD_TIMEOUT_S} s")

    assert done.returncode == 0, done.stderr[-300:]
    half, full = (float(value) for value in done.stdout.split())
    assert full < LIMIT_S
    assert full < DOUBLING * max(half, FLOOR_S)  # twice the text, at most about twice the time
