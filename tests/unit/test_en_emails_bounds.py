"""English pack: bounded regex work on huge tokens (`voxrelay.pii.lang.en.emails`, `...residual`).

The timing cases run in a child interpreter with a hard timeout, as in the Turkish robustness
tests: a quadratic regex holds the GIL. No real text: runs of one letter, a dot or a marker.
"""

import os
import subprocess
import sys
from typing import Final

import pytest

from tests.support import REPO_ROOT

TOKEN: Final = 100_000
LIMIT_S: Final = 2.0
DOUBLING: Final = 3.0
FLOOR_S: Final = 0.1  # below this a ratio is noise
HARD_TIMEOUT_S: Final = 8.0
CHILD: Final = """
import sys, time
from voxrelay.pii.lang.en.emails import detect_emails
from voxrelay.pii.lang.en.residual import has_email_residue, has_number_residue

targets = {
    "detect_emails": detect_emails,
    "has_email_residue": has_email_residue,
    "has_number_residue": has_number_residue,
}
unit, repeat, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]


def best(count, runs):
    times = []
    for _ in range(runs):
        started = time.process_time()
        targets[name](unit * count)
        times.append(time.process_time() - started)
    return min(times)


print(best(repeat // 2, 2), best(repeat, 3))
"""
CASES: Final = (
    ("detect_emails", "a", TOKEN),
    ("detect_emails", "a.", TOKEN // 2),
    ("detect_emails", "ab.", TOKEN // 3),
    ("detect_emails", "a@", TOKEN // 2),
    ("detect_emails", "ab dot ", TOKEN // 7),
    ("detect_emails", "email ab dot ", TOKEN // 13),
    ("detect_emails", "ab at ", TOKEN // 6),
    ("detect_emails", "x at gmail ", TOKEN // 11),
    ("detect_emails", " ", TOKEN),
    ("has_email_residue", "email ab dot com ", TOKEN // 17),
    ("has_email_residue", "a.", TOKEN // 2),
    ("has_number_residue", "1 ", TOKEN // 2),
    ("has_number_residue", "1 pm ", TOKEN // 5),
)


@pytest.mark.parametrize(("target", "unit", "repeat"), CASES)
def test_huge_input_is_processed_in_bounded_time(target: str, unit: str, repeat: int) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, own interpreter
            [sys.executable, "-c", CHILD, unit, str(repeat), target],
            capture_output=True,
            text=True,
            timeout=HARD_TIMEOUT_S,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{target} on {repeat} x {unit!r} did not finish in {HARD_TIMEOUT_S} s")

    assert done.returncode == 0, done.stderr[-300:]
    half, full = (float(value) for value in done.stdout.split())
    assert full < LIMIT_S
    assert full < DOUBLING * max(half, FLOOR_S)  # twice the text, at most about twice the time
