"""Leak review: bounded regex work in the English name rules (`voxrelay.pii.lang.en.names`).

The timing cases run in a child interpreter with a hard timeout, as in the other `bounded_time`
tests: a quadratic regex holds the GIL. No real text: runs of hyphen-chained letters or words.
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
from voxrelay.pii.lang.en.names import find_patterns, name_spans, usable_names
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.masker import mask_text
from voxrelay.pii.model import Detector

targets = {
    "find_patterns": find_patterns,
    "name_spans": lambda t: name_spans(t, ("Ab", "Smith", "May"), Detector.LLM, exclude=()),
    "usable_names": lambda t: usable_names((t,)),
    "usable_names_gap": lambda t: usable_names(("a" + t + "a",)),
    "mask_text": lambda t: mask_text(t, ("Ab",), pack=ENGLISH, reference_year=2027),
    "strong_spans": lambda t: name_spans(t, find_patterns(t).strong, Detector.PATTERN, exclude=()),
    "fold": ENGLISH.fold,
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
    ("find_patterns", "ab-"),
    ("find_patterns", "Ab-"),
    ("find_patterns", "twenty-"),
    ("find_patterns", "one-"),
    ("find_patterns", "Ab-Cd "),
    ("find_patterns", "Ab "),
    ("find_patterns", "my name is, uh, "),
    ("find_patterns", "my name is ab "),
    ("find_patterns", "name, "),
    ("find_patterns", "Ab, "),
    ("find_patterns", "Ab uh "),
    ("find_patterns", "a"),
    ("name_spans", "Ab "),
    ("name_spans", "Smiths "),
    ("name_spans", "thanks, May "),
    ("usable_names", "Ab "),
    ("usable_names_gap", "."),
    ("mask_text", "twenty-"),
    ("mask_text", "one-"),
    ("mask_text", "Ab-"),
    ("mask_text", "my name is Ab. I'm Abs. Thanks, May. "),
    ("find_patterns", "my name is April Ab, "),
    ("strong_spans", "my name is April Ab, "),
    ("strong_spans", "My name is O'Brien. I'm OBrien. "),
    ("fold", "\u00e9"),
    ("find_patterns", "my wife, "),
    ("find_patterns", "my mother-in-law Ab "),
    ("mask_text", "my son Ab. Ab. "),
)


@pytest.mark.parametrize(("target", "unit"), CASES)
def test_huge_input_is_processed_in_bounded_time(target: str, unit: str) -> None:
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
