"""Task 4.4 (L11, L12): bounded regex work on huge tokens, and chunk overlap for the name detector.

The timing cases run in a child interpreter with a hard timeout: a quadratic regex holds the GIL, so
a thread could never be interrupted. No real text: runs of one letter, one digit or one dot.
"""

import itertools
import os
import subprocess
import sys
from typing import Final

import pytest

from tests.support import REPO_ROOT
from voxrelay.pii.masker import MAX_CHUNK_CHARS, chunk_text

TOKEN: Final = 100_000
LIMIT_S: Final = 2.0
DOUBLING: Final = 3.0
FLOOR_S: Final = 0.1  # below this a ratio is noise
HARD_TIMEOUT_S: Final = 8.0
CHILD: Final = """
import sys, time
from voxrelay.pii.lang.tr.detect import detect_emails, scan_numbers
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import deterministic_spans
from voxrelay.pii.validators import EMAIL_RE

targets = {
    "EMAIL_RE": EMAIL_RE.search,
    "scan_numbers": scan_numbers,
    "detect_emails": detect_emails,
    "deterministic_spans": lambda t: deterministic_spans(t, pack=TURKISH),
}
unit, repeat, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]


def best(count, runs):
    # CPU time of the child, the best of a few runs: a loaded machine does not fail the test
    times = []
    for _ in range(runs):
        started = time.process_time()
        targets[name](unit * count)
        times.append(time.process_time() - started)
    return min(times)


print(best(repeat // 2, 2), best(repeat, 3))
"""
CASES: Final = (
    ("EMAIL_RE", "a", TOKEN),
    ("EMAIL_RE", "a.", TOKEN // 2),
    ("EMAIL_RE", "a@", TOKEN // 2),
    ("EMAIL_RE", "-", TOKEN),
    ("EMAIL_RE", "ç", TOKEN),
    ("scan_numbers", "1", TOKEN),
    ("scan_numbers", "1.", TOKEN // 2),
    ("scan_numbers", "0", TOKEN),
    ("detect_emails", "a", TOKEN),
    ("detect_emails", "a.", TOKEN // 2),
    ("detect_emails", "a nokta ", TOKEN // 8),
    ("deterministic_spans", "a", TOKEN),
    ("deterministic_spans", "a@", TOKEN // 2),
)


@pytest.mark.parametrize(("target", "unit", "repeat"), CASES)
def test_huge_token_is_processed_in_bounded_time(target: str, unit: str, repeat: int) -> None:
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


# ---------------------------------------------------------------------------------------------
# L12: overlap between chunks

WORDS: Final = tuple(f"k{i:05d}" for i in range(3000))
LONG_TEXT: Final = " ".join(WORDS)


def _bounds(text: str, pieces: tuple[str, ...]) -> list[tuple[int, int]]:
    found = []
    for piece in pieces:
        start = text.find(piece)
        assert start >= 0
        found.append((start, start + len(piece)))
    return found


def test_consecutive_chunks_overlap_by_about_two_hundred_characters() -> None:
    pieces = chunk_text(LONG_TEXT, MAX_CHUNK_CHARS)

    bounds = _bounds(LONG_TEXT, pieces)
    assert len(pieces) >= 3  # noqa: PLR2004
    assert all(len(piece) <= MAX_CHUNK_CHARS for piece in pieces)
    for (_, end), (start, _) in itertools.pairwise(bounds):
        overlap = end - start
        assert 100 <= overlap <= 400  # noqa: PLR2004


def test_every_adjacent_pair_of_words_is_whole_inside_some_chunk() -> None:
    pieces = chunk_text(LONG_TEXT, MAX_CHUNK_CHARS)

    for first, second in itertools.pairwise(WORDS):
        phrase = f"{first} {second}"
        assert any(phrase in piece for piece in pieces), phrase


def test_a_two_word_name_on_a_chunk_boundary_is_never_split() -> None:
    for before in range(5900, 6100):
        text = "dosya " * (before // 6) + "Ayşe Nurdan Kaya " + "tamam " * 400
        pieces = chunk_text(text, MAX_CHUNK_CHARS)

        assert any("Ayşe Nurdan Kaya" in piece for piece in pieces), before


def test_chunks_cover_the_whole_text_and_start_and_end_on_words() -> None:
    pieces = chunk_text(LONG_TEXT, MAX_CHUNK_CHARS)

    assert pieces[0].startswith(WORDS[0])
    assert pieces[-1].endswith(WORDS[-1])
    for piece in pieces:
        assert piece == piece.strip()
        assert piece.split()[0] in WORDS
        assert piece.split()[-1] in WORDS
