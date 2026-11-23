"""A long digit run glued to a clock hour is a number, not a booking (pure).

`4111 1111 1111 1111 1111 1111 1111 12 pm`: the card takes its sixteen digits, the rest of the run
has no validator and no keyword, and its last group (`12 pm`) is no booking either, because the
temporal rules refuse to protect an hour that a digit group stands right before
(`voxrelay.pii.lang.en.temporal`). Nine or more digits that end in such an hour are masked as a
`NUMBER`: over-mask rather than leave an identifier that the English residue check
(`voxrelay.pii.lang.en.residual`) would then refuse.

Only the parts of a leftover stretch outside the claimed and protected spans count. Every regex is
anchored; nothing is cached.
"""

import re
from collections.abc import Sequence
from typing import Final

from voxrelay.pii.lang.en.detect import DigitRun, RangeIndex
from voxrelay.pii.lang.en.pieces import stretch_groups
from voxrelay.pii.model import Detector, PiiType, Span, cut_around

GLUED_MIN_DIGITS: Final = 9
_HOUR_RE: Final = re.compile(r"0?[1-9]|1[0-2]")
_TIME_AFTER_RE: Final = re.compile(r"\s?(?:[ap]\.?m\.?|o['\u2019]?\s?clock)(?![^\W\d_])")


def glued_hour_spans(
    text: str,
    folded: str,
    leftovers: Sequence[DigitRun],
    blockers: RangeIndex,
) -> list[Span]:
    """`NUMBER`s for the leftover stretches of nine or more digits that end in a clock hour.

    `folded` is `en_casefold(text)`; `blockers` are the claimed and the protected spans.
    """
    found: list[Span] = []
    for run in leftovers:
        for start, end in cut_around(run.start, run.end, blockers.within(run.start, run.end)):
            if _TIME_AFTER_RE.match(folded, end) is None:
                continue  # cheap first: only a stretch right before a time word can be one
            groups = stretch_groups(text, start, end)
            if (
                sum(len(group.digits) for group in groups) >= GLUED_MIN_DIGITS
                and _HOUR_RE.fullmatch(groups[-1].digits) is not None
                and _TIME_AFTER_RE.match(folded, groups[-1].end) is not None
            ):
                found.append(
                    Span(groups[0].start, groups[-1].end, PiiType.NUMBER, Detector.CONTEXT)
                )
    return found
