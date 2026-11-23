"""Ranges the kinds cut around, indexed so a lookup costs a binary search (pure).

`Blockers` holds fixed ranges (sorted once, any overlap among them) and the disjoint spans a kind
adds while it runs. `within` returns only the ranges that may overlap a stretch, so cutting a
phrase around them never scans every range of a long text: a long text costs linear time.
"""

from bisect import bisect_left, bisect_right, insort
from collections.abc import Iterable

from voxrelay.pii.model import Ranged, Region


def _start_of(item: tuple[int, Ranged]) -> int:
    start, _ = item
    return start


class Blockers:
    """Fixed ranges plus added ones (each added range is disjoint from the other added ones)."""

    def __init__(self, fixed: Iterable[Ranged] = ()) -> None:
        ordered = sorted((item.start, item.end) for item in fixed)
        self._starts = [start for start, _ in ordered]
        self._fixed = [Region(start, end) for start, end in ordered]
        self._reach: list[int] = []  # the largest end so far, never decreasing
        for _, end in ordered:
            self._reach.append(max(end, self._reach[-1]) if self._reach else end)
        self._added: list[tuple[int, Ranged]] = []

    def add(self, items: Iterable[Ranged]) -> None:
        for item in items:
            insort(self._added, (item.start, item), key=_start_of)

    def within(self, start: int, end: int) -> list[Ranged]:
        """The ranges that may overlap `[start, end)` (a superset of those that do)."""
        last = bisect_left(self._starts, end)
        first = bisect_left(self._reach, start + 1, 0, last)
        found: list[Ranged] = list(self._fixed[first:last])
        low = max(bisect_right(self._added, start, key=_start_of) - 1, 0)
        high = bisect_left(self._added, end, key=_start_of)
        found += [item for _, item in self._added[low:high]]
        return found

    def overlaps(self, start: int, end: int) -> bool:
        """True if `[start, end)` shares a character with one of the ranges."""
        return any(item.start < end and start < item.end for item in self.within(start, end))
