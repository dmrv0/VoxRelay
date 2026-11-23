"""English pack: digit pieces for the context rule (`voxrelay.pii.lang.en.pieces`, pure).

Synthetic strings only (fictional `555-01xx` numbers, the test card `4111 ...`).
"""

import pytest

from tests.support import imported_roots
from voxrelay.pii.lang.en import pieces as pieces_module
from voxrelay.pii.lang.en.detect import DigitRun, scan_numbers
from voxrelay.pii.lang.en.pieces import Piece, pieces_of, short_gap, validated_paths
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Region, Span
from voxrelay.pii.text import en_casefold

PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}
PHONE_DIGITS = "2125550147"


def _pieces(text: str, claimed: tuple[Span, ...] = ()) -> list[str]:
    scan = scan_numbers(text)
    found = pieces_of(text, en_casefold(text), scan.leftovers, claimed, protected_in(text))
    return [piece.digits for piece in found]


def _phone(_first: Piece, _last: Piece, joined: str) -> str | None:
    return joined if joined == PHONE_DIGITS else None


def _always(_piece: Piece) -> bool:
    return True


def _never(_piece: Piece) -> bool:
    return False


def _paths(text: str) -> list[str]:
    scan = scan_numbers(text)
    found = pieces_of(text, en_casefold(text), scan.leftovers, ())
    return [answer for _, answer in validated_paths(text, found, _phone, _always)]


# ---------------------------------------------------------------------------------------------
# pieces


def test_spoken_digits_between_pauses_are_one_piece() -> None:
    assert _pieces("one two three, four five, six seven eight nine") == ["123", "45", "6789"]


def test_written_groups_split_on_punctuation_and_merge_on_spaces() -> None:
    assert _pieces("1234 5678, 90.12") == ["12345678", "90", "12"]


def test_spoken_zeros_are_digits() -> None:
    assert _pieces("sort code twenty, oh oh, oh oh") == ["20", "00", "00"]


@pytest.mark.parametrize(
    "text",
    [
        "see you 14:30 then",
        "it was 05/03/2027 then",
        "it was 5-3-27 then",
        "it was 3 5 2027 then",
        "it is $1,250 then",
        "it is £ 40 then",
        "it is 1,250.00 dollars",
        "it is twelve hundred pounds",
        "it is 50 bucks",
        "it is 99 cents",
        "it is 40 quid",
        "it is 30 pence",
        "it is 50p",
        "on 5, 6 and 7 March",
        "Tuesday at 4:30",
        "between 2 and 4",
    ],
)
def test_bookings_times_dates_and_amounts_are_not_pieces(text: str) -> None:
    assert _pieces(text) == []


def test_an_impossible_date_is_a_number() -> None:
    assert _pieces("sort code 20-00-00") == ["200000"]


def test_only_the_amount_of_a_stretch_is_dropped() -> None:
    assert _pieces("account 12345678 50 dollars") == ["12345678"]
    assert _pieces("account 1234 $5 then") == ["1234"]
    assert _pieces("it is $1,250.99 then") == []
    assert _pieces("it is $12.5000 then") == ["5000"]


def test_only_the_days_before_a_month_are_dropped() -> None:
    assert _pieces("account 12345678 5 March") == ["12345678"]
    assert _pieces("account 123 5 may be closed") == ["1235"]


def test_digits_next_to_a_clock_colon_are_dropped() -> None:
    assert _pieces("ref 99:123 then") == []


def test_pieces_are_cut_around_claimed_spans() -> None:
    text = "12 34 56"

    assert _pieces(text, (Span(3, 5, PiiType.NAME, Detector.PATTERN),)) == ["12", "56"]


def test_pieces_inside_a_protected_span_are_dropped() -> None:
    text = "ref 1234 5678"
    found = pieces_of(text, text, scan_numbers(text).leftovers, (), (Region(9, 13),))

    assert [piece.digits for piece in found] == ["1234"]


def test_piece_repr_hides_digits() -> None:
    assert "2125" not in repr(Piece(0, 4, "2125"))


# ---------------------------------------------------------------------------------------------
# read-back paths


@pytest.mark.parametrize(
    "text",
    [
        "two one two, noted, five five five, noted, oh one four seven",
        "212. Got it. 555. Noted. 0147",
        "212, noted, 555, next, 0147",
        "212 right 555 and then 0147",
        "212, one moment, 555, 0147",
        "two one two. Two one two, noted. Five five five. Oh one four seven",
    ],
)
def test_read_back_paths(text: str) -> None:
    assert _paths(text) == [PHONE_DIGITS]


@pytest.mark.parametrize(
    "text",
    [
        "212, let me just check that, 555, 0147",
        "212, extraordinarily, 555, 0147",
        "212, 7, 555 0147",
        "212: 555 0147",
        "212 [NAME] 555 0147",
    ],
)
def test_no_path_across_long_or_odd_gaps(text: str) -> None:
    assert _paths(text) == []


def test_paths_never_cross_a_stop() -> None:
    text = "212, noted, 555, noted, 0147"
    found = pieces_of(text, text, scan_numbers(text).leftovers, ())
    stop = Region(text.index("555") + 3, text.index("0147"))

    assert validated_paths(text, found, _phone, _always, stops=(stop,)) == []


def test_paths_respect_shape_and_limit() -> None:
    text = "212, noted, 555, noted, 0147"
    found = pieces_of(text, text, scan_numbers(text).leftovers, ())

    def short(piece: Piece) -> bool:
        return len(piece.digits) < len("0147")

    def two(_piece: Piece) -> int:
        return 2

    assert validated_paths(text, found, _phone, _always, shape=short) == []
    assert validated_paths(text, found, _phone, _always, limit=two) == []
    assert validated_paths(text, found, _phone, _never) == []


def test_paths_do_not_overlap_and_longest_wins() -> None:
    text = "212, noted, 555, noted, 0147, noted, 212, noted, 555, noted, 0147"
    found = pieces_of(text, text, scan_numbers(text).leftovers, ())

    paths = validated_paths(text, found, _phone, _always)

    assert [answer for _, answer in paths] == [PHONE_DIGITS, PHONE_DIGITS]
    assert paths[0][0][-1] < paths[1][0][0]


def test_paths_skip_at_most_a_few_pieces() -> None:
    text = "212, " + "one, " * 8 + "555, 0147"
    found = pieces_of(text, text, scan_numbers(text).leftovers, ())

    assert validated_paths(text, found, _phone, _always) == []


@pytest.mark.parametrize(
    ("gap", "expected"),
    [
        (", got it, ", True),
        (". Okay. ", True),
        (" a b c ", True),
        (" a b c d ", False),
        (" extraordinarily ", False),
        (" 7 ", False),
        (": ", False),
        (" [NAME] ", False),
    ],
)
def test_short_gap(gap: str, expected: bool) -> None:
    text = f"1{gap}2"

    assert short_gap(text, 1, 1 + len(gap)) is expected


def test_empty_leftovers_give_no_pieces() -> None:
    assert pieces_of("text", "text", (DigitRun(0, 4, ""),), ()) == []


def test_pieces_module_is_pure() -> None:
    assert not (imported_roots(pieces_module) & PURE_FORBIDDEN)


def test_a_walk_may_be_told_not_to_skip() -> None:
    text = "212, one, 555, 0147"
    found = pieces_of(text, text, scan_numbers(text).leftovers, ())

    assert [answer for _, answer in validated_paths(text, found, _phone, _always)] == [PHONE_DIGITS]
    assert validated_paths(text, found, _phone, _always, may_skip=_never) == []
