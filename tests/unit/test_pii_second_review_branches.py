"""Task 4.5: branch-level cases for the new pieces module, the residue check and the loop."""

import pytest

import voxrelay.pii.masker as masker_module
from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.lang.tr.detect import DigitRun
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.lang.tr.pieces import Piece, pieces_of, short_gap, validated_paths
from voxrelay.pii.lang.tr.residual import has_email_residue
from voxrelay.pii.masker import MaskIncomplete, mask_text
from voxrelay.pii.model import Detector, PiiType, Span, drop_covered
from voxrelay.pii.text import tr_casefold


def _always(_first: Piece, _last: Piece, joined: str) -> str:
    return joined


def _anywhere(_piece: Piece) -> bool:
    return True


def _only_54(_first: Piece, _last: Piece, joined: str) -> str | None:
    return joined if joined == "54" else None


def _runs(text: str, *stretches: str) -> list[DigitRun]:
    runs = []
    for stretch in stretches:
        start = text.index(stretch)
        runs.append(DigitRun(start, start + len(stretch), ""))
    return runs


def test_pieces_are_digit_groups_in_raw_offsets_without_times_dates_or_prices() -> None:
    text = "a 12 b 14.30 c 11 3 2027 d 10, 11 Kasım e 99 lira f 7 34 g 15:20"
    runs = _runs(text, "12", "14.30", "11 3 2027", "10, 11", "99", "7 34", "15:20")

    found = pieces_of(text, tr_casefold(text), runs, ())

    assert [text[p.start : p.end] for p in found] == ["12", "7", "34"]
    assert [piece.digits for piece in found] == ["12", "7", "34"]


def test_pieces_are_cut_around_claimed_spans() -> None:
    text = "1 2 3 4 5"
    claimed = [Span(2, 5, PiiType.EMAIL, Detector.REGEX)]

    found = pieces_of(text, text, _runs(text, text), claimed)

    assert [piece.digits for piece in found] == ["1", "4", "5"]


def test_short_gap_counts_words_not_punctuation() -> None:
    assert short_gap("1 . 2", 1, 4)
    assert short_gap("1 Aldım. Tamam, evet 2", 1, 21)
    assert not short_gap("1 a b c d 2", 1, 10)
    assert not short_gap("1 uzunuzunuzunuzun 2", 1, 19)
    assert not short_gap("1 a: 2", 1, 5)
    assert not short_gap("1 [PHONE] 2", 1, 10)
    assert not short_gap("1 a 5 b 2", 1, 8)


def test_paths_cross_short_gaps_and_skip_a_spoken_piece() -> None:
    text = "5 aa 3 bb 4"
    pieces = [Piece(0, 1, "5"), Piece(5, 6, "3"), Piece(10, 11, "4")]

    found = validated_paths(text, pieces, _always, _anywhere)

    assert [(path, answer) for path, answer in found] == [((0, 1, 2), "534")]


def test_a_spoken_word_piece_can_be_left_out_of_the_digits() -> None:
    text = "5 aa Bir bb 4"
    pieces = [Piece(0, 1, "5"), Piece(5, 8, "1"), Piece(12, 13, "4")]

    found = validated_paths(text, pieces, _always, _anywhere)

    assert [answer for _, answer in found] == ["514"]
    skipping = validated_paths(text, pieces, _only_54, _anywhere)
    assert [(path, answer) for path, answer in skipping] == [((0, 2), "54")]


def test_a_written_digit_piece_is_never_skipped() -> None:
    text = "5 aa 7 bb 4"
    pieces = [Piece(0, 1, "5"), Piece(5, 6, "7"), Piece(10, 11, "4")]

    found = validated_paths(text, pieces, _only_54, _anywhere)

    assert found == []


def test_a_path_stops_at_twelve_pieces_and_twenty_four_digits() -> None:
    text = " a ".join(["1"] * 14)
    pieces = [Piece(i * 4, i * 4 + 1, "1") for i in range(14)]

    found = validated_paths(text, pieces, _always, _anywhere)

    assert max(len(path) for path, _ in found) == 12  # noqa: PLR2004
    big = [Piece(0, 5, "1" * 20), Piece(9, 14, "2" * 20)]
    assert validated_paths("11111 a 22222", big, _always, _anywhere) == []


def test_only_candidate_pieces_start_a_path() -> None:
    text = "5 a 3"
    pieces = [Piece(0, 1, "5"), Piece(4, 5, "3")]

    assert validated_paths(text, pieces, _always, lambda piece: False) == []


@pytest.mark.parametrize(
    "text",
    [
        "ahmet kuyruklu a gmail.com",
        "mail ahmet kaya@gmail.com",
        "ahmet et şirket.com",
        "adres gmail nokta com",
    ],
)
def test_residue_anchors_and_evidence(text: str) -> None:
    assert has_email_residue(text)


@pytest.mark.parametrize(
    "text",
    [
        "kuyruklu bir hayvan, adres yok",
        "ahmet gmail nokta com",
        "mail adresim yok. İyi günler.",
        "mail şunu söyledi 1 2 3 4 5 6 7 8 9 10 gmail nokta com",
        "",
    ],
)
def test_residue_needs_an_anchor_and_evidence_within_eight_tokens(text: str) -> None:
    assert not has_email_residue(text)


def test_four_changes_in_a_row_then_a_quiet_text_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def next_x(text: str, _year: int | None = None, *, pack: LanguagePack) -> tuple[Span, ...]:
        assert pack is TURKISH
        at = text.find("x")
        return () if at < 0 else (Span(at, at + 1, PiiType.NUMBER, Detector.CONTEXT),)

    monkeypatch.setattr(masker_module, "single_pass_spans", next_x)

    assert mask_text("x x x x", pack=TURKISH).text == "[NUMBER] [NUMBER] [NUMBER] [NUMBER]"
    with pytest.raises(MaskIncomplete):
        mask_text("x x x x x", pack=TURKISH)


def test_a_street_word_that_is_the_last_token_does_not_start_an_address() -> None:
    assert mask_text("Sokak", pack=TURKISH).text == "Sokak"


def test_drop_covered_keeps_a_span_start_only_when_asked() -> None:
    spans = [Span(2, 6, PiiType.NUMBER, Detector.CONTEXT)]

    assert drop_covered([0, 2, 4, 6, 8], spans, keep_start=True) == [0, 2, 6, 8]
    assert drop_covered([0, 2, 4, 6, 8], spans, keep_start=False) == [0, 6, 8]
