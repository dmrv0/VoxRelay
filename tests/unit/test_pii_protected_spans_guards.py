"""Task 4.6: branch-level cases for the guard in every fuzzy rule (synthetic strings only)."""

import pytest

from voxrelay.pii.lang.tr.context import MAX_IBAN_GROUPS, MAX_JOINED_GROUPS, context_spans
from voxrelay.pii.lang.tr.detect import DigitRun, detect_all, detect_emails, scan_numbers
from voxrelay.pii.lang.tr.emails import find_emails
from voxrelay.pii.lang.tr.kinds import kind_spans
from voxrelay.pii.lang.tr.names import find_patterns
from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.lang.tr.pieces import Piece, pieces_of, validated_paths
from voxrelay.pii.lang.tr.residual import has_email_residue
from voxrelay.pii.lang.tr.temporal import protected_in, protected_ranges
from voxrelay.pii.masker import mask_text, single_pass_spans, verify_masked
from voxrelay.pii.model import (
    Detector,
    PiiType,
    Ranged,
    Region,
    Span,
    cut_around,
    drop_covered,
    overlaps,
)
from voxrelay.pii.text import tr_casefold

YEAR = 2027


def _same(text: str) -> None:
    assert mask_text(text, reference_year=YEAR, pack=TURKISH).text == text


def _types(text: str) -> set[PiiType]:
    return {entity.type for entity in mask_text(text, reference_year=YEAR, pack=TURKISH).entities}


# ---------------------------------------------------------------------------------------------
# model


def test_a_region_is_a_non_empty_range() -> None:
    assert Region(0, 1) < Region(0, 2) < Region(1, 2)
    for start, end in ((-1, 3), (3, 3), (4, 3)):
        with pytest.raises(ValueError, match="invalid region"):
            Region(start, end)


def test_overlaps_cut_around_and_drop_covered_take_spans_and_regions() -> None:
    span = Span(2, 4, PiiType.EMAIL, Detector.REGEX)
    region = Region(6, 8)
    ranges: list[Ranged] = [region, span]

    assert overlaps(3, 5, ranges)
    assert overlaps(7, 9, ranges)
    assert not overlaps(4, 6, ranges)
    assert not overlaps(0, 2, ranges)
    assert not overlaps(0, 9, [])
    assert cut_around(0, 10, ranges) == [(0, 2), (4, 6), (8, 10)]
    assert drop_covered([1, 2, 3, 5, 6, 7, 9], ranges, keep_start=False) == [1, 5, 9]
    assert drop_covered([2, 6], ranges, keep_start=True) == [2, 6]


# ---------------------------------------------------------------------------------------------
# the protected ranges in normalized coordinates, and the masker version


def test_protected_ranges_are_in_the_offsets_of_the_normalized_copy() -> None:
    text = "tamam on beş Kasım olsun"
    norm = normalize_numbers(text)

    (region,) = protected_ranges(norm)

    assert norm.text[region.start : region.end] == "15 Kasım"
    assert text[protected_in(text)[0].start : protected_in(text)[0].end] == "on beş Kasım"


# ---------------------------------------------------------------------------------------------
# validated numbers: a digit group inside a protected span is not in "its own digit run"


def test_a_luhn_valid_hour_list_is_not_a_card_but_a_card_next_to_it_still_is() -> None:
    hours = "saat 12, 15, 17, 11, 10, 17, 14"
    text = f"kart {hours} ve 4111 1111 1111 1111"

    masked = mask_text(text, reference_year=YEAR, pack=TURKISH)

    assert hours in masked.text
    assert masked.text.endswith("[CARD]")
    assert [entity.type for entity in masked.entities] == [PiiType.CARD]


def test_a_validated_window_starts_after_a_protected_group() -> None:
    text = "saat 14, 05321234567 tamam"

    assert [text[span.start : span.end] for span in scan_numbers(text).validated] == ["05321234567"]
    assert "saat 14" in mask_text(text, reference_year=YEAR, pack=TURKISH).text


# ---------------------------------------------------------------------------------------------
# pieces and the read-back join


def _runs(text: str, *stretches: str) -> list[DigitRun]:
    runs = []
    for stretch in stretches:
        start = text.index(stretch)
        runs.append(DigitRun(start, start + len(stretch), ""))
    return runs


def test_pieces_inside_a_protected_span_are_not_pieces() -> None:
    text = "a 12 b 34 c 56"
    runs = _runs(text, "12", "34", "56")

    found = pieces_of(text, tr_casefold(text), runs, (), [Region(7, 11)])

    assert [piece.digits for piece in found] == ["12", "56"]


def test_a_path_never_crosses_a_protected_span_and_obeys_shape_and_limit() -> None:
    text = "11 aa 22 bb 33 cc 44"
    pieces = [Piece(0, 2, "11"), Piece(6, 8, "22"), Piece(12, 14, "33"), Piece(18, 20, "44")]

    def always(_first: Piece, _last: Piece, joined: str) -> str:
        return joined

    def anywhere(_piece: Piece) -> bool:
        return True

    free = validated_paths(text, pieces, always, anywhere)
    stopped = validated_paths(text, pieces, always, anywhere, stops=[Region(9, 11)])
    short = validated_paths(text, pieces, always, anywhere, limit=lambda _piece: 2)
    odd = validated_paths(text, pieces, always, anywhere, shape=lambda piece: piece.digits != "22")

    assert [answer for _, answer in free] == ["11223344"]
    assert [answer for _, answer in stopped] == ["1122", "3344"]
    assert [answer for _, answer in short] == ["1122", "3344"]
    assert odd == [((2, 3), "3344")]


_CARD = "4111111111111111"


def _dictated(sizes: tuple[int, ...]) -> str:
    groups, position = [], 0
    for size in sizes:
        groups.append(_CARD[position : position + size])
        position += size
    return ". Aldım. ".join(groups)


def test_a_card_is_only_joined_from_groups_of_four() -> None:
    assert PiiType.CARD in _types(f"kart numaram {_dictated((4, 4, 4, 4))} tamam")
    for sizes in ((3, 4, 4, 5), (2, 4, 4, 4, 2), (4, 2, 2, 2, 2, 4)):
        assert PiiType.CARD not in _types(f"kart numaram {_dictated(sizes)} tamam")


def test_a_phone_is_joined_from_up_to_six_groups_and_an_iban_from_twelve() -> None:
    assert (MAX_JOINED_GROUPS, MAX_IBAN_GROUPS) == (6, 12)
    phone = "905321234567"
    six = ". Aldım. ".join(phone[i : i + 2] for i in range(0, 12, 2))
    iban = "TR330006100519786457841326"
    twelve = "TR" + ". Aldım. ".join(iban[i : i + 2] for i in range(2, 26, 2))

    assert PiiType.PHONE in _types(f"telefon numaram {six} tamam")
    assert PiiType.IBAN in _types(f"iban {twelve} tamam")


def test_context_numbers_are_computed_with_or_without_the_protected_spans() -> None:
    text = "telefon saat 10, 11, 12, 13 ve 14.30 tamam"
    leftovers = scan_numbers(text).leftovers

    assert context_spans(text, (), leftovers) == context_spans(
        text, (), leftovers, protected_in(text)
    )
    assert context_spans(text, (), leftovers) == ()


def test_a_cluster_does_not_join_across_a_protected_span() -> None:
    assert context_spans("telefon 1234 5678", (), scan_numbers("telefon 1234 5678").leftovers)
    text = "telefon 1234 saat 14 5678"

    assert context_spans(text, (), scan_numbers(text).leftovers) == ()


# ---------------------------------------------------------------------------------------------
# e-mail: walk stops, TLD trimming, markers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("randevu yarın ali at gmail nokta com", "randevu yarın [EMAIL]"),
        ("randevu Kasım ali at gmail nokta com", "randevu [EMAIL]"),
        ("randevumu ali at gmail nokta com", "randevumu [EMAIL]"),
        ("randevu.ali at gmail nokta com", "[EMAIL]"),
        ("randevu 5 Kasım ahmet kaya@gmail.com", "randevu 5 Kasım [EMAIL]"),
    ],
)
def test_the_local_part_walk_stops_at_booking_words_and_protected_spans(
    text: str, expected: str
) -> None:
    assert mask_text(text, reference_year=YEAR, pack=TURKISH).text == expected


def test_find_emails_computes_the_protected_spans_unless_given() -> None:
    text = "on dörtte ali at gmail nokta com"
    copies = (normalize_numbers(text), normalize_numbers(text, words=False))

    free = find_emails(copies, ())
    given = find_emails(copies, (), protected_in(text))
    open_ = find_emails(copies, (), [])

    assert free == given
    assert text[free[0].start : free[0].end] == "ali at gmail nokta com"
    assert text[open_[0].start : open_[0].end] == text
    assert detect_emails(text) == free
    assert detect_all(text).validated == free


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ali@gmail.com. sonra", "[EMAIL]. sonra"),
        ("ali@gmail.com. teşekkürler", "[EMAIL]. teşekkürler"),
        ("ali@gmail.com. TC", "[EMAIL]. TC"),
        ("ali@gmail. kasım", "[EMAIL]. kasım"),
        ("mail adresim ali at gmail nokta com. sonra", "mail adresim [EMAIL]. sonra"),
        ("mail adresim ali at gmail nokta com. Sonra", "mail adresim [EMAIL]. Sonra"),
        ("mail adresim ali at gmail . com sonra", "mail adresim [EMAIL] sonra"),
    ],
)
def test_after_a_dot_and_a_space_only_a_plain_short_word_is_a_tld(text: str, expected: str) -> None:
    assert mask_text(text, reference_year=YEAR, pack=TURKISH).text == expected


def test_a_sentence_word_or_a_function_word_after_a_dot_is_not_a_domain() -> None:
    _same("mail adresim yok.tamam")
    _same("mail adresim lütfen. TC kimlik")
    _same("mail adresim yok.evet ona bakalım")


def test_only_a_strong_marker_vouches_for_a_label_without_a_tld() -> None:
    assert (
        mask_text("mail adresim ali at gmail", reference_year=YEAR, pack=TURKISH).text
        == "mail adresim [EMAIL]"
    )
    assert mask_text(
        "mail adresim ali et işareti gmail", reference_year=YEAR, pack=TURKISH
    ).text == ("mail adresim [EMAIL]")
    assert mask_text(
        "mail adresim ali kuyruklu a gmail", reference_year=YEAR, pack=TURKISH
    ).text == ("mail adresim [EMAIL]")
    assert mask_text("adresim ali et gmail nokta", reference_year=YEAR, pack=TURKISH).text == (
        "adresim [EMAIL] nokta"
    )
    assert mask_text("adresim ali et gmail. tamam", reference_year=YEAR, pack=TURKISH).text == (
        "adresim [EMAIL]. tamam"
    )
    _same("mail adresim ali et gmail tamam")


def test_a_local_part_of_function_words_is_no_address() -> None:
    _same("mail adresim yok at gmail")
    _same("mail adresim lütfen tamam at gmail")
    assert (
        "[EMAIL]"
        in mask_text("mail adresim yok nokta ali at gmail", reference_year=YEAR, pack=TURKISH).text
    )


def test_net_is_a_tld_like_any_other_when_the_first_label_is_a_name() -> None:
    assert mask_text(
        "mail adresim ali gmail nokta net", reference_year=YEAR, pack=TURKISH
    ).text == ("mail adresim [EMAIL]")
    assert (
        mask_text("ali at hotmail nokta net", reference_year=YEAR, pack=TURKISH).text == "[EMAIL]"
    )


def test_a_demonstrative_first_label_is_no_domain_but_a_dotted_one_may_be() -> None:
    _same("mail adresim bu nokta com")
    assert (
        "[EMAIL]" in mask_text("mail adresim ali at bu.com", reference_year=YEAR, pack=TURKISH).text
    )


def test_an_attached_dot_before_a_capital_is_a_break_unless_a_marker_precedes() -> None:
    _same("mail adresim yok.Tamam")
    assert mask_text(
        "mail adresim ali at gmail.Com tamam", reference_year=YEAR, pack=TURKISH
    ).text == ("mail adresim [EMAIL] tamam")
    assert mask_text(
        "mail adresim ali@gmail.Com tamam", reference_year=YEAR, pack=TURKISH
    ).text == ("mail adresim [EMAIL] tamam")


# ---------------------------------------------------------------------------------------------
# kinds


def test_a_plate_touching_a_protected_span_is_dropped_with_or_without_the_keyword() -> None:
    assert _types("aracım 34 ABC 123 olacak") == {PiiType.PLATE}
    assert _types("plakam 34 abc 123 olacak") == {PiiType.PLATE}
    assert len(kind_spans("saat 14 A 123", (), YEAR)) == 0
    assert len(kind_spans("saat 14 A 123", (), YEAR, [])) == 1
    assert len(kind_spans("plaka saat 14 A 123", (), YEAR)) == 0
    assert len(kind_spans("plaka saat 14 A 123", (), YEAR, [])) == 1


def test_kind_spans_computes_the_protected_spans_unless_given() -> None:
    text = "Gül Sokak No 5 10-11 arası"

    assert kind_spans(text, ()) == kind_spans(text, (), None, protected_in(text))
    assert kind_spans(text, (), None, [])[0].end > kind_spans(text, ())[0].end


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Gül sokak no 5", "[ADDRESS]"),
        ("Gül Sokak aynı", "[ADDRESS]"),
        ("gül sokak aynı", "gül sokak aynı"),
        ("Her sokak aynı", "Her sokak aynı"),
        ("Her sokak no 5", "[ADDRESS]"),
        ("5. Sokak yanı", "5. [ADDRESS]"),
        ("Gül Mah. Papatya Sok. No 5", "[ADDRESS]"),
        ("Gül Mahallesi Saat Kulesi yanı No 5", "[ADDRESS]"),
        ("Gül Mahallesi saat 14 de gelin", "[ADDRESS] saat 14 de gelin"),
        ("Gül Mahallesi Saat Kulesi yanı, saat 14:00 olsun", "[ADDRESS], saat 14:00 olsun"),
        ("Gül Mahallesi 5 Kasım", "[ADDRESS] 5 Kasım"),
        ("Gül Mahallesi 19 Mayıs Caddesi", "[ADDRESS]"),
        ("Gül Mahallesi yarın Sokak aynı", "[ADDRESS]"),
        ("Gül Mahallesi saat Kulesi yanı", "[ADDRESS]"),
        ("Gül Mahallesi saat 14", "[ADDRESS] saat 14"),
        ("Gül Mahallesi saat", "[ADDRESS] saat"),
    ],
)
def test_street_words_and_the_stop_rule(text: str, expected: str) -> None:
    assert mask_text(text, reference_year=YEAR, pack=TURKISH).text == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("doğum günüm 15.03.85", "doğum günüm [DOB]"),
        ("doğum günüm 15 mart 85", "doğum günüm [DOB]"),
        ("doğum günüm 15 mart 23", "doğum günüm 15 mart 23"),
        ("doğum günüm 15 mart 24", "doğum günüm [DOB]"),
        ("doğum günüm 15 mart 85'te", "doğum günüm 15 mart 85'te"),
        ("doğum günüm 15.03.85'te", "doğum günüm 15.03.85'te"),
        ("doğum günüm 15 mart 1985'te", "doğum günüm [DOB]'te"),
        ("doğum günüm 7 Kasım", "doğum günüm 7 Kasım"),
        ("doğum tarihim 7 Kasım 14", "doğum tarihim [DOB]"),
    ],
)
def test_the_birthday_cue_needs_a_real_year(text: str, expected: str) -> None:
    assert mask_text(text, reference_year=YEAR, pack=TURKISH).text == expected


# ---------------------------------------------------------------------------------------------
# names: the weak `ben X` guard and the Cf-dropped patterns


@pytest.mark.parametrize(
    "text",
    ["Ben Saat 14'te geleceğim", "Ben Haftaya gelirim", "Ben Dörtte gelirim"],
)
def test_a_weak_name_that_is_a_booking_expression_is_not_masked(text: str) -> None:
    _same(text)


def test_a_weak_name_elsewhere_is_still_masked() -> None:
    assert mask_text(
        "Ben Zeynep geldim, yarın saat 14", reference_year=YEAR, pack=TURKISH
    ).text == ("Ben [NAME] geldim, yarın saat 14")


def test_weak_hits_are_offsets_of_the_text_with_its_zero_width_characters() -> None:
    text = "Ben Ah\u200bmet geldim"

    patterns = find_patterns(text)

    (hit,) = patterns.weak
    assert hit.name == "Ahmet"
    assert text[hit.start : hit.end] == "Ah\u200bmet"
    assert mask_text(text, pack=TURKISH).text == "Ben [NAME] geldim"
    assert find_patterns("Ah\u200bmet Bey geldi").strong == ("Ahmet",)


# ---------------------------------------------------------------------------------------------
# residue


@pytest.mark.parametrize(
    "text",
    [
        "mail adresim ali nokta com",
        "mail adresim ali at gmail nokta tr nokta tr",
        "mail adresim ali et gmail nokta com",
        "mail adresim ali kuyruklu a gmail nokta com",
        "mail adresim ali et işareti gmail nokta com",
    ],
)
def test_the_residue_check_sees_a_label_a_marker_and_a_tld(text: str) -> None:
    assert has_email_residue(text)


@pytest.mark.parametrize(
    "text",
    [
        "mail adresim bu nokta com",
        "mail adresim ali gmail nokta com",
        "mail adresim ali at gmail nokta net",
        "mail adresim ali at gmail nokta",
        "mail adresim ali.Sonra",
        "mail adresim 5.Kasım",
        "mail adresim ali.kasım",
        "mail adresim 5 kasım at nokta",
    ],
)
def test_the_residue_check_stays_quiet_where_the_rules_say_so(text: str) -> None:
    assert not has_email_residue(text)


def test_the_residue_check_ignores_evidence_inside_a_protected_span() -> None:
    assert has_email_residue("mail adresim ali.saat")
    assert not has_email_residue("mail adresim saat 14.30 ve 15.30")


def test_verify_masked_and_single_pass_agree_on_a_booking_text() -> None:
    text = "mail adresim yok, randevu 5 Kasım saat 14 e olsun"

    assert single_pass_spans(text, YEAR, pack=TURKISH) == ()
    verify_masked(text, YEAR, pack=TURKISH)
