"""English pack: written and spoken e-mail addresses (`voxrelay.pii.lang.en.emails`, pure).

Synthetic strings only: made-up local parts at `example.com` and the big providers. Every leak
form has its own test; so has every protection (`at` is one of the commonest English words).
"""

import pytest

from voxrelay.pii.lang.en import emails
from voxrelay.pii.lang.en.emails import detect_emails, find_emails
from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.residual import has_email_residue
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Region, Span


def _pieces(text: str) -> list[str]:
    return [text[span.start : span.end] for span in detect_emails(text)]


def _masked(text: str) -> str:
    for span in sorted(detect_emails(text), reverse=True):
        text = f"{text[: span.start]}[EMAIL]{text[span.end :]}"
    return text


def _copies(text: str) -> tuple:  # type: ignore[type-arg]
    return normalize_numbers(text), normalize_numbers(text, words=False)


def _assert_whole(text: str, address: str) -> None:
    start = text.index(address)
    end = start + len(address)
    spans = detect_emails(text)
    assert any(span.start <= start and end <= span.end for span in spans), _pieces(text)
    assert not has_email_residue(_masked(text))


# ---------------------------------------------------------------------------------------------
# leak forms, one test each


def test_dotted_local_part_at_example_dot_com() -> None:
    text = "oliver dot brandt at example dot com"

    assert _pieces(text) == [text]


def test_spelled_local_part_with_underscore_after_my_email_is() -> None:
    text = "my email is j o h n underscore smith at gmail dot com"

    assert _pieces(text) == ["j o h n underscore smith at gmail dot com"]
    assert _masked(text) == "my email is [EMAIL]"


def test_number_words_in_the_local_part_and_co_dot_uk() -> None:
    text = "it's megan seventy two at outlook dot co dot uk"

    assert _pieces(text) == ["megan seventy two at outlook dot co dot uk"]


def test_dash_joiner_and_all_one_word_tail() -> None:
    text = "priya dash n at example dot org, all one word"

    assert _pieces(text) == [text]


def test_written_address() -> None:
    text = "oliver.brandt@example.com"

    assert _pieces(text) == [text]


def test_written_address_takes_the_glued_word_before_it() -> None:
    text = "oliver brandt@example.com"

    assert _pieces(text) == [text]


def test_written_local_part_stops_at_function_words() -> None:
    assert _masked("my email is oliver brandt@example.com") == "my email is [EMAIL]"


def test_the_first_at_is_not_the_marker() -> None:
    text = "email me at oliver at example dot com"

    assert _masked(text) == "email me at [EMAIL]"


# ---------------------------------------------------------------------------------------------
# protections


@pytest.mark.parametrize(
    "text",
    [
        "see you Tuesday at four",
        "look at the bill dot",
        "I'm at the office",
        "at least two weeks",
        "dot com companies are doing well",
        "the dot com bubble burst",
        "I work at a dot com startup",
        "see you at the office dot",
        "can you point me to the email",
        "the email said version two point oh",
        "for a period of time, email us",
        "she wore a polka dot dress",
        "at that point in time we sent the email",
        "Mr. Smith will email you. Thanks.",
        "I'm at home. ok. bye",
        "it costs four point five percent at most",
        "the email went out at 4 pm",
        "email marketing for dot com companies",
    ],
)
def test_ordinary_english_is_not_an_address(text: str) -> None:
    assert detect_emails(text) == ()
    assert not has_email_residue(text)


def test_a_booking_time_before_the_address_stays_unmasked() -> None:
    text = "at 4 pm john at gmail dot com"

    assert _masked(text) == "at 4 pm [EMAIL]"


def test_tuesday_at_four_next_to_an_address_is_kept() -> None:
    text = "see you Tuesday at four, my email is ann at example dot com"

    assert _masked(text) == "see you Tuesday at four, my email is [EMAIL]"


def test_a_booking_word_stops_the_local_part() -> None:
    assert _masked("tomorrow john at gmail dot com") == "tomorrow [EMAIL]"


def test_a_lone_month_name_right_before_the_marker_is_the_local_part() -> None:
    assert _pieces("april at gmail dot com") == ["april at gmail dot com"]


def test_a_month_name_joined_by_a_joiner_is_the_local_part() -> None:
    text = "june dot smith at gmail dot com"

    assert _pieces(text) == [text]


def test_a_weekday_before_a_taken_word_stops_the_walk() -> None:
    assert _masked("see you tuesday john at gmail dot com") == "see you tuesday [EMAIL]"


def test_a_dated_month_is_never_crossed() -> None:
    assert _masked("on april 5th john at gmail dot com") == "on april 5th [EMAIL]"


# ---------------------------------------------------------------------------------------------
# separators, markers, joiners, tails


@pytest.mark.parametrize(
    "text",
    [
        "anna at gmail period com",
        "anna at gmail point com",
        "anna at gmail . com",
        "anna at gmail. com",
        "anna at gmail.com",
        "anna at sign gmail dot com",
        "anna at symbol gmail dot com",
        "anna @ gmail dot com",
        "anna, at, gmail, dot, com",
        "anna hyphen lee at example dot net",
        "anna minus lee at example dot net",
        "anna plus news at example dot io",
        "anna dot lee at mail dot example dot edu",
        "anna at example dot ac dot uk",
        "anna at example dot org dot uk",
        "anna double seven at example dot com",
        "anna nineteen eighty five at example dot com",
        "anna one two three four five at example dot com",
        "o'brien at example dot com",
        "Anna Dot Lee At Example Dot Com",
    ],
)
def test_spoken_forms_are_one_address(text: str) -> None:
    assert _pieces(text) == [text]


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("anna at example dot com, all lowercase", ""),
        ("anna at example dot com all lower case", ""),
        ("anna at example dot com, no spaces", ""),
        ("anna at example dot co uk", ""),
        ("anna at example dot com. Thanks", ". Thanks"),
        ("anna at example dot com thanks", " thanks"),
        ("anna at example dot com, all good", ", all good"),
    ],
)
def test_tails_belong_only_right_after_the_tld(text: str, kept: str) -> None:
    assert _masked(text) == f"[EMAIL]{kept}"


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("send it to anna at gmail", "send it to [EMAIL]"),
        ("send it to anna at gmail com", "send it to [EMAIL]"),
        ("send it to anna at hotmail co uk please", "send it to [EMAIL] please"),
        ("it is anna @ example", "it is [EMAIL]"),
        ("it is anna@example", "it is [EMAIL]"),
    ],
)
def test_no_tld_forms_with_a_provider_or_a_literal_at(text: str, masked: str) -> None:
    assert _masked(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "we will look at gmail later",
        "I sent it at gmail",
        "they meet at live events",
    ],
)
def test_provider_rule_needs_a_local_part(text: str) -> None:
    assert detect_emails(text) == ()


def test_keyword_without_a_marker_takes_the_words_before_the_domain() -> None:
    text = "my email address is oliver brandt example dot com"

    assert _masked(text) == "my email address is [EMAIL]"


def test_provider_domain_counts_as_its_own_keyword() -> None:
    assert _masked("it is anna lee gmail dot com") == "it is [EMAIL]"


def test_a_domain_without_marker_or_keyword_is_no_address() -> None:
    assert detect_emails("we visited example dot com yesterday") == ()


def test_glued_three_part_domain_counts_alone() -> None:
    assert _masked("oliver.brandt.example.com") == "[EMAIL]"


def test_a_stop_word_first_label_is_retried_from_the_next_label() -> None:
    assert _masked("email the dot example dot com") == "email the dot [EMAIL]"


def test_a_longer_match_is_shortened_until_it_is_plausible() -> None:
    assert _masked("anna at example dot com. jolly good") == "[EMAIL]. jolly good"
    assert _masked("anna at example dot com point five") == "[EMAIL] point five"
    assert _masked("anna at example dot com dot then") == "[EMAIL] dot then"


@pytest.mark.parametrize(
    "text",
    [
        "my email: I sent it.Then we talked",
        "email done.then we talked",
        "the email arrived. Com was the subject",
    ],
)
def test_sentence_dots_are_not_domains(text: str) -> None:
    assert detect_emails(text) == ()


def test_a_marker_makes_an_attached_dot_an_address_even_before_a_capital() -> None:
    assert _masked("anna at example.Com") == "[EMAIL]"


def test_a_booking_word_after_a_spaced_dot_is_not_the_tld() -> None:
    assert _masked("anna at gmail.com. tomorrow at 4 then") == "[EMAIL]. tomorrow at 4 then"


def test_a_stop_word_after_a_spaced_dot_is_not_the_tld() -> None:
    assert _masked("anna at example.com. then bye") == "[EMAIL]. then bye"


def test_a_shortened_match_must_still_end_in_a_tld_shape() -> None:
    assert detect_emails("anna at sales dot example dot then") == ()


def test_a_written_address_loses_a_word_after_a_spaced_dot() -> None:
    assert _masked("anna@gmail.com. tomorrow at 4") == "[EMAIL]. tomorrow at 4"
    assert _masked("anna@example. com") == "[EMAIL]"


def test_a_protected_word_after_a_written_spaced_dot_is_not_the_tld() -> None:
    text = "anna@mail.biz. com"
    protected = (Region(15, 18),)

    spans = find_emails(_copies(text), (), protected)

    assert [text[span.start : span.end] for span in spans] == ["anna@mail.biz"]


def test_the_local_part_walk_is_bounded_in_tokens() -> None:
    text = "words alpha bravo charlie delta echo at example dot com"

    assert _pieces(text) == ["bravo charlie delta echo at example dot com"]


def test_the_local_part_walk_is_bounded_in_characters() -> None:
    long = "x" * 100
    text = f"words {long} at example dot com"

    assert _pieces(text) == ["at example dot com"]


def test_a_marker_without_local_part_still_masks_the_domain() -> None:
    assert _masked("see you at office dot com") == "see you [EMAIL]"


def test_comma_ends_a_written_local_part() -> None:
    assert _masked("anna, lee@example.com") == "anna, [EMAIL]"


def test_two_addresses_stay_two_spans() -> None:
    text = "anna at example dot com and bob at example dot net"

    assert _pieces(text) == ["anna at example dot com", "bob at example dot net"]


def test_written_and_spoken_overlap_is_united() -> None:
    text = "email anna.lee@example.com"

    assert _pieces(text) == ["anna.lee@example.com"]


# ---------------------------------------------------------------------------------------------
# find_emails: claimed numbers, protected spans, offsets


def test_find_emails_spans_are_raw_offsets_through_number_words() -> None:
    text = "ok megan seventy two at outlook dot com ok"

    spans = find_emails(_copies(text), (), protected_in(text))

    assert spans == (Span(3, len(text) - 3, PiiType.EMAIL, Detector.REGEX),)


def test_a_claimed_number_stops_the_local_part() -> None:
    text = "call 212 555 0147 anna at example dot com"
    claimed = (Span(5, 17, PiiType.PHONE, Detector.REGEX),)

    spans = find_emails(_copies(text), claimed, protected_in(text))

    assert [text[span.start : span.end] for span in spans] == ["anna at example dot com"]


def test_a_claimed_span_counts_as_one_token_in_the_keyword_window() -> None:
    digits = " ".join(["5"] * 14)
    text = f"email {digits} anna example dot com"
    claimed = (Span(6, 6 + len(digits), PiiType.NUMBER, Detector.CONTEXT),)

    spans = find_emails(_copies(text), claimed, protected_in(text))

    assert [text[span.start : span.end] for span in spans] == ["anna example dot com"]
    assert detect_emails(text) == ()  # without the claim the fourteen digits are fourteen tokens


def test_a_keyword_inside_a_claimed_span_does_not_count() -> None:
    text = "ref email anna example dot com"
    claimed = (Span(0, 9, PiiType.NUMBER, Detector.CONTEXT),)

    assert find_emails(_copies(text), claimed, protected_in(text)) == ()


def test_given_protected_spans_stop_the_walk() -> None:
    text = "ok anna at example dot com"
    protected = (Region(3, 7),)

    spans = find_emails(_copies(text), (), protected)

    assert [text[span.start : span.end] for span in spans] == ["at example dot com"]


def test_a_protected_tld_after_a_spaced_dot_is_trimmed() -> None:
    text = "anna at mail.biz. com"
    protected = (Region(18, 21),)

    spans = find_emails(_copies(text), (), protected)

    assert [text[span.start : span.end] for span in spans] == ["anna at mail.biz"]


def test_detect_emails_matches_find_emails_with_no_claims() -> None:
    text = "my email is anna at example dot com, see you Tuesday at four"

    assert detect_emails(text) == find_emails(_copies(text), (), protected_in(text))


def test_spans_carry_no_text_and_scan_repr_has_no_text() -> None:
    text = "anna at example dot com"
    norm = normalize_numbers(text)
    scan = emails._scan(norm, (), ())

    assert "anna" not in repr(detect_emails(text))
    assert "anna" not in repr(scan)
