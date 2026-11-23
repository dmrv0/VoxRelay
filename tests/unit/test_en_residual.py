"""English pack: the independent residue checks on masked text (`voxrelay.pii.lang.en.residual`).

Synthetic strings only (`example.com`, fictional `555-01xx` numbers). These checks do not use the
detectors: what they fire on must be narrow enough that ordinary English never fails a pass.
"""

import pytest

from voxrelay.pii.lang.en.residual import RESIDUE_TOKENS, has_email_residue, has_number_residue

# ---------------------------------------------------------------------------------------------
# e-mail residue


@pytest.mark.parametrize(
    "text",
    [
        "my email is anna at example dot com",
        "email: anna@example.com",
        "email [EMAIL] or anna@example",
        "send it to anna at example.com",
        "the address is example.org",
        "at example dot net please",
        "at example dot co dot uk",
        "at example dot co uk",
        "at Example Dot Com",
        "email example dot edu",
        "email example dot gov",
        "email example dot io",
        "it's at mail.example.com, thanks",
        "anna at gmail dot com",
        "my gmail is anna dot com",
        "e-mail anna dot org",
    ],
)
def test_signs_of_an_address_near_an_anchor_are_residue(text: str) -> None:
    assert has_email_residue(text)


@pytest.mark.parametrize(
    "text",
    [
        "my email is [EMAIL]",
        "email [EMAIL], all one word",
        "at [EMAIL] dot com",
        "see you Tuesday at four",
        "look at the bill dot",
        "I'm at the office",
        "at least two weeks",
        "dot com companies are doing well",
        "I work at a dot com startup",
        "at the height of the dot com bubble",
        "email done.Then we talked",
        "email done.then we talked",
        "the email arrives at 4.30 today",
        "email me at 4 p.m. or at 5 a.m.",
        "the email says e.g. this",
        "example dot com without any anchor",
        "anna@",
        "at example dot info",  # not one of the residue TLDs
        "email dot com",  # no label before the dot
        "email . com",
    ],
)
def test_ordinary_or_masked_text_is_no_residue(text: str) -> None:
    assert not has_email_residue(text)


def test_an_at_sign_far_from_any_anchor_is_no_residue() -> None:
    near = " ".join(["word"] * (RESIDUE_TOKENS - 1))
    far = " ".join(["word"] * RESIDUE_TOKENS)

    assert has_email_residue(f"email {near} x@y")
    assert not has_email_residue(f"email {far} x@y")
    assert not has_email_residue("x@y")


def test_evidence_before_the_anchor_counts_too() -> None:
    assert has_email_residue("anna at example dot com was my email")
    assert has_email_residue("example.com is the email")


def test_a_dotted_token_inside_a_booking_span_is_no_residue() -> None:
    assert not has_email_residue("email me at 10.30 tomorrow")
    assert not has_email_residue("email tuesday.monday")


def test_the_dot_com_needs_a_tld_word_after_it() -> None:
    assert not has_email_residue("email anna dot")
    assert not has_email_residue("email anna dot jolly")


# ---------------------------------------------------------------------------------------------
# number residue


@pytest.mark.parametrize(
    "text",
    [
        "call 212 555 0147 7 pm",
        "call 212 555 0147 7pm",
        "call 212 555 0147 7 p.m.",
        "call 212-555-0147 7 o'clock",
        "call two one two five five five oh one four seven seven pm",
        "call 07700 900123 4 PM",
        "call 212 555 0147 07 pm",
        "call 212 555 0147 12 pm",
    ],
)
def test_a_long_run_ending_in_a_bare_clock_hour_is_residue(text: str) -> None:
    assert has_number_residue(text)


@pytest.mark.parametrize(
    "text",
    [
        "call [PHONE] 7 pm",
        "call 212 555 0147, at 7 pm",
        "call 212 555 0147 tomorrow",
        "see you at 4 pm",
        "order 1234567 7 pm",  # eight digits: below the run length
        "the 212 555 0147 7th floor",
        "it is 2125550147",
        "between 2 and 4 pm on 5/3",
        # the last group is no clock hour: the booking rules cannot have claimed it
        "ref 123456789 pm",
        "ref 123 456 789 pm",
        "call 212 555 0147 13 pm",
        "call 212 555 0147 0 pm",
        "call 212 555 0147 00 o'clock",
    ],
)
def test_short_runs_protected_times_and_masked_numbers_are_no_number_residue(text: str) -> None:
    assert not has_number_residue(text)
