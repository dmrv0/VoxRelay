"""English pack: phone classification, SSN, NINO and UK postcode shapes (pure).

Synthetic values only: fictional NANP `555-01xx` numbers, Ofcom drama numbers `07700 900xxx`,
HMRC's documentation NINO `QQ 12 34 56 C`, made-up SSNs.
"""

import pytest

from voxrelay.pii.lang.en.validators import (
    EnPhoneKind,
    nino_valid,
    phone_kind_en,
    postcode_valid,
    ssn_valid,
)

# ---------------------------------------------------------------------------------------------
# phones


@pytest.mark.parametrize(
    ("digits", "kind"),
    [
        ("2125550147", EnPhoneKind.NANP),
        ("12125550147", EnPhoneKind.NANP),
        ("9175550100", EnPhoneKind.NANP),
        ("2002000000", EnPhoneKind.NANP),
        ("07700900123", EnPhoneKind.UK_MOBILE),
        ("447700900123", EnPhoneKind.UK_MOBILE),
        ("02079460000", EnPhoneKind.UK_LANDLINE),
        ("01632960001", EnPhoneKind.UK_LANDLINE),
        ("441632960001", EnPhoneKind.UK_LANDLINE),
        ("03069990000", EnPhoneKind.UK_NON_GEOGRAPHIC),
        ("08081570000", EnPhoneKind.UK_NON_GEOGRAPHIC),
        ("0800123456", EnPhoneKind.UK_NON_GEOGRAPHIC),
        ("440800123456", EnPhoneKind.UK_NON_GEOGRAPHIC),
        ("44800123456", EnPhoneKind.UK_NON_GEOGRAPHIC),
        ("0169773000", EnPhoneKind.UK_LANDLINE),
        ("4407700900123", EnPhoneKind.UK_MOBILE),
    ],
)
def test_phone_kinds(digits: str, kind: EnPhoneKind) -> None:
    assert phone_kind_en(digits) is kind


@pytest.mark.parametrize(
    "digits",
    [
        "",
        "abc",
        "212555014x",
        "1125550147",  # area code starts with 1
        "0225550147",  # area code starts with 0 (and not a UK 10-digit shape)
        "2121550147",  # exchange starts with 1
        "2120550147",  # exchange starts with 0
        "22125550147",  # 11 digits not led by 1 or 0
        "11125550147",  # leading 1, then an invalid area code
        "212555014",
        "212555014712",
        "05700900123",  # UK 05 is not a phone range here
        "04700900123",
        "06700900123",
        "09700900123",
        "00700900123",
        "457700900123",  # 12 digits not led by 44
        "0700900123",  # 10 digits: only 01 and 08 are short UK numbers
        "0300900123",
        # Unicode digits are not ASCII digits
        "\uff12\uff11\uff12\uff15\uff15\uff15\uff10\uff11\uff14\uff17",
    ],
)
def test_not_phones(digits: str) -> None:
    assert phone_kind_en(digits) is None


def test_phone_kind_values_are_plain_strings() -> None:
    assert {kind.value for kind in EnPhoneKind} == {
        "nanp",
        "uk_mobile",
        "uk_landline",
        "uk_non_geographic",
    }


# ---------------------------------------------------------------------------------------------
# SSN


@pytest.mark.parametrize("digits", ["123456789", "078051120", "001010001", "899999999"])
def test_valid_ssns(digits: str) -> None:
    assert ssn_valid(digits)


@pytest.mark.parametrize(
    "digits",
    [
        "000123456",
        "666123456",
        "900123456",
        "999123456",
        "123006789",
        "123450000",
        "12345678",
        "1234567890",
        "12345678x",
        "",
        "\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19",
    ],
)
def test_invalid_ssns(digits: str) -> None:
    assert not ssn_valid(digits)


# ---------------------------------------------------------------------------------------------
# NINO


@pytest.mark.parametrize(
    "text",
    [
        "QQ123456C",
        "QQ 12 34 56 C",
        "qq 12 34 56 c",
        "AB123456A",
        "AB 123456 D",
        "ab-12-34-56-b",
        "JG103759A",
        "ZY123456B",
        "OA123456C",
    ],
)
def test_valid_ninos(text: str) -> None:
    assert nino_valid(text)


@pytest.mark.parametrize(
    "text",
    [
        "DA123456A",  # first letter D
        "FA123456A",
        "IA123456A",
        "QA123456A",  # Q is only accepted in the documentation prefix QQ
        "UA123456A",
        "VA123456A",
        "AD123456A",  # second letter D
        "AF123456A",
        "AI123456A",
        "AQ123456A",
        "AU123456A",
        "AV123456A",
        "AO123456A",  # second letter O
        "BG123456A",
        "GB123456A",
        "NK123456A",
        "KN123456A",
        "TN123456A",
        "NT123456A",
        "ZZ123456A",
        "AB123456E",  # suffix outside A-D
        "AB12345A",
        "AB1234567A",
        "AB123456",
        "A1123456A",
        "",
        "ßS123456C",  # non-ASCII is never folded into a valid shape
    ],
)
def test_invalid_ninos(text: str) -> None:
    assert not nino_valid(text)


# ---------------------------------------------------------------------------------------------
# postcodes


@pytest.mark.parametrize(
    "text",
    [
        "M1 1AE",
        "M11AE",
        "B33 8TH",
        "W1A 0AX",
        "CR2 6XH",
        "DN55 1PT",
        "SW1A 1AA",
        "sw1a 1aa",
        "EC1A  1BB",
        "GIR 0AA",
    ],
)
def test_valid_postcodes(text: str) -> None:
    assert postcode_valid(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "M1",
        "1AA",
        "M1 1A",
        "M1 1AAA",
        "MMM1 1AA",
        "M123 1AA",
        "SW1AA 1AA",
        "M1 AAA",
        "M1-1AA",
        "M1   1AA",
        "\uff33\uff371A 1AA",
        "12345",
    ],
)
def test_invalid_postcodes(text: str) -> None:
    assert not postcode_valid(text)
