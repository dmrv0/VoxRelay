"""Task 4.2: the synthetic transcript every masking test shares.

Fictional names, standard test numbers (TCKN `10000000146`, the Visa test card, the IBAN registry
example for Turkey) and a fictional e-mail address. Never real transcript text.
"""

import importlib
from typing import Any, Final

SYNTH: Final = (
    "Merhaba, benim adım Zeynep Kaya. TC kimlik numaram 10000000146, telefonum 0532 123 45 67. "
    "E-posta zeynep.kaya@example.com, IBAN TR33 0006 1005 1978 6457 8413 26, "
    "kart 4111 1111 1111 1111. Salı saat üçte uygun."
)
SYNTH_MASKED: Final = (
    "Merhaba, benim adım [NAME] [NAME]. TC kimlik numaram [TCKN], telefonum [PHONE]. "
    "E-posta [EMAIL], IBAN [IBAN], kart [CARD]. Salı saat üçte uygun."
)
SEG1: Final = "Merhaba, benim adım Zeynep Kaya. TC kimlik numaram 10000000146, telefonum 0532 123"
SEG2: Final = (
    "45 67. E-posta zeynep.kaya@example.com, IBAN TR33 0006 1005 1978 6457 8413 26, "
    "kart 4111 1111 1111 1111. Salı saat üçte uygun."
)
MASKED_SEG1: Final = (
    "Merhaba, benim adım [NAME] [NAME]. TC kimlik numaram [TCKN], telefonum [PHONE]"
)
MASKED_SEG2: Final = ". E-posta [EMAIL], IBAN [IBAN], kart [CARD]. Salı saat üçte uygun."

# Values planted in SYNTH, in text order, with the placeholder each one becomes.
PLANTED: Final = (
    ("Zeynep", "[NAME]"),
    ("Kaya", "[NAME]"),
    ("10000000146", "[TCKN]"),
    ("0532 123 45 67", "[PHONE]"),
    ("zeynep.kaya@example.com", "[EMAIL]"),
    ("TR33 0006 1005 1978 6457 8413 26", "[IBAN]"),
    ("4111 1111 1111 1111", "[CARD]"),
)
NEEDLES: Final = (
    "Zeynep",
    "Kaya",
    "zeynep",
    "10000000146",
    "0532 123 45 67",
    "05321234567",
    "zeynep.kaya@example.com",
    "4111 1111 1111 1111",
    "TR33",
    "6457 8413",
)
EXPECTED_ENTITIES: Final = (
    ("NAME", "pattern"),
    ("NAME", "pattern"),
    ("TCKN", "tckn_checksum"),
    ("PHONE", "regex"),
    ("EMAIL", "regex"),
    ("IBAN", "iban_mod97"),
    ("CARD", "luhn"),
)


def current_masker_version() -> Any:
    """`MASKER_VERSION` wherever the builder put it (`pii.masker` or `steps.mask`).

    Task 4.4 (M7) names the constant but not its module; the tests accept either place and fail
    with a clear message while it does not exist yet.
    """
    for name in ("voxrelay.pii.masker", "voxrelay.steps.mask"):
        module = importlib.import_module(name)
        if hasattr(module, "MASKER_VERSION"):
            return module.MASKER_VERSION
    raise AssertionError(
        "MASKER_VERSION is missing from voxrelay.pii.masker and voxrelay.steps.mask"
    )
