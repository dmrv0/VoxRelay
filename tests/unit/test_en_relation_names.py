"""English names after a relation word (`my wife Jenny`): a strong pattern, no LLM needed.

Every name here is fictional.
"""

import pytest

from voxrelay.pii.lang.en.names import pattern_names
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.masker import mask_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("my wife Jenny called", ("Jenny",)),
        ("My husband, Tomasz, has the account", ("Tomasz",)),
        ("our son Lukas Brandt", ("Lukas", "Brandt")),
        ("her daughter Lily", ("Lily",)),
        ("my mother-in-law Agnieszka", ("Agnieszka",)),
        ("my colleague Priya", ("Priya",)),
        ("my neighbour Okafor", ("Okafor",)),
        ("my partner Sam", ("Sam",)),
        ("my son Will", ("Will",)),
        ("my boss, Dr Okafor", ("Okafor",)),
    ],
)
def test_relation_names(text: str, expected: tuple[str, ...]) -> None:
    assert pattern_names(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "my wife and I",
        "my son will call",
        "my daughter Monday",
        "my husband. Then",
        "my wife Sorry",
        "a wife Jenny",
        "mywife Jenny",
        "my wifeJenny",
    ],
)
def test_no_relation_name(text: str) -> None:
    assert pattern_names(text) == ()


def test_a_relation_name_is_masked_at_every_occurrence() -> None:
    text = "My wife Jenny set it up. Jenny has the card, ask jenny."

    masked = mask_text(text, (), pack=ENGLISH).text

    assert masked == "My wife [NAME] set it up. [NAME] has the card, ask [NAME]."
