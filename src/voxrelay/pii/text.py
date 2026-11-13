"""Turkish-aware text helpers (pure)."""

_ASCII_LETTERS: dict[int, int] = {
    ord(source): ord(target) for source, target in zip("çğıöşüâîû", "cgiosuaiu", strict=True)
}


_TURKISH_CASE: dict[int, int] = {ord("İ"): ord("i"), ord("I"): ord("ı")}


def tr_casefold(text: str) -> str:
    """Lowercase with Turkish dotted/dotless i; the result always has the length of `text`.

    `İ` is the only character whose lowercase is longer than itself, and it is mapped first.
    """
    return text.translate(_TURKISH_CASE).lower()


def ascii_fold(text: str) -> str:
    """`tr_casefold` without Turkish diacritics (`ş` is `s`, `ı` is `i`); same length as `text`."""
    return tr_casefold(text).translate(_ASCII_LETTERS)
