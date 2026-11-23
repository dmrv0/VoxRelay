"""Length-preserving case and letter folds for Turkish and English text (pure)."""

import unicodedata
from itertools import chain

_ASCII_LETTERS: dict[int, int] = {
    ord(source): ord(target) for source, target in zip("çğıöşüâîû", "cgiosuaiu", strict=True)
}


_TURKISH_CASE: dict[int, int] = {ord("İ"): ord("i"), ord("I"): ord("ı")}
_ENGLISH_CASE: dict[int, int] = {ord("İ"): ord("i")}
# Latin letters with no canonical decomposition that names still write with a stroke.
_STROKED: dict[int, int] = {
    ord(source): ord(target) for source, target in zip("øłđħıŧ", "oldhit", strict=True)
}
_LATIN_BLOCKS: tuple[range, ...] = (range(0x00C0, 0x0250), range(0x1E00, 0x1F00))


def _base_letter(char: str) -> str | None:
    """The base letter of an accented letter (`é` is `e`), or None when it has none."""
    parts = unicodedata.normalize("NFD", char)
    marks = parts[1:]
    if marks and parts[0].isalpha() and all(unicodedata.combining(mark) for mark in marks):
        return parts[0]
    return None


_ENGLISH_ACCENTS: dict[int, int] = {
    **{
        code: ord(base)
        for code in chain.from_iterable(_LATIN_BLOCKS)
        if (base := _base_letter(chr(code))) is not None
    },
    **_STROKED,
}


def tr_casefold(text: str) -> str:
    """Lowercase with Turkish dotted/dotless i; the result always has the length of `text`.

    `İ` is the only character whose lowercase is longer than itself, and it is mapped first.
    """
    return text.translate(_TURKISH_CASE).lower()


def ascii_fold(text: str) -> str:
    """`tr_casefold` without Turkish diacritics (`ş` is `s`, `ı` is `i`); same length as `text`."""
    return tr_casefold(text).translate(_ASCII_LETTERS)


def en_casefold(text: str) -> str:
    """Lowercase for English (`I` is `i`, never dotless); the result has the length of `text`.

    `İ` is the only character whose lowercase is longer than itself; it is mapped to `i` first.
    """
    return text.translate(_ENGLISH_CASE).lower()


def en_accent_fold(text: str) -> str:
    """`en_casefold` with every accented Latin letter as its base letter (`José` is `jose`,
    `Nguyễn` is `nguyen`, `ø` is `o`); one character for one, so the length of `text` is kept.

    A combining mark written apart (`e` + U+0301) stays as it is.
    """
    return en_casefold(text).translate(_ENGLISH_ACCENTS)
