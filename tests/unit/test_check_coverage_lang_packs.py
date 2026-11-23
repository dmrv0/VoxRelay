"""Language packs: shared normalization, the registry and both packs are at 100% (pure)."""

from tests.support import REPO_ROOT
from tests.unit.test_check_coverage import LANG_PACKS_STRICT, _load

FULL = 100.0
ENGLISH_MODULES = (
    "__init__",
    "context",
    "context_expiry",
    "context_glued",
    "detect",
    "emails",
    "kinds",
    "kinds_address",
    "kinds_birth",
    "kinds_codes",
    "kinds_index",
    "names",
    "numbers",
    "pack",
    "pieces",
    "residual",
    "temporal",
    "validators",
)


def test_language_pack_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in LANG_PACKS_STRICT:
        assert strict.get(module) == FULL, module


def test_every_english_pack_module_is_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES
    english = REPO_ROOT / "src" / "voxrelay" / "pii" / "lang" / "en"
    modules = sorted(path.relative_to(REPO_ROOT).as_posix() for path in english.glob("*.py"))

    assert len(modules) >= len(ENGLISH_MODULES)
    assert set(modules) <= set(LANG_PACKS_STRICT)
    for module in modules:
        assert strict.get(module) == FULL, module


def test_every_english_module_is_named() -> None:
    assert {f"src/voxrelay/pii/lang/en/{name}.py" for name in ENGLISH_MODULES} <= set(
        LANG_PACKS_STRICT
    )
