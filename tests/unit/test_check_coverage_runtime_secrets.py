"""Phase 5 review: the runtime secrets writer joins the 100% coverage gate (pure)."""

from tests.unit.test_check_coverage import RUNTIME_SECRETS_STRICT, _load

FULL = 100.0


def test_runtime_secrets_is_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in RUNTIME_SECRETS_STRICT:
        assert strict.get(module) == FULL, module
