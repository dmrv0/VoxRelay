"""Task 1.2: scripts/check_coverage.py enforces 100% on the strict modules (pure)."""

import importlib.util
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any, cast

from tests.support import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "check_coverage.py"
TENANCY = "src/voxrelay/db/tenancy.py"
APIKEYS = "src/voxrelay/apikeys.py"
INGEST = "src/voxrelay/ingest.py"
OTHER = "src/voxrelay/queue/claim.py"
NEARLY = 99.5

# Phase 2 adds the queue modules whose branches must all be covered, one group per task. The pin
# is the union of the groups listed in QUEUE_STRICT (a task's commit lists its own and earlier).
TASK_2_1_STRICT = ("src/voxrelay/queue/claim.py", "src/voxrelay/queue/heartbeat.py")
TASK_2_2_STRICT = ("src/voxrelay/queue/errors.py", "src/voxrelay/queue/retry.py")
TASK_2_3_STRICT = ("src/voxrelay/queue/jobs.py",)
QUEUE_STRICT = (*TASK_2_1_STRICT, *TASK_2_2_STRICT, *TASK_2_3_STRICT)

# Phase 3 adds the transcription modules (R1 truncation, R17 encryption, never re-transcribe).
TASK_3_1_STRICT = (
    "src/voxrelay/crypto.py",
    "src/voxrelay/stt/audio.py",
    "src/voxrelay/steps/transcribe.py",
)
TASK_3_2_STRICT = ("src/voxrelay/httpx_errors.py", "src/voxrelay/stt/groq.py")
STT_STRICT = (*TASK_3_1_STRICT, *TASK_3_2_STRICT)

# Phase 4 adds the PII modules (R4 masking correctness, R8 LLM error classification).
TASK_4_1_STRICT = (
    "src/voxrelay/pii/validators.py",
    "src/voxrelay/pii/lang/tr/numbers.py",
    "src/voxrelay/pii/lang/tr/detect.py",
    "src/voxrelay/pii/text.py",
)
# Task 4.2's group lives in test_check_coverage_task_4_2.py; here it is only tolerated, so the
# Task 4.1 commit (which does not have it yet) and the Task 4.2 commit both pass this pin.
TASK_4_2_STRICT = (
    "src/voxrelay/pii/masker.py",
    "src/voxrelay/pii/lang/tr/names.py",
    "src/voxrelay/stt/clean.py",
    "src/voxrelay/steps/mask.py",
    "src/voxrelay/llm/groq.py",
    "src/voxrelay/groq_common.py",
)
# Task 4.4's group is pinned in test_check_coverage_task_4_4.py; tolerated here like Task 4.2's.
TASK_4_4_STRICT = (
    "src/voxrelay/pii/lang/tr/emails.py",
    "src/voxrelay/pii/lang/tr/context.py",
    "src/voxrelay/pii/lang/tr/kinds.py",
)
# Task 4.5's group is pinned in test_check_coverage_task_4_5.py; tolerated here too.
TASK_4_5_STRICT = (
    "src/voxrelay/pii/lang/tr/pieces.py",
    "src/voxrelay/pii/lang/tr/residual.py",
)
# Task 4.6's group is pinned in test_check_coverage_task_4_6.py; tolerated here too.
TASK_4_6_STRICT = ("src/voxrelay/pii/lang/tr/temporal.py",)
# Phase 5 groups (extract, resolve, choose_slot) are pinned in their own files; tolerated here.
TASK_5_1_STRICT = ("src/voxrelay/steps/extract.py", "src/voxrelay/llm/extract_model.py")
TASK_5_2_STRICT = ("src/voxrelay/scheduling/resolve.py",)
TASK_5_3_STRICT = ("src/voxrelay/scheduling/choose_slot.py", "src/voxrelay/scheduling/model.py")
# The runtime secrets writer joins the gate in the Phase 5 review fixes; pinned in its own file.
RUNTIME_SECRETS_STRICT = ("src/voxrelay/runtime_secrets.py",)
TASK_6_1_STRICT = ("src/voxrelay/crm/limiter.py",)
# Task 6.2's group is pinned in test_check_coverage_task_6_2.py; tolerated here like the others.
TASK_6_2_STRICT = (
    "src/voxrelay/crm/body.py",
    "src/voxrelay/crm/client.py",
    "src/voxrelay/crm/sync.py",
    "src/voxrelay/steps/crm_sync.py",
)
# The outbox store and the CRM-written SQL join the gate in the Phase 6 review fixes; pinned in
# test_check_coverage_task_6_2b.py and tolerated here.
TASK_6_2B_STRICT = ("src/voxrelay/crm/store.py", "src/voxrelay/crm/written.py")
# Task 7.1's group is pinned in test_check_coverage_task_7_1.py; tolerated here too.
TASK_7_1_STRICT = ("src/voxrelay/api/auth.py",)
# Task 8.1's group is pinned in test_check_coverage_task_8_1.py; tolerated here too.
TASK_8_1_STRICT = ("src/voxrelay/llm/demo_extract.py",)
# The language packs (shared normalization, the registry, the Turkish and English packs) are
# pinned in test_check_coverage_lang_packs.py; tolerated here too.
LANG_PACKS_STRICT = (
    "src/voxrelay/pii/normalize.py",
    "src/voxrelay/pii/lang/__init__.py",
    "src/voxrelay/pii/lang/tr/__init__.py",
    "src/voxrelay/pii/lang/tr/validators.py",
    "src/voxrelay/pii/lang/tr/pack.py",
    "src/voxrelay/pii/lang/en/__init__.py",
    "src/voxrelay/pii/lang/en/numbers.py",
    "src/voxrelay/pii/lang/en/temporal.py",
    "src/voxrelay/pii/lang/en/validators.py",
    "src/voxrelay/pii/lang/en/context.py",
    "src/voxrelay/pii/lang/en/detect.py",
    "src/voxrelay/pii/lang/en/emails.py",
    "src/voxrelay/pii/lang/en/kinds.py",
    "src/voxrelay/pii/lang/en/kinds_address.py",
    "src/voxrelay/pii/lang/en/kinds_codes.py",
    "src/voxrelay/pii/lang/en/names.py",
    "src/voxrelay/pii/lang/en/pack.py",
    "src/voxrelay/pii/lang/en/pieces.py",
    "src/voxrelay/pii/lang/en/residual.py",
    "src/voxrelay/pii/lang/en/context_expiry.py",
    "src/voxrelay/pii/lang/en/context_glued.py",
    "src/voxrelay/pii/lang/en/kinds_birth.py",
    "src/voxrelay/pii/lang/en/kinds_index.py",
    "src/voxrelay/steps/base.py",  # `require_pack`: every step's language refusal
)
PII_STRICT = TASK_4_1_STRICT


def _load() -> ModuleType:
    assert SCRIPT.is_file(), "scripts/check_coverage.py does not exist yet"
    spec = importlib.util.spec_from_file_location("check_coverage_under_test", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report(percentages: Mapping[str, float]) -> dict[str, Any]:
    """The shape of coverage.py's JSON report (`coverage json`)."""
    return {
        "files": {
            path: {"summary": {"percent_covered": percent}} for path, percent in percentages.items()
        }
    }


def _check() -> Callable[[Mapping[str, Any], Mapping[str, float]], list[str]]:
    return cast("Callable[[Mapping[str, Any], Mapping[str, float]], list[str]]", _load().check)


def test_strict_modules_are_the_security_critical_ones_at_100_percent() -> None:
    expected = {TENANCY: 100.0, APIKEYS: 100.0, INGEST: 100.0}
    expected.update(dict.fromkeys((*QUEUE_STRICT, *STT_STRICT, *PII_STRICT), 100.0))

    actual: dict[str, float] = _load().STRICT_MODULES
    assert {key: actual[key] for key in expected} == expected
    # only the Task 4.2, 4.4, 4.5, 4.6, Phase 5, Phase 6, Task 7.1, Task 8.1 and language pack
    # groups may join
    assert set(actual) - set(expected) <= {
        *TASK_4_2_STRICT,
        *TASK_4_4_STRICT,
        *TASK_4_5_STRICT,
        *TASK_4_6_STRICT,
        *TASK_5_1_STRICT,
        *TASK_5_2_STRICT,
        *TASK_5_3_STRICT,
        *RUNTIME_SECRETS_STRICT,
        *TASK_6_1_STRICT,
        *TASK_6_2_STRICT,
        *TASK_6_2B_STRICT,
        *TASK_7_1_STRICT,
        *TASK_8_1_STRICT,
        *LANG_PACKS_STRICT,
    }
    assert set(actual.values()) == {100.0}


def test_below_threshold_is_one_failure() -> None:
    failures = _check()(_report({TENANCY: NEARLY}), {TENANCY: 100.0})

    assert len(failures) == 1
    assert TENANCY in failures[0]


def test_module_missing_from_report_is_a_failure() -> None:
    failures = _check()(_report({"src/voxrelay/other.py": 100.0}), {TENANCY: 100.0})

    assert len(failures) == 1
    assert TENANCY in failures[0]


def test_full_coverage_has_no_failures() -> None:
    assert _check()(_report({TENANCY: 100.0}), {TENANCY: 100.0}) == []


def test_each_strict_module_is_checked_independently() -> None:
    strict = {TENANCY: 100.0, OTHER: 100.0}

    failures = _check()(_report({TENANCY: 100.0, OTHER: NEARLY}), strict)

    assert len(failures) == 1
    assert OTHER in failures[0]
