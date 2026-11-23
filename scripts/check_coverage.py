"""Fail the build if a security-critical module is below its coverage threshold.

Reads the JSON report pytest-cov writes (`--cov-report=json:/tmp/coverage.json`). With branch
coverage on, `percent_covered` counts statements and branches together, so 100.0 means every line
and every branch. Run after pytest by `scripts/ci.sh`.
"""

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_REPORT = Path("/tmp/coverage.json")  # noqa: S108 - matches pyproject's pytest addopts

# Modules that must stay fully covered (statements and branches), with the required percentage.
STRICT_MODULES: dict[str, float] = {
    "src/voxrelay/db/tenancy.py": 100.0,
    "src/voxrelay/apikeys.py": 100.0,
    "src/voxrelay/ingest.py": 100.0,
    "src/voxrelay/queue/claim.py": 100.0,
    "src/voxrelay/queue/heartbeat.py": 100.0,
    "src/voxrelay/queue/errors.py": 100.0,
    "src/voxrelay/queue/retry.py": 100.0,
    "src/voxrelay/queue/jobs.py": 100.0,
    "src/voxrelay/crypto.py": 100.0,
    "src/voxrelay/stt/audio.py": 100.0,
    "src/voxrelay/steps/transcribe.py": 100.0,
    "src/voxrelay/httpx_errors.py": 100.0,
    "src/voxrelay/stt/groq.py": 100.0,
    "src/voxrelay/pii/validators.py": 100.0,
    "src/voxrelay/pii/lang/tr/numbers.py": 100.0,
    "src/voxrelay/pii/lang/tr/detect.py": 100.0,
    "src/voxrelay/pii/text.py": 100.0,
    "src/voxrelay/pii/masker.py": 100.0,
    "src/voxrelay/pii/lang/tr/names.py": 100.0,
    "src/voxrelay/pii/lang/tr/emails.py": 100.0,
    "src/voxrelay/pii/lang/tr/context.py": 100.0,
    "src/voxrelay/pii/lang/tr/kinds.py": 100.0,
    "src/voxrelay/pii/lang/tr/pieces.py": 100.0,
    "src/voxrelay/pii/lang/tr/residual.py": 100.0,
    "src/voxrelay/pii/lang/tr/temporal.py": 100.0,
    "src/voxrelay/stt/clean.py": 100.0,
    "src/voxrelay/steps/mask.py": 100.0,
    "src/voxrelay/llm/groq.py": 100.0,
    "src/voxrelay/groq_common.py": 100.0,
    "src/voxrelay/scheduling/choose_slot.py": 100.0,
    "src/voxrelay/scheduling/resolve.py": 100.0,
    "src/voxrelay/scheduling/model.py": 100.0,
    "src/voxrelay/steps/extract.py": 100.0,
    "src/voxrelay/llm/extract_model.py": 100.0,
    "src/voxrelay/runtime_secrets.py": 100.0,
    "src/voxrelay/crm/limiter.py": 100.0,
    "src/voxrelay/crm/body.py": 100.0,
    "src/voxrelay/crm/client.py": 100.0,
    "src/voxrelay/crm/sync.py": 100.0,
    "src/voxrelay/crm/store.py": 100.0,
    "src/voxrelay/crm/written.py": 100.0,
    "src/voxrelay/steps/crm_sync.py": 100.0,
    "src/voxrelay/api/auth.py": 100.0,
    "src/voxrelay/llm/demo_extract.py": 100.0,
    "src/voxrelay/pii/normalize.py": 100.0,
    "src/voxrelay/pii/lang/__init__.py": 100.0,
    "src/voxrelay/pii/lang/tr/__init__.py": 100.0,
    "src/voxrelay/pii/lang/tr/validators.py": 100.0,
    "src/voxrelay/pii/lang/tr/pack.py": 100.0,
    "src/voxrelay/pii/lang/en/__init__.py": 100.0,
    "src/voxrelay/pii/lang/en/numbers.py": 100.0,
    "src/voxrelay/pii/lang/en/temporal.py": 100.0,
    "src/voxrelay/pii/lang/en/validators.py": 100.0,
    "src/voxrelay/pii/lang/en/context.py": 100.0,
    "src/voxrelay/pii/lang/en/detect.py": 100.0,
    "src/voxrelay/pii/lang/en/emails.py": 100.0,
    "src/voxrelay/pii/lang/en/kinds.py": 100.0,
    "src/voxrelay/pii/lang/en/kinds_address.py": 100.0,
    "src/voxrelay/pii/lang/en/kinds_codes.py": 100.0,
    "src/voxrelay/pii/lang/en/names.py": 100.0,
    "src/voxrelay/pii/lang/en/pack.py": 100.0,
    "src/voxrelay/pii/lang/en/pieces.py": 100.0,
    "src/voxrelay/pii/lang/en/residual.py": 100.0,
    "src/voxrelay/pii/lang/en/context_expiry.py": 100.0,
    "src/voxrelay/pii/lang/en/context_glued.py": 100.0,
    "src/voxrelay/pii/lang/en/kinds_birth.py": 100.0,
    "src/voxrelay/pii/lang/en/kinds_index.py": 100.0,
    "src/voxrelay/steps/base.py": 100.0,
}


def check(report: Mapping[str, Any], strict: Mapping[str, float]) -> list[str]:
    """Return one failure message per strict module that is missing or below its threshold."""
    files: Mapping[str, Any] = report.get("files", {})
    failures: list[str] = []
    for module, required in strict.items():
        entry = files.get(module)
        if entry is None:
            failures.append(f"{module}: missing from the coverage report")
            continue
        actual = float(entry["summary"]["percent_covered"])
        if actual < required:
            failures.append(f"{module}: {actual:.2f}% covered, {required:.2f}% required")
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    """Check the report at argv[0] (default `/tmp/coverage.json`); 0 if clean, 1 otherwise."""
    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]) if args else DEFAULT_REPORT
    report = json.loads(path.read_text(encoding="utf-8"))
    failures = check(report, STRICT_MODULES)
    for failure in failures:
        sys.stderr.write(f"coverage gate: {failure}\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
