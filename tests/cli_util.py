"""Task 2.3: run the CLI in-process and get an exit code, whatever way it reports usage errors."""

from collections.abc import Sequence

from voxrelay.cli import main


def run_cli(argv: Sequence[str]) -> int:
    """`main(argv)`'s return value, or the code of the `SystemExit` argparse raises on bad usage."""
    try:
        return main(argv)
    except SystemExit as exc:
        assert isinstance(exc.code, int), f"unexpected exit code {exc.code!r}"
        return exc.code
