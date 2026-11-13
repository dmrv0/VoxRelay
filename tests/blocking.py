"""Run a callable with a deadline, so a regression that blocks fails instead of hanging."""

import threading
from collections.abc import Callable


def call_within[T](seconds: float, func: Callable[[], T]) -> T:
    """Return `func()` or re-raise its error; fail if it is still running after `seconds`."""
    results: list[T] = []
    errors: list[Exception] = []

    def target() -> None:
        try:
            results.append(func())
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise AssertionError(f"call still blocked after {seconds} seconds")
    if errors:
        raise errors[0]
    return results[0]
