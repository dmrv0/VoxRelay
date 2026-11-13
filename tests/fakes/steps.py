"""Task 2.3: scripted step handlers for the worker, reprocess and kill tests.

`FakeSteps` builds a step registry whose handlers record every call (thread-safe, keyed by
`(job_id, Step)`), optionally sleep, optionally fail on a script, and optionally run a test hook
(to steal a lease, spin on `check_lease`, hand back a `persist` probe ...). The behaviour can be
switched between runs: `fail(step, error, times=N)` fails the next N calls and then succeeds,
`fail(step, error)` fails until `fix(step)` is called ("broken key, then fixed").

No provider, no network, no transcript text: a handler does nothing but what its script says.
"""

import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from uuid import UUID

from voxrelay.queue.model import WORK_STEPS, Step
from voxrelay.steps.base import Registry, StepContext, StepHandler, StepResult

Hook = Callable[[StepContext], StepResult | None]


@dataclass
class _Failure:
    error: BaseException
    remaining: int | None  # None = until fixed


class FakeSteps:
    """Registry factory with per-step scripted behaviour and a call log."""

    def __init__(self, *, sleep: Mapping[Step, float] | None = None) -> None:
        self._lock = threading.Lock()
        self._calls: list[tuple[UUID, Step]] = []
        self._sleep: dict[Step, float] = dict(sleep or {})
        self._failures: dict[Step, _Failure] = {}
        self._hooks: dict[Step, Hook] = {}

    def registry(self, *, omit: Collection[Step] = ()) -> Registry:
        """A handler for every working step except `omit` (to test a missing handler)."""
        return {step: self._handler(step) for step in WORK_STEPS if step not in omit}

    def fail(self, step: Step, error: BaseException, *, times: int | None = None) -> None:
        """Raise `error` on the next `times` calls of `step`; `None` means until `fix(step)`."""
        with self._lock:
            self._failures[step] = _Failure(error, times)

    def fix(self, step: Step) -> None:
        """Stop failing `step`."""
        with self._lock:
            self._failures.pop(step, None)

    def on_call(self, step: Step, hook: Hook) -> None:
        """Run `hook(ctx)` inside every call of `step`; its `StepResult` (if any) is returned."""
        with self._lock:
            self._hooks[step] = hook

    def calls(self) -> list[tuple[UUID, Step]]:
        """Every handler call so far, in order."""
        with self._lock:
            return list(self._calls)

    def count(self, job_id: UUID, step: Step) -> int:
        """How often `step` ran for `job_id`."""
        return Counter(self.calls())[(job_id, step)]

    def count_step(self, step: Step) -> int:
        """How often `step` ran for any job."""
        return sum(1 for _, called in self.calls() if called is step)

    def counts(self) -> Counter[tuple[UUID, Step]]:
        """Calls per `(job_id, step)`."""
        return Counter(self.calls())

    def _next_error(self, step: Step) -> BaseException | None:
        failure = self._failures.get(step)
        if failure is None or failure.remaining == 0:
            return None
        if failure.remaining is not None:
            failure.remaining -= 1
        return failure.error

    def _handler(self, step: Step) -> StepHandler:
        def handler(ctx: StepContext) -> StepResult:
            with self._lock:
                self._calls.append((ctx.lease.job_id, ctx.lease.step))
                error = self._next_error(step)
                hook = self._hooks.get(step)
                delay = self._sleep.get(step, 0.0)
            if delay > 0:
                time.sleep(delay)
            if error is not None:
                raise error
            result = hook(ctx) if hook is not None else None
            return result if result is not None else StepResult()

        return handler
