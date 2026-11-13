"""The `crm_sync` step: create the recording's complaint and booking in the CRM, at most once.

All the work is `voxrelay.crm.sync.sync`; this step wires it to the job: the outbox store is bound
to the job's lease (`PostgresCrmStore`) and the heartbeat's `check_lease` fences every send. The
outcomes (created ids, conflicts, follow-ups) are stored by the algorithm itself, one fenced
transaction at a time and never across an HTTP call, so the step returns an empty `StepResult`:
the worker's fenced `advance` only moves the job to `done`. A recording with nothing to send is
`done` without a request. No extraction row is `PermanentError("extraction_missing")`.
"""

from dataclasses import dataclass

from voxrelay.crm.client import CrmClient
from voxrelay.crm.store import PostgresCrmStore
from voxrelay.crm.sync import sync
from voxrelay.steps.base import StepContext, StepResult


@dataclass(frozen=True)
class CrmSyncStep:
    """A `StepHandler`: sync one recording to the CRM through `client`."""

    client: CrmClient

    def __call__(self, ctx: StepContext) -> StepResult:
        context: dict[str, str | int] = {
            "recording_id": str(ctx.lease.recording_id),
            "attempt": ctx.lease.attempt,
        }
        sync(PostgresCrmStore(ctx), self.client, ctx.check_lease, context=context)
        return StepResult()
