"""One SQL definition of "this recording already has CRM writes" (Task 6.2 rewind guard).

True when any `crm_actions` row exists for the recording (a request was frozen, so a send may have
happened), or its meeting is `booked`, or its complaint is `created` (an adopted record leaves no
action row). The extract step and the rewind query both refuse to change a recording for which it
holds: a new extraction could produce another summary, note or slot for a call whose records the
CRM already has. The fragment reads `tenant_id` and `recording_id` of an alias named `j`, and is
meant to run inside the caller's tenant transaction (row-level security scopes every subquery).
"""

from typing import Final

CRM_WRITTEN: Final = """(
    EXISTS (SELECT 1 FROM crm_actions AS a
             WHERE a.tenant_id = j.tenant_id AND a.recording_id = j.recording_id)
    OR EXISTS (SELECT 1 FROM meetings AS m
                WHERE m.tenant_id = j.tenant_id AND m.recording_id = j.recording_id
                  AND m.status = 'booked')
    OR EXISTS (SELECT 1 FROM complaints AS c
                WHERE c.tenant_id = j.tenant_id AND c.recording_id = j.recording_id
                  AND c.status = 'created')
)"""
