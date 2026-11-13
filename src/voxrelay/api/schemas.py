"""Response models of the read API: exactly the fields served, nothing internal.

No model has a tenant id, a database id, a file path or a raw-transcript column. Times are ISO 8601
text in `Europe/Istanbul` (built by `voxrelay.api.queries`), `null` when absent.
"""

from pydantic import BaseModel, ConfigDict


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class JobStatusOut(_Model):
    step: str | None
    state: str
    attempts: int
    rate_limited_waits: int
    last_error_class: str | None
    last_error_code: str | None
    next_run_at: str | None
    updated_at: str | None


class MeetingOut(_Model):
    external_id: str
    status: str
    requested_kind: str | None
    requested_start: str | None
    requested_end: str | None
    requested_phrase: str | None
    note: str | None
    booked_slot_start: str | None
    crm_booking_id: str | None
    follow_up_reason: str | None
    updated_at: str | None


class ComplaintOut(_Model):
    external_id: str
    summary: str
    status: str
    crm_complaint_id: str | None
    created_at: str | None
    updated_at: str | None


class RecordingOut(_Model):
    external_id: str
    recorded_at: str
    language: str
    channel: str
    duration_s: float | None
    transcript_masked: bool
    status: JobStatusOut


class RecordingDetailOut(RecordingOut):
    meeting: MeetingOut | None
    complaint: ComplaintOut | None


class Segment(BaseModel):
    """One masked segment; unknown keys in the stored JSON are ignored, never served."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    start_s: float
    end_s: float
    text: str


class TranscriptOut(_Model):
    external_id: str
    language: str
    duration_s: float
    provider: str
    model: str
    masked_at: str
    text: str
    segments: list[Segment]


class RecordingList(_Model):
    items: list[RecordingOut]


class MeetingList(_Model):
    items: list[MeetingOut]


class ComplaintList(_Model):
    items: list[ComplaintOut]
