-- Phase 5 review: `meetings_unresolved` let a row through when status = 'needs_follow_up' and
-- follow_up_reason IS NULL (the comparison is NULL, and a CHECK passes on NULL). IS NOT DISTINCT FROM
-- makes it false, so such a row must carry a request. 0010 is already applied elsewhere: edit nothing there.
-- Runs as voxrelay_owner.

ALTER TABLE meetings DROP CONSTRAINT meetings_unresolved;
ALTER TABLE meetings ADD CONSTRAINT meetings_unresolved CHECK ((requested_kind IS NULL) =
    (status = 'needs_follow_up' AND follow_up_reason IS NOT DISTINCT FROM 'invalid_date'));
