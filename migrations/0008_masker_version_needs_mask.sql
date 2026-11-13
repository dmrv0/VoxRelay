-- Task 4.5: a masker version only makes sense on a row that has masked text. Migration 0007 added
-- the column on its own; this ties it to the masked columns (which are already tied to each other
-- by `transcripts_masked_together` and `transcripts_segments_masked_with_text`). Runs as
-- voxrelay_owner; every existing row either has no version or was masked, so it validates at once.
ALTER TABLE transcripts
    ADD CONSTRAINT transcripts_masker_version_needs_mask
    CHECK (masker_version IS NULL OR masked_text IS NOT NULL);
