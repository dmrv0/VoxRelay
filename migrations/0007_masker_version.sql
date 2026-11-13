-- Task 4.4: version the masker, allow re-masking, three new entity types. Runs as voxrelay_owner.
-- Each migration file runs in one transaction (voxrelay.db.migrate); `ALTER TYPE ... ADD VALUE` is
-- allowed there since PostgreSQL 12 as long as the new labels are not used in the same
-- transaction, and nothing below uses them.

ALTER TYPE pii_type ADD VALUE IF NOT EXISTS 'PLATE';
ALTER TYPE pii_type ADD VALUE IF NOT EXISTS 'DOB';
ALTER TYPE pii_type ADD VALUE IF NOT EXISTS 'ADDRESS';

-- Which version of the masker produced masked_text and the entities. NULL (every row masked
-- before this migration, and every unmasked row) counts as stale: the mask step masks it again.
ALTER TABLE transcripts ADD COLUMN masker_version integer
    CONSTRAINT transcripts_masker_version_positive CHECK (masker_version > 0);
GRANT UPDATE (masker_version) ON transcripts TO voxrelay_app;

-- Re-masking replaces a recording's entities inside the fenced transaction. FORCE ROW LEVEL
-- SECURITY is on and the policy is FOR ALL, so a DELETE only ever reaches the transaction's own
-- tenant; there is still no UPDATE, and no DELETE on transcripts.
GRANT DELETE ON pii_entities TO voxrelay_app;
