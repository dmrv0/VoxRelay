-- English language pack: three entity types the English rules store. Runs as voxrelay_owner.
-- Each migration file runs in one transaction (voxrelay.db.migrate); `ALTER TYPE ... ADD VALUE` is
-- allowed there since PostgreSQL 12 as long as the new labels are not used in the same
-- transaction, and nothing below uses them. The detectors are unchanged.

ALTER TYPE pii_type ADD VALUE IF NOT EXISTS 'SSN';
ALTER TYPE pii_type ADD VALUE IF NOT EXISTS 'NINO';
ALTER TYPE pii_type ADD VALUE IF NOT EXISTS 'POSTCODE';
