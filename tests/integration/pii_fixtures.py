"""Task 4.2: direct `pii_entities` inserts for the schema tests (no production imports)."""

from typing import Any

from tests.integration.sqlutil import Conn


def insert_entity(admin: Conn, tenant_id: str, recording_id: Any, **overrides: Any) -> None:
    """Insert a valid `pii_entities` row (admin); `overrides` replace single columns."""
    values: dict[str, Any] = {
        "tenant_id": tenant_id,
        "recording_id": recording_id,
        "type": "NAME",
        "detector": "pattern",
        "raw_start": 0,
        "raw_end": 4,
        "masked_start": 0,
        "masked_end": 6,
        **overrides,
    }
    columns = ", ".join(values)
    marks = ", ".join(f"%({name})s" for name in values)
    admin.execute(f"INSERT INTO pii_entities ({columns}) VALUES ({marks})", values)  # noqa: S608
