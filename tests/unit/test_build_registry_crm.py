"""Task 6.2: `build_registry` wires the `crm_sync` step; `close_registry` closes its client."""

import base64
from typing import Any, cast

import pytest
from pydantic import SecretStr

import voxrelay.steps as steps_module
from voxrelay.config import Settings
from voxrelay.crm.client import CrmClient
from voxrelay.crm.limiter import PostgresRateLimiter, crm_resource
from voxrelay.queue.model import Step
from voxrelay.steps import build_registry, close_registry
from voxrelay.steps.crm_sync import CrmSyncStep

KEY = SecretStr(base64.b64encode(bytes(range(32))).decode())
CRM_URL = "http://crm.example:9090"


class _Closable:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def _settings(**extra: Any) -> Settings:
    return Settings(stt_provider="fake", llm_provider="fake", transcript_key=KEY, **extra)


def test_registry_has_every_working_step(clean_settings_env: pytest.MonkeyPatch) -> None:
    registry = build_registry(_settings())

    assert set(registry) == {Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC}
    handler = registry[Step.CRM_SYNC]
    assert isinstance(handler, CrmSyncStep)
    assert isinstance(handler.client, CrmClient)  # built without a database password: lazy
    close_registry(registry)


def test_the_client_gets_the_crm_url_and_a_postgres_limiter(
    clean_settings_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[Any, ...]] = []

    class _Spy(_Closable):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            seen.append((args, kwargs))

    monkeypatch.setattr(steps_module, "CrmClient", _Spy)

    registry = build_registry(_settings(crm_base_url=CRM_URL))

    ((args, _),) = seen
    assert args[0] == CRM_URL
    assert isinstance(args[1], PostgresRateLimiter)
    assert crm_resource(CRM_URL) == "crm:http://crm.example:9090"
    assert isinstance(registry[Step.CRM_SYNC], CrmSyncStep)


def test_close_registry_closes_the_crm_client() -> None:
    spy = _Closable()
    registry = {Step.CRM_SYNC: CrmSyncStep(cast(CrmClient, spy))}

    close_registry(registry)

    assert spy.closed == 1
