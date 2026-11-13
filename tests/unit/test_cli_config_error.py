"""Task 3.2 (builder's additions): a configuration error names the setting on stderr.

A worker that cannot start because of its configuration is restarted by Docker; without the name
of the setting in its log, the crash loop would give an operator nothing to fix.
"""

import json

import pytest

from voxrelay import cli

EXIT_FAILED = 1
MARKER = "SENTETIKSIRRIQX"


def _lines(err: str) -> list[str]:
    return [line for line in err.splitlines() if line]


def test_missing_transcript_key_is_named(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["worker"])

    captured = capsys.readouterr()
    assert code == EXIT_FAILED
    assert captured.out == ""
    assert "error: TRANSCRIPT_KEY is not set" in _lines(captured.err)
    event = json.loads(_lines(captured.err)[-1])
    assert (event["event"], event["error_class"]) == ("cli.failed", "ConfigError")


def test_bad_model_name_is_named_but_never_echoed(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_settings_env.setenv("STT_MODEL", f"bad model {MARKER}")

    code = cli.main(["worker"])

    err = capsys.readouterr().err
    assert code == EXIT_FAILED
    assert "error: STT_MODEL is not an allowed model name" in _lines(err)
    assert MARKER not in err


def test_an_unknown_provider_is_named_but_never_echoed(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_settings_env.setenv("STT_PROVIDER", f"elevenlabs-{MARKER}")

    code = cli.main(["worker"])

    captured = capsys.readouterr()
    assert code == EXIT_FAILED
    assert captured.out == ""
    assert _lines(captured.err)[0] == "error: STT_PROVIDER is invalid"
    assert MARKER not in captured.err
    event = json.loads(_lines(captured.err)[-1])
    assert (event["event"], event["error_class"]) == ("cli.failed", "ValidationError")


def test_every_invalid_setting_gets_its_own_line(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_settings_env.setenv("TRANSCRIPT_KEY", f"not base64 {MARKER}!")
    clean_settings_env.setenv("LOG_LEVEL", f"LOUD{MARKER}")

    code = cli.main(["status", "demo"])

    err = capsys.readouterr().err
    assert code == EXIT_FAILED
    assert "error: TRANSCRIPT_KEY is invalid" in _lines(err)
    assert "error: LOG_LEVEL is invalid" in _lines(err)
    assert MARKER not in err


def test_a_non_numeric_port_is_named(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_settings_env.setenv("POSTGRES_PORT", f"{MARKER}")

    cli.main(["status", "demo"])

    lines = [line for line in _lines(capsys.readouterr().err) if line.startswith("error:")]
    assert lines == ["error: POSTGRES_PORT is invalid"]


def test_demo_llm_with_a_real_stt_provider_is_named(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_settings_env.setenv("LLM_PROVIDER", "demo")
    clean_settings_env.setenv("STT_PROVIDER", "groq")

    code = cli.main(["worker"])

    err = capsys.readouterr().err
    assert code == EXIT_FAILED
    assert "error: LLM_PROVIDER is not allowed with the configured STT_PROVIDER" in _lines(err)
