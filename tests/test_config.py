"""Tests for environment-backed configuration."""

from pathlib import Path

import pytest

from innova.config import Settings


def test_settings_use_safe_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "APP_NAME", "APP_ENV", "LOG_LEVEL", "LOG_FILE", "PROVIDER", "MODEL",
        "API_KEY", "BASE_URL", "APP_DATA_DIR", "MAX_TOKENS", "REQUEST_TIMEOUT",
        "INNOVA_WORKSPACE", "VOICE_STT_MODEL", "VOICE_STT_DEVICE",
        "VOICE_COMPUTE_TYPE", "VOICE_VAD_AGGRESSIVENESS",
        "VOICE_SILENCE_DURATION", "INNOVA_TRAINER_ANUSHKA_CODE",
        "INNOVA_TRAINER_DIBYARAJ_CODE", "INNOVA_TRAINER_MOHAN_CODE",
        "INNOVA_DEVELOPER_CHANGE_CODE",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings.from_env()

    assert settings.app_name == "Innova"
    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.log_file == Path("logs/innova.log")
    assert settings.provider == "anthropic"
    assert settings.model == ""
    assert settings.app_data_dir == Path("data")
    assert settings.workspace_dir == Path("innova_workspace")
    assert settings.max_tokens == 2048
    assert settings.request_timeout == 60
    assert settings.voice_stt_model == "base"
    assert settings.voice_stt_device == "cpu"
    assert settings.voice_compute_type == "int8"
    assert settings.voice_vad_aggressiveness == 1
    assert settings.voice_silence_duration == 0.8


def test_settings_accept_cuda_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_STT_DEVICE", "cuda")
    monkeypatch.setenv("VOICE_COMPUTE_TYPE", "float16")
    monkeypatch.setenv("VOICE_STT_MODEL", "small")

    settings = Settings.from_env()

    assert settings.voice_stt_device == "cuda"
    assert settings.voice_compute_type == "float16"
    assert settings.voice_stt_model == "small"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("VOICE_STT_DEVICE", "tpu"),
        ("VOICE_STT_MODEL", ""),
        ("VOICE_VAD_AGGRESSIVENESS", "4"),
        ("VOICE_SILENCE_DURATION", "nan"),
        ("VOICE_COMPUTE_TYPE", "unsupported"),
    ],
)
def test_settings_reject_invalid_voice_configuration(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)

    with pytest.raises(ValueError, match=key):
        Settings.from_env()


def test_settings_load_configured_application_data_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path))

    assert Settings.from_env().app_data_dir == tmp_path


def test_settings_load_configured_workspace(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("INNOVA_WORKSPACE", str(workspace))

    assert Settings.from_env().workspace_dir == workspace


@pytest.mark.parametrize(
    ("key", "value"),
    [("APP_ENV", "staging"), ("LOG_LEVEL", "TRACE")],
)
def test_settings_reject_invalid_choices(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)

    with pytest.raises(ValueError, match=key):
        Settings.from_env()


@pytest.mark.parametrize(
    ("key", "value"),
    [("PROVIDER", "unsupported"), ("MAX_TOKENS", "0"), ("REQUEST_TIMEOUT", "nan")],
)
def test_settings_reject_invalid_provider_and_limits(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)

    with pytest.raises(ValueError, match=key):
        Settings.from_env()
