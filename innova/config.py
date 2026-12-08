"""Environment-backed application settings."""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv()
load_dotenv(_PROJECT_ROOT / ".env.training", override=False)

_ENVIRONMENTS = {"development", "test", "production"}
_LOG_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
_PROVIDERS = {"anthropic", "openai", "ollama"}
_VOICE_DEVICES = {"cpu", "cuda"}
_VOICE_COMPUTE_TYPES = {
    "int8", "int8_float16", "int8_float32", "int16", "float16", "float32"
}


def _validated_choice(name: str, value: str, choices: set[str]) -> str:
    normalized = value.strip().lower() if name == "APP_ENV" else value.strip().upper()
    if normalized not in choices:
        options = ", ".join(sorted(choices))
        raise ValueError(f"{name} must be one of: {options}")
    return normalized


@dataclass(frozen=True)
class Settings:
    """Validated settings loaded from environment variables."""

    app_name: str
    environment: str
    log_level: str
    log_file: Path
    provider: str = "anthropic"
    model: str = ""
    api_key: str = field(default="", repr=False)
    base_url: str = ""
    app_data_dir: Path = Path("data")
    workspace_dir: Path = Path("innova_workspace")
    max_tokens: int = 2048
    request_timeout: float = 60.0
    voice_stt_model: str = "base"
    voice_stt_device: str = "cpu"
    voice_compute_type: str = "int8"
    voice_vad_aggressiveness: int = 1
    voice_silence_duration: float = 0.8
    trainer_anushka_code: str = field(default="", repr=False)
    trainer_dibyaraj_code: str = field(default="", repr=False)
    trainer_mohan_code: str = field(default="", repr=False)
    developer_change_code: str = field(default="", repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        app_name = os.getenv("APP_NAME", "Innova").strip()
        if not app_name:
            raise ValueError("APP_NAME must not be empty")

        provider = os.getenv("PROVIDER", "anthropic").strip().lower()
        if provider not in _PROVIDERS:
            options = ", ".join(sorted(_PROVIDERS))
            raise ValueError(f"PROVIDER must be one of: {options}")

        model = os.getenv("MODEL", "").strip()
        api_key = os.getenv("API_KEY", "").strip()
        base_url = os.getenv("BASE_URL", "").strip()
        app_data_dir_value = os.getenv("APP_DATA_DIR", "data").strip()
        if not app_data_dir_value:
            raise ValueError("APP_DATA_DIR must not be empty")
        workspace_dir_value = os.getenv(
            "INNOVA_WORKSPACE", "innova_workspace"
        ).strip()
        if not workspace_dir_value:
            raise ValueError("INNOVA_WORKSPACE must not be empty")
        try:
            max_tokens = int(os.getenv("MAX_TOKENS", "2048"))
            request_timeout = float(os.getenv("REQUEST_TIMEOUT", "60"))
        except ValueError as exc:
            raise ValueError("MAX_TOKENS and REQUEST_TIMEOUT must be numbers") from exc
        if max_tokens <= 0:
            raise ValueError("MAX_TOKENS must be greater than zero")
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise ValueError("REQUEST_TIMEOUT must be greater than zero")

        voice_stt_model = os.getenv("VOICE_STT_MODEL", "base").strip()
        if not voice_stt_model:
            raise ValueError("VOICE_STT_MODEL must not be empty")
        voice_stt_device = os.getenv("VOICE_STT_DEVICE", "cpu").strip().lower()
        if voice_stt_device not in _VOICE_DEVICES:
            raise ValueError("VOICE_STT_DEVICE must be cpu or cuda")
        voice_compute_type = os.getenv("VOICE_COMPUTE_TYPE", "int8").strip().lower()
        if voice_compute_type not in _VOICE_COMPUTE_TYPES:
            raise ValueError("VOICE_COMPUTE_TYPE is not supported")
        if voice_stt_device == "cuda" and voice_compute_type == "int8_float32":
            raise ValueError("VOICE_COMPUTE_TYPE int8_float32 is CPU-only")
        try:
            voice_vad_aggressiveness = int(os.getenv("VOICE_VAD_AGGRESSIVENESS", "1"))
            voice_silence_duration = float(
                os.getenv("VOICE_SILENCE_DURATION", "0.8")
            )
        except ValueError as exc:
            raise ValueError(
                "VOICE_VAD_AGGRESSIVENESS and VOICE_SILENCE_DURATION must be numbers"
            ) from exc
        if not 0 <= voice_vad_aggressiveness <= 3:
            raise ValueError("VOICE_VAD_AGGRESSIVENESS must be between 0 and 3")
        if (
            not math.isfinite(voice_silence_duration)
            or not 0.3 <= voice_silence_duration <= 3.0
        ):
            raise ValueError("VOICE_SILENCE_DURATION must be between 0.3 and 3 seconds")

        environment = _validated_choice(
            "APP_ENV", os.getenv("APP_ENV", "development"), _ENVIRONMENTS
        )
        log_level = _validated_choice(
            "LOG_LEVEL", os.getenv("LOG_LEVEL", "INFO"), _LOG_LEVELS
        )
        log_file_value = os.getenv("LOG_FILE", "logs/innova.log").strip()
        if not log_file_value:
            raise ValueError("LOG_FILE must not be empty")

        return cls(
            app_name=app_name,
            environment=environment,
            log_level=log_level,
            log_file=Path(log_file_value),
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            app_data_dir=Path(app_data_dir_value),
            workspace_dir=Path(workspace_dir_value),
            max_tokens=max_tokens,
            request_timeout=request_timeout,
            voice_stt_model=voice_stt_model,
            voice_stt_device=voice_stt_device,
            voice_compute_type=voice_compute_type,
            voice_vad_aggressiveness=voice_vad_aggressiveness,
            voice_silence_duration=voice_silence_duration,
            trainer_anushka_code=os.getenv("INNOVA_TRAINER_ANUSHKA_CODE", "").strip(),
            trainer_dibyaraj_code=os.getenv("INNOVA_TRAINER_DIBYARAJ_CODE", "").strip(),
            trainer_mohan_code=os.getenv("INNOVA_TRAINER_MOHAN_CODE", "").strip(),
            developer_change_code=os.getenv(
                "INNOVA_DEVELOPER_CHANGE_CODE", ""
            ).strip(),
        )
