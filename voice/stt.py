"""Local speech recognition backed by faster-whisper."""

from dataclasses import dataclass
from typing import Any, Callable

from voice.vad import SAMPLE_RATE

_COMPUTE_TYPES = {
    "int8", "int8_float16", "int8_float32", "int16", "float16", "float32"
}


class SpeechRecognitionError(RuntimeError):
    """Raised when audio cannot be transcribed by the local model."""


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str | None = None
    language_probability: float | None = None
    average_log_probability: float | None = None


class SpeechToText:
    """Load a local Whisper model lazily and transcribe 16 kHz mono PCM16 audio."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not model_size.strip():
            raise ValueError("Speech recognition model size must not be empty.")
        if device not in {"cpu", "cuda"}:
            raise ValueError("Speech recognition device must be cpu or cuda.")
        if compute_type not in _COMPUTE_TYPES:
            raise ValueError("Speech recognition compute type is unsupported.")
        if device == "cuda" and compute_type == "int8_float32":
            raise ValueError("int8_float32 is not supported on CUDA.")
        self.model_size = model_size.strip()
        self.device = device
        self.compute_type = compute_type
        self.language = language.strip() if language and language.strip() else None
        self._model_factory = model_factory
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            if self._model_factory is None:
                from faster_whisper import WhisperModel

                factory = WhisperModel
            else:
                factory = self._model_factory
            self._model = factory(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        except ImportError:
            raise SpeechRecognitionError(
                "faster-whisper is unavailable for this Python environment."
            ) from None
        except Exception as exc:
            raise SpeechRecognitionError(
                f"Could not load the local speech model ({type(exc).__name__})."
            ) from None
        return self._model

    def load_model(self) -> None:
        """Load the selected model before recording so setup errors are visible."""
        self._get_model()

    def transcribe(
        self, pcm_audio: bytes, sample_rate: int = SAMPLE_RATE
    ) -> TranscriptionResult:
        if sample_rate != SAMPLE_RATE:
            raise ValueError("Speech recognition requires 16 kHz audio.")
        if not pcm_audio or len(pcm_audio) % 2:
            raise ValueError("Audio must contain non-empty mono PCM16 samples.")
        try:
            import numpy as np
        except ImportError:
            raise SpeechRecognitionError("NumPy is required for speech recognition.") from None

        audio = np.frombuffer(pcm_audio, dtype=np.int16).astype(np.float32)
        audio /= 32768.0
        model = self._get_model()
        try:
            segments, info = model.transcribe(
                audio,
                language=self.language,
                beam_size=1,
                vad_filter=False,
                best_of=1,
                temperature=0,
                without_timestamps=True,
            )
            segments = list(segments)
        except Exception as exc:
            raise SpeechRecognitionError(
                f"Local transcription failed ({type(exc).__name__})."
            ) from None

        text = " ".join(
            segment.text.strip() for segment in segments if segment.text.strip()
        ).strip()
        probabilities = [
            float(segment.avg_logprob)
            for segment in segments
            if isinstance(getattr(segment, "avg_logprob", None), (int, float))
        ]
        language_probability = getattr(info, "language_probability", None)
        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", None),
            language_probability=(
                float(language_probability)
                if isinstance(language_probability, (int, float))
                else None
            ),
            average_log_probability=(
                sum(probabilities) / len(probabilities) if probabilities else None
            ),
        )
