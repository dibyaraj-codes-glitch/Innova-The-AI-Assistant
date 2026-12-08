"""WebRTC voice activity detection for mono PCM frames."""

from typing import Any

SAMPLE_RATE = 16_000
FRAME_DURATION_MS = 20
SAMPLE_WIDTH_BYTES = 2
FRAME_BYTES = SAMPLE_RATE * FRAME_DURATION_MS // 1000 * SAMPLE_WIDTH_BYTES
_SUPPORTED_SAMPLE_RATES = {8_000, 16_000, 32_000, 48_000}
_SUPPORTED_FRAME_DURATIONS = {10, 20, 30}


class VoiceActivityError(RuntimeError):
    """Raised when WebRTC VAD is unavailable or cannot process audio."""


class VoiceActivityDetector:
    """Classify correctly sized PCM16 frames as speech or silence."""

    def __init__(self, aggressiveness: int = 2, vad_engine: Any = None) -> None:
        if isinstance(aggressiveness, bool) or not 0 <= aggressiveness <= 3:
            raise ValueError("VAD aggressiveness must be between 0 and 3.")
        if vad_engine is None:
            try:
                import webrtcvad
            except ImportError:
                raise VoiceActivityError(
                    "WebRTC VAD is unavailable; install webrtcvad-wheels."
                ) from None
            vad_engine = webrtcvad.Vad(aggressiveness)
        self._vad = vad_engine

    def is_speech(
        self,
        frame: bytes,
        sample_rate: int = SAMPLE_RATE,
        frame_duration_ms: int = FRAME_DURATION_MS,
    ) -> bool:
        if sample_rate not in _SUPPORTED_SAMPLE_RATES:
            raise ValueError("WebRTC VAD sample rate is unsupported.")
        if frame_duration_ms not in _SUPPORTED_FRAME_DURATIONS:
            raise ValueError("VAD frame duration must be 10, 20, or 30 ms.")
        expected_bytes = sample_rate * frame_duration_ms // 1000 * SAMPLE_WIDTH_BYTES
        if len(frame) != expected_bytes:
            raise ValueError("Audio frame must contain mono PCM16 samples.")
        try:
            return bool(self._vad.is_speech(frame, sample_rate))
        except (ValueError, RuntimeError):
            raise VoiceActivityError("WebRTC VAD could not process the audio frame.") from None

    def is_silence(
        self,
        frame: bytes,
        sample_rate: int = SAMPLE_RATE,
        frame_duration_ms: int = FRAME_DURATION_MS,
    ) -> bool:
        return not self.is_speech(frame, sample_rate, frame_duration_ms)
