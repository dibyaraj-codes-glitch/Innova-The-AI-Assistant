"""Push-to-talk microphone capture with VAD-based endpointing."""

from collections import deque
from typing import Callable, Protocol

from voice.vad import (
    FRAME_BYTES,
    FRAME_DURATION_MS,
    SAMPLE_RATE,
    SAMPLE_WIDTH_BYTES,
    VoiceActivityDetector,
)

MAX_RECORDING_SECONDS = 15.0
DEFAULT_SILENCE_DURATION = 0.8
_START_TIMEOUT_SECONDS = 5.0
_PRE_ROLL_FRAMES = 15


class AudioInputError(RuntimeError):
    """Raised when microphone capture cannot start or continue."""


class NoSpeechDetected(AudioInputError):
    """Raised when the recording ends without detecting speech."""


class _AudioStream(Protocol):
    def __enter__(self) -> "_AudioStream": ...

    def __exit__(self, *args: object) -> object: ...

    def read(self, frames: int) -> tuple[bytes, bool]: ...


def _capture_frames(
    stream: _AudioStream,
    detector: VoiceActivityDetector,
    silence_duration: float,
    max_duration: float,
    start_timeout: float,
) -> bytes:
    silence_limit = max(
        1, round(silence_duration * 1000 / FRAME_DURATION_MS)
    )
    max_frames = max(1, int(max_duration * 1000 / FRAME_DURATION_MS))
    start_frames = max(1, int(start_timeout * 1000 / FRAME_DURATION_MS))
    pre_roll: deque[bytes] = deque(maxlen=_PRE_ROLL_FRAMES)
    captured: list[bytes] = []
    speech_started = False
    silence_frames = 0

    for frame_index in range(max_frames):
        data, overflowed = stream.read(FRAME_BYTES // SAMPLE_WIDTH_BYTES)
        if overflowed:
            raise AudioInputError("Microphone audio overflowed; please try again.")
        frame = bytes(data)
        speaking = detector.is_speech(frame)
        if speaking:
            if not speech_started:
                captured.extend(pre_roll)
                speech_started = True
            captured.append(frame)
            silence_frames = 0
        elif speech_started:
            captured.append(frame)
            silence_frames += 1
            if silence_frames >= silence_limit:
                break
        else:
            pre_roll.append(frame)
            if frame_index + 1 >= start_frames:
                raise NoSpeechDetected("No speech was detected.")

    if not speech_started:
        raise NoSpeechDetected("No speech was detected.")
    return b"".join(captured)


def record_speech(
    detector: VoiceActivityDetector | None = None,
    *,
    silence_duration: float = DEFAULT_SILENCE_DURATION,
    max_duration: float = MAX_RECORDING_SECONDS,
    start_timeout: float = _START_TIMEOUT_SECONDS,
    stream_factory: Callable[..., _AudioStream] | None = None,
) -> bytes:
    """Record mono 16 kHz PCM until silence or the 15-second hard limit."""
    if not 0.3 <= silence_duration <= 3.0:
        raise ValueError("Silence duration must be between 0.3 and 3 seconds.")
    if not 0 < max_duration <= MAX_RECORDING_SECONDS:
        raise ValueError("Maximum recording duration must be between 0 and 15 seconds.")
    if not 0 < start_timeout <= MAX_RECORDING_SECONDS:
        raise ValueError("Speech start timeout must be between 0 and 15 seconds.")
    active_detector = detector or VoiceActivityDetector()
    if stream_factory is None:
        try:
            import sounddevice
        except ImportError:
            raise AudioInputError(
                "Microphone input is unavailable; install sounddevice."
            ) from None
        stream_factory = sounddevice.RawInputStream

    try:
        stream = stream_factory(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_BYTES // SAMPLE_WIDTH_BYTES,
        )
        with stream:
            return _capture_frames(
                stream, active_detector, silence_duration, max_duration, start_timeout
            )
    except AudioInputError:
        raise
    except Exception as exc:
        raise AudioInputError(
            f"Microphone capture failed ({type(exc).__name__})."
        ) from None
