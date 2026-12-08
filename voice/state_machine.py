"""Voice activation state machine and locally generated wake chime."""

from enum import Enum
import math
import struct
from threading import Event
import time
from typing import Callable, Protocol


class VoiceState(str, Enum):
    SLEEPING = "SLEEPING"
    WAKING = "WAKING"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    FOLLOW_UP = "FOLLOW_UP"


class InvalidVoiceTransition(RuntimeError):
    """Raised when a voice state transition is not valid."""


class _OutputStream(Protocol):
    def __enter__(self) -> "_OutputStream": ...

    def __exit__(self, *args: object) -> object: ...

    def write(self, data: bytes) -> None: ...


class VoiceStateMachine:
    """Track voice interaction state, follow-up timeout, and cancellation."""

    def __init__(
        self,
        *,
        follow_up_seconds: float = 8.0,
        clock: Callable[[], float] = time.monotonic,
        on_state_change: Callable[[VoiceState], None] | None = None,
        stop_speech: Callable[[], None] | None = None,
        cancel_operation: Callable[[], None] | None = None,
    ) -> None:
        if not math.isfinite(follow_up_seconds) or follow_up_seconds <= 0:
            raise ValueError("Follow-up duration must be greater than zero.")
        self.follow_up_seconds = follow_up_seconds
        self._clock = clock
        self._on_state_change = on_state_change
        self._stop_speech = stop_speech or (lambda: None)
        self._cancel_operation = cancel_operation or (lambda: None)
        self._state = VoiceState.SLEEPING
        self._follow_up_deadline: float | None = None
        self._microphone_enabled = True
        self.cancellation = Event()

    @property
    def state(self) -> VoiceState:
        return self._state

    @property
    def microphone_enabled(self) -> bool:
        return self._microphone_enabled

    def set_microphone_enabled(self, enabled: bool) -> None:
        """Expose a hard mute control for callers owning the microphone stream."""
        if not isinstance(enabled, bool):
            raise ValueError("Microphone enabled state must be boolean.")
        self._microphone_enabled = enabled

    def wake(self) -> None:
        self._transition(VoiceState.WAKING, {VoiceState.SLEEPING})

    def listen(self) -> None:
        self._transition(
            VoiceState.LISTENING,
            {VoiceState.WAKING, VoiceState.FOLLOW_UP},
        )
        self._follow_up_deadline = None

    def think(self) -> None:
        self.cancellation.clear()
        self._transition(VoiceState.THINKING, {VoiceState.LISTENING})

    def speak(self) -> None:
        self._transition(VoiceState.SPEAKING, {VoiceState.THINKING})

    def finish_speaking(self) -> None:
        self._transition(VoiceState.FOLLOW_UP, {VoiceState.SPEAKING})
        self._follow_up_deadline = self._clock() + self.follow_up_seconds

    def sleep(self) -> None:
        if self._state is VoiceState.SPEAKING:
            self._stop_speech()
        if self._state is VoiceState.THINKING:
            self.cancellation.set()
            self._cancel_operation()
        self._follow_up_deadline = None
        self._transition(VoiceState.SLEEPING, set(VoiceState))

    def interrupt(self) -> None:
        """Stop speech and signal cancellation of any cancellable active work."""
        if self._state not in {
            VoiceState.THINKING,
            VoiceState.SPEAKING,
        }:
            return
        self.cancellation.set()
        self._cancel_operation()
        if self._state is VoiceState.SPEAKING:
            self._stop_speech()
            self._transition(VoiceState.FOLLOW_UP, {VoiceState.SPEAKING})
            self._follow_up_deadline = self._clock() + self.follow_up_seconds
        else:
            self._transition(VoiceState.LISTENING, {VoiceState.THINKING})

    def poll_timeout(self) -> bool:
        """Return to sleep when the follow-up window expires."""
        if (
            self._state is VoiceState.FOLLOW_UP
            and self._follow_up_deadline is not None
            and self._clock() >= self._follow_up_deadline
        ):
            self.sleep()
            return True
        return False

    def _transition(
        self,
        target: VoiceState,
        allowed_from: set[VoiceState],
    ) -> None:
        if self._state not in allowed_from:
            raise InvalidVoiceTransition(
                f"Cannot transition from {self._state.value} to {target.value}."
            )
        self._state = target
        if self._on_state_change is not None:
            self._on_state_change(target)


def generate_wake_chime(
    *,
    sample_rate: int = 16_000,
    duration: float = 0.24,
    volume: float = 0.18,
) -> bytes:
    """Generate a short two-tone PCM16 chime in memory; no audio file is written."""
    if sample_rate <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Chime sample rate and duration must be positive.")
    if not math.isfinite(volume) or not 0 < volume <= 1:
        raise ValueError("Chime volume must be greater than zero and at most one.")
    sample_count = round(sample_rate * duration)
    samples = bytearray()
    for index in range(sample_count):
        time_value = index / sample_rate
        frequency = 660.0 if time_value < duration / 2 else 880.0
        envelope = min(1.0, (duration - time_value) * 18.0, time_value * 80.0)
        amplitude = int(32767 * volume * max(0.0, envelope))
        value = int(amplitude * math.sin(2 * math.pi * frequency * time_value))
        samples.extend(struct.pack("<h", value))
    return bytes(samples)


def play_wake_chime(
    *,
    sample_rate: int = 16_000,
    stream_factory: Callable[..., _OutputStream] | None = None,
) -> None:
    """Play the locally synthesized chime through the default audio output."""
    if stream_factory is None:
        try:
            import sounddevice
        except ImportError:
            raise RuntimeError("Wake chime playback requires sounddevice.") from None
        stream_factory = sounddevice.RawOutputStream
    audio = generate_wake_chime(sample_rate=sample_rate)
    with stream_factory(
        samplerate=sample_rate,
        channels=1,
        dtype="int16",
    ) as stream:
        stream.write(audio)
