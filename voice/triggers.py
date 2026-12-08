"""Local audio triggers for double-clap and wake-phrase activation."""

import argparse
from dataclasses import dataclass
import math
import statistics
import struct
from typing import Callable, Protocol

from voice.vad import FRAME_BYTES, FRAME_DURATION_MS, SAMPLE_RATE


class TriggerError(RuntimeError):
    """Raised when wake-trigger audio cannot be calibrated or processed."""


class _AudioStream(Protocol):
    def __enter__(self) -> "_AudioStream": ...

    def __exit__(self, *args: object) -> object: ...

    def read(self, frames: int) -> tuple[bytes, bool]: ...


def rms_energy(frame: bytes) -> float:
    """Return RMS amplitude for a mono PCM16 audio frame."""
    if not frame or len(frame) % 2:
        raise ValueError("Audio must contain non-empty mono PCM16 samples.")
    samples = (sample[0] for sample in struct.iter_unpack("<h", frame))
    squared_sum = sum(sample * sample for sample in samples)
    sample_count = len(frame) // 2
    return math.sqrt(squared_sum / sample_count)


def calibrate_noise(
    frames: list[bytes] | tuple[bytes, ...],
    *,
    calibration_seconds: float = 2.0,
    sample_rate: int = SAMPLE_RATE,
    frame_duration_ms: int = FRAME_DURATION_MS,
) -> float:
    """Estimate ambient RMS as the median over a two-second sample."""
    if not math.isfinite(calibration_seconds) or calibration_seconds <= 0:
        raise ValueError("Calibration duration must be greater than zero.")
    expected_frames = round(calibration_seconds * 1000 / frame_duration_ms)
    if len(frames) != expected_frames:
        raise ValueError(
            f"Calibration requires exactly {calibration_seconds:g} seconds of audio."
        )
    if sample_rate != SAMPLE_RATE or frame_duration_ms != FRAME_DURATION_MS:
        raise ValueError("Calibration requires 16 kHz, 20 ms PCM frames.")
    return float(statistics.median(rms_energy(frame) for frame in frames))


def calibrate_microphone(
    *,
    calibration_seconds: float = 2.0,
    stream_factory: Callable[..., _AudioStream] | None = None,
) -> float:
    """Sample ambient sound briefly without retaining or saving the recording."""
    if not math.isfinite(calibration_seconds) or calibration_seconds <= 0:
        raise ValueError("Calibration duration must be greater than zero.")
    if stream_factory is None:
        try:
            import sounddevice
        except ImportError:
            raise TriggerError(
                "Microphone input is unavailable; install sounddevice."
            ) from None
        stream_factory = sounddevice.RawInputStream

    frame_count = round(calibration_seconds * 1000 / FRAME_DURATION_MS)
    levels: list[float] = []
    try:
        stream = stream_factory(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_BYTES // 2,
        )
        with stream:
            for _ in range(frame_count):
                data, overflowed = stream.read(FRAME_BYTES // 2)
                if overflowed:
                    raise TriggerError("Microphone audio overflowed during calibration.")
                levels.append(rms_energy(bytes(data)))
    except TriggerError:
        raise
    except Exception as exc:
        raise TriggerError(
            f"Microphone calibration failed ({type(exc).__name__})."
        ) from None
    return float(statistics.median(levels))


@dataclass(frozen=True)
class ClapThresholds:
    """Tunable acoustic thresholds and timing for double-clap detection."""

    multiplier: float = 3.0
    minimum_rms: float = 900.0
    minimum_gap: float = 0.15
    maximum_gap: float = 0.7
    refractory_period: float = 1.5
    maximum_peak_duration: float = 0.12

    def __post_init__(self) -> None:
        numeric_values = (
            self.multiplier,
            self.minimum_rms,
            self.minimum_gap,
            self.maximum_gap,
            self.refractory_period,
            self.maximum_peak_duration,
        )
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError("Clap thresholds must be finite numbers.")
        if self.multiplier <= 1 or self.minimum_rms <= 0:
            raise ValueError("Clap energy thresholds must be positive.")
        if not 0 < self.minimum_gap < self.maximum_gap:
            raise ValueError("Clap gap thresholds are invalid.")
        if self.refractory_period <= 0 or self.maximum_peak_duration <= 0:
            raise ValueError("Clap timing thresholds must be positive.")


class DoubleClapDetector:
    """Detect two short RMS peaks separated by the configured clap interval."""

    def __init__(
        self,
        ambient_rms: float,
        thresholds: ClapThresholds | None = None,
    ) -> None:
        if not math.isfinite(ambient_rms) or ambient_rms < 0:
            raise ValueError("Ambient RMS must be a finite non-negative value.")
        self.ambient_rms = ambient_rms
        self.thresholds = thresholds or ClapThresholds()
        self._elapsed = 0.0
        self._peak_start: float | None = None
        self._peak_frames = 0
        self._previous_peak: float | None = None
        self._refractory_until = 0.0

    @property
    def trigger_rms(self) -> float:
        return max(
            self.thresholds.minimum_rms,
            self.ambient_rms * self.thresholds.multiplier,
        )

    def process_frame(self, frame: bytes) -> bool:
        """Return True once for a valid double clap; audio is not retained."""
        energy = rms_energy(frame)
        threshold = self.trigger_rms
        release_threshold = threshold * 0.65
        triggered = False

        if self._peak_start is None:
            if energy >= threshold:
                self._peak_start = self._elapsed
                self._peak_frames = 1
        elif energy >= release_threshold:
            self._peak_frames += 1
        else:
            peak_duration = self._peak_frames * FRAME_DURATION_MS / 1000
            if peak_duration <= self.thresholds.maximum_peak_duration:
                peak_time = self._peak_start + peak_duration / 2
                triggered = self._record_peak(peak_time)
            self._peak_start = None
            self._peak_frames = 0

        self._elapsed += FRAME_DURATION_MS / 1000
        return triggered

    def reset(self) -> None:
        """Discard a partial clap pair, for example when the microphone is muted."""
        self._peak_start = None
        self._peak_frames = 0
        self._previous_peak = None

    def _record_peak(self, peak_time: float) -> bool:
        if peak_time < self._refractory_until:
            return False
        previous = self._previous_peak
        self._previous_peak = peak_time
        if previous is None:
            return False
        gap = peak_time - previous
        if self.thresholds.minimum_gap <= gap <= self.thresholds.maximum_gap:
            self._previous_peak = None
            self._refractory_until = peak_time + self.thresholds.refractory_period
            return True
        if gap < self.thresholds.minimum_gap:
            self._previous_peak = None
        return False


class WakePhraseDetector:
    """Match likely INNOVA wake phrases using local fuzzy string similarity."""

    PHRASES = ("hey innova", "hey inova", "hey nova", "innova")

    def __init__(self, threshold: float = 88.0) -> None:
        if not math.isfinite(threshold) or not 0 <= threshold <= 100:
            raise ValueError("Wake phrase threshold must be between 0 and 100.")
        try:
            from rapidfuzz import fuzz
        except ImportError:
            raise TriggerError("Wake phrase matching requires RapidFuzz.") from None
        self._fuzz = fuzz
        self.threshold = threshold

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(
            "".join(character.lower() if character.isalnum() else " " for character in text)
            .split()
        )

    def score(self, transcription: str) -> float:
        normalized = self._normalize(transcription)
        if not normalized:
            return 0.0
        return max(
            self._fuzz.ratio(normalized, phrase)
            for phrase in self.PHRASES
        )

    def matches(self, transcription: str) -> bool:
        return self.command_after_wake_phrase(transcription) is not None

    def command_after_wake_phrase(self, transcription: str) -> str | None:
        """Return the utterance after a leading wake phrase, if present."""
        words = transcription.split()
        for phrase in sorted(self.PHRASES, key=lambda value: len(value.split()), reverse=True):
            phrase_words = phrase.split()
            prefix = " ".join(words[: len(phrase_words)])
            if (
                len(words) >= len(phrase_words)
                and self._fuzz.ratio(self._normalize(prefix), phrase) >= self.threshold
            ):
                return " ".join(words[len(phrase_words) :]).lstrip(" ,.!?;:")
        return None


def is_stop_command(transcription: str) -> bool:
    """Recognize only explicit stop commands, not incidental mentions."""
    normalized = WakePhraseDetector._normalize(transcription)
    return normalized in {"stop", "innova stop"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate INNOVA's local clap trigger.")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="sample ambient microphone noise for two seconds",
    )
    args = parser.parse_args(argv)
    if not args.calibrate:
        parser.error("select --calibrate")
    try:
        ambient = calibrate_microphone()
    except TriggerError as exc:
        parser.exit(1, f"Calibration failed: {exc}\n")
    print(f"Ambient RMS: {ambient:.1f}")
    print(f"Clap trigger RMS (default thresholds): {DoubleClapDetector(ambient).trigger_rms:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
