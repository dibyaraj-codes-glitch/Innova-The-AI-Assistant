"""Tests for WebRTC VAD and bounded push-to-talk capture."""

import pytest

from voice.audio_in import (
    AudioInputError,
    NoSpeechDetected,
    record_speech,
)
from voice.vad import (
    FRAME_BYTES,
    SAMPLE_RATE,
    VoiceActivityDetector,
)


class FakeVad:
    def is_speech(self, frame, sample_rate):
        assert sample_rate == SAMPLE_RATE
        return frame[0] == 1


class FakeStream:
    def __init__(self, flags, overflow=False):
        self.flags = iter(flags)
        self.overflow = overflow

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, frames):
        assert frames == FRAME_BYTES // 2
        return bytes([next(self.flags)]) * FRAME_BYTES, self.overflow


def test_vad_detects_speech_and_silence():
    detector = VoiceActivityDetector(vad_engine=FakeVad())

    assert detector.is_speech(bytes([1]) * FRAME_BYTES)
    assert detector.is_silence(bytes([0]) * FRAME_BYTES)


def test_vad_rejects_invalid_frame_and_aggressiveness():
    with pytest.raises(ValueError, match="aggressiveness"):
        VoiceActivityDetector(aggressiveness=4, vad_engine=FakeVad())

    detector = VoiceActivityDetector(vad_engine=FakeVad())
    with pytest.raises(ValueError, match="PCM16"):
        detector.is_speech(b"\0" * 10)


def test_capture_stops_after_configured_silence_and_keeps_preroll():
    detector = VoiceActivityDetector(vad_engine=FakeVad())
    stream = FakeStream([0, 0, 1, 1] + [0] * 30)

    audio = record_speech(
        detector,
        silence_duration=0.3,
        max_duration=1.0,
        stream_factory=lambda **_kwargs: stream,
    )

    assert len(audio) == 19 * FRAME_BYTES


def test_capture_stops_without_speech_and_handles_overflow():
    detector = VoiceActivityDetector(vad_engine=FakeVad())
    silent_stream = FakeStream([0] * 10)
    with pytest.raises(NoSpeechDetected):
        record_speech(
            detector,
            silence_duration=0.3,
            max_duration=1.0,
            start_timeout=0.1,
            stream_factory=lambda **_kwargs: silent_stream,
        )

    overflowing_stream = FakeStream([1], overflow=True)
    with pytest.raises(AudioInputError, match="overflowed"):
        record_speech(
            detector,
            max_duration=1.0,
            stream_factory=lambda **_kwargs: overflowing_stream,
        )


def test_capture_enforces_fifteen_second_ceiling():
    detector = VoiceActivityDetector(vad_engine=FakeVad())
    with pytest.raises(ValueError, match="15 seconds"):
        record_speech(detector, max_duration=15.1)
