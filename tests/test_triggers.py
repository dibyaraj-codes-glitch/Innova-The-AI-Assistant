"""Synthetic-audio tests for clap and wake-phrase triggers."""

import struct

import pytest

from voice.triggers import (
    ClapThresholds,
    DoubleClapDetector,
    TriggerError,
    WakePhraseDetector,
    calibrate_microphone,
    calibrate_noise,
    is_stop_command,
    rms_energy,
)
from voice.vad import FRAME_BYTES
import main


def _frame(amplitude: int) -> bytes:
    return struct.pack("<h", amplitude) * (FRAME_BYTES // 2)


def _peak(detector: DoubleClapDetector, amplitude: int = 3000) -> bool:
    detector.process_frame(_frame(amplitude))
    return detector.process_frame(_frame(0))


def _advance(detector: DoubleClapDetector, seconds: float) -> None:
    frames = round(seconds * 1000 / 20)
    for _ in range(frames):
        detector.process_frame(_frame(0))


def test_rms_energy_and_two_second_ambient_calibration():
    assert rms_energy(_frame(100)) == pytest.approx(100)
    ambient = calibrate_noise([_frame(100)] * 100)

    assert ambient == pytest.approx(100)
    with pytest.raises(ValueError, match="exactly 2"):
        calibrate_noise([_frame(100)] * 99)


def test_microphone_calibration_reads_two_seconds_without_persisting_audio():
    class Stream:
        def __init__(self):
            self.reads = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, frames):
            assert frames == FRAME_BYTES // 2
            self.reads += 1
            return _frame(80), False

    stream = Stream()
    ambient = calibrate_microphone(stream_factory=lambda **_kwargs: stream)

    assert ambient == pytest.approx(80)
    assert stream.reads == 100


def test_double_clap_gap_bounds_and_refractory_period():
    detector = DoubleClapDetector(
        ambient_rms=100,
        thresholds=ClapThresholds(minimum_rms=500),
    )
    assert not _peak(detector)
    _advance(detector, 0.2)
    assert _peak(detector)
    _advance(detector, 0.2)
    assert not _peak(detector)

    too_fast = DoubleClapDetector(100, ClapThresholds(minimum_rms=500))
    assert not _peak(too_fast)
    _advance(too_fast, 0.08)
    assert not _peak(too_fast)

    too_slow = DoubleClapDetector(100, ClapThresholds(minimum_rms=500))
    assert not _peak(too_slow)
    _advance(too_slow, 0.8)
    assert not _peak(too_slow)
    _advance(too_slow, 0.2)
    assert _peak(too_slow)


def test_long_loud_speech_is_not_a_clap_and_threshold_is_configurable():
    detector = DoubleClapDetector(
        ambient_rms=300,
        thresholds=ClapThresholds(
            multiplier=4,
            minimum_rms=500,
            maximum_peak_duration=0.1,
        ),
    )
    assert detector.trigger_rms == 1200
    for _ in range(10):
        assert not detector.process_frame(_frame(4000))
    assert not detector.process_frame(_frame(0))


@pytest.mark.parametrize(
    "phrase",
    ["Hey Innova", "Hey Inova", "Hey Nova", "Innova", "hey innóva"],
)
def test_wake_phrase_matches_expected_variations(phrase):
    assert WakePhraseDetector().matches(phrase)


def test_wake_phrase_can_prefix_a_command():
    detector = WakePhraseDetector()

    assert detector.command_after_wake_phrase("Hey Innova, what time is it?") == (
        "what time is it?"
    )
    assert detector.command_after_wake_phrase("Hey Innova") == ""
    assert detector.command_after_wake_phrase("What time is it?") is None


def test_wake_phrase_avoids_normal_speech_and_configures_threshold():
    detector = WakePhraseDetector(threshold=96)

    assert not detector.matches("Can you tell me the weather?")
    assert not detector.matches("Hey innovation")
    with pytest.raises(ValueError, match="between 0 and 100"):
        WakePhraseDetector(threshold=101)


def test_stop_command_requires_explicit_phrase():
    assert is_stop_command("Stop!")
    assert is_stop_command("Innova, stop")
    assert not is_stop_command("Please don't stop the music")


def test_rapidfuzz_is_required_for_local_phrase_matching(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "rapidfuzz":
            raise ImportError
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(TriggerError, match="RapidFuzz"):
        WakePhraseDetector()


def test_main_calibrate_mode_does_not_initialize_agent(monkeypatch, capsys):
    monkeypatch.setattr("voice.triggers.calibrate_microphone", lambda: 100.0)

    assert main.main(["--calibrate"]) == 0
    assert "Ambient RMS: 100.0" in capsys.readouterr().out
