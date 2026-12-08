"""Tests for concise, asynchronous, interruptible offline speech output."""

from threading import Event
from types import SimpleNamespace
import time

import pytest

from voice.language import detect_language
from voice.tts import (
    SpeechOutputError,
    SpeechSynthesizer,
    speech_summary,
)


class FakeEngine:
    def __init__(self):
        self.busy = False
        self.spoken_text = ""
        self.voice_id = "english"
        self.voices = [
            SimpleNamespace(id="english", languages=[b"\x05en-US"]),
            SimpleNamespace(id="french", languages=["fr-FR"]),
        ]
        self.spoken = Event()
        self.voice_changed = Event()
        self.stopped = Event()

    def startLoop(self, useDriverLoop=True):
        assert useDriverLoop is False

    def getProperty(self, name):
        if name == "voices":
            return self.voices
        if name == "voice":
            return self.voice_id
        raise AssertionError(f"Unexpected property: {name}")

    def setProperty(self, name, value):
        assert name == "voice"
        self.voice_id = value
        self.voice_changed.set()

    def say(self, text):
        self.spoken_text = text
        self.busy = True
        self.spoken.set()

    def iterate(self):
        pass

    def isBusy(self):
        return self.busy

    def stop(self):
        self.busy = False
        self.stopped.set()

    def endLoop(self):
        pass


def test_speech_summary_omits_code_and_limits_length():
    text = "I wrote the function.\n```python\ndef reverse(value):\n return value\n```"

    summary = speech_summary(text)

    assert "reverse" not in summary
    assert "function" in summary
    assert "displayed in the chat" in summary
    assert len(speech_summary("word " * 200)) <= 280
    assert speech_summary(" ```python\nprint('x')\n``` ") == (
        "I've displayed the code in the chat."
    )


def test_empty_speech_is_ignored_and_playback_is_interruptible():
    engine = FakeEngine()
    speaker = SpeechSynthesizer(engine_factory=lambda: engine)
    try:
        speaker.speak("   ")
        assert not speaker.is_speaking()

        speaker.speak("The answer is ready.")
        assert engine.spoken.wait(timeout=1)
        assert speaker.is_speaking()
        speaker.stop()
        deadline = time.monotonic() + 1
        while speaker.is_speaking() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not speaker.is_speaking()
        assert engine.stopped.is_set()
    finally:
        speaker.close()


def test_speech_selects_voice_for_reply_language():
    engine = FakeEngine()
    speaker = SpeechSynthesizer(engine_factory=lambda: engine)
    try:
        speaker.speak("Bonjour, comment allez-vous?")
        assert engine.spoken.wait(timeout=1)
        assert engine.voice_changed.wait(timeout=1)
        assert engine.voice_id == "french"
        engine.voice_changed.clear()
        speaker.speak("Yes")
        assert engine.voice_changed.wait(timeout=1)
        assert engine.voice_id == "english"
    finally:
        speaker.close()


def test_english_understand_does_not_select_german_voice():
    engine = FakeEngine()
    speaker = SpeechSynthesizer(engine_factory=lambda: engine)
    try:
        speaker.speak(
            "I understand. To confirm the developer names, I need to use the "
            "secret code. Please provide the secret code to proceed."
        )
        assert engine.spoken.wait(timeout=1)
        assert engine.voice_id == "english"
    finally:
        speaker.close()


def test_missing_language_voice_is_reported_without_disabling_other_languages():
    engine = FakeEngine()
    speaker = SpeechSynthesizer(engine_factory=lambda: engine)
    try:
        with pytest.raises(SpeechOutputError, match="Hindi"):
            speaker.speak("नमस्ते, आप कैसे हैं?")

        speaker.speak("The answer is ready.")
        assert engine.spoken.wait(timeout=1)
        assert engine.voice_id == "english"
    finally:
        speaker.close()


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("नमस्ते", "hi"),
        ("ನಮಸ್ಕಾರ", "kn"),
        ("こんにちは", "ja"),
        ("Bonjour, merci beaucoup", "fr"),
        ("I understand. The answer is ready.", "en"),
        ("Ich verstehe und danke.", "de"),
        ("The answer is ready.", "en"),
    ],
)
def test_detect_language_for_common_reply_languages(text, language):
    assert detect_language(text) == language


def test_engine_initialization_failure_is_visible():
    def fail_to_initialize():
        raise RuntimeError("driver unavailable")

    with pytest.raises(SpeechOutputError, match="RuntimeError"):
        SpeechSynthesizer(engine_factory=fail_to_initialize)
