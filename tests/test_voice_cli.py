"""Tests for voice-mode routing into the existing agent."""

from types import SimpleNamespace
import sys
from threading import Event
import time

from innova.config import Settings
import main
import voice.audio_in
import voice.state_machine
import voice.stt
import voice.tts
import voice.triggers
import voice.vad


def test_wake_utterance_buffer_keeps_preroll_and_ends_on_vad_silence():
    buffer = main._UtteranceBuffer()
    silence = bytes(voice.vad.FRAME_BYTES)
    speech = bytes([1]) * voice.vad.FRAME_BYTES

    assert buffer.process(silence, False, 2, 20) is None
    assert buffer.process(silence, False, 2, 20) is None
    assert buffer.process(speech, True, 2, 20) is None
    assert buffer.process(speech, True, 2, 20) is None
    assert buffer.process(silence, False, 2, 20) is None
    utterance = buffer.process(silence, False, 2, 20)

    assert utterance == silence + silence + speech + speech + silence + silence
    assert buffer.process(silence, False, 2, 20) is None


def test_voice_loop_transcribes_sends_and_speaks(monkeypatch, capsys, tmp_path):
    class FakeAgent:
        received = None

        def respond(self, text):
            self.received = text
            return "A reverse function is ready.\n```python\nprint('code')\n```"

    class FakeRecognizer:
        def __init__(self, *args, **kwargs):
            self.loaded = False

        def load_model(self):
            self.loaded = True

        def transcribe(self, audio):
            assert audio == b"pcm"
            return SimpleNamespace(
                text="Write a function to reverse a string.",
                language="en",
                language_probability=0.95,
            )

    class FakeSpeaker:
        instance = None

        def __init__(self):
            self.spoken = []
            self.closed = False
            FakeSpeaker.instance = self

        def speak(self, text):
            self.spoken.append(text)

        def stop(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(voice.vad, "VoiceActivityDetector", lambda *_args: object())
    monkeypatch.setattr(voice.stt, "SpeechToText", FakeRecognizer)
    monkeypatch.setattr(voice.tts, "SpeechSynthesizer", FakeSpeaker)
    monkeypatch.setattr(voice.audio_in, "record_speech", lambda *_args, **_kwargs: b"pcm")
    commands = iter(["", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(commands))
    agent = FakeAgent()
    settings = Settings(
        app_name="Innova",
        environment="test",
        log_level="INFO",
        log_file=tmp_path / "innova.log",
    )

    result = main._run_voice(agent, settings)

    assert result == 0
    assert agent.received == "Write a function to reverse a string."
    assert FakeSpeaker.instance.spoken == [
        "A reverse function is ready.\n```python\nprint('code')\n```"
    ]
    assert FakeSpeaker.instance.closed
    output = capsys.readouterr().out
    assert "Detected language: en (0.95 confidence)" in output
    assert "print('code')" in output


def test_wake_voice_mode_imports_and_initializes_vad(monkeypatch, capsys, tmp_path):
    def unavailable_detector(*_args):
        raise voice.vad.VoiceActivityError("test VAD unavailable")

    monkeypatch.setattr(voice.vad, "VoiceActivityDetector", unavailable_detector)
    settings = Settings(
        app_name="Innova",
        environment="test",
        log_level="INFO",
        log_file=tmp_path / "innova.log",
    )

    assert main._run_wake_voice(object(), settings) == 1
    assert "test VAD unavailable" in capsys.readouterr().out


def test_wake_voice_mode_processes_speech_without_wake_phrase(
    monkeypatch, capsys, tmp_path
):
    class FakeAgent:
        received = None

        def respond(self, text):
            self.received = text
            return "Here is a joke."

    class FakeStream:
        def __enter__(self):
            self.reads = 0
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _frames):
            self.reads += 1
            time.sleep(0.001)
            if self.reads == 1:
                return bytes([1]) * voice.vad.FRAME_BYTES, False
            return bytes(voice.vad.FRAME_BYTES), False

    class FakeDetector:
        def __init__(self, *_args):
            pass

        def is_speech(self, frame):
            return frame[0] == 1

    class FakeRecognizer:
        def __init__(self, *_args, **_kwargs):
            pass

        def load_model(self):
            pass

        def transcribe(self, _audio):
            return SimpleNamespace(text="Tell me a joke.")

    class FakeSpeaker:
        instance = None

        def __init__(self):
            self.response_spoken = Event()
            FakeSpeaker.instance = self

        def speak(self, _text):
            self.response_spoken.set()

        def is_speaking(self):
            return False

        def stop(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(voice.vad, "VoiceActivityDetector", FakeDetector)
    monkeypatch.setattr(voice.stt, "SpeechToText", FakeRecognizer)
    monkeypatch.setattr(voice.tts, "SpeechSynthesizer", FakeSpeaker)
    monkeypatch.setattr(voice.triggers, "calibrate_microphone", lambda: 0.0)
    monkeypatch.setattr(voice.state_machine, "play_wake_chime", lambda: None)
    fake_sounddevice = SimpleNamespace(
        RawInputStream=lambda **_kwargs: FakeStream()
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    def quit_after_response(_prompt):
        FakeSpeaker.instance.response_spoken.wait(3)
        return "q"

    monkeypatch.setattr("builtins.input", quit_after_response)
    settings = Settings(
        app_name="Innova",
        environment="test",
        log_level="INFO",
        log_file=tmp_path / "innova.log",
    )
    agent = FakeAgent()

    result = main._run_wake_voice(agent, settings)

    assert result == 0
    assert agent.received == "Tell me a joke."
    assert "You: Tell me a joke." in capsys.readouterr().out
