"""Tests for local faster-whisper transcription normalization."""

import struct
from types import SimpleNamespace

import pytest

from voice.stt import SpeechRecognitionError, SpeechToText
from voice.vad import SAMPLE_RATE


class FakeModel:
    def __init__(self, segments, info):
        self.segments = segments
        self.info = info
        self.audio = None
        self.options = None

    def transcribe(self, audio, **kwargs):
        self.audio = audio
        self.options = kwargs
        return iter(self.segments), self.info


def test_transcribes_pcm_and_returns_text_and_confidence():
    model = FakeModel(
        [
            SimpleNamespace(text=" Write a function ", avg_logprob=-0.2),
            SimpleNamespace(text="to reverse a string.", avg_logprob=-0.4),
        ],
        SimpleNamespace(language="en", language_probability=0.91),
    )
    arguments = {}

    def factory(model_size, **kwargs):
        arguments.update(model_size=model_size, **kwargs)
        return model

    result = SpeechToText(model_factory=factory).transcribe(
        struct.pack("<hh", 32767, -32768)
    )

    assert result.text == "Write a function to reverse a string."
    assert result.language == "en"
    assert result.language_probability == 0.91
    assert result.average_log_probability == pytest.approx(-0.3)
    assert arguments == {
        "model_size": "base",
        "device": "cpu",
        "compute_type": "int8",
    }
    assert model.options["language"] is None
    assert model.audio.tolist() == pytest.approx([32767 / 32768, -1.0])


def test_model_size_language_device_and_compute_type_are_configurable():
    model = FakeModel([], SimpleNamespace(language="fr", language_probability=0.8))
    result = SpeechToText(
        model_size="small",
        device="cuda",
        compute_type="float16",
        language="fr",
        model_factory=lambda *_args, **_kwargs: model,
    ).transcribe(struct.pack("<h", 0))

    assert result.text == ""
    assert model.options["language"] == "fr"


@pytest.mark.parametrize(
    ("audio", "sample_rate"),
    [(b"", SAMPLE_RATE), (b"\x00", SAMPLE_RATE), (b"\x00\x00", 8000)],
)
def test_rejects_empty_or_wrong_format_audio(audio, sample_rate):
    with pytest.raises(ValueError):
        SpeechToText(model_factory=lambda *_args, **_kwargs: None).transcribe(
            audio, sample_rate
        )


def test_model_and_transcription_errors_are_reported():
    audio = struct.pack("<h", 0)
    missing_model = SpeechToText(
        model_factory=lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError())
    )
    with pytest.raises(SpeechRecognitionError, match="Could not load"):
        missing_model.transcribe(audio)

    broken_model = FakeModel([], SimpleNamespace())
    broken_model.transcribe = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        RuntimeError()
    )
    recognizer = SpeechToText(model_factory=lambda *_args, **_kwargs: broken_model)
    with pytest.raises(SpeechRecognitionError, match="transcription failed"):
        recognizer.transcribe(audio)
