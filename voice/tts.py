"""Asynchronous offline speech output with interruption support."""

from collections.abc import Callable
from queue import Empty, Queue
import re
from threading import Event, Lock, Thread
from typing import Protocol

from voice.language import detect_language, language_name

_FENCED_CODE = re.compile(r"```.*?```|```.*$", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`]*`")
_CODE_LINE = re.compile(
    r"^(?:def |class |import |from |return\b|if __name__|for .+ in |while |"
    r"try:|except\b|print\(|[A-Za-z_]\w*\s*=\s*.+)"
)
_MAX_SPOKEN_CHARACTERS = 280


class SpeechOutputError(RuntimeError):
    """Raised when the offline speech engine cannot be initialized."""


class _SpeechEngine(Protocol):
    def startLoop(self, useDriverLoop: bool = True) -> None: ...

    def getProperty(self, name: str) -> object: ...

    def setProperty(self, name: str, value: object) -> None: ...

    def say(self, text: str) -> None: ...

    def iterate(self) -> None: ...

    def isBusy(self) -> bool: ...

    def stop(self) -> None: ...

    def endLoop(self) -> None: ...


def speech_summary(text: str, max_characters: int = _MAX_SPOKEN_CHARACTERS) -> str:
    """Return a short spoken summary without reading fenced or obvious source code."""
    if max_characters < 1:
        raise ValueError("Speech summary length must be positive.")
    if not text.strip():
        return ""
    had_code = "```" in text
    content = _FENCED_CODE.sub(" ", text)
    lines: list[str] = []
    omitted_code = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped and _CODE_LINE.match(stripped):
            omitted_code = True
            continue
        lines.append(line)
    content = _INLINE_CODE.sub("code", " ".join(lines))
    content = re.sub(r"\s+", " ", content).strip()
    if not content:
        return "I've displayed the code in the chat." if had_code or omitted_code else ""

    sentences = re.split(r"(?<=[.!?])\s+", content)
    summary = ""
    for sentence in sentences:
        candidate = f"{summary} {sentence}".strip()
        if len(candidate) > max_characters:
            break
        summary = candidate
        if len(summary) >= max_characters * 0.75:
            break
    if not summary:
        summary = content[:max_characters].rsplit(" ", 1)[0] or content[:max_characters]
    if (had_code or omitted_code) and len(summary) < max_characters - 32:
        summary = f"{summary} The code is displayed in the chat."
    return summary[:max_characters].rstrip()


def _create_engine() -> _SpeechEngine:
    import pyttsx3

    return pyttsx3.init()


class SpeechSynthesizer:
    """Own a pyttsx3 event loop on a worker thread."""

    def __init__(
        self,
        engine_factory: Callable[[], _SpeechEngine] | None = None,
        startup_timeout: float = 10.0,
    ) -> None:
        self._engine_factory = engine_factory or _create_engine
        self._commands: Queue[tuple[str, str, str | None]] = Queue()
        self._ready = Event()
        self._speaking = Event()
        self._lock = Lock()
        self._error: str | None = None
        self._voices: list[object] = []
        self._default_voice_id: str | None = None
        self._closed = False
        self._thread = Thread(target=self._worker, name="innova-tts", daemon=True)
        self._thread.start()
        if not self._ready.wait(startup_timeout):
            self.close()
            raise SpeechOutputError("Speech engine initialization timed out.")
        if self._error is not None:
            raise SpeechOutputError(self._error)

    def speak(self, text: str, language: str | None = None) -> None:
        summary = speech_summary(text)
        if not summary:
            return
        self._ensure_usable()
        language = language or detect_language(summary)
        voice = self._voice_for_language(language)
        voice_id = getattr(voice, "id", self._default_voice_id)
        with self._lock:
            self._discard_pending_commands()
            self._commands.put(("speak", summary, voice_id))

    def stop(self) -> None:
        if self._closed or not self._thread.is_alive():
            return
        with self._lock:
            self._discard_pending_commands()
            self._commands.put(("stop", "", None))

    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._thread.is_alive():
            self._commands.put(("close", "", None))
            self._thread.join(timeout=3)

    def _ensure_usable(self) -> None:
        if self._closed:
            raise SpeechOutputError("Speech engine is closed.")
        if self._error is not None:
            raise SpeechOutputError(self._error)

    def _discard_pending_commands(self) -> None:
        while True:
            try:
                self._commands.get_nowait()
            except Empty:
                return

    def _voice_for_language(self, language: str | None) -> object | None:
        if not language:
            return None
        base_language = language.strip().replace("_", "-").split("-", 1)[0].casefold()
        for voice in self._voices:
            voice_languages = getattr(voice, "languages", ())
            identifiers = [getattr(voice, "id", ""), getattr(voice, "name", "")]
            for value in voice_languages:
                if isinstance(value, bytes):
                    value = value.decode("utf-8", errors="ignore")
                identifiers.append(str(value))
            for identifier in identifiers:
                normalized = re.sub(r"[^a-z-]", "", identifier.casefold())
                if (
                    normalized == base_language
                    or normalized.startswith(base_language + "-")
                    or re.search(
                        rf"(?:^|-)({re.escape(base_language)})(?:-|$)",
                        normalized,
                    )
                ):
                    return voice
        raise SpeechOutputError(
            f"No installed offline speech voice supports "
            f"{language_name(base_language)}. Install that language's speech "
            "voice in Windows Settings > Time & language > Language & region."
        )

    def _worker(self) -> None:
        engine: _SpeechEngine | None = None
        try:
            engine = self._engine_factory()
            engine.startLoop(False)
            voices = engine.getProperty("voices")
            self._voices = list(voices) if isinstance(voices, (list, tuple)) else []
            default_voice_id = engine.getProperty("voice")
            self._default_voice_id = (
                default_voice_id if isinstance(default_voice_id, str) else None
            )
        except Exception as exc:
            self._error = f"Could not initialize offline speech ({type(exc).__name__})."
            self._ready.set()
            return
        self._ready.set()
        try:
            while True:
                try:
                    command, text, voice_id = self._commands.get(timeout=0.02)
                except Empty:
                    command, text, voice_id = "", "", None
                if command == "close":
                    engine.stop()
                    break
                if command == "stop":
                    engine.stop()
                    self._speaking.clear()
                elif command == "speak":
                    if engine.isBusy():
                        engine.stop()
                    if voice_id is not None:
                        engine.setProperty("voice", voice_id)
                    engine.say(text)
                    self._speaking.set()
                engine.iterate()
                if not engine.isBusy():
                    self._speaking.clear()
        except Exception as exc:
            self._error = f"Offline speech failed ({type(exc).__name__})."
            self._speaking.clear()
        finally:
            self._speaking.clear()
            try:
                engine.stop()
                engine.endLoop()
            except Exception:
                self._error = self._error or "Offline speech engine could not stop cleanly."


_default_lock = Lock()
_default_synthesizer: SpeechSynthesizer | None = None


def _get_default_synthesizer() -> SpeechSynthesizer:
    global _default_synthesizer
    with _default_lock:
        if _default_synthesizer is None:
            _default_synthesizer = SpeechSynthesizer()
        return _default_synthesizer


def speak(text: str) -> None:
    if not text.strip():
        return
    _get_default_synthesizer().speak(text)


def stop() -> None:
    if _default_synthesizer is not None:
        _default_synthesizer.stop()


def is_speaking() -> bool:
    return _default_synthesizer is not None and _default_synthesizer.is_speaking()


def close_speech() -> None:
    global _default_synthesizer
    if _default_synthesizer is not None:
        _default_synthesizer.close()
        _default_synthesizer = None
