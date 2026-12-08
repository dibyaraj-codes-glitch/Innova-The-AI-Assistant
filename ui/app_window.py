"""CustomTkinter desktop application for INNOVA."""

from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from io import BytesIO
import json
import math
import os
from pathlib import Path
import queue
import re
import sys
import tempfile
from threading import Event, Lock, Thread
import time
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Any, Callable

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageTk

from core.agent import Agent
from core.brain import Brain
from core.memory import MemoryStore, MemoryStoreError
from core.safety import SafetyEngine
from innova.config import Settings
from tools.registry import ToolDefinition, ToolRegistry, ToolResult
from tools.registry import get_default_registry
from ui.tray import SystemTray
from voice.state_machine import VoiceState, VoiceStateMachine
from voice.tts import SpeechOutputError, SpeechSynthesizer
from voice.utterance import UtteranceBuffer as _UtteranceBuffer

_PROVIDERS = {"anthropic", "openai", "ollama"}
_VOICE_ENGINES = {"pyttsx3", "off"}
_PREFERENCE_FIELDS = {
    "provider",
    "model",
    "voice_engine",
    "microphone_device",
    "wake_threshold",
    "clap_multiplier",
    "workspace_dir",
    "start_at_login",
}
_STARTUP_LINK_NAME = "INNOVA.lnk"
_UTTERANCE_LIMIT_SECONDS = 15.0
_ATTACHMENT_LIMIT_BYTES = 100_000
_IMAGE_ATTACHMENT_LIMIT_BYTES = 10_000_000
_IMAGE_MEDIA_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}
_COLORS = {
    "background": "#101112",
    "sidebar": "#151616",
    "surface": "#1C1D1E",
    "surface_hover": "#272726",
    "surface_inset": "#171818",
    "border": "#30302E",
    "gold": "#C5A46D",
    "gold_muted": "#81715B",
    "ivory": "#E9E2D5",
    "stone": "#A5A39D",
    "muted": "#777671",
    "error": "#D99A8F",
}
_CODE_ORB_COLORS = {
    VoiceState.SLEEPING: (89, 85, 76),
    VoiceState.WAKING: (177, 143, 91),
    VoiceState.LISTENING: (197, 164, 109),
    VoiceState.THINKING: (216, 190, 143),
    VoiceState.SPEAKING: (233, 226, 213),
    VoiceState.FOLLOW_UP: (197, 164, 109),
}


class UISettingsError(ValueError):
    """Raised when desktop preferences are invalid or cannot be saved."""


@dataclass(frozen=True)
class UIPreferences:
    provider: str
    model: str
    voice_engine: str = "pyttsx3"
    microphone_device: int | None = None
    wake_threshold: float = 88.0
    clap_multiplier: float = 3.0
    workspace_dir: str = "innova_workspace"
    start_at_login: bool = False


def default_preferences(settings: Settings) -> UIPreferences:
    return UIPreferences(
        provider=settings.provider,
        model=settings.model,
        workspace_dir=str(settings.workspace_dir),
    )


def _validate_preferences(preferences: UIPreferences) -> UIPreferences:
    if (
        not isinstance(preferences.provider, str)
        or preferences.provider not in _PROVIDERS
    ):
        raise UISettingsError("Choose a supported provider.")
    if not isinstance(preferences.model, str) or len(preferences.model.strip()) > 200:
        raise UISettingsError("Model name must be 200 characters or fewer.")
    if (
        not isinstance(preferences.voice_engine, str)
        or preferences.voice_engine not in _VOICE_ENGINES
    ):
        raise UISettingsError("Choose a supported voice engine.")
    if preferences.microphone_device is not None and (
        isinstance(preferences.microphone_device, bool)
        or not isinstance(preferences.microphone_device, int)
        or preferences.microphone_device < 0
    ):
        raise UISettingsError("Choose a valid microphone.")
    if (
        isinstance(preferences.wake_threshold, bool)
        or not isinstance(preferences.wake_threshold, (int, float))
        or not math.isfinite(preferences.wake_threshold)
        or not 70 <= preferences.wake_threshold <= 100
    ):
        raise UISettingsError("Wake phrase sensitivity must be between 70 and 100.")
    if (
        isinstance(preferences.clap_multiplier, bool)
        or not isinstance(preferences.clap_multiplier, (int, float))
        or not math.isfinite(preferences.clap_multiplier)
        or not 2 <= preferences.clap_multiplier <= 6
    ):
        raise UISettingsError("Clap sensitivity must be between 2 and 6.")
    if (
        not isinstance(preferences.workspace_dir, str)
        or not preferences.workspace_dir.strip()
    ):
        raise UISettingsError("Workspace directory must not be empty.")
    if not isinstance(preferences.start_at_login, bool):
        raise UISettingsError("Start-at-login must be enabled or disabled.")
    return replace(preferences, model=preferences.model.strip())


def load_preferences(path: Path, defaults: UIPreferences) -> UIPreferences:
    if not path.exists():
        return _validate_preferences(defaults)
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise UISettingsError("Desktop settings could not be read.") from None
    if not isinstance(stored, dict) or set(stored) - _PREFERENCE_FIELDS:
        raise UISettingsError("Desktop settings file has an invalid format.")
    values = asdict(defaults)
    values.update(stored)
    try:
        return _validate_preferences(UIPreferences(**values))
    except TypeError:
        raise UISettingsError("Desktop settings file has an invalid format.") from None


def save_preferences(path: Path, preferences: UIPreferences) -> None:
    validated = _validate_preferences(preferences)
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(asdict(validated), stream, ensure_ascii=True, indent=2)
            stream.write("\n")
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError):
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise UISettingsError("Desktop settings could not be saved.") from None


def load_chat_start_id(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        start_id = int(path.read_text(encoding="utf-8").strip())
    except (OSError, UnicodeDecodeError, ValueError):
        raise UISettingsError("Conversation state could not be read.") from None
    if start_id < 0:
        raise UISettingsError("Conversation state could not be read.")
    return start_id


def save_chat_start_id(path: Path, start_id: int) -> None:
    if isinstance(start_id, bool) or not isinstance(start_id, int) or start_id < 0:
        raise UISettingsError("Conversation state is invalid.")
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{start_id}\n")
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise UISettingsError("Conversation state could not be saved.") from None


def state_color(state: VoiceState) -> tuple[int, int, int]:
    return _CODE_ORB_COLORS[state]


def _startup_link_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if not appdata:
        raise UISettingsError("Windows Startup folder is unavailable.")
    return (
        Path(appdata)
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "Startup"
        / _STARTUP_LINK_NAME
    )


def _startup_target_and_arguments() -> tuple[Path, str, Path]:
    project_dir = Path(__file__).resolve().parents[1]
    entry_point = project_dir / "main.py"
    preferred_pythonw = project_dir / ".venv311" / "Scripts" / "pythonw.exe"
    pythonw = (
        preferred_pythonw
        if preferred_pythonw.is_file()
        else Path(sys.executable).with_name("pythonw.exe")
    )
    if not pythonw.is_file():
        pythonw = Path(sys.executable)
    return pythonw.resolve(), f'"{entry_point}" --gui', project_dir


def _microphone_choices(sounddevice: Any) -> list[tuple[str, int | None]]:
    choices: list[tuple[str, int | None]] = [("Default input", None)]
    for index, device in enumerate(sounddevice.query_devices()):
        if device["max_input_channels"] < 1:
            continue
        try:
            sounddevice.check_input_settings(
                device=index,
                channels=1,
                dtype="int16",
                samplerate=16_000,
            )
        except sounddevice.PortAudioError:
            continue
        choices.append((f"{index} - {device['name']}", index))
    return choices


def _read_startup_shortcut(path: Path) -> tuple[Path, str]:
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    try:
        shortcut = win32com.client.Dispatch("WScript.Shell").CreateShortcut(str(path))
        return Path(shortcut.TargetPath).resolve(), str(shortcut.Arguments)
    finally:
        pythoncom.CoUninitialize()


def _is_managed_startup_shortcut(path: Path) -> bool:
    expected_target, expected_arguments, project_dir = _startup_target_and_arguments()
    try:
        target, arguments = _read_startup_shortcut(path)
    except (OSError, RuntimeError, TypeError):
        return False
    legacy_target = (
        project_dir / ".venv" / "Scripts" / "pythonw.exe"
    ).resolve()
    return (
        target in {expected_target, legacy_target}
        and arguments == expected_arguments
    )


def set_start_at_login(enabled: bool) -> None:
    if os.name != "nt":
        raise UISettingsError("Start-at-login is available only on Windows.")
    link_path = _startup_link_path()
    if enabled:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists():
            if not _is_managed_startup_shortcut(link_path):
                raise UISettingsError(
                    "A different INNOVA startup shortcut exists; it was not changed."
                )
            target, arguments, _ = _startup_target_and_arguments()
            try:
                existing_target, existing_arguments = _read_startup_shortcut(link_path)
            except (OSError, RuntimeError, TypeError):
                raise UISettingsError(
                    "The INNOVA startup shortcut could not be inspected."
                ) from None
            if existing_target == target and existing_arguments == arguments:
                return
            link_path.unlink()
        target, arguments, working_directory = _startup_target_and_arguments()
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            try:
                shortcut = win32com.client.Dispatch("WScript.Shell").CreateShortcut(
                    str(link_path)
                )
                shortcut.TargetPath = str(target)
                shortcut.Arguments = arguments
                shortcut.WorkingDirectory = str(working_directory)
                shortcut.Description = "Start the INNOVA desktop assistant."
                shortcut.Save()
            finally:
                pythoncom.CoUninitialize()
        except (ImportError, OSError, RuntimeError):
            raise UISettingsError("Could not create the INNOVA startup shortcut.") from None
        return
    if not link_path.exists():
        return
    if not _is_managed_startup_shortcut(link_path):
        raise UISettingsError(
            "The INNOVA startup shortcut was changed outside this app; it was not removed."
        )
    try:
        link_path.unlink()
    except OSError:
        raise UISettingsError("Could not remove the INNOVA startup shortcut.") from None


class _ActivityRegistry:
    def __init__(
        self,
        registry: ToolRegistry,
        on_activity: Callable[[str], None],
    ) -> None:
        self._registry = registry
        self._on_activity = on_activity

    def schemas(self) -> list[dict[str, Any]]:
        return self._registry.schemas()

    def get(self, name: str) -> ToolDefinition | None:
        return self._registry.get(name)

    def dispatch(
        self,
        name: str,
        arguments: Any,
        safety: SafetyEngine,
        confirmation: Callable[..., bool] | None = None,
        brain: Brain | None = None,
    ) -> ToolResult:
        self._on_activity(f"Using {name}")
        try:
            result = self._registry.dispatch(
                name,
                arguments,
                safety,
                confirmation=confirmation,
                brain=brain,
            )
        except Exception:
            self._on_activity(f"Tool failed: {name}")
            raise
        self._on_activity(
            f"Tool failed: {name}" if result.is_error else f"Ready • {name}"
        )
        return result


class SpeechService:
    """Initialize and run offline speech away from the Tk thread."""

    def __init__(
        self,
        engine: str,
        emit: Callable[[str, Any], None],
        speaker_factory: Callable[[], SpeechSynthesizer] = SpeechSynthesizer,
    ) -> None:
        self._engine = engine
        self._emit = emit
        self._speaker_factory = speaker_factory
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="innova-tts")
        self._lock = Lock()
        self._speaker: SpeechSynthesizer | None = None
        self._generation = 0
        self._pending = 0
        self._closed = False

    def set_engine(self, engine: str) -> None:
        if engine not in _VOICE_ENGINES:
            raise UISettingsError("Choose a supported voice engine.")
        self.stop()
        with self._lock:
            self._engine = engine

    def speak(self, text: str) -> bool:
        with self._lock:
            if self._closed or self._engine == "off" or not text.strip():
                return False
            generation = self._generation
            self._pending += 1
        try:
            self._executor.submit(self._speak, text, generation)
        except RuntimeError:
            with self._lock:
                self._pending = max(0, self._pending - 1)
            self._emit("speech_error", "Speech service is unavailable.")
            return False
        return True

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            speaker = self._speaker
        if speaker is not None:
            speaker.stop()

    def is_active(self) -> bool:
        with self._lock:
            pending = self._pending > 0
            speaker = self._speaker
        return pending or (speaker is not None and speaker.is_speaking())

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.stop()
        with self._lock:
            speaker = self._speaker
        if speaker is not None:
            try:
                self._executor.submit(self._close_speaker, speaker)
            except RuntimeError:
                pass
        self._executor.shutdown(wait=False)

    def _speak(self, text: str, generation: int) -> None:
        try:
            with self._lock:
                if generation != self._generation:
                    return
                speaker = self._speaker
            if speaker is None:
                speaker = self._speaker_factory()
                with self._lock:
                    if generation != self._generation:
                        self._close_speaker(speaker)
                        return
                    self._speaker = speaker
            speaker.speak(text)
            start_deadline = time.monotonic() + 2.0
            while time.monotonic() < start_deadline:
                with self._lock:
                    if generation != self._generation:
                        return
                if speaker.is_speaking():
                    break
                time.sleep(0.025)
            while speaker.is_speaking():
                with self._lock:
                    if generation != self._generation:
                        return
                time.sleep(0.025)
        except SpeechOutputError as exc:
            self._emit("speech_error", str(exc))
        except RuntimeError as exc:
            self._emit("speech_error", f"Speech output failed ({type(exc).__name__}).")
        finally:
            with self._lock:
                self._pending = max(0, self._pending - 1)
            self._emit("speech_finished", None)

    def _close_speaker(self, speaker: SpeechSynthesizer) -> None:
        try:
            speaker.close()
        except SpeechOutputError as exc:
            self._emit("speech_error", f"Speech shutdown failed ({type(exc).__name__}).")


class VoiceWorker:
    """Own microphone capture and the wake/listen/follow-up state machine."""

    def __init__(
        self,
        settings: Settings,
        preferences: UIPreferences,
        submit_agent: Callable[[str], Future[str]],
        speech: SpeechService,
        emit: Callable[[str, Any], None],
    ) -> None:
        self._settings = settings
        self._preferences = preferences
        self._submit_agent = submit_agent
        self._speech = speech
        self._emit = emit
        self._stop = Event()
        self._commands: queue.Queue[str] = queue.Queue()
        self._thread: Thread | None = None

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.active:
            return
        self._stop.clear()
        self._thread = Thread(
            target=self._run,
            name="innova-desktop-voice",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._commands.put("stop")

    def interrupt(self) -> None:
        self._commands.put("interrupt")

    def _run(self) -> None:
        from voice.audio_in import AudioInputError
        from voice.state_machine import play_wake_chime
        from voice.stt import SpeechRecognitionError, SpeechToText
        from voice.triggers import (
            ClapThresholds,
            DoubleClapDetector,
            TriggerError,
            WakePhraseDetector,
            calibrate_microphone,
            is_stop_command,
        )
        from voice.vad import (
            FRAME_BYTES,
            FRAME_DURATION_MS,
            SAMPLE_RATE,
            VoiceActivityDetector,
            VoiceActivityError,
        )

        machine: VoiceStateMachine | None = None
        pending_operation: Future[str] | None = None
        operation_generation = 0
        pending_generation = 0
        speech_started = False
        try:
            import sounddevice

            def stream_factory(**kwargs: Any) -> Any:
                return sounddevice.RawInputStream(
                    device=self._preferences.microphone_device,
                    **kwargs,
                )

            self._emit("activity", "Loading local voice models")
            detector = VoiceActivityDetector(self._settings.voice_vad_aggressiveness)
            recognizer = SpeechToText(
                self._settings.voice_stt_model,
                device=self._settings.voice_stt_device,
                compute_type=self._settings.voice_compute_type,
            )
            recognizer.load_model()
            self._emit("activity", "Calibrating microphone")
            ambient_rms = calibrate_microphone(stream_factory=stream_factory)
            clap_detector = DoubleClapDetector(
                ambient_rms,
                ClapThresholds(multiplier=self._preferences.clap_multiplier),
            )
            wake_phrase = WakePhraseDetector(
                threshold=self._preferences.wake_threshold
            )

            def cancel_operation() -> None:
                nonlocal operation_generation
                operation_generation += 1
                if pending_operation is not None:
                    pending_operation.cancel()

            machine = VoiceStateMachine(
                on_state_change=lambda state: self._emit("voice_state", state),
                stop_speech=self._speech.stop,
                cancel_operation=cancel_operation,
            )
            machine.wake()
            machine.listen()
            stream = stream_factory(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=FRAME_BYTES // 2,
            )
            utterance = _UtteranceBuffer()
            maximum_frames = round(_UTTERANCE_LIMIT_SECONDS * 1000 / FRAME_DURATION_MS)
            silence_frames = max(
                1,
                round(
                    self._settings.voice_silence_duration
                    * 1000
                    / FRAME_DURATION_MS
                ),
            )
            self._emit("voice_active", True)
            self._emit("activity", "Listening locally; speak now")
            with stream:
                while not self._stop.is_set():
                    while True:
                        try:
                            command = self._commands.get_nowait()
                        except queue.Empty:
                            break
                        if command == "stop":
                            self._stop.set()
                            break
                        if command == "interrupt":
                            machine.interrupt()
                    if self._stop.is_set():
                        break
                    data, overflowed = stream.read(FRAME_BYTES // 2)
                    if overflowed:
                        raise AudioInputError("Microphone audio overflowed.")
                    frame = bytes(data)
                    if len(frame) != FRAME_BYTES:
                        raise AudioInputError("Microphone returned an incomplete audio frame.")

                    if (
                        machine.state is VoiceState.SLEEPING
                        and clap_detector.process_frame(frame)
                    ):
                        machine.wake()
                        try:
                            play_wake_chime()
                        except Exception as exc:
                            self._emit(
                                "voice_error",
                                f"Wake chime unavailable ({type(exc).__name__}).",
                            )
                        machine.listen()

                    speaking = detector.is_speech(frame)
                    active_silence_frames = (
                        min(silence_frames, 15)
                        if machine.state in {VoiceState.THINKING, VoiceState.SPEAKING}
                        else silence_frames
                    )
                    completed_audio = utterance.process(
                        frame,
                        speaking,
                        active_silence_frames,
                        maximum_frames,
                    )
                    if completed_audio is not None:
                        try:
                            text = recognizer.transcribe(completed_audio).text.strip()
                        except SpeechRecognitionError as exc:
                            self._emit("voice_error", str(exc))
                            continue
                        if not text:
                            self._emit(
                                "activity",
                                "No words recognized; speak clearly near the microphone",
                            )
                            continue
                        state = machine.state
                        if state is VoiceState.SLEEPING:
                            if wake_phrase.matches(text):
                                machine.wake()
                                try:
                                    play_wake_chime()
                                except Exception as exc:
                                    self._emit(
                                        "voice_error",
                                        f"Wake chime unavailable ({type(exc).__name__}).",
                                    )
                                machine.listen()
                            continue
                        if is_stop_command(text) and state in {
                            VoiceState.THINKING,
                            VoiceState.SPEAKING,
                        }:
                            machine.interrupt()
                            pending_operation = None
                            speech_started = False
                            self._emit("activity", "Speech and operation stopped")
                            continue
                        if state not in {VoiceState.LISTENING, VoiceState.FOLLOW_UP}:
                            continue
                        if state is VoiceState.FOLLOW_UP:
                            machine.listen()
                        self._emit("transcript", text)
                        machine.think()
                        operation_generation += 1
                        pending_generation = operation_generation
                        pending_operation = self._submit_agent(text)

                    if pending_operation is not None and pending_operation.done():
                        operation = pending_operation
                        result_generation = pending_generation
                        pending_operation = None
                        if (
                            result_generation != operation_generation
                            or machine.state is not VoiceState.THINKING
                            or machine.cancellation.is_set()
                        ):
                            continue
                        try:
                            response = operation.result()
                        except CancelledError:
                            machine.interrupt()
                        except Exception as exc:
                            self._emit(
                                "voice_error",
                                f"INNOVA could not respond ({type(exc).__name__}).",
                            )
                            machine.interrupt()
                        else:
                            self._emit("voice_response", response)
                            machine.speak()
                            if self._speech.speak(response):
                                speech_started = False
                            else:
                                machine.finish_speaking()

                    if machine.state is VoiceState.SPEAKING:
                        if self._speech.is_active():
                            speech_started = True
                        elif speech_started:
                            machine.finish_speaking()
                            speech_started = False
                    machine.poll_timeout()
        except (AudioInputError, TriggerError, SpeechRecognitionError, VoiceActivityError) as exc:
            self._emit("voice_error", str(exc))
        except ImportError:
            if sys.version_info >= (3, 15):
                self._emit(
                    "voice_error",
                    "Local voice needs Python 3.11–3.14. Start INNOVA with "
                    ".venv311\\Scripts\\python.exe main.py --gui.",
                )
            else:
                self._emit(
                    "voice_error",
                    "Local voice dependencies are missing. Install requirements.txt "
                    "in the supported Python environment and restart INNOVA.",
                )
        except Exception as exc:
            self._emit("voice_error", f"Microphone unavailable ({type(exc).__name__}).")
        finally:
            if machine is not None:
                machine.sleep()
            self._emit("voice_state", VoiceState.SLEEPING)
            self._emit("voice_active", False)
            self._emit("activity", "Ready")


class InnovaApp(ctk.CTk):
    """Editorial desktop chat UI with non-blocking agent, voice, and tray services."""

    def __init__(self, settings: Settings) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        super().__init__()
        self.title("INNOVA — AI Assistant")
        self.geometry("1180x800")
        self.minsize(880, 620)
        self.configure(fg_color=_COLORS["background"])

        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="innova-agent",
        )
        self._confirmation_lock = Lock()
        self._confirmation_waiters: list[dict[str, Any]] = []
        self._chat_futures: set[Future[str]] = set()
        self._chat_generation = 0
        self._closing = False
        self._state = VoiceState.SLEEPING
        self._animation_step = 0
        self._conversation_title = "New conversation"
        self._attachment: tuple[Path, str] | tuple[Path, bytes, str] | None = None
        self._welcome_visible = True
        self.settings = settings
        self._preferences_path = settings.app_data_dir / "ui-settings.json"
        self._initial_error = ""
        try:
            self.preferences = load_preferences(
                self._preferences_path,
                default_preferences(settings),
            )
        except UISettingsError as exc:
            self.preferences = default_preferences(settings)
            self._initial_error = str(exc)
        self.settings = replace(
            settings,
            provider=self.preferences.provider,
            model=self.preferences.model,
            workspace_dir=Path(self.preferences.workspace_dir).expanduser(),
        )
        self._memory = MemoryStore(self.settings.app_data_dir)
        self._chat_start_path = self.settings.app_data_dir / "desktop-chat-start-id"
        try:
            self._chat_start_id = load_chat_start_id(self._chat_start_path)
        except UISettingsError as exc:
            self._chat_start_id = self._memory.latest_message_id()
            self._initial_error = f"{self._initial_error} {exc}".strip()
        self._speech = SpeechService(self.preferences.voice_engine, self._emit)
        self._voice = self._create_voice_worker()
        self.agent: Agent | None = None
        self._agent_error = ""

        self._build_widgets()
        self._create_agent()
        self._restore_history()
        if self._initial_error:
            self._show_error(self._initial_error)
        elif self._agent_error:
            self._show_error(self._agent_error)

        self._tray = SystemTray(
            on_show=lambda: self._dispatch_to_ui(self._show_window),
            on_hide=lambda: self._dispatch_to_ui(self._hide_window),
            on_quit=lambda: self._dispatch_to_ui(self._quit),
            on_error=lambda error: self._emit("tray_error", error),
        )
        self._tray_available = False
        try:
            self._tray.start()
            self._tray_available = True
        except Exception as exc:
            self._show_error(f"System tray unavailable ({type(exc).__name__}).")
        self.protocol("WM_DELETE_WINDOW", self._on_window_close)
        self.after(60, self._drain_events)
        self.after(100, self._animate_orb)

    def _emit(self, name: str, value: Any) -> None:
        self._events.put((name, value))

    def _dispatch_to_ui(self, callback: Callable[[], None]) -> None:
        if self._closing:
            return
        try:
            self.after(0, callback)
        except tk.TclError:
            return

    def _create_agent(self) -> None:
        try:
            registry = _ActivityRegistry(
                get_default_registry(),
                lambda activity: self._emit("activity", activity),
            )
            self.agent = Agent(
                Brain(self.settings),
                memory=self._memory,
                registry=registry,
                safety=SafetyEngine(self.settings.workspace_dir),
                confirmation=self._request_confirmation,
            )
            self._agent_error = ""
        except Exception as exc:
            self.agent = None
            self._agent_error = (
                f"Chat is unavailable ({type(exc).__name__}). Configure provider, "
                "model, and credentials in the environment; API keys are not shown here."
            )

    def _create_voice_worker(self) -> VoiceWorker:
        return VoiceWorker(
            self.settings,
            self.preferences,
            self._submit_agent,
            self._speech,
            self._emit,
        )

    def _build_widgets(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self._build_sidebar()
        self._build_header()
        self._build_content()
        self._build_composer()

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(
            self,
            width=218,
            fg_color=_COLORS["sidebar"],
            corner_radius=0,
        )
        sidebar.grid(row=0, column=0, rowspan=4, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(9, weight=1)

        ctk.CTkLabel(
            sidebar,
            text="INNOVA",
            text_color=_COLORS["ivory"],
            font=("Times New Roman", 25),
            anchor="w",
        ).grid(row=0, column=0, padx=22, pady=(28, 2), sticky="ew")
        ctk.CTkLabel(
            sidebar,
            text="PERSONAL INTELLIGENCE",
            text_color=_COLORS["gold_muted"],
            font=("Times New Roman", 10),
            anchor="w",
        ).grid(row=1, column=0, padx=24, pady=(0, 24), sticky="ew")
        ctk.CTkFrame(
            sidebar,
            height=1,
            fg_color=_COLORS["border"],
            corner_radius=0,
        ).grid(row=2, column=0, padx=18, pady=(0, 18), sticky="ew")

        ctk.CTkButton(
            sidebar,
            text="＋   New conversation",
            height=42,
            corner_radius=10,
            anchor="w",
            fg_color="#292722",
            hover_color="#37332B",
            text_color=_COLORS["ivory"],
            font=("Times New Roman", 13),
            command=self._new_conversation,
        ).grid(row=3, column=0, padx=12, pady=(0, 24), sticky="ew")

        ctk.CTkLabel(
            sidebar,
            text="YOUR SPACE",
            text_color=_COLORS["muted"],
            font=("Times New Roman", 11, "bold"),
            anchor="w",
        ).grid(row=4, column=0, padx=22, pady=(0, 8), sticky="ew")
        navigation = (
            ("◷   History", self._show_history),
            ("◇   Memory", self._show_memory),
            ("▤   Projects", self._open_projects),
            ("⚙   Settings", self._open_settings),
        )
        for row, (label, command) in enumerate(navigation, start=5):
            ctk.CTkButton(
                sidebar,
                text=label,
                height=38,
                corner_radius=9,
                anchor="w",
                fg_color="transparent",
                hover_color=_COLORS["surface_hover"],
                text_color=_COLORS["stone"],
                font=("Times New Roman", 13),
                command=command,
            ).grid(row=row, column=0, padx=12, pady=2, sticky="ew")

        ctk.CTkFrame(
            sidebar,
            height=1,
            fg_color=_COLORS["border"],
            corner_radius=0,
        ).grid(row=10, column=0, padx=18, pady=(4, 12), sticky="ew")
        ctk.CTkLabel(
            sidebar,
            text="VOICE",
            text_color=_COLORS["muted"],
            font=("Times New Roman", 11, "bold"),
        ).grid(row=11, column=0, padx=22, pady=(0, 0), sticky="w")
        self._orb_caption = ctk.CTkLabel(
            sidebar,
            text="SLEEPING",
            text_color=_COLORS["stone"],
            font=("Times New Roman", 11),
        )
        self._orb_caption.grid(row=12, column=0, padx=22, pady=(2, 0), sticky="w")
        self._orb_canvas = tk.Canvas(
            sidebar,
            width=170,
            height=150,
            bg=_COLORS["sidebar"],
            highlightthickness=0,
        )
        self._orb_canvas.grid(row=13, column=0, padx=20, pady=(0, 8), sticky="ew")
        self._transcript_label = ctk.CTkLabel(
            sidebar,
            text="Waiting for voice input",
            text_color=_COLORS["stone"],
            font=("Times New Roman", 11),
            justify="left",
            wraplength=170,
        )
        self._transcript_label.grid(
            row=14,
            column=0,
            padx=22,
            pady=(0, 8),
            sticky="ew",
        )
        self._response_label = ctk.CTkLabel(
            sidebar,
            text="Your assistant is ready.",
            text_color=_COLORS["ivory"],
            font=("Times New Roman", 11),
            justify="left",
            wraplength=170,
        )
        self._response_label.grid(
            row=15,
            column=0,
            padx=22,
            pady=(0, 18),
            sticky="ew",
        )

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent", height=72)
        header.grid(row=0, column=1, padx=(30, 34), pady=(16, 8), sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        self._conversation_title_label = ctk.CTkLabel(
            header,
            text=self._conversation_title,
            text_color=_COLORS["ivory"],
            font=("Times New Roman", 19),
            anchor="w",
        )
        self._conversation_title_label.grid(row=0, column=0, sticky="w")
        model_name = (
            f"{self.preferences.provider.title()}  ·  "
            f"{self.preferences.model[:24]}"
        )
        self._model_label = ctk.CTkLabel(
            header,
            text=model_name,
            text_color=_COLORS["stone"],
            fg_color=_COLORS["surface"],
            corner_radius=16,
            font=("Times New Roman", 11),
            padx=12,
            pady=7,
        )
        self._model_label.grid(row=0, column=1, padx=(12, 14), sticky="e")
        self._activity_label = ctk.CTkLabel(
            header,
            text="READY",
            text_color=_COLORS["gold"],
            fg_color="#2A261F",
            corner_radius=12,
            font=("Times New Roman", 11, "bold"),
            padx=11,
            pady=7,
        )
        self._activity_label.grid(row=0, column=2, padx=(0, 12), sticky="e")
        self._settings_button = ctk.CTkButton(
            header,
            text="Settings",
            width=78,
            height=34,
            corner_radius=10,
            fg_color=_COLORS["surface"],
            hover_color=_COLORS["surface_hover"],
            text_color=_COLORS["ivory"],
            font=("Times New Roman", 12),
            command=self._open_settings,
        )
        self._settings_button.grid(row=0, column=3, sticky="e")

    def _build_content(self) -> None:
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=1, column=1, padx=(30, 34), pady=(0, 8), sticky="nsew")
        self.grid_rowconfigure(1, weight=1)
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(0, weight=1)
        self._conversation = ctk.CTkTextbox(
            content,
            fg_color=_COLORS["background"],
            text_color=_COLORS["ivory"],
            border_width=0,
            corner_radius=12,
            wrap="word",
            font=("Times New Roman", 14),
        )
        self._conversation.grid(row=0, column=0, sticky="nsew")
        self._configure_conversation_tags()
        self._conversation.configure(state="disabled")

        self._welcome_frame = ctk.CTkFrame(content, fg_color=_COLORS["background"])
        self._welcome_frame.place(relx=0.5, rely=0.46, anchor="center")
        self._welcome_heading = ctk.CTkLabel(
            self._welcome_frame,
            text="A quieter way to think.",
            text_color=_COLORS["ivory"],
            font=("Times New Roman", 36),
            wraplength=640,
            justify="center",
        )
        self._welcome_heading.pack(padx=18, pady=(0, 8))
        content.bind("<Configure>", self._resize_welcome)
        ctk.CTkLabel(
            self._welcome_frame,
            text="Your personal intelligence, ready when you are.",
            text_color=_COLORS["stone"],
            font=("Times New Roman", 14),
        ).pack(padx=18, pady=(0, 14))
        ctk.CTkFrame(
            self._welcome_frame,
            width=42,
            height=2,
            fg_color=_COLORS["gold"],
            corner_radius=1,
        ).pack()

    def _resize_welcome(self, event: tk.Event[Any]) -> None:
        self._welcome_heading.configure(wraplength=max(320, event.width - 48))

    def _build_composer(self) -> None:
        composer = ctk.CTkFrame(
            self,
            fg_color=_COLORS["surface"],
            corner_radius=16,
            border_width=1,
            border_color=_COLORS["border"],
        )
        composer.grid(row=2, column=1, padx=(30, 34), pady=(4, 8), sticky="ew")
        composer.grid_columnconfigure(1, weight=1)
        self._attachment_button = ctk.CTkButton(
            composer,
            text="＋",
            width=38,
            height=42,
            corner_radius=11,
            fg_color="transparent",
            hover_color=_COLORS["surface_hover"],
            text_color=_COLORS["stone"],
            font=("Times New Roman", 19),
            command=self._attach_file,
        )
        self._attachment_button.grid(row=0, column=0, padx=(8, 2), pady=8)
        self._message_entry = ctk.CTkEntry(
            composer,
            placeholder_text="Write a message...",
            height=44,
            corner_radius=11,
            fg_color=_COLORS["surface_inset"],
            border_color=_COLORS["border"],
            text_color=_COLORS["ivory"],
            font=("Times New Roman", 14),
        )
        self._message_entry.grid(
            row=0,
            column=1,
            padx=4,
            pady=8,
            sticky="ew",
        )
        self._message_entry.bind("<Return>", self._on_return)
        self._microphone_button = ctk.CTkButton(
            composer,
            text="Mic",
            width=56,
            height=40,
            corner_radius=10,
            fg_color="transparent",
            hover_color=_COLORS["surface_hover"],
            text_color=_COLORS["stone"],
            font=("Times New Roman", 12),
            command=self._toggle_microphone,
        )
        self._microphone_button.grid(row=0, column=2, padx=3, pady=8)
        self._send_button = ctk.CTkButton(
            composer,
            text="Send  ↗",
            width=82,
            height=40,
            corner_radius=10,
            fg_color=_COLORS["gold"],
            hover_color="#D2B783",
            text_color="#171614",
            font=("Times New Roman", 12, "bold"),
            command=self._send_message,
        )
        self._send_button.grid(row=0, column=3, padx=(3, 5), pady=8)
        self._stop_button = ctk.CTkButton(
            composer,
            text="Stop",
            width=52,
            height=40,
            corner_radius=10,
            fg_color="transparent",
            hover_color="#352725",
            text_color=_COLORS["error"],
            font=("Times New Roman", 12),
            command=self._stop_current,
        )
        self._stop_button.grid(row=0, column=4, padx=(2, 8), pady=8)
        self._attachment_label = ctk.CTkButton(
            composer,
            text="",
            height=20,
            fg_color="transparent",
            hover_color=_COLORS["surface_hover"],
            text_color=_COLORS["gold_muted"],
            font=("Times New Roman", 11),
            anchor="w",
            command=self._clear_attachment,
        )
        self._attachment_label.grid(
            row=1,
            column=0,
            columnspan=5,
            padx=14,
            pady=(0, 7),
            sticky="ew",
        )
        self._error_label = ctk.CTkLabel(
            self,
            text="",
            text_color=_COLORS["error"],
            font=("Times New Roman", 12),
            anchor="w",
        )
        self._error_label.grid(
            row=3,
            column=1,
            padx=(32, 34),
            pady=(0, 8),
            sticky="ew",
        )

    def _append_message(self, role: str, text: str) -> None:
        if self._welcome_visible:
            self._welcome_frame.place_forget()
            self._welcome_visible = False
        self._conversation.configure(state="normal")
        is_user = role.lower().startswith("you") or role.lower() == "user"
        role_tag = "message_user_role" if is_user else "message_assistant_role"
        body_tag = "message_user" if is_user else "message_assistant"
        display_role = "YOU" if is_user else "INNOVA"
        if is_user and self._conversation_title == "New conversation":
            self._conversation_title = " ".join(text.split())[:42]
            self._conversation_title_label.configure(text=self._conversation_title)
        self._conversation.insert("end", f"{display_role}\n", role_tag)
        self._insert_markdown(text.strip(), body_tag)
        self._conversation.insert("end", "\n\n")
        self._conversation.see("end")
        self._conversation.configure(state="disabled")

    def _configure_conversation_tags(self) -> None:
        tags = {
            "message_user_role": {
                "foreground": _COLORS["gold"],
                "font": ("Times New Roman", 11, "bold"),
                "spacing1": 15,
                "spacing3": 3,
            },
            "message_assistant_role": {
                "foreground": _COLORS["stone"],
                "font": ("Times New Roman", 11, "bold"),
                "spacing1": 15,
                "spacing3": 3,
            },
            "message_user": {
                "foreground": _COLORS["ivory"],
                "font": ("Times New Roman", 14),
                "background": "#211F1B",
                "lmargin1": 14,
                "lmargin2": 14,
                "rmargin": 90,
                "spacing3": 8,
            },
            "message_assistant": {
                "foreground": _COLORS["ivory"],
                "font": ("Times New Roman", 14),
                "lmargin1": 14,
                "lmargin2": 14,
                "rmargin": 60,
                "spacing3": 8,
            },
            "heading": {
                "foreground": _COLORS["ivory"],
                "font": ("Times New Roman", 16, "bold"),
            },
            "bold": {"font": ("Times New Roman", 14, "bold")},
            "italic": {"font": ("Times New Roman", 14, "italic")},
            "inline_code": {
                "foreground": _COLORS["gold"],
                "font": ("Times New Roman", 12),
                "background": _COLORS["surface"],
            },
            "code": {
                "foreground": _COLORS["ivory"],
                "font": ("Times New Roman", 12),
                "background": _COLORS["surface_inset"],
                "lmargin1": 24,
                "lmargin2": 24,
                "rmargin": 90,
            },
            "code_keyword": {"foreground": "#D7B97F"},
            "code_string": {"foreground": "#C5B79D"},
            "code_comment": {"foreground": "#85837C"},
            "code_number": {"foreground": "#D7C8A8"},
        }
        self._conversation_fonts: dict[str, ctk.CTkFont] = {}
        for name, options in tags.items():
            tag_options = options.copy()
            font_style = tag_options.pop("font", None)
            self._conversation.tag_config(name, **tag_options)
            if font_style is not None:
                styles = set(font_style[2:])
                font = ctk.CTkFont(
                    family=font_style[0],
                    size=font_style[1],
                    weight="bold" if "bold" in styles else "normal",
                    slant="italic" if "italic" in styles else "roman",
                )
                self._conversation_fonts[name] = font
                self._conversation._textbox.tag_config(name, font=font)

    def _insert_markdown(self, text: str, body_tag: str) -> None:
        in_code_block = False
        for line in text.splitlines():
            if line.strip().startswith("```"):
                in_code_block = not in_code_block
                continue
            if in_code_block:
                self._insert_code_line(line, body_tag)
            else:
                heading = re.match(r"^\s{0,3}#{1,6}\s+(.*)$", line)
                if heading:
                    self._conversation.insert(
                        "end",
                        heading.group(1) + "\n",
                        (body_tag, "heading"),
                    )
                else:
                    self._insert_inline_markdown(line, body_tag)
                    self._conversation.insert("end", "\n")
        if in_code_block:
            self._conversation.insert("end", "\n", "code")

    def _insert_inline_markdown(self, line: str, body_tag: str) -> None:
        pattern = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)")
        position = 0
        for match in pattern.finditer(line):
            if match.start() > position:
                self._conversation.insert("end", line[position:match.start()], body_tag)
            token = match.group()
            if token.startswith("`"):
                self._conversation.insert(
                    "end",
                    token[1:-1],
                    (body_tag, "inline_code"),
                )
            elif token.startswith("**"):
                self._conversation.insert(
                    "end",
                    token[2:-2],
                    (body_tag, "bold"),
                )
            else:
                self._conversation.insert(
                    "end",
                    token[1:-1],
                    (body_tag, "italic"),
                )
            position = match.end()
        if position < len(line):
            self._conversation.insert("end", line[position:], body_tag)

    def _insert_code_line(self, line: str, body_tag: str) -> None:
        token_pattern = re.compile(
            r"(#.*|//.*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|"
            r"\b\d+(?:\.\d+)?\b|\b(?:async|await|break|class|const|continue|"
            r"def|elif|else|False|for|from|function|if|import|in|let|None|"
            r"pass|return|self|True|var|while|with|yield)\b)"
        )
        position = 0
        for match in token_pattern.finditer(line):
            if match.start() > position:
                self._conversation.insert(
                    "end",
                    line[position:match.start()],
                    (body_tag, "code"),
                )
            token = match.group()
            if token.startswith(("#", "//")):
                tag = "code_comment"
            elif token.startswith(("'", '"')):
                tag = "code_string"
            elif token[0].isdigit():
                tag = "code_number"
            else:
                tag = "code_keyword"
            self._conversation.insert("end", token, (body_tag, "code", tag))
            position = match.end()
        if position < len(line):
            self._conversation.insert("end", line[position:], (body_tag, "code"))
        self._conversation.insert("end", "\n", "code")

    def _restore_history(self) -> None:
        messages = self._memory.get_recent_messages(
            limit=20,
            after_id=self._chat_start_id,
        )
        if self.agent is not None:
            self.agent.brain.restore_history(
                [
                    {"role": message.role, "content": message.content}
                    for message in messages
                    if not MemoryStore.contains_sensitive_information(message.content)
                ]
            )
        for message in messages:
            self._append_message(message.role, message.content)

    def _new_conversation(self) -> None:
        if self._chat_futures or self._voice.active:
            self._show_error("Stop the current response before starting a new conversation.")
            return
        try:
            start_id = self._memory.latest_message_id()
            save_chat_start_id(self._chat_start_path, start_id)
        except (MemoryStoreError, UISettingsError) as exc:
            self._show_error(str(exc))
            return
        self._chat_start_id = start_id
        self._speech.stop()
        if self.agent is not None:
            self.agent.brain.restore_history([])
        self._conversation.configure(state="normal")
        self._conversation.delete("1.0", "end")
        self._conversation.configure(state="disabled")
        self._welcome_frame.place(relx=0.5, rely=0.46, anchor="center")
        self._welcome_visible = True
        self._conversation_title = "New conversation"
        self._conversation_title_label.configure(text=self._conversation_title)
        self._transcript_label.configure(text="Waiting for voice input")
        self._response_label.configure(text="Your assistant is ready.")
        self._show_error("")
        self._set_state(VoiceState.SLEEPING)
        self._set_activity("Ready")
        self._message_entry.focus_set()

    def _open_readonly_window(
        self,
        title: str,
        description: str,
        entries: list[tuple[str, str]],
        empty_message: str,
    ) -> None:
        window = ctk.CTkToplevel(self)
        window.title(f"INNOVA — {title}")
        window.geometry("600x680")
        window.minsize(440, 400)
        window.configure(fg_color=_COLORS["background"])
        window.transient(self)
        panel = ctk.CTkScrollableFrame(
            window,
            fg_color=_COLORS["surface"],
            corner_radius=14,
        )
        panel.pack(fill="both", expand=True, padx=16, pady=16)
        responsive_labels: list[ctk.CTkLabel] = []
        ctk.CTkLabel(
            panel,
            text=title,
            text_color=_COLORS["ivory"],
            font=("Times New Roman", 26),
            anchor="w",
        ).pack(fill="x", padx=18, pady=(18, 5))
        description_label = ctk.CTkLabel(
            panel,
            text=description,
            text_color=_COLORS["stone"],
            font=("Times New Roman", 12),
            wraplength=500,
            justify="left",
            anchor="w",
        )
        description_label.pack(fill="x", padx=18, pady=(0, 16))
        responsive_labels.append(description_label)
        if not entries:
            empty_label = ctk.CTkLabel(
                panel,
                text=empty_message,
                text_color=_COLORS["stone"],
                font=("Times New Roman", 13),
                anchor="w",
            )
            empty_label.pack(fill="x", padx=18, pady=16)
            responsive_labels.append(empty_label)
        else:
            for heading, content in entries:
                card = ctk.CTkFrame(
                    panel,
                    fg_color=_COLORS["surface_inset"],
                    corner_radius=10,
                )
                card.pack(fill="x", padx=12, pady=5)
                ctk.CTkLabel(
                    card,
                    text=heading,
                    text_color=_COLORS["gold"],
                    font=("Times New Roman", 12, "bold"),
                    anchor="w",
                ).pack(fill="x", padx=14, pady=(11, 3))
                content_label = ctk.CTkLabel(
                    card,
                    text=content,
                    text_color=_COLORS["ivory"],
                    font=("Times New Roman", 13),
                    justify="left",
                    anchor="w",
                    wraplength=490,
                )
                content_label.pack(fill="x", padx=14, pady=(0, 11))
                responsive_labels.append(content_label)

        def resize_content(event: tk.Event[Any]) -> None:
            wraplength = max(220, event.width - 110)
            for label in responsive_labels:
                label.configure(wraplength=wraplength)

        window.bind("<Configure>", resize_content)

    def _show_history(self) -> None:
        try:
            messages = self._memory.get_recent_messages(limit=100)
        except MemoryStoreError as exc:
            self._show_error(str(exc))
            return
        entries = [
            (
                f"{message.role.title()}  ·  "
                f"{message.timestamp.replace('T', ' ')[:19]}",
                message.content,
            )
            for message in reversed(messages)
        ]
        self._open_readonly_window(
            "Conversation history",
            "Recent messages saved locally on this device.",
            entries,
            "Your conversation history will appear here.",
        )

    def _show_memory(self) -> None:
        try:
            facts = self._memory.list_facts()
        except MemoryStoreError as exc:
            self._show_error(str(exc))
            return
        entries = [
            (
                fact.key,
                f"{fact.value}\n\nUpdated {fact.timestamp.replace('T', ' ')[:19]}",
            )
            for fact in facts
        ]
        self._open_readonly_window(
            "Memory",
            "Facts you have explicitly asked INNOVA to remember.",
            entries,
            "No saved memories yet. Ask INNOVA to remember something.",
        )

    def _open_projects(self) -> None:
        workspace = Path(self.settings.workspace_dir).expanduser().resolve()
        if not workspace.is_dir():
            self._show_error(f"Workspace folder is unavailable: {workspace}")
            return
        open_folder = getattr(os, "startfile", None)
        if open_folder is None:
            self._show_error("Opening the workspace folder is unavailable on this system.")
            return
        try:
            open_folder(str(workspace))
        except OSError as exc:
            self._show_error(f"Could not open the workspace folder ({exc}).")

    def _attach_file(self) -> None:
        filename = filedialog.askopenfilename(
            title="Attach a file",
            filetypes=[
                (
                    "Supported files",
                    "*.txt *.md *.py *.json *.csv *.log *.yaml *.yml "
                    "*.toml *.xml *.html *.css *.js *.ts "
                    "*.png *.jpg *.jpeg *.gif *.webp",
                ),
                ("Images", "*.png *.jpg *.jpeg *.gif *.webp"),
                (
                    "Text and source files",
                    "*.txt *.md *.py *.json *.csv *.log *.yaml *.yml "
                    "*.toml *.xml *.html *.css *.js *.ts",
                ),
            ],
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
            try:
                with path.open("rb") as attachment_file:
                    content = attachment_file.read(_IMAGE_ATTACHMENT_LIMIT_BYTES + 1)
            except OSError as exc:
                self._show_error(f"Could not read the selected attachment ({exc}).")
                return
            if len(content) > _IMAGE_ATTACHMENT_LIMIT_BYTES:
                self._show_error("Images must be 10 MB or smaller.")
                return
            try:
                with Image.open(BytesIO(content)) as image:
                    media_type = _IMAGE_MEDIA_TYPES.get(image.format or "")
                    width, height = image.size
                    if media_type is None or width * height > 40_000_000:
                        raise ValueError("unsupported image")
                    image.verify()
            except (OSError, ValueError, Image.DecompressionBombError):
                self._show_error(
                    "Choose a valid PNG, JPEG, GIF, or WebP image smaller than 40 megapixels."
                )
                return
            self._attachment = (path, content, media_type)
            self._attachment_label.configure(
                text=f"Attached image · {path.name}  ×",
                text_color=_COLORS["gold"],
            )
            return
        if path.suffix.lower() not in {
            ".txt",
            ".md",
            ".py",
            ".json",
            ".csv",
            ".log",
            ".yaml",
            ".yml",
            ".toml",
            ".xml",
            ".html",
            ".css",
            ".js",
            ".ts",
        }:
            self._show_error("Choose a supported plain-text or source-code file.")
            return
        try:
            with path.open("rb") as attachment_file:
                content = attachment_file.read(_ATTACHMENT_LIMIT_BYTES + 1)
        except OSError as exc:
            self._show_error(f"Could not read the selected attachment ({exc}).")
            return
        if len(content) > _ATTACHMENT_LIMIT_BYTES:
            self._show_error("Attachments must be 100 KB or smaller.")
            return
        try:
            decoded = content.decode("utf-8")
        except UnicodeDecodeError:
            self._show_error("Attachments must be UTF-8 text files.")
            return
        self._attachment = (path, decoded)
        self._attachment_label.configure(
            text=f"Attached · {path.name}  ×",
            text_color=_COLORS["gold"],
        )

    def _clear_attachment(self) -> None:
        self._attachment = None
        self._attachment_label.configure(text="")

    def _submit_agent(
        self,
        text: str,
        image: tuple[bytes, str] | None = None,
    ) -> Future[str]:
        if self.agent is None:
            raise RuntimeError("Chat agent is not configured.")
        if image is None:
            return self._executor.submit(self.agent.respond, text)
        return self._executor.submit(self.agent.respond, text, image)

    def _send_message(self) -> None:
        text = self._message_entry.get().strip()
        attachment = getattr(self, "_attachment", None)
        image: tuple[bytes, str] | None = None
        if attachment is not None:
            if len(attachment) == 3:
                path, image_data, media_type = attachment
                image = (image_data, media_type)
                text = text or "Describe this image."
                text = f"{text}\n\n[Attached image: {path.name}]"
            else:
                path, content = attachment
                text = f"{text}\n\n[Attached file: {path.name}]\n{content}"
            self._clear_attachment()
        if not text:
            return
        self._message_entry.delete(0, "end")
        self._append_message("You", text)
        self._transcript_label.configure(text=f"Typed · {text[:100]}")
        self._set_state(VoiceState.THINKING)
        self._set_activity("Thinking")
        try:
            if image is None:
                future = self._submit_agent(text)
            else:
                future = self._submit_agent(text, image)
        except RuntimeError:
            self._show_error(
                "Chat is unavailable. Configure provider, model, and credentials in Settings."
            )
            self._set_state(VoiceState.SLEEPING)
            self._set_activity("Ready")
            return
        generation = self._chat_generation
        self._chat_futures.add(future)
        self._set_send_loading(True)
        future.add_done_callback(
            lambda completed: self._post_chat_result(completed, generation)
        )

    def _set_send_loading(self, loading: bool) -> None:
        self._send_button.configure(
            state="disabled" if loading else "normal",
            text="Working…" if loading else "Send  ↗",
            fg_color=_COLORS["gold_muted"] if loading else _COLORS["gold"],
            text_color=_COLORS["ivory"] if loading else "#171614",
        )

    def _on_return(self, _event: tk.Event[Any]) -> str:
        self._send_message()
        return "break"

    def _post_chat_result(self, future: Future[str], generation: int) -> None:
        try:
            result = ("success", future.result())
        except CancelledError:
            result = ("cancelled", "")
        except Exception as exc:
            result = ("error", type(exc).__name__)
        self._emit("chat_result", (generation, future, result))

    def _toggle_microphone(self) -> None:
        if self._voice.active:
            self._voice.stop()
            self._microphone_button.configure(text="Mic")
            self._set_activity("Microphone stopping")
            return
        self._show_error("")
        self._voice.start()
        self._microphone_button.configure(text="Stop mic")
        self._set_activity("Starting local voice")

    def _stop_current(self) -> None:
        self._speech.stop()
        self._voice.interrupt()
        self._chat_generation += 1
        for future in tuple(self._chat_futures):
            future.cancel()
        self._chat_futures.clear()
        self._set_send_loading(False)
        self._set_state(
            VoiceState.LISTENING if self._voice.active else VoiceState.SLEEPING
        )
        self._set_activity("Stop requested")

    def _request_confirmation(
        self,
        definition: ToolDefinition,
        arguments: dict[str, Any],
    ) -> bool:
        result: dict[str, Any] = {"approved": False, "event": Event()}
        with self._confirmation_lock:
            self._confirmation_waiters.append(result)
        self._emit("confirmation", (definition, arguments, result))
        completed = result["event"].wait(timeout=120)
        with self._confirmation_lock:
            if result in self._confirmation_waiters:
                self._confirmation_waiters.remove(result)
        return completed and bool(result["approved"])

    @staticmethod
    def _confirmation_preview(arguments: dict[str, Any]) -> str:
        redacted = {
            key: "[hidden]" if re.search(r"key|token|password|secret", key, re.I) else value
            for key, value in arguments.items()
        }
        rendered = json.dumps(redacted, ensure_ascii=True, default=str)
        return rendered[:1000]

    def _handle_confirmation(
        self,
        definition: ToolDefinition,
        arguments: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        if self._closing:
            result["event"].set()
            return
        self._show_window()
        approved = messagebox.askyesno(
            "INNOVA action approval",
            f"Allow {definition.name}?\n\n{definition.description}\n\n"
            f"Arguments: {self._confirmation_preview(arguments)}",
            parent=self,
        )
        result["approved"] = approved
        result["event"].set()

    def _open_settings(self) -> None:
        window = ctk.CTkToplevel(self)
        window.title("INNOVA Settings")
        window.geometry("520x720")
        window.minsize(460, 620)
        window.configure(fg_color=_COLORS["background"])
        window.transient(self)
        window.grab_set()
        panel = ctk.CTkScrollableFrame(
            window,
            fg_color=_COLORS["surface"],
            corner_radius=16,
        )
        panel.pack(fill="both", expand=True, padx=18, pady=18)
        panel.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            panel,
            text="Settings",
            font=("Times New Roman", 26),
            text_color=_COLORS["ivory"],
        ).grid(row=0, column=0, columnspan=2, padx=18, pady=(18, 8), sticky="w")
        ctk.CTkLabel(
            panel,
            text="Credentials remain in your environment; API keys are never displayed.",
            font=("Times New Roman", 12),
            text_color=_COLORS["stone"],
            wraplength=420,
        ).grid(row=1, column=0, columnspan=2, padx=18, pady=(0, 12), sticky="w")

        provider = ctk.StringVar(value=self.preferences.provider)
        model = ctk.CTkEntry(
            panel,
            placeholder_text="Model name",
            fg_color=_COLORS["surface_inset"],
            border_color=_COLORS["border"],
            text_color=_COLORS["ivory"],
        )
        model.insert(0, self.preferences.model)
        voice_engine = ctk.StringVar(value=self.preferences.voice_engine)
        microphone = ctk.StringVar(value="Default input")
        device_options: dict[str, int | None] = {"Default input": None}
        wake_threshold = ctk.DoubleVar(value=self.preferences.wake_threshold)
        clap_multiplier = ctk.DoubleVar(value=self.preferences.clap_multiplier)
        workspace = ctk.CTkEntry(
            panel,
            fg_color=_COLORS["surface_inset"],
            border_color=_COLORS["border"],
            text_color=_COLORS["ivory"],
        )
        workspace.insert(0, self.preferences.workspace_dir)
        start_at_login = ctk.BooleanVar(value=self.preferences.start_at_login)

        row = 2
        ctk.CTkLabel(panel, text="Provider", text_color=_COLORS["ivory"]).grid(
            row=row, column=0, padx=18, pady=8, sticky="w"
        )
        ctk.CTkOptionMenu(
            panel,
            values=sorted(_PROVIDERS),
            variable=provider,
            fg_color=_COLORS["surface_inset"],
            button_color=_COLORS["gold_muted"],
            button_hover_color=_COLORS["gold"],
            text_color=_COLORS["ivory"],
        ).grid(row=row, column=1, padx=18, pady=8, sticky="ew")
        row += 1
        ctk.CTkLabel(panel, text="Model", text_color=_COLORS["ivory"]).grid(
            row=row, column=0, padx=18, pady=8, sticky="w"
        )
        model.grid(row=row, column=1, padx=18, pady=8, sticky="ew")
        row += 1
        ctk.CTkLabel(panel, text="Voice engine", text_color=_COLORS["ivory"]).grid(
            row=row, column=0, padx=18, pady=8, sticky="w"
        )
        ctk.CTkOptionMenu(
            panel,
            values=sorted(_VOICE_ENGINES),
            variable=voice_engine,
            fg_color=_COLORS["surface_inset"],
            button_color=_COLORS["gold_muted"],
            button_hover_color=_COLORS["gold"],
            text_color=_COLORS["ivory"],
        ).grid(row=row, column=1, padx=18, pady=8, sticky="ew")
        row += 1
        ctk.CTkLabel(panel, text="Microphone", text_color=_COLORS["ivory"]).grid(
            row=row, column=0, padx=18, pady=8, sticky="w"
        )
        microphone_menu = ctk.CTkOptionMenu(
            panel,
            values=["Default input"],
            variable=microphone,
            fg_color=_COLORS["surface_inset"],
            button_color=_COLORS["gold_muted"],
            button_hover_color=_COLORS["gold"],
            text_color=_COLORS["ivory"],
        )
        microphone_menu.grid(row=row, column=1, padx=18, pady=8, sticky="ew")
        if self.preferences.microphone_device is not None:
            microphone.set(f"Device {self.preferences.microphone_device}")
            device_options[microphone.get()] = self.preferences.microphone_device
            microphone_menu.configure(values=list(device_options))
        row += 1
        ctk.CTkLabel(
            panel,
            text="Wake phrase\nHey Innova • Hey Inova • Hey Nova • Innova",
            text_color=_COLORS["ivory"],
            justify="left",
        ).grid(row=row, column=0, padx=18, pady=8, sticky="w")
        wake_value = ctk.CTkLabel(panel, text=f"{wake_threshold.get():.0f}")
        wake_slider = ctk.CTkSlider(
            panel,
            from_=70,
            to=100,
            variable=wake_threshold,
            fg_color=_COLORS["border"],
            progress_color=_COLORS["gold_muted"],
            button_color=_COLORS["gold"],
            button_hover_color="#D2B783",
            command=lambda value: wake_value.configure(text=f"{value:.0f}"),
        )
        wake_slider.grid(row=row, column=1, padx=18, pady=(8, 0), sticky="ew")
        wake_value.grid(row=row, column=1, padx=18, pady=(28, 4), sticky="w")
        row += 1
        ctk.CTkLabel(panel, text="Clap sensitivity", text_color=_COLORS["ivory"]).grid(
            row=row, column=0, padx=18, pady=8, sticky="w"
        )
        clap_value = ctk.CTkLabel(panel, text=f"{clap_multiplier.get():.1f}×")
        clap_slider = ctk.CTkSlider(
            panel,
            from_=2,
            to=6,
            variable=clap_multiplier,
            fg_color=_COLORS["border"],
            progress_color=_COLORS["gold_muted"],
            button_color=_COLORS["gold"],
            button_hover_color="#D2B783",
            command=lambda value: clap_value.configure(text=f"{value:.1f}×"),
        )
        clap_slider.grid(row=row, column=1, padx=18, pady=(8, 0), sticky="ew")
        clap_value.grid(row=row, column=1, padx=18, pady=(28, 4), sticky="w")
        row += 1
        ctk.CTkLabel(panel, text="Workspace directory", text_color=_COLORS["ivory"]).grid(
            row=row, column=0, padx=18, pady=8, sticky="w"
        )
        workspace.grid(row=row, column=1, padx=18, pady=8, sticky="ew")
        row += 1
        ctk.CTkButton(
            panel,
            text="Browse...",
            width=100,
            fg_color=_COLORS["surface_hover"],
            hover_color="#37332B",
            text_color=_COLORS["ivory"],
            command=lambda: self._choose_workspace(workspace),
        ).grid(row=row, column=1, padx=18, pady=(0, 8), sticky="e")
        row += 1
        ctk.CTkCheckBox(
            panel,
            text="Start INNOVA at login",
            variable=start_at_login,
            text_color=_COLORS["ivory"],
            fg_color=_COLORS["gold_muted"],
            hover_color=_COLORS["gold"],
            border_color=_COLORS["gold_muted"],
            checkmark_color=_COLORS["background"],
        ).grid(row=row, column=0, columnspan=2, padx=18, pady=10, sticky="w")
        row += 1
        ctk.CTkLabel(
            panel,
            text="Voice activation uses local VAD and faster-whisper.",
            text_color=_COLORS["stone"],
            font=("Times New Roman", 12),
        ).grid(row=row, column=0, columnspan=2, padx=18, pady=(2, 8), sticky="w")
        row += 1
        window_error = ctk.CTkLabel(panel, text="", text_color=_COLORS["error"])
        window_error.grid(row=row, column=0, columnspan=2, padx=18, sticky="w")
        row += 1

        def save() -> None:
            try:
                selected_preferences = UIPreferences(
                    provider=provider.get(),
                    model=model.get(),
                    voice_engine=voice_engine.get(),
                    microphone_device=device_options.get(microphone.get()),
                    wake_threshold=float(wake_threshold.get()),
                    clap_multiplier=float(clap_multiplier.get()),
                    workspace_dir=workspace.get().strip(),
                    start_at_login=bool(start_at_login.get()),
                )
                self._save_settings(selected_preferences)
            except (UISettingsError, ValueError) as exc:
                window_error.configure(text=str(exc))
                return
            window.destroy()

        ctk.CTkButton(
            panel,
            text="Save settings",
            height=44,
            corner_radius=13,
            fg_color=_COLORS["gold"],
            hover_color="#D2B783",
            text_color="#171614",
            command=save,
        ).grid(row=row, column=0, columnspan=2, padx=18, pady=(8, 20), sticky="ew")

        def load_devices() -> None:
            try:
                import sounddevice

                choices = _microphone_choices(sounddevice)
                self._emit("microphones", (window, microphone_menu, microphone, device_options, choices))
            except Exception as exc:
                self._emit(
                    "settings_error",
                    (window, f"Microphone list unavailable ({type(exc).__name__})."),
                )

        Thread(target=load_devices, name="innova-audio-devices", daemon=True).start()

    @staticmethod
    def _choose_workspace(entry: ctk.CTkEntry) -> None:
        selected = filedialog.askdirectory(title="Choose INNOVA workspace")
        if selected:
            entry.delete(0, "end")
            entry.insert(0, selected)

    def _save_settings(self, preferences: UIPreferences) -> None:
        preferences = _validate_preferences(preferences)
        new_settings = replace(
            self.settings,
            provider=preferences.provider,
            model=preferences.model,
            workspace_dir=Path(preferences.workspace_dir).expanduser(),
        )
        SafetyEngine(new_settings.workspace_dir)
        old_preferences = self.preferences
        if preferences.start_at_login != old_preferences.start_at_login:
            set_start_at_login(preferences.start_at_login)
        try:
            save_preferences(self._preferences_path, preferences)
        except UISettingsError:
            if preferences.start_at_login != old_preferences.start_at_login:
                set_start_at_login(old_preferences.start_at_login)
            raise
        was_voice_active = self._voice.active
        if was_voice_active:
            self._voice.stop()
        self.preferences = preferences
        self.settings = new_settings
        self._speech.set_engine(preferences.voice_engine)
        self._voice = self._create_voice_worker()
        self._create_agent()
        self._model_label.configure(
            text=f"{preferences.provider.title()}  ·  {preferences.model[:24]}"
        )
        self._show_error(self._agent_error)
        if was_voice_active:
            self._microphone_button.configure(text="Mic")
        self._set_activity("Settings saved")

    def _drain_events(self) -> None:
        if self._closing:
            return
        while True:
            try:
                name, value = self._events.get_nowait()
            except queue.Empty:
                break
            if name == "activity":
                self._set_activity(str(value))
            elif name == "voice_state":
                self._set_state(value)
            elif name == "voice_active":
                self._microphone_button.configure(
                    text="Stop mic" if value else "Mic"
                )
                if not value:
                    self._set_state(VoiceState.SLEEPING)
            elif name == "transcript":
                self._transcript_label.configure(text=f"Voice · {str(value)[:100]}")
                self._append_message("You • voice", str(value))
            elif name == "voice_response":
                self._show_response(str(value), speak=False)
            elif name == "chat_result":
                generation, future, result = value
                self._chat_futures.discard(future)
                self._set_send_loading(bool(self._chat_futures))
                if generation != self._chat_generation:
                    continue
                result_type, response = result
                if result_type == "success":
                    self._show_response(str(response), speak=True)
                elif result_type == "error":
                    self._show_error(
                        f"INNOVA could not respond ({response}). Check provider settings."
                    )
                    if not self._voice.active:
                        self._set_state(VoiceState.SLEEPING)
                if result_type == "cancelled":
                    if not self._voice.active:
                        self._set_state(VoiceState.SLEEPING)
            elif name in {"voice_error", "speech_error"}:
                self._show_error(str(value))
            elif name == "tray_error":
                self._tray_available = False
                self._show_error(f"System tray unavailable ({value}).")
            elif name == "speech_finished":
                if (
                    not self._voice.active
                    and self._state is VoiceState.SPEAKING
                    and not self._speech.is_active()
                ):
                    state = (
                        VoiceState.THINKING
                        if self._chat_futures
                        else VoiceState.SLEEPING
                    )
                    self._set_state(state)
                    self._set_activity(
                        "Thinking" if state is VoiceState.THINKING else "Ready"
                    )
            elif name == "confirmation":
                self._handle_confirmation(*value)
            elif name == "microphones":
                window, menu, variable, device_options, choices = value
                if self._widget_exists(window):
                    device_options.clear()
                    device_options.update(dict(choices))
                    values = list(device_options)
                    menu.configure(values=values)
                    selected = next(
                        (
                            label
                            for label, device in choices
                            if device == self.preferences.microphone_device
                        ),
                        "Default input",
                    )
                    variable.set(selected)
            elif name == "settings_error":
                window, error = value
                if self._widget_exists(window):
                    self._show_error(str(error))
        self.after(60, self._drain_events)

    @staticmethod
    def _widget_exists(widget: Any) -> bool:
        try:
            return bool(widget.winfo_exists())
        except tk.TclError:
            return False

    def _set_activity(self, activity: str) -> None:
        self._activity_label.configure(text=activity.upper()[:24])

    def _show_error(self, message: str) -> None:
        self._error_label.configure(text=message)

    def _set_state(self, state: VoiceState) -> None:
        if not isinstance(state, VoiceState):
            return
        self._state = state
        self._orb_caption.configure(text=state.value.replace("_", " ").upper())

    def _show_response(self, response: str, *, speak: bool) -> None:
        self._append_message("INNOVA", response)
        self._response_label.configure(text=response[:140])
        self._show_error("")
        if speak and self._speech.speak(response):
            self._set_state(VoiceState.SPEAKING)
            self._set_activity("Speaking")
        elif not self._voice.active:
            self._set_state(VoiceState.SLEEPING)
        self._set_activity("Ready")

    def _animate_orb(self) -> None:
        if self._closing:
            return
        self._animation_step += 1
        image = Image.new("RGBA", (160, 140), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        red, green, blue = state_color(self._state)
        pulse = 0.5 + 0.5 * math.sin(self._animation_step / 7)
        center = (80, 68)
        outer_radius = 33 + int(pulse * 5)
        if self._state is VoiceState.SPEAKING:
            outer_radius += int(pulse * 9)
        for index in range(10, 0, -1):
            radius = outer_radius + index * 3
            alpha = max(2, 10 - index // 2)
            draw.ellipse(
                (
                    center[0] - radius,
                    center[1] - radius,
                    center[0] + radius,
                    center[1] + radius,
                ),
                fill=(red, green, blue, alpha),
            )
        radius = 27 + int(pulse * 2)
        draw.ellipse(
            (
                center[0] - radius,
                center[1] - radius,
                center[0] + radius,
                center[1] + radius,
            ),
            fill=(39, 36, 31, 255),
            outline=(red, green, blue, 175),
            width=2,
        )
        if self._state is VoiceState.THINKING:
            start = (self._animation_step * 9) % 360
            draw.arc(
                (
                    center[0] - 33,
                    center[1] - 33,
                    center[0] + 33,
                    center[1] + 33,
                ),
                start=start,
                end=start + 105,
                fill=(red, green, blue, 230),
                width=2,
            )
        highlight = 9 + int(pulse * 2)
        draw.ellipse(
            (
                center[0] - highlight,
                center[1] - highlight,
                center[0] + highlight,
                center[1] + highlight,
            ),
            fill=(
                min(255, red + 28),
                min(255, green + 28),
                min(255, blue + 28),
                255,
            ),
        )
        self._orb_photo = ImageTk.PhotoImage(image)
        self._orb_canvas.delete("all")
        self._orb_canvas.create_image(80, 68, image=self._orb_photo)
        self.after(120, self._animate_orb)

    def _show_window(self) -> None:
        self.deiconify()
        self.lift()
        self.focus_force()

    def _hide_window(self) -> None:
        self.withdraw()

    def _on_window_close(self) -> None:
        if self._tray_available:
            self._hide_window()
        else:
            self._quit()

    def _quit(self) -> None:
        if self._closing:
            return
        self._closing = True
        with self._confirmation_lock:
            for waiter in self._confirmation_waiters:
                waiter["event"].set()
            self._confirmation_waiters.clear()
        self._voice.stop()
        self._speech.close()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._tray.stop()
        self.destroy()


def run_app(settings: Settings) -> int:
    app = InnovaApp(settings)
    app.mainloop()
    return 0
