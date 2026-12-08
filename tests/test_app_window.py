"""Focused tests for desktop settings and non-blocking UI integrations."""

from concurrent.futures import Future
from pathlib import Path
import json
import queue
from threading import Event
from types import SimpleNamespace
import tkinter as tk

import pytest

from core.memory import MemoryStore
from innova.config import Settings
import main
import ui.app_window as app_window
from ui.app_window import (
    InnovaApp,
    SpeechService,
    UISettingsError,
    _ActivityRegistry,
    default_preferences,
    _microphone_choices,
    load_chat_start_id,
    load_preferences,
    save_chat_start_id,
    save_preferences,
    state_color,
)
from voice.state_machine import VoiceState


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        app_name="Innova",
        environment="test",
        log_level="INFO",
        log_file=tmp_path / "innova.log",
        model="test-model",
        api_key="must-not-be-saved",
        app_data_dir=tmp_path / "data",
        workspace_dir=tmp_path / "workspace",
    )


def test_preferences_round_trip_without_credentials(tmp_path):
    settings = _settings(tmp_path)
    preferences = default_preferences(settings)
    path = tmp_path / "ui-settings.json"

    save_preferences(path, preferences)
    loaded = load_preferences(path, default_preferences(settings))

    assert loaded == preferences
    assert "must-not-be-saved" not in path.read_text(encoding="utf-8")
    assert "api_key" not in json.loads(path.read_text(encoding="utf-8"))


def test_malformed_preference_values_are_reported(tmp_path):
    settings = _settings(tmp_path)
    path = tmp_path / "ui-settings.json"
    path.write_text('{"wake_threshold": "high"}', encoding="utf-8")

    with pytest.raises(UISettingsError, match="Wake phrase sensitivity"):
        load_preferences(path, default_preferences(settings))


def test_voice_states_have_distinct_status_color_groups():
    assert state_color(VoiceState.SLEEPING) == (89, 85, 76)
    assert state_color(VoiceState.LISTENING) == (197, 164, 109)
    assert state_color(VoiceState.THINKING)[0] > state_color(VoiceState.THINKING)[2]
    assert state_color(VoiceState.SPEAKING) == (233, 226, 213)


def test_typed_input_is_submitted_without_blocking_ui():
    future = Future()

    class Entry:
        def __init__(self):
            self.deleted = False

        def get(self):
            return "  Hello INNOVA  "

        def delete(self, *_args):
            self.deleted = True

    fake = SimpleNamespace(
        _message_entry=Entry(),
        _transcript_label=SimpleNamespace(configure=lambda **_kwargs: None),
        _append_message=lambda *_args: None,
        _set_state=lambda *_args: None,
        _set_activity=lambda *_args: None,
        _submit_agent=lambda _text: future,
        _chat_generation=0,
        _chat_futures=set(),
        _post_chat_result=lambda *_args: None,
        _show_error=lambda *_args: None,
        _set_send_loading=lambda _loading: None,
    )

    InnovaApp._send_message(fake)

    assert fake._message_entry.deleted
    assert future in fake._chat_futures


def test_new_conversation_clears_visible_and_in_memory_history(tmp_path):
    calls = []

    class Conversation:
        def configure(self, **kwargs):
            calls.append(("state", kwargs["state"]))

        def delete(self, *_args):
            calls.append(("delete",))

    fake = SimpleNamespace(
        _chat_futures=set(),
        _chat_start_path=tmp_path / "desktop-chat-start-id",
        _memory=SimpleNamespace(latest_message_id=lambda: 12),
        _voice=SimpleNamespace(active=False),
        _speech=SimpleNamespace(stop=lambda: calls.append(("speech_stop",))),
        agent=SimpleNamespace(
            brain=SimpleNamespace(
                restore_history=lambda history: calls.append(("history", history))
            )
        ),
        _conversation=Conversation(),
        _welcome_frame=SimpleNamespace(place=lambda **_kwargs: calls.append(("welcome",))),
        _conversation_title="A previous conversation",
        _conversation_title_label=SimpleNamespace(
            configure=lambda **kwargs: calls.append(("title", kwargs["text"]))
        ),
        _transcript_label=SimpleNamespace(
            configure=lambda **kwargs: calls.append(("transcript", kwargs["text"]))
        ),
        _response_label=SimpleNamespace(
            configure=lambda **kwargs: calls.append(("response", kwargs["text"]))
        ),
        _show_error=lambda message: calls.append(("error", message)),
        _set_state=lambda state: calls.append(("state_voice", state)),
        _set_activity=lambda activity: calls.append(("activity", activity)),
        _message_entry=SimpleNamespace(focus_set=lambda: calls.append(("focus",))),
    )

    InnovaApp._new_conversation(fake)

    assert ("history", []) in calls
    assert ("delete",) in calls
    assert ("title", "New conversation") in calls
    assert load_chat_start_id(fake._chat_start_path) == 12


def test_restore_history_only_loads_messages_after_new_chat_marker():
    appended = []
    restored = []

    class Memory:
        def get_recent_messages(self, limit, *, after_id):
            assert limit == 20
            assert after_id == 7
            return [
                SimpleNamespace(role="user", content="New question"),
                SimpleNamespace(role="assistant", content="New answer"),
            ]

    fake = SimpleNamespace(
        _memory=Memory(),
        _chat_start_id=7,
        agent=SimpleNamespace(
            brain=SimpleNamespace(restore_history=restored.append)
        ),
        _append_message=lambda role, content: appended.append((role, content)),
    )

    InnovaApp._restore_history(fake)

    assert restored == [[
        {"role": "user", "content": "New question"},
        {"role": "assistant", "content": "New answer"},
    ]]
    assert appended == [
        ("user", "New question"),
        ("assistant", "New answer"),
    ]


def test_chat_start_marker_rejects_invalid_values(tmp_path):
    marker = tmp_path / "desktop-chat-start-id"

    with pytest.raises(UISettingsError, match="Conversation state"):
        save_chat_start_id(marker, -1)

    marker.write_text("-1", encoding="utf-8")
    with pytest.raises(UISettingsError, match="Conversation state"):
        load_chat_start_id(marker)


def test_startup_shortcut_prefers_supported_project_environment(monkeypatch, tmp_path):
    project_dir = tmp_path / "innova"
    startup_pythonw = project_dir / ".venv311" / "Scripts" / "pythonw.exe"
    startup_pythonw.parent.mkdir(parents=True)
    startup_pythonw.touch()
    (project_dir / "ui").mkdir(parents=True)
    app_file = project_dir / "ui" / "app_window.py"
    app_file.touch()
    monkeypatch.setattr(app_window, "__file__", str(app_file))
    monkeypatch.setattr(app_window.sys, "executable", str(tmp_path / "python.exe"))

    target, arguments, working_directory = app_window._startup_target_and_arguments()

    assert target == startup_pythonw.resolve()
    assert arguments == f'"{project_dir / "main.py"}" --gui'
    assert working_directory == project_dir


def test_legacy_startup_shortcut_is_recognized_for_safe_migration(
    monkeypatch, tmp_path
):
    project_dir = tmp_path / "innova"
    startup_pythonw = project_dir / ".venv311" / "Scripts" / "pythonw.exe"
    startup_pythonw.parent.mkdir(parents=True)
    startup_pythonw.touch()
    (project_dir / "ui").mkdir(parents=True)
    app_file = project_dir / "ui" / "app_window.py"
    app_file.touch()
    monkeypatch.setattr(app_window, "__file__", str(app_file))
    legacy_target = project_dir / ".venv" / "Scripts" / "pythonw.exe"
    _, arguments, _ = app_window._startup_target_and_arguments()
    monkeypatch.setattr(
        app_window,
        "_read_startup_shortcut",
        lambda _path: (legacy_target.resolve(), arguments),
    )

    assert app_window._is_managed_startup_shortcut(tmp_path / "INNOVA.lnk")


def test_microphone_picker_includes_only_16khz_compatible_inputs():
    class FakeSoundDevice:
        PortAudioError = ValueError

        def query_devices(self):
            return [
                {"name": "Working mic", "max_input_channels": 1},
                {"name": "Output only", "max_input_channels": 0},
                {"name": "Unsupported mic", "max_input_channels": 1},
            ]

        def check_input_settings(self, *, device, **_kwargs):
            if device == 2:
                raise self.PortAudioError("invalid sample rate")

    assert _microphone_choices(FakeSoundDevice()) == [
        ("Default input", None),
        ("0 - Working mic", 0),
    ]


def test_markdown_renderer_formats_headings_and_highlights_code():
    class Text:
        def __init__(self):
            self.insertions = []

        def insert(self, _position, text, tags=()):
            self.insertions.append((text, tags))

    fake = SimpleNamespace(_conversation=Text())
    fake._insert_inline_markdown = lambda line, tag: InnovaApp._insert_inline_markdown(
        fake, line, tag
    )
    fake._insert_code_line = lambda line, tag: InnovaApp._insert_code_line(
        fake, line, tag
    )

    InnovaApp._insert_markdown(
        fake,
        "## Heading\n**Bold** and `inline`\n```py\nreturn 42\n```",
        "message_assistant",
    )

    assert ("Heading\n", ("message_assistant", "heading")) in fake._conversation.insertions
    assert ("Bold", ("message_assistant", "bold")) in fake._conversation.insertions
    assert ("inline", ("message_assistant", "inline_code")) in fake._conversation.insertions
    assert ("42", ("message_assistant", "code", "code_number")) in fake._conversation.insertions


def test_attachment_reads_small_utf8_text_file(monkeypatch, tmp_path):
    attachment = tmp_path / "notes.md"
    attachment.write_text("A short note", encoding="utf-8")
    monkeypatch.setattr(
        "ui.app_window.filedialog.askopenfilename",
        lambda **_kwargs: str(attachment),
    )
    shown = []
    fake = SimpleNamespace(
        _show_error=lambda message: shown.append(message),
        _attachment_label=SimpleNamespace(
            configure=lambda **kwargs: shown.append(kwargs["text"])
        ),
    )

    InnovaApp._attach_file(fake)

    assert fake._attachment == (attachment, "A short note")
    assert shown == ["Attached · notes.md  ×"]


def test_attachment_reads_valid_image_and_detects_its_media_type(monkeypatch, tmp_path):
    attachment = tmp_path / "photo.png"
    app_window.Image.new("RGB", (2, 2), color="red").save(attachment)
    monkeypatch.setattr(
        "ui.app_window.filedialog.askopenfilename",
        lambda **_kwargs: str(attachment),
    )
    shown = []
    fake = SimpleNamespace(
        _show_error=lambda message: shown.append(message),
        _attachment_label=SimpleNamespace(
            configure=lambda **kwargs: shown.append(kwargs["text"])
        ),
    )

    InnovaApp._attach_file(fake)

    assert fake._attachment[0] == attachment
    assert fake._attachment[2] == "image/png"
    assert fake._attachment[1].startswith(b"\x89PNG")
    assert shown == ["Attached image · photo.png  ×"]


def test_image_only_message_uses_image_attachment():
    future = Future()
    submitted = []

    class Entry:
        def get(self):
            return ""

        def delete(self, *_args):
            pass

    fake = SimpleNamespace(
        _message_entry=Entry(),
        _attachment=(Path("photo.png"), b"image-bytes", "image/png"),
        _clear_attachment=lambda: setattr(fake, "_attachment", None),
        _transcript_label=SimpleNamespace(configure=lambda **_kwargs: None),
        _append_message=lambda role, text: submitted.append((role, text)),
        _set_state=lambda *_args: None,
        _set_activity=lambda *_args: None,
        _submit_agent=lambda *args: submitted.append(args) or future,
        _chat_generation=0,
        _chat_futures=set(),
        _post_chat_result=lambda *_args: None,
        _show_error=lambda *_args: None,
        _set_send_loading=lambda _loading: None,
    )

    InnovaApp._send_message(fake)

    assert submitted[0] == (
        "You",
        "Describe this image.\n\n[Attached image: photo.png]",
    )
    assert submitted[1] == (
        "Describe this image.\n\n[Attached image: photo.png]",
        (b"image-bytes", "image/png"),
    )


def test_history_and_memory_buttons_use_saved_local_data(tmp_path):
    memory = MemoryStore(tmp_path / "data")
    memory.save_message("user", "A saved question")
    memory.remember_fact("project deadline", "Friday")
    opened = []
    fake = SimpleNamespace(
        _memory=memory,
        _show_error=lambda message: pytest.fail(message),
        _open_readonly_window=lambda *args: opened.append(args),
    )

    InnovaApp._show_history(fake)
    InnovaApp._show_memory(fake)

    assert opened[0][0] == "Conversation history"
    assert opened[0][2][0][1] == "A saved question"
    assert opened[1][0] == "Memory"
    assert opened[1][2][0][0] == "project deadline"


def test_projects_button_opens_the_configured_workspace(monkeypatch, tmp_path):
    opened = []
    errors = []
    monkeypatch.setattr(
        app_window.os,
        "startfile",
        lambda path: opened.append(path),
        raising=False,
    )
    fake = SimpleNamespace(
        settings=SimpleNamespace(workspace_dir=tmp_path),
        _show_error=errors.append,
    )

    InnovaApp._open_projects(fake)

    assert opened == [str(tmp_path.resolve())]
    assert not errors


def test_send_button_exposes_loading_and_ready_states():
    updates = []
    fake = SimpleNamespace(
        _send_button=SimpleNamespace(configure=lambda **kwargs: updates.append(kwargs))
    )

    InnovaApp._set_send_loading(fake, True)
    InnovaApp._set_send_loading(fake, False)

    assert updates[0]["state"] == "disabled"
    assert updates[0]["text"] == "Working…"
    assert updates[1]["state"] == "normal"
    assert updates[1]["text"] == "Send  ↗"


def test_welcome_heading_wraps_to_resized_conversation_width():
    updates = []
    fake = SimpleNamespace(
        _welcome_heading=SimpleNamespace(
            configure=lambda **kwargs: updates.append(kwargs["wraplength"])
        )
    )

    InnovaApp._resize_welcome(fake, SimpleNamespace(width=500))

    assert updates == [452]


def test_microphone_button_starts_and_stops_voice_worker():
    calls = []

    class Voice:
        active = False

        def start(self):
            calls.append("start")

        def stop(self):
            calls.append("stop")

    class Button:
        def configure(self, **kwargs):
            calls.append(kwargs["text"])

    fake = SimpleNamespace(
        _voice=Voice(),
        _microphone_button=Button(),
        _show_error=lambda _message: None,
        _set_activity=lambda activity: calls.append(activity),
    )
    InnovaApp._toggle_microphone(fake)
    assert calls == ["start", "Stop mic", "Starting local voice"]

    fake._voice.active = True
    InnovaApp._toggle_microphone(fake)
    assert calls[-3:] == ["stop", "Mic", "Microphone stopping"]


def test_stop_button_stops_speech_and_cancels_pending_chat():
    future = Future()
    calls = []
    fake = SimpleNamespace(
        _speech=SimpleNamespace(stop=lambda: calls.append("speech")),
        _voice=SimpleNamespace(
            active=False,
            interrupt=lambda: calls.append("voice"),
        ),
        _chat_generation=0,
        _chat_futures={future},
        _set_send_loading=lambda loading: calls.append(("loading", loading)),
        _set_state=lambda state: calls.append(state),
        _set_activity=lambda activity: calls.append(activity),
    )

    InnovaApp._stop_current(fake)

    assert calls[:2] == ["speech", "voice"]
    assert fake._chat_generation == 1
    assert future.cancelled()
    assert not fake._chat_futures


@pytest.mark.parametrize("argv", [[], ["--gui"]])
def test_gui_mode_does_not_construct_the_cli_agent(monkeypatch, tmp_path, argv):
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        main.Settings,
        "from_env",
        staticmethod(lambda: settings),
    )
    monkeypatch.setattr(main, "configure_logging", lambda _settings: None)
    monkeypatch.setattr(
        "ui.app_window.run_app",
        lambda passed_settings: 0 if passed_settings is settings else 1,
    )
    monkeypatch.setattr(
        main,
        "Agent",
        lambda *_args, **_kwargs: pytest.fail("CLI Agent should not be constructed"),
    )

    assert main.main(argv) == 0


def test_explicit_text_mode_remains_available(monkeypatch, capsys, tmp_path):
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        main.Settings,
        "from_env",
        staticmethod(lambda: settings),
    )
    monkeypatch.setattr(main, "configure_logging", lambda _settings: None)
    monkeypatch.setattr(main, "Brain", lambda _settings: object())
    monkeypatch.setattr(main, "Agent", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("builtins.input", lambda _prompt: "exit")

    assert main.main(["--text"]) == 0
    assert "Welcome to INNOVA" in capsys.readouterr().out


def test_web_mode_starts_local_server_without_cli_agent(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        main.Settings,
        "from_env",
        staticmethod(lambda: settings),
    )
    monkeypatch.setattr(main, "configure_logging", lambda _settings: None)
    monkeypatch.setattr(
        "ui.web_server.run_web_app",
        lambda passed_settings: 0 if passed_settings is settings else 1,
    )
    monkeypatch.setattr(
        main,
        "Agent",
        lambda *_args, **_kwargs: pytest.fail("CLI Agent should not be constructed"),
    )

    assert main.main(["--web"]) == 0


@pytest.mark.parametrize(
    ("has_pending_chat", "expected_state"),
    [
        (False, VoiceState.SLEEPING),
        (True, VoiceState.THINKING),
    ],
)
def test_speech_completion_restores_chat_state(has_pending_chat, expected_state):
    fake = SimpleNamespace(
        _closing=False,
        _events=queue.Queue(),
        _voice=SimpleNamespace(active=False),
        _chat_futures={Future()} if has_pending_chat else set(),
        _state=VoiceState.SPEAKING,
        _speech=SimpleNamespace(is_active=lambda: False),
        _set_state=lambda state: setattr(fake, "_state", state),
        _set_activity=lambda _activity: None,
        _drain_events=lambda: None,
        after=lambda *_args: None,
    )
    fake._events.put(("speech_finished", None))

    InnovaApp._drain_events(fake)

    assert fake._state is expected_state


def test_closed_settings_window_is_safe_to_check():
    class ClosedWidget:
        def winfo_exists(self):
            raise tk.TclError("window was destroyed")

    assert not InnovaApp._widget_exists(ClosedWidget())


def test_activity_registry_reports_tool_completion(tmp_path):
    from core.safety import RiskClassification, SafetyEngine
    from tools.registry import ToolDefinition, ToolRegistry

    events = []
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="test_tool",
            description="Test activity forwarding.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            risk=RiskClassification.SAFE,
            function=lambda _context: "done",
        )
    )
    activity_registry = _ActivityRegistry(registry, events.append)

    result = activity_registry.dispatch(
        "test_tool",
        {},
        SafetyEngine(tmp_path / "workspace"),
    )

    assert result.content == "done"
    assert events == ["Using test_tool", "Ready • test_tool"]


def test_speech_service_emits_completion_after_offline_playback():
    started = Event()
    finished = Event()
    observed_playing = Event()
    playing = Event()

    class Speaker:
        def speak(self, _text):
            playing.set()
            started.set()

        def is_speaking(self):
            active = playing.is_set()
            if active:
                observed_playing.set()
            return active

        def stop(self):
            playing.clear()

        def close(self):
            playing.clear()

    def emit(name, _value):
        if name == "speech_finished":
            finished.set()

    service = SpeechService("pyttsx3", emit, speaker_factory=Speaker)
    try:
        assert service.speak("A local response.")
        assert started.wait(timeout=1)
        assert observed_playing.wait(timeout=1)
        playing.clear()
        assert finished.wait(timeout=1)
    finally:
        service.close()
