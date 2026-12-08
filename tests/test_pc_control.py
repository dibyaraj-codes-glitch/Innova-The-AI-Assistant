"""Mocked safety and behavior tests for Windows PC controls."""

from types import SimpleNamespace

import pytest

import tools.pc_control as pc_control
from core.safety import RiskClassification, SafetyEngine
from tools.registry import ToolContext, ToolExecutionError, get_default_registry


@pytest.fixture
def context(tmp_path):
    safety = SafetyEngine(tmp_path / "workspace")
    return ToolContext(safety, approved=True)


def test_desktop_tools_are_registered_with_expected_risks():
    registry = get_default_registry()
    expected = {
        "get_active_window",
        "list_windows",
        "open_application",
        "open_browser",
        "focus_window",
        "switch_window",
        "close_application",
        "type_text",
        "press_shortcut",
        "set_volume",
        "increase_volume",
        "decrease_volume",
        "mute_audio",
        "unmute_audio",
        "get_brightness",
        "set_brightness",
        "take_screenshot",
        "open_vscode",
        "vscode_open_workspace",
        "vscode_open_python_file",
        "vscode_create_file",
        "vscode_open_terminal",
        "vscode_open_command_palette",
        "vscode_run_active_python_file",
    }

    assert expected <= {schema["name"] for schema in registry.schemas()}
    assert registry.get("type_text").risk is RiskClassification.CONFIRM
    assert registry.get("press_shortcut").risk is RiskClassification.CONFIRM
    assert registry.get("take_screenshot").risk is RiskClassification.CONFIRM
    assert registry.get("vscode_run_active_python_file").risk is RiskClassification.CONFIRM


def test_open_application_uses_allowlisted_path_and_never_a_shell(
    context, monkeypatch, tmp_path
):
    calls = []
    executable = tmp_path / "notepad.exe"
    monkeypatch.setattr(pc_control, "_require_windows", lambda: None)
    monkeypatch.setattr(
        pc_control, "resolve_application_executable", lambda app: executable
    )
    monkeypatch.setattr(
        pc_control.subprocess,
        "Popen",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )

    assert pc_control.open_application(context, "notepad") == "Opened notepad."
    assert calls == [
        ([str(executable)], {"shell": False, "close_fds": True})
    ]


def test_unknown_application_cannot_be_resolved(monkeypatch):
    monkeypatch.setattr(pc_control, "_require_windows", lambda: None)

    with pytest.raises(ToolExecutionError, match="approved application"):
        pc_control.resolve_application_executable("powershell")


def test_foreground_window_uses_win32_foreground_handle(monkeypatch):
    observed = []
    window = object()

    class Desktop:
        def window(self, **kwargs):
            observed.append(kwargs)
            return SimpleNamespace(wrapper_object=lambda: window)

    monkeypatch.setattr(pc_control, "_require_windows", lambda: None)
    monkeypatch.setattr(pc_control, "_desktop", lambda: Desktop())
    monkeypatch.setitem(
        __import__("sys").modules,
        "win32gui",
        SimpleNamespace(GetForegroundWindow=lambda: 1234),
    )

    assert pc_control._foreground_window() is window
    assert observed == [{"handle": 1234}]


def test_active_window_requires_exact_allowlisted_application_and_title(
    monkeypatch,
):
    window = SimpleNamespace(window_text=lambda: "Editor - Visual Studio Code")
    monkeypatch.setattr(pc_control, "_foreground_window", lambda: window)
    monkeypatch.setattr(pc_control, "_matches_application", lambda _window, app: app == "vscode")

    assert pc_control._active_window(
        "vscode", "Editor - Visual Studio Code"
    ) is window
    with pytest.raises(ToolExecutionError, match="does not match"):
        pc_control._active_window("vscode", "Unexpected window")
    with pytest.raises(ToolExecutionError, match="approved application"):
        pc_control._active_window("powershell", "Editor - Visual Studio Code")


def test_configured_browser_is_allowlisted(context, monkeypatch):
    launched = []
    monkeypatch.setenv("INNOVA_BROWSER", "edge")
    monkeypatch.setattr(
        pc_control, "_launch", lambda application: launched.append(application) or "ok"
    )

    assert pc_control.open_browser(context) == "ok"
    assert launched == ["edge"]
    with pytest.raises(ToolExecutionError, match="must be chrome"):
        pc_control.open_browser(context, "powershell")


def test_active_window_information_and_focus_use_allowlisted_title(
    context, monkeypatch
):
    first = SimpleNamespace(
        window_text=lambda: "Editor - Visual Studio Code",
        set_focus=lambda: "focused",
    )
    desktop = SimpleNamespace(
        get_active=lambda: first,
        windows=lambda: [first],
    )
    monkeypatch.setattr(pc_control, "_desktop", lambda: desktop)
    monkeypatch.setattr(pc_control, "_foreground_window", lambda: first)
    monkeypatch.setattr(pc_control, "_matches_application", lambda _window, app: app == "vscode")

    assert pc_control.get_active_window(context) == {
        "application": "vscode",
        "title": "Editor - Visual Studio Code",
    }
    assert pc_control.list_windows(context) == [
        {"application": "vscode", "title": "Editor - Visual Studio Code"}
    ]
    assert pc_control.focus_window(
        context, "vscode", "Editor - Visual Studio Code"
    ).startswith("Focused vscode")


def test_close_window_is_confirmed_and_limited_to_approved_apps(
    context, monkeypatch
):
    calls = []
    window = SimpleNamespace(close=lambda: calls.append("closed"))
    monkeypatch.setattr(pc_control, "_find_window", lambda *_args: window)

    assert pc_control.close_application(
        context, "notepad", "Untitled - Notepad"
    ).startswith("Sent a close request")
    assert calls == ["closed"]

    with pytest.raises(ToolExecutionError, match="requires explicit approval"):
        pc_control.close_application(
            ToolContext(context.safety),
            "notepad",
            "Untitled - Notepad",
        )
    with pytest.raises(ToolExecutionError, match="not approved for closing"):
        pc_control.close_application(context, "calculator", "Calculator")


def test_typing_requires_approval_exact_active_window_and_non_password_field(
    context, monkeypatch
):
    typed = []
    monkeypatch.setattr(pc_control, "_active_window", lambda *_args: object())
    monkeypatch.setattr(pc_control, "_ensure_not_password_field", lambda: None)
    monkeypatch.setattr(
        pc_control,
        "_pyautogui",
        lambda: SimpleNamespace(write=lambda text, interval: typed.append((text, interval))),
    )

    result = pc_control.type_text(
        context,
        "notepad",
        "Untitled - Notepad",
        "A safe test.",
    )
    assert result == "Typed 12 characters into notepad."
    assert typed == [("A safe test.", 0.01)]

    denied = ToolContext(context.safety)
    with pytest.raises(ToolExecutionError, match="requires approval"):
        pc_control.type_text(denied, "notepad", "Untitled - Notepad", "no")


def test_password_check_fails_closed_for_password_fields_and_unavailable_uia(
    monkeypatch
):
    monkeypatch.setattr(
        pc_control, "_focused_element", lambda: SimpleNamespace(CurrentIsPassword=True)
    )
    with pytest.raises(ToolExecutionError, match="password fields"):
        pc_control._ensure_not_password_field()

    def unavailable():
        raise RuntimeError("UIA unavailable")

    monkeypatch.setattr(pc_control, "_focused_element", unavailable)
    with pytest.raises(ToolExecutionError, match="input refused"):
        pc_control._ensure_not_password_field()


def test_shortcuts_are_limited_to_allowlisted_keys(context, monkeypatch):
    sent = []
    monkeypatch.setattr(
        pc_control,
        "_send_shortcut",
        lambda app, title, keys: sent.append((app, title, keys)),
    )
    assert pc_control.press_shortcut(
        context, "vscode", "project - Visual Studio Code", "ctrl+s"
    ) == "Sent ctrl+s to vscode."
    assert sent == [
        ("vscode", "project - Visual Studio Code", ("ctrl", "s"))
    ]
    with pytest.raises(ToolExecutionError, match="approved list"):
        pc_control.press_shortcut(
            context, "vscode", "project - Visual Studio Code", "win+r"
        )
    with pytest.raises(ToolExecutionError, match="approved list"):
        pc_control.press_shortcut(
            context, "vscode", "project - Visual Studio Code", "ctrl+v"
        )


def test_volume_is_set_and_adjustments_are_clamped(context, monkeypatch):
    class Volume:
        scalar = 0.9
        muted = False

        def GetMasterVolumeLevelScalar(self):
            return self.scalar

        def SetMasterVolumeLevelScalar(self, value, _event):
            self.scalar = value

        def GetMute(self):
            return self.muted

        def SetMute(self, value, _event):
            self.muted = bool(value)

    volume = Volume()
    monkeypatch.setattr(pc_control, "_endpoint_volume", lambda: volume)

    assert pc_control.set_volume(context, 30) == {"percent": 30.0, "muted": False}
    assert pc_control.increase_volume(context, 20)["percent"] == 50.0
    assert pc_control.decrease_volume(context, 80)["percent"] == 0.0
    assert pc_control.mute_audio(context)["muted"]
    assert not pc_control.unmute_audio(context)["muted"]
    with pytest.raises(ToolExecutionError, match="between 0 and 100"):
        pc_control.set_volume(context, 101)


def test_screenshot_is_new_png_confined_to_workspace(context, monkeypatch):
    class Image:
        def save(self, file, format):
            assert format == "PNG"
            file.write(b"synthetic-png")

    monkeypatch.setattr(pc_control, "_require_windows", lambda: None)
    monkeypatch.setattr(
        pc_control, "_pyautogui", lambda: SimpleNamespace(screenshot=Image)
    )

    result = pc_control.take_screenshot(context, "capture.png")
    assert result == {"status": "saved", "path": "capture.png"}
    assert (context.safety.workspace / "capture.png").read_bytes() == b"synthetic-png"
    with pytest.raises(ToolExecutionError, match="already exists"):
        pc_control.take_screenshot(context, "capture.png")
    with pytest.raises(ToolExecutionError, match="inside the configured workspace"):
        pc_control.take_screenshot(context, "../outside.png")


def test_screenshot_requires_explicit_approval(context):
    denied = ToolContext(context.safety)
    with pytest.raises(ToolExecutionError, match="requires explicit approval"):
        pc_control.take_screenshot(denied, "capture.png")


def test_brightness_uses_supported_display_api_and_validates_range(
    context, monkeypatch
):
    brightness = SimpleNamespace(
        current=[44],
        get_brightness=lambda **_kwargs: brightness.current,
        set_brightness=lambda value, **_kwargs: brightness.current.__setitem__(0, value),
    )
    monkeypatch.setattr(pc_control, "_require_windows", lambda: None)
    monkeypatch.setitem(__import__("sys").modules, "screen_brightness_control", brightness)

    assert pc_control.get_brightness(context) == {"percent": 44}
    assert pc_control.set_brightness(context, 30) == {"percent": 30}
    with pytest.raises(ToolExecutionError, match="between 0 and 100"):
        pc_control.set_brightness(context, 101)


def test_audio_and_keyboard_tools_fail_with_clear_dependency_errors(
    context, monkeypatch
):
    monkeypatch.setattr(pc_control, "_require_windows", lambda: None)
    monkeypatch.setattr(
        pc_control,
        "_active_window",
        lambda *_args: object(),
    )
    monkeypatch.setattr(pc_control, "_ensure_not_password_field", lambda: None)
    monkeypatch.setattr(
        pc_control,
        "_pyautogui",
        lambda: (_ for _ in ()).throw(ToolExecutionError("pyautogui missing")),
    )

    with pytest.raises(ToolExecutionError, match="pyautogui missing"):
        pc_control.type_text(context, "notepad", "Untitled", "hello")
