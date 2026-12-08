"""Allowlisted Windows desktop controls with explicit focus and input guards."""

import os
from pathlib import Path
import subprocess
from typing import Any

from core.safety import RiskClassification, SafetyViolation
from tools.registry import ToolContext, ToolExecutionError, tool

APPLICATIONS = {
    "vscode",
    "notepad",
    "calculator",
    "file_explorer",
    "chrome",
    "edge",
    "firefox",
}
_CLOSABLE_APPLICATIONS = {"vscode", "notepad", "chrome", "edge", "firefox"}
_PROCESS_NAMES = {
    "vscode": {"code.exe"},
    "notepad": {"notepad.exe"},
    "calculator": {"calculatorapp.exe", "applicationframehost.exe", "calc.exe"},
    "file_explorer": {"explorer.exe"},
    "chrome": {"chrome.exe"},
    "edge": {"msedge.exe"},
    "firefox": {"firefox.exe"},
}
_SHORTCUTS = {
    "ctrl+c": ("ctrl", "c"),
    "ctrl+x": ("ctrl", "x"),
    "ctrl+z": ("ctrl", "z"),
    "ctrl+y": ("ctrl", "y"),
    "ctrl+s": ("ctrl", "s"),
    "ctrl+f": ("ctrl", "f"),
    "ctrl+shift+p": ("ctrl", "shift", "p"),
    "ctrl+backtick": ("ctrl", "`"),
    "alt+tab": ("alt", "tab"),
}
_MAX_TYPED_CHARACTERS = 2000


def _require_windows() -> None:
    if os.name != "nt":
        raise ToolExecutionError("Desktop controls are supported only on Windows.")


def _pyautogui() -> Any:
    _require_windows()
    try:
        import pyautogui
    except ImportError:
        raise ToolExecutionError(
            "Desktop input and screenshots require the pyautogui dependency."
        ) from None
    return pyautogui


def _desktop() -> Any:
    _require_windows()
    try:
        from pywinauto import Desktop
    except ImportError:
        raise ToolExecutionError(
            "Window controls require the pywinauto dependency."
        ) from None
    return Desktop(backend="uia")


def _foreground_window() -> Any:
    _require_windows()
    try:
        import win32gui

        handle = win32gui.GetForegroundWindow()
    except ImportError:
        raise ToolExecutionError("Active window detection requires pywin32.") from None
    if not handle:
        raise ToolExecutionError("Windows did not report an active window.")
    try:
        return _desktop().window(handle=handle).wrapper_object()
    except Exception as exc:
        raise ToolExecutionError(
            f"Could not inspect the active window ({type(exc).__name__})."
        ) from None


def _focused_element() -> Any:
    _require_windows()
    try:
        from pywinauto.uia_defines import IUIA
        from pywinauto.uia_element_info import UIAElementInfo

        return UIAElementInfo(IUIA().get_focused_element()).element
    except ImportError:
        raise ToolExecutionError(
            "Focused-control inspection requires the pywinauto dependency."
        ) from None


def resolve_application_executable(application: str) -> Path:
    """Resolve a fixed, allowlisted executable path; never invoke a shell."""
    _require_windows()
    home = Path.home()
    local_app_data = Path(
        os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local"))
    )
    program_files = Path(os.environ.get("PROGRAMFILES", "C:\\Program Files"))
    program_files_x86 = Path(
        os.environ.get("PROGRAMFILES(X86)", "C:\\Program Files (x86)")
    )
    windows = Path(os.environ.get("WINDIR", "C:\\Windows"))
    paths: dict[str, tuple[Path, ...]] = {
        "vscode": (
            local_app_data / "Programs" / "Microsoft VS Code" / "Code.exe",
            program_files / "Microsoft VS Code" / "Code.exe",
            program_files_x86 / "Microsoft VS Code" / "Code.exe",
        ),
        "notepad": (windows / "System32" / "notepad.exe",),
        "calculator": (windows / "System32" / "calc.exe",),
        "file_explorer": (windows / "explorer.exe",),
        "chrome": (
            program_files / "Google" / "Chrome" / "Application" / "chrome.exe",
            program_files_x86 / "Google" / "Chrome" / "Application" / "chrome.exe",
            local_app_data / "Google" / "Chrome" / "Application" / "chrome.exe",
        ),
        "edge": (
            program_files_x86 / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            program_files / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        ),
        "firefox": (
            program_files / "Mozilla Firefox" / "firefox.exe",
            program_files_x86 / "Mozilla Firefox" / "firefox.exe",
            local_app_data / "Mozilla Firefox" / "firefox.exe",
            home / "AppData" / "Local" / "Mozilla Firefox" / "firefox.exe",
        ),
    }
    if application not in paths:
        raise ToolExecutionError("Application is not in the approved application list.")
    for candidate in paths[application]:
        if candidate.is_file():
            return candidate.resolve()
    raise ToolExecutionError(
        f"The approved application '{application}' is not installed in a known location."
    )


def _launch(application: str, arguments: list[str] | None = None) -> str:
    executable = resolve_application_executable(application)
    try:
        subprocess.Popen(
            [str(executable), *(arguments or [])],
            shell=False,
            close_fds=True,
        )
    except OSError as exc:
        raise ToolExecutionError(
            f"Could not open {application} ({type(exc).__name__})."
        ) from None
    return f"Opened {application}."


def _process_name(window: Any) -> str:
    try:
        import psutil

        process_id = int(window.element_info.process_id)
        return psutil.Process(process_id).name().casefold()
    except Exception:
        return ""


def _matches_application(window: Any, application: str) -> bool:
    process_name = _process_name(window)
    if process_name not in _PROCESS_NAMES[application]:
        return False
    if (
        application == "calculator"
        and process_name == "applicationframehost.exe"
        and "calculator" not in window.window_text().casefold()
    ):
        return False
    return True


def _find_window(application: str, title: str) -> Any:
    if application not in APPLICATIONS:
        raise ToolExecutionError("Application is not in the approved application list.")
    if not title.strip():
        raise ToolExecutionError("An exact window title is required.")
    for window in _desktop().windows():
        if (
            window.window_text().casefold() == title.casefold()
            and _matches_application(window, application)
        ):
            return window
    raise ToolExecutionError(
        "The requested application window was not found; no desktop action was taken."
    )


def _active_window(application: str, expected_title: str) -> Any:
    if application not in APPLICATIONS:
        raise ToolExecutionError("Application is not in the approved application list.")
    window = _foreground_window()
    if (
        window.window_text().casefold() != expected_title.casefold()
        or not _matches_application(window, application)
    ):
        raise ToolExecutionError(
            "The active window does not match the confirmed application and title."
        )
    return window


def _ensure_not_password_field() -> None:
    try:
        element = _focused_element()
        is_password = bool(element.CurrentIsPassword)
    except Exception:
        raise ToolExecutionError(
            "Could not verify the focused control is not a password field; input refused."
        ) from None
    if is_password:
        raise ToolExecutionError("Keyboard input is disabled in password fields.")


def _workspace_target(context: ToolContext, path: str) -> Path:
    try:
        return context.safety.resolve_path(path)
    except (SafetyViolation, OSError, ValueError):
        raise ToolExecutionError("Path must be inside the configured workspace.") from None


def _endpoint_volume() -> Any:
    _require_windows()
    try:
        from comtypes import CLSCTX_ALL
        from ctypes import POINTER, cast
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        device = AudioUtilities.GetSpeakers()
        interface = device.Activate(
            IAudioEndpointVolume._iid_,
            CLSCTX_ALL,
            None,
        )
        return cast(interface, POINTER(IAudioEndpointVolume))
    except ImportError:
        raise ToolExecutionError("Audio controls require the pycaw dependency.") from None
    except Exception as exc:
        raise ToolExecutionError(
            f"Windows audio control is unavailable ({type(exc).__name__})."
        ) from None


def _volume_result(volume: Any) -> dict[str, float | bool]:
    return {
        "percent": round(float(volume.GetMasterVolumeLevelScalar()) * 100, 1),
        "muted": bool(volume.GetMute()),
    }


@tool(
    name="get_active_window",
    description="Get the active window title and its allowlisted application, if recognized.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def get_active_window(_context: ToolContext) -> dict[str, str]:
    del _context
    window = _foreground_window()
    title = window.window_text()
    app = next(
        (
            name
            for name in APPLICATIONS
            if _matches_application(window, name)
        ),
        "unknown",
    )
    return {"application": app, "title": title}


@tool(
    name="list_windows",
    description="List visible window titles and allowlisted application names.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def list_windows(_context: ToolContext) -> list[dict[str, str]]:
    del _context
    results: list[dict[str, str]] = []
    for window in _desktop().windows():
        title = window.window_text().strip()
        if not title:
            continue
        app = next(
            (
                name
                for name in APPLICATIONS
                if _matches_application(window, name)
            ),
            "unknown",
        )
        results.append({"application": app, "title": title})
    return results[:100]


@tool(
    name="open_application",
    description="Open one of the allowlisted Windows applications.",
    input_schema={
        "type": "object",
        "properties": {
            "application": {
                "type": "string",
                "enum": ["vscode", "notepad", "calculator", "file_explorer"],
            }
        },
        "required": ["application"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def open_application(_context: ToolContext, application: str) -> str:
    del _context
    return _launch(application)


@tool(
    name="open_browser",
    description="Open Chrome, Edge, or Firefox; defaults to INNOVA_BROWSER or Chrome.",
    input_schema={
        "type": "object",
        "properties": {
            "browser": {
                "type": "string",
                "enum": ["chrome", "edge", "firefox"],
            }
        },
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def open_browser(
    _context: ToolContext,
    browser: str | None = None,
) -> str:
    del _context
    selected = (browser or os.environ.get("INNOVA_BROWSER", "chrome")).strip().lower()
    if selected not in {"chrome", "edge", "firefox"}:
        raise ToolExecutionError("Configured browser must be chrome, edge, or firefox.")
    return _launch(selected)


def _focus_window(application: str, window_title: str) -> str:
    window = _find_window(application, window_title)
    try:
        window.set_focus()
    except Exception as exc:
        raise ToolExecutionError(
            f"Could not focus the requested window ({type(exc).__name__})."
        ) from None
    return f"Focused {application}: {window_title}"


@tool(
    name="focus_window",
    description="Focus an existing window by allowlisted application and exact title.",
    input_schema={
        "type": "object",
        "properties": {
            "application": {"type": "string", "enum": sorted(APPLICATIONS)},
            "window_title": {"type": "string", "minLength": 1, "maxLength": 300},
        },
        "required": ["application", "window_title"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def focus_window(
    _context: ToolContext,
    application: str,
    window_title: str,
) -> str:
    del _context
    return _focus_window(application, window_title)


@tool(
    name="switch_window",
    description="Switch focus to an existing allowlisted window by exact title.",
    input_schema={
        "type": "object",
        "properties": {
            "application": {"type": "string", "enum": sorted(APPLICATIONS)},
            "window_title": {"type": "string", "minLength": 1, "maxLength": 300},
        },
        "required": ["application", "window_title"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def switch_window(
    _context: ToolContext,
    application: str,
    window_title: str,
) -> str:
    del _context
    return _focus_window(application, window_title)


@tool(
    name="close_application",
    description="Close an approved application window after explicit confirmation.",
    input_schema={
        "type": "object",
        "properties": {
            "application": {
                "type": "string",
                "enum": sorted(_CLOSABLE_APPLICATIONS),
            },
            "window_title": {"type": "string", "minLength": 1, "maxLength": 300},
        },
        "required": ["application", "window_title"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def close_application(
    context: ToolContext,
    application: str,
    window_title: str,
) -> str:
    if not context.approved:
        raise ToolExecutionError("Closing an application requires explicit approval.")
    if application not in _CLOSABLE_APPLICATIONS:
        raise ToolExecutionError("This application is not approved for closing.")
    window = _find_window(application, window_title)
    try:
        window.close()
    except Exception as exc:
        raise ToolExecutionError(
            f"Could not close the approved application ({type(exc).__name__})."
        ) from None
    return f"Sent a close request to {application}: {window_title}"


@tool(
    name="type_text",
    description="Type confirmed printable text into a verified, non-password active window.",
    input_schema={
        "type": "object",
        "properties": {
            "application": {"type": "string", "enum": sorted(APPLICATIONS)},
            "window_title": {"type": "string", "minLength": 1, "maxLength": 300},
            "text": {"type": "string", "minLength": 1, "maxLength": _MAX_TYPED_CHARACTERS},
        },
        "required": ["application", "window_title", "text"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def type_text(
    context: ToolContext,
    application: str,
    window_title: str,
    text: str,
) -> str:
    if not context.approved:
        raise ToolExecutionError("Typing into another application requires approval.")
    _active_window(application, window_title)
    if not text.isascii() or any(not character.isprintable() for character in text):
        raise ToolExecutionError("Only printable ASCII text can be typed.")
    _ensure_not_password_field()
    try:
        _pyautogui().write(text, interval=0.01)
    except ToolExecutionError:
        raise
    except Exception as exc:
        raise ToolExecutionError(
            f"Could not type into the verified window ({type(exc).__name__})."
        ) from None
    return f"Typed {len(text)} characters into {application}."


@tool(
    name="press_shortcut",
    description="Send an approved, confirmed keyboard shortcut to a verified window.",
    input_schema={
        "type": "object",
        "properties": {
            "application": {"type": "string", "enum": sorted(APPLICATIONS)},
            "window_title": {"type": "string", "minLength": 1, "maxLength": 300},
            "shortcut": {"type": "string", "enum": sorted(_SHORTCUTS)},
        },
        "required": ["application", "window_title", "shortcut"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def press_shortcut(
    context: ToolContext,
    application: str,
    window_title: str,
    shortcut: str,
) -> str:
    if not context.approved:
        raise ToolExecutionError("Sending a keyboard shortcut requires approval.")
    if shortcut not in _SHORTCUTS:
        raise ToolExecutionError("Keyboard shortcut is not in the approved list.")
    _send_shortcut(application, window_title, _SHORTCUTS[shortcut])
    return f"Sent {shortcut} to {application}."


def _send_shortcut(
    application: str,
    window_title: str,
    keys: tuple[str, ...],
) -> None:
    _active_window(application, window_title)
    _ensure_not_password_field()
    try:
        _pyautogui().hotkey(*keys)
    except ToolExecutionError:
        raise
    except Exception as exc:
        raise ToolExecutionError(
            f"Could not send the approved shortcut ({type(exc).__name__})."
        ) from None


@tool(
    name="set_volume",
    description="Set the Windows master output volume from 0 to 100 percent.",
    input_schema={
        "type": "object",
        "properties": {"percent": {"type": "integer", "minimum": 0, "maximum": 100}},
        "required": ["percent"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def set_volume(_context: ToolContext, percent: int) -> dict[str, float | bool]:
    del _context
    if isinstance(percent, bool) or not 0 <= percent <= 100:
        raise ToolExecutionError("Volume must be between 0 and 100 percent.")
    volume = _endpoint_volume()
    volume.SetMasterVolumeLevelScalar(percent / 100, None)
    return _volume_result(volume)


def _adjust_volume(amount: int) -> dict[str, float | bool]:
    volume = _endpoint_volume()
    current = float(volume.GetMasterVolumeLevelScalar()) * 100
    volume.SetMasterVolumeLevelScalar(
        min(100, max(0, current + amount)) / 100,
        None,
    )
    return _volume_result(volume)


@tool(
    name="increase_volume",
    description="Increase Windows master output volume by a percentage amount.",
    input_schema={
        "type": "object",
        "properties": {"amount": {"type": "integer", "minimum": 1, "maximum": 100}},
        "required": ["amount"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def increase_volume(_context: ToolContext, amount: int) -> dict[str, float | bool]:
    del _context
    if isinstance(amount, bool) or not 1 <= amount <= 100:
        raise ToolExecutionError("Volume adjustment must be between 1 and 100.")
    return _adjust_volume(amount)


@tool(
    name="decrease_volume",
    description="Decrease Windows master output volume by a percentage amount.",
    input_schema={
        "type": "object",
        "properties": {"amount": {"type": "integer", "minimum": 1, "maximum": 100}},
        "required": ["amount"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def decrease_volume(_context: ToolContext, amount: int) -> dict[str, float | bool]:
    del _context
    if isinstance(amount, bool) or not 1 <= amount <= 100:
        raise ToolExecutionError("Volume adjustment must be between 1 and 100.")
    return _adjust_volume(-amount)


@tool(
    name="mute_audio",
    description="Mute Windows master audio output.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def mute_audio(_context: ToolContext) -> dict[str, float | bool]:
    del _context
    volume = _endpoint_volume()
    volume.SetMute(1, None)
    return _volume_result(volume)


@tool(
    name="unmute_audio",
    description="Unmute Windows master audio output.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def unmute_audio(_context: ToolContext) -> dict[str, float | bool]:
    del _context
    volume = _endpoint_volume()
    volume.SetMute(0, None)
    return _volume_result(volume)


@tool(
    name="get_brightness",
    description="Get display brightness where the Windows display supports it.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def get_brightness(_context: ToolContext) -> dict[str, int]:
    del _context
    _require_windows()
    try:
        import screen_brightness_control as brightness

        levels = brightness.get_brightness(display=0)
    except ImportError:
        raise ToolExecutionError(
            "Display brightness control requires screen-brightness-control."
        ) from None
    except Exception as exc:
        raise ToolExecutionError(
            f"Display brightness is not supported ({type(exc).__name__})."
        ) from None
    if not levels:
        raise ToolExecutionError("No controllable display brightness was found.")
    return {"percent": int(levels[0])}


@tool(
    name="set_brightness",
    description="Set display brightness from 0 to 100 percent where supported.",
    input_schema={
        "type": "object",
        "properties": {"percent": {"type": "integer", "minimum": 0, "maximum": 100}},
        "required": ["percent"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def set_brightness(_context: ToolContext, percent: int) -> dict[str, int]:
    del _context
    if isinstance(percent, bool) or not 0 <= percent <= 100:
        raise ToolExecutionError("Brightness must be between 0 and 100 percent.")
    _require_windows()
    try:
        import screen_brightness_control as brightness

        brightness.set_brightness(percent, display=0)
        levels = brightness.get_brightness(display=0)
    except ImportError:
        raise ToolExecutionError(
            "Display brightness control requires screen-brightness-control."
        ) from None
    except Exception as exc:
        raise ToolExecutionError(
            f"Display brightness could not be changed ({type(exc).__name__})."
        ) from None
    if not levels:
        raise ToolExecutionError("No controllable display brightness was found.")
    return {"percent": int(levels[0])}


@tool(
    name="take_screenshot",
    description="Capture the desktop and create a PNG only inside the workspace.",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 240}},
        "required": ["path"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def take_screenshot(context: ToolContext, path: str) -> dict[str, str]:
    _require_windows()
    if not context.approved:
        raise ToolExecutionError("Capturing a screenshot requires explicit approval.")
    target = _workspace_target(context, path)
    if target.suffix.casefold() != ".png":
        raise ToolExecutionError("Screenshots must use a .png filename.")
    if target.exists():
        raise ToolExecutionError("Screenshot path already exists; overwriting is disabled.")
    if not target.parent.is_dir():
        raise ToolExecutionError("Screenshot parent directory must already exist.")
    image = _pyautogui().screenshot()
    descriptor: int | None = None
    try:
        descriptor = os.open(
            target,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
            0o600,
        )
        with os.fdopen(descriptor, "wb") as screenshot_file:
            descriptor = None
            image.save(screenshot_file, format="PNG")
    except FileExistsError:
        raise ToolExecutionError(
            "Screenshot path already exists; overwriting is disabled."
        ) from None
    except (OSError, ValueError) as exc:
        if descriptor is not None:
            os.close(descriptor)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        raise ToolExecutionError(
            f"Screenshot could not be saved ({type(exc).__name__})."
        ) from None
    relative = target.relative_to(context.safety.workspace).as_posix()
    return {"status": "saved", "path": relative}
