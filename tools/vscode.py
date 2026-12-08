"""Workspace-confined Visual Studio Code operations."""

import os
from pathlib import Path
import subprocess

from core.safety import RiskClassification, SafetyViolation
from tools.pc_control import (
    _active_window,
    _ensure_not_password_field,
    _pyautogui,
    _send_shortcut,
    resolve_application_executable,
)
from tools.registry import ToolContext, ToolExecutionError, tool

_MAX_NEW_FILE_BYTES = 1_000_000


def _workspace_path(context: ToolContext, relative_path: str) -> Path:
    try:
        return context.safety.resolve_path(relative_path)
    except (SafetyViolation, OSError, ValueError):
        raise ToolExecutionError("VS Code paths must be inside the configured workspace.") from None


def _launch_code(arguments: list[str]) -> str:
    executable = resolve_application_executable("vscode")
    try:
        subprocess.Popen(
            [str(executable), *arguments],
            shell=False,
            close_fds=True,
        )
    except OSError as exc:
        raise ToolExecutionError(
            f"Could not launch VS Code ({type(exc).__name__})."
        ) from None
    return "VS Code request started."


def _has_unique_workspace_basename(workspace: Path, target: Path) -> bool:
    found = False
    visited = 0
    def fail_walk(error: OSError) -> None:
        raise ToolExecutionError(
            "Could not verify the active Python file unambiguously."
        ) from error

    for folder, directories, filenames in os.walk(
        workspace, followlinks=False, onerror=fail_walk
    ):
        directories[:] = [
            name
            for name in directories
            if not (Path(folder) / name).is_symlink()
        ]
        visited += len(directories) + len(filenames)
        if visited > 10_000:
            raise ToolExecutionError(
                "Workspace is too large to verify the active Python file unambiguously."
            )
        for filename in filenames:
            if filename.casefold() == target.name.casefold():
                candidate = (Path(folder) / filename).resolve()
                if candidate != target or found:
                    return False
                found = True
    return found


@tool(
    name="open_vscode",
    description="Open the allowlisted Visual Studio Code application.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def open_vscode(_context: ToolContext) -> str:
    del _context
    return _launch_code([])


@tool(
    name="vscode_open_workspace",
    description="Open an existing folder inside the configured workspace in VS Code.",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 240}},
        "required": ["path"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def vscode_open_workspace(context: ToolContext, path: str) -> str:
    if not context.approved:
        raise ToolExecutionError("Opening a VS Code workspace requires approval.")
    target = _workspace_path(context, path)
    if not target.is_dir():
        raise ToolExecutionError("VS Code workspace must be an existing folder.")
    return _launch_code(["--reuse-window", str(target)])


@tool(
    name="vscode_open_python_file",
    description="Open an existing Python file inside the configured workspace.",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 240}},
        "required": ["path"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def vscode_open_python_file(context: ToolContext, path: str) -> str:
    target = _workspace_path(context, path)
    if target.suffix.casefold() != ".py" or not target.is_file():
        raise ToolExecutionError("An existing Python file inside the workspace is required.")
    return _launch_code(["--reuse-window", str(target)])


@tool(
    name="vscode_create_file",
    description="Create a new file only inside the workspace; existing files are never overwritten.",
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1, "maxLength": 240},
            "content": {"type": "string", "maxLength": _MAX_NEW_FILE_BYTES},
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def vscode_create_file(
    context: ToolContext,
    path: str,
    content: str,
) -> dict[str, str]:
    target = _workspace_path(context, path)
    if target.exists():
        raise ToolExecutionError("File already exists; overwriting is disabled.")
    if not target.parent.is_dir():
        raise ToolExecutionError("File parent folder must already exist.")
    if len(content.encode("utf-8")) > _MAX_NEW_FILE_BYTES:
        raise ToolExecutionError("File exceeds the one-megabyte creation limit.")
    descriptor: int | None = None
    try:
        descriptor = os.open(
            target,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as new_file:
            descriptor = None
            new_file.write(content)
    except FileExistsError:
        raise ToolExecutionError("File already exists; overwriting is disabled.") from None
    except (OSError, UnicodeEncodeError) as exc:
        if descriptor is not None:
            os.close(descriptor)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        raise ToolExecutionError(
            f"New file could not be created ({type(exc).__name__})."
        ) from None
    return {
        "status": "created",
        "path": target.relative_to(context.safety.workspace).as_posix(),
    }


@tool(
    name="vscode_open_terminal",
    description="Open the VS Code integrated terminal with a confirmed shortcut.",
    input_schema={
        "type": "object",
        "properties": {
            "window_title": {"type": "string", "minLength": 1, "maxLength": 300}
        },
        "required": ["window_title"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def vscode_open_terminal(context: ToolContext, window_title: str) -> str:
    if not context.approved:
        raise ToolExecutionError("Opening the integrated terminal requires approval.")
    _active_window("vscode", window_title)
    _ensure_not_password_field()
    _send_shortcut("vscode", window_title, ("ctrl", "`"))
    return "Opened the VS Code integrated terminal."


@tool(
    name="vscode_open_command_palette",
    description="Open the VS Code command palette with a confirmed shortcut.",
    input_schema={
        "type": "object",
        "properties": {
            "window_title": {"type": "string", "minLength": 1, "maxLength": 300}
        },
        "required": ["window_title"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def vscode_open_command_palette(
    context: ToolContext,
    window_title: str,
) -> str:
    if not context.approved:
        raise ToolExecutionError("Opening the command palette requires approval.")
    _active_window("vscode", window_title)
    _ensure_not_password_field()
    _send_shortcut("vscode", window_title, ("ctrl", "shift", "p"))
    return "Opened the VS Code command palette."


@tool(
    name="vscode_run_active_python_file",
    description="Run the active workspace Python file in VS Code; requires explicit source review and approval.",
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1, "maxLength": 240},
            "window_title": {"type": "string", "minLength": 1, "maxLength": 300},
        },
        "required": ["path", "window_title"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def vscode_run_active_python_file(
    context: ToolContext,
    path: str,
    window_title: str,
) -> str:
    if not context.approved:
        raise ToolExecutionError("Running a Python file requires explicit approval.")
    target = _workspace_path(context, path)
    if target.suffix.casefold() != ".py" or not target.is_file():
        raise ToolExecutionError("An existing workspace Python file is required.")
    _active_window("vscode", window_title)
    title_file = (
        window_title.replace("●", "")
        .split(" - ", 1)[0]
        .split(" — ", 1)[0]
        .strip()
    )
    if title_file.casefold() != target.name.casefold():
        raise ToolExecutionError(
            "The requested Python file is not the active VS Code editor file."
        )
    if not _has_unique_workspace_basename(context.safety.workspace, target):
        raise ToolExecutionError(
            "The active file name is ambiguous in the workspace; refusing to run it."
        )
    _ensure_not_password_field()
    try:
        _pyautogui().hotkey("ctrl", "f5")
    except ToolExecutionError:
        raise
    except Exception as exc:
        raise ToolExecutionError(
            f"VS Code could not start the active Python file ({type(exc).__name__})."
        ) from None
    return f"Sent VS Code's Run Without Debugging shortcut for {target.name}."
