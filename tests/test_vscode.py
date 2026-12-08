"""Mocked workspace and confirmation tests for Visual Studio Code tools."""

from types import SimpleNamespace

import pytest

import main
import tools.vscode as vscode
from core.safety import RiskClassification, SafetyEngine
from tools.registry import ToolContext, ToolExecutionError, get_default_registry


@pytest.fixture
def context(tmp_path):
    return ToolContext(SafetyEngine(tmp_path / "workspace"), approved=True)


def test_open_workspace_uses_safety_path_and_argument_list(
    context, monkeypatch, tmp_path
):
    commands = []
    executable = tmp_path / "Code.exe"
    monkeypatch.setattr(vscode, "resolve_application_executable", lambda _app: executable)
    monkeypatch.setattr(
        vscode.subprocess,
        "Popen",
        lambda command, **kwargs: commands.append((command, kwargs)),
    )

    result = vscode.vscode_open_workspace(context, ".")
    assert result == "VS Code request started."
    assert commands == [
        (
            [str(executable), "--reuse-window", str(context.safety.workspace)],
            {"shell": False, "close_fds": True},
        )
    ]


def test_open_workspace_requires_confirmation_and_workspace_path(
    context, monkeypatch
):
    launched = []
    monkeypatch.setattr(
        vscode,
        "_launch_code",
        lambda args: launched.append(args) or "VS Code request started.",
    )
    with pytest.raises(ToolExecutionError, match="requires approval"):
        vscode.vscode_open_workspace(ToolContext(context.safety), ".")
    with pytest.raises(ToolExecutionError, match="inside the configured workspace"):
        vscode.vscode_open_workspace(context, "../outside")
    assert launched == []


def test_open_python_file_requires_existing_workspace_py_file(
    context, monkeypatch
):
    launched = []
    target = context.safety.workspace / "sample.py"
    target.write_text("print('safe')\n", encoding="utf-8")
    monkeypatch.setattr(
        vscode,
        "_launch_code",
        lambda args: launched.append(args) or "VS Code request started.",
    )

    assert vscode.vscode_open_python_file(context, "sample.py")
    assert launched == [["--reuse-window", str(target)]]
    with pytest.raises(ToolExecutionError, match="existing Python file"):
        vscode.vscode_open_python_file(context, "missing.py")
    with pytest.raises(ToolExecutionError, match="existing Python file"):
        vscode.vscode_open_python_file(context, "sample.txt")


def test_create_file_is_workspace_confined_and_never_overwrites(context):
    (context.safety.workspace / "tests").mkdir()
    result = vscode.vscode_create_file(context, "tests/new_test.py", "print('ok')\n")
    created = context.safety.workspace / "tests" / "new_test.py"
    assert result == {"status": "created", "path": "tests/new_test.py"}
    assert created.read_text(encoding="utf-8") == "print('ok')\n"

    with pytest.raises(ToolExecutionError, match="already exists"):
        vscode.vscode_create_file(context, "tests/new_test.py", "changed")
    with pytest.raises(ToolExecutionError, match="inside the configured workspace"):
        vscode.vscode_create_file(context, "../outside.py", "no")


def test_vscode_shortcut_tools_require_approval_and_verified_window(
    context, monkeypatch
):
    actions = []
    monkeypatch.setattr(vscode, "_active_window", lambda *args: object())
    monkeypatch.setattr(vscode, "_ensure_not_password_field", lambda: None)
    monkeypatch.setattr(
        vscode,
        "_send_shortcut",
        lambda app, title, keys: actions.append((app, title, keys)),
    )

    vscode.vscode_open_terminal(context, "project - Visual Studio Code")
    vscode.vscode_open_command_palette(context, "project - Visual Studio Code")
    assert actions == [
        ("vscode", "project - Visual Studio Code", ("ctrl", "`")),
        ("vscode", "project - Visual Studio Code", ("ctrl", "shift", "p")),
    ]
    with pytest.raises(ToolExecutionError, match="requires approval"):
        vscode.vscode_open_terminal(
            ToolContext(context.safety),
            "project - Visual Studio Code",
        )


def test_run_requires_approved_active_python_file_and_only_sends_run_shortcut(
    context, monkeypatch
):
    target = context.safety.workspace / "test.py"
    target.write_text("print('approved')\n", encoding="utf-8")
    hotkeys = []
    monkeypatch.setattr(vscode, "_active_window", lambda *_args: object())
    monkeypatch.setattr(vscode, "_ensure_not_password_field", lambda: None)
    monkeypatch.setattr(
        vscode,
        "_pyautogui",
        lambda: SimpleNamespace(hotkey=lambda *keys: hotkeys.append(keys)),
    )
    title = "test.py - workspace - Visual Studio Code"

    result = vscode.vscode_run_active_python_file(context, "test.py", title)
    assert result.endswith("test.py.")
    assert hotkeys == [("ctrl", "f5")]

    with pytest.raises(ToolExecutionError, match="not the active"):
        vscode.vscode_run_active_python_file(context, "test.py", "other.py - workspace")
    with pytest.raises(ToolExecutionError, match="requires explicit approval"):
        vscode.vscode_run_active_python_file(
            ToolContext(context.safety),
            "test.py",
            title,
        )


def test_run_refuses_ambiguous_active_file_basename(context, monkeypatch):
    target = context.safety.workspace / "test.py"
    target.write_text("print('approved')\n", encoding="utf-8")
    nested = context.safety.workspace / "nested"
    nested.mkdir()
    (nested / "TEST.PY").write_text("print('different file')\n", encoding="utf-8")
    monkeypatch.setattr(vscode, "_active_window", lambda *_args: object())
    with pytest.raises(ToolExecutionError, match="ambiguous"):
        vscode.vscode_run_active_python_file(
            context,
            "test.py",
            "test.py - workspace - Visual Studio Code",
        )


def test_run_tool_requires_registry_confirmation_and_preview(
    context, monkeypatch, capsys
):
    registry = get_default_registry()
    assert (
        registry.get("vscode_run_active_python_file").risk
        is RiskClassification.CONFIRM
    )
    source = context.safety.workspace / "run_me.py"
    source.write_text("print('review this')\n", encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")

    approved = main._confirm_tool(
        registry.get("vscode_run_active_python_file"),
        {"path": "run_me.py", "window_title": "run_me.py - workspace"},
        str(context.safety.workspace),
    )
    output = capsys.readouterr().out
    assert approved
    assert "print('review this')" in output


def test_all_desktop_operations_registered_without_terminal_command_tool():
    names = {schema["name"] for schema in get_default_registry().schemas()}
    assert "vscode_open_terminal" in names
    assert "vscode_run_active_python_file" in names
    assert not any("command" in name and "palette" not in name for name in names)
