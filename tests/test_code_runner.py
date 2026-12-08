"""Tests for confirmation-gated workspace Python execution."""

import json

import pytest

from core.safety import RiskClassification, SafetyEngine
from tools.code_runner import (
    CodeRunnerError,
    ExecutionApprovalRequired,
    run_python_file,
)
from tools.registry import get_default_registry


def _write_script(workspace, name, source):
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / name
    path.write_text(source, encoding="utf-8")
    return path


def test_runs_python_and_captures_output(tmp_path):
    workspace = tmp_path / "workspace"
    _write_script(workspace, "hello.py", "print('hello')\n")

    result = run_python_file(
        "hello.py", safety=SafetyEngine(workspace), approved=True
    )

    assert result.succeeded
    assert result.stdout.strip() == "hello"
    assert result.stderr == ""


def test_requires_explicit_approval(tmp_path):
    workspace = tmp_path / "workspace"
    _write_script(workspace, "hello.py", "print('hello')\n")

    with pytest.raises(ExecutionApprovalRequired, match="Explicit approval"):
        run_python_file("hello.py", safety=SafetyEngine(workspace))


def test_returns_syntax_and_runtime_errors(tmp_path):
    workspace = tmp_path / "workspace"
    _write_script(workspace, "syntax.py", "if True print('bad')\n")
    _write_script(workspace, "runtime.py", "raise RuntimeError('broken')\n")
    safety = SafetyEngine(workspace)

    syntax = run_python_file("syntax.py", safety=safety, approved=True)
    runtime = run_python_file("runtime.py", safety=safety, approved=True)

    assert syntax.exit_code != 0
    assert "SyntaxError" in syntax.stderr
    assert runtime.exit_code != 0
    assert "RuntimeError: broken" in runtime.stderr


def test_missing_file_and_invalid_path_are_reported(tmp_path):
    workspace = tmp_path / "workspace"
    safety = SafetyEngine(workspace)

    missing = run_python_file("missing.py", safety=safety, approved=True)

    assert missing.exit_code == 2
    assert "does not exist" in missing.stderr
    with pytest.raises(CodeRunnerError, match="inside the Innova workspace"):
        run_python_file("..\\outside.py", safety=safety, approved=True)
    with pytest.raises(CodeRunnerError, match="Only Python"):
        run_python_file("notes.txt", safety=safety, approved=True)


def test_timeout_stops_execution(tmp_path):
    workspace = tmp_path / "workspace"
    _write_script(workspace, "slow.py", "import time\ntime.sleep(5)\n")

    result = run_python_file(
        "slow.py", timeout=0.2, safety=SafetyEngine(workspace), approved=True
    )

    assert result.timed_out
    assert not result.succeeded


def test_output_is_bounded(tmp_path):
    workspace = tmp_path / "workspace"
    _write_script(workspace, "large.py", "print('x' * 100000)\n")

    result = run_python_file(
        "large.py", safety=SafetyEngine(workspace), approved=True
    )

    assert result.output_truncated
    assert len(result.stdout.encode("utf-8")) <= 32_768


def test_workspace_local_imports_remain_available(tmp_path):
    workspace = tmp_path / "workspace"
    _write_script(workspace, "helper.py", "VALUE = 'import works'\n")
    _write_script(workspace, "main.py", "import helper\nprint(helper.VALUE)\n")

    result = run_python_file(
        "main.py", safety=SafetyEngine(workspace), approved=True
    )

    assert result.succeeded
    assert result.stdout.strip() == "import works"


def test_timeout_must_be_within_limit(tmp_path):
    safety = SafetyEngine(tmp_path / "workspace")

    with pytest.raises(CodeRunnerError, match="Timeout"):
        run_python_file("hello.py", timeout=31, safety=safety, approved=True)


def test_registered_runner_requires_and_receives_confirmation(tmp_path):
    workspace = tmp_path / "workspace"
    _write_script(workspace, "hello.py", "print('confirmed')\n")
    registry = get_default_registry()
    safety = SafetyEngine(workspace)
    definition = registry.get("run_python_file")

    assert definition is not None
    assert definition.risk is RiskClassification.CONFIRM
    denied = registry.dispatch("run_python_file", {"path": "hello.py"}, safety)
    approved = registry.dispatch(
        "run_python_file",
        {"path": "hello.py"},
        safety,
        confirmation=lambda tool_definition, arguments: (
            tool_definition.name == "run_python_file"
            and arguments.get("path") == "hello.py"
        ),
    )

    assert denied.is_error
    assert json.loads(approved.content)["stdout"].strip() == "confirmed"
