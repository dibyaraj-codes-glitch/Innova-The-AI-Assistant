"""Tests for filesystem workspace and risk safety controls."""

import pytest

from core.safety import RiskClassification, SafetyEngine, SafetyViolation


def test_safety_engine_creates_workspace_and_resolves_relative_path(tmp_path):
    workspace = tmp_path / "workspace"
    safety = SafetyEngine(workspace)

    assert workspace.is_dir()
    assert safety.resolve_path("src/hello.py") == workspace / "src" / "hello.py"
    assert {level.value for level in RiskClassification} == {
        "SAFE", "CONFIRM", "BLOCKED"
    }


@pytest.mark.parametrize("path", ["../outside.txt", "..\\outside.txt", "C:\\Windows\\win.ini"])
def test_rejects_traversal_and_absolute_paths(tmp_path, path):
    safety = SafetyEngine(tmp_path / "workspace")

    with pytest.raises(SafetyViolation):
        safety.resolve_path(path)


def test_rejects_workspaces_that_overlap_protected_directories(tmp_path):
    protected = tmp_path / "protected"

    with pytest.raises(SafetyViolation, match="protected"):
        SafetyEngine(protected / "workspace", protected_paths={protected})


def test_rejects_symlink_traversal(tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    outside.mkdir()
    safety = SafetyEngine(workspace)
    link = workspace / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is not permitted in this environment")

    with pytest.raises(SafetyViolation, match="Symbolic links"):
        safety.resolve_path("escape/secret.txt")
