"""Tests for supervised debugging and backup handling."""

from core.brain import Brain
from core.llm_types import LLMResponse
from core.safety import SafetyEngine
from innova.config import Settings
from tools.code_runner import ExecutionApprovalRequired
from tools.debugger import debug_file


class FakeClient:
    provider = "test"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def complete(self, messages, system_prompt, tools=None):
        del messages, system_prompt, tools
        self.calls += 1
        response = self.responses.pop(0)
        return response if isinstance(response, LLMResponse) else LLMResponse(response)


def _brain(client, tmp_path):
    return Brain(
        settings=Settings(
            app_name="Innova",
            environment="test",
            log_level="INFO",
            log_file=tmp_path / "innova.log",
        ),
        client=client,
    )


def test_successful_script_needs_no_correction(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "hello.py").write_text("print('hello')\n", encoding="utf-8")
    client = FakeClient([])
    requests = []

    result = debug_file(
        "hello.py",
        safety=SafetyEngine(workspace),
        approved=True,
        brain=_brain(client, tmp_path),
        confirmation=lambda definition, arguments: requests.append(
            (definition.name, arguments)
        ) or True,
    )

    assert result.status == "success"
    assert result.execution.stdout.strip() == "hello"
    assert client.calls == 0
    assert requests == []


def test_valid_correction_requires_approval_and_creates_backup(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original = "print(1 / 0)\n"
    source_path = workspace / "broken.py"
    source_path.write_text(original, encoding="utf-8")
    client = FakeClient(["print('fixed')\n"])
    approvals = []

    def approve(definition, arguments):
        approvals.append((definition.name, arguments))
        return definition.name == "apply_code_correction"

    result = debug_file(
        "broken.py",
        safety=SafetyEngine(workspace),
        approved=True,
        brain=_brain(client, tmp_path),
        confirmation=approve,
    )

    assert result.status == "fixed"
    assert result.attempts == 2
    assert source_path.read_text(encoding="utf-8") == "print('fixed')\n"
    assert len(result.backups) == 1
    assert (workspace / result.backups[0]).read_text(encoding="utf-8") == original
    assert approvals[0][0] == "apply_code_correction"
    assert client.calls == 1


def test_invalid_or_unapproved_correction_never_changes_original(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original = "raise RuntimeError('broken')\n"
    source_path = workspace / "broken.py"
    source_path.write_text(original, encoding="utf-8")

    invalid = debug_file(
        "broken.py",
        safety=SafetyEngine(workspace),
        approved=True,
        brain=_brain(FakeClient(["if True:\n"]), tmp_path),
        confirmation=lambda definition, arguments: (
            definition.name == "apply_code_correction"
            and arguments.get("path") == "broken.py"
        ),
    )
    assert invalid.status == "invalid_correction"
    assert source_path.read_text(encoding="utf-8") == original
    assert not list(workspace.glob("*.bak"))

    denied = debug_file(
        "broken.py",
        safety=SafetyEngine(workspace),
        approved=True,
        brain=_brain(FakeClient(["print('fixed')\n"]), tmp_path),
        confirmation=lambda definition, arguments: (
            definition.name == "apply_code_correction"
            and arguments.get("path") == "never.py"
        ),
    )
    assert denied.status == "approval_denied"
    assert source_path.read_text(encoding="utf-8") == original
    assert not list(workspace.glob("*.bak"))


def test_truncated_provider_response_is_rejected(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original = "raise RuntimeError('broken')\n"
    source_path = workspace / "broken.py"
    source_path.write_text(original, encoding="utf-8")

    result = debug_file(
        "broken.py",
        safety=SafetyEngine(workspace),
        approved=True,
        brain=_brain(
            FakeClient([LLMResponse("print('plausible')\n", finish_reason="length")]),
            tmp_path,
        ),
        confirmation=lambda definition, arguments: (
            definition.name == "apply_code_correction" and bool(arguments)
        ),
    )

    assert result.status == "invalid_correction"
    assert source_path.read_text(encoding="utf-8") == original
    assert not list(workspace.glob("*.bak"))


def test_debugger_requires_approval_and_caps_attempts(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "broken.py").write_text(
        "raise RuntimeError('still broken')\n", encoding="utf-8"
    )
    safety = SafetyEngine(workspace)

    try:
        debug_file("broken.py", safety=safety)
    except ExecutionApprovalRequired:
        pass
    else:
        raise AssertionError("debug_file should require explicit approval")

    client = FakeClient(
        ["raise RuntimeError('still broken')\n", "raise RuntimeError('still broken')\n"]
    )
    result = debug_file(
        "broken.py",
        max_attempts=3,
        safety=safety,
        approved=True,
        brain=_brain(client, tmp_path),
        confirmation=lambda definition, arguments: (
            definition.name == "apply_code_correction"
            and bool(arguments.get("content"))
        ),
    )

    assert result.status == "failed"
    assert result.attempts == 3
    assert client.calls == 2
    assert len(result.backups) == 2
