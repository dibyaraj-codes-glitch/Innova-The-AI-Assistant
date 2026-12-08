"""Tests for tool registration, validation, execution, and logging."""

import logging
import json

import pytest

from core.safety import RiskClassification, SafetyEngine
from tools.registry import (
    ToolRegistry,
    ToolRegistrationError,
    get_default_registry,
    tool,
)


_VALUE_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "string"}},
    "required": ["value"],
    "additionalProperties": False,
}


def test_decorator_registers_schema_and_safe_tool(tmp_path):
    registry = ToolRegistry()

    @tool(
        name="echo",
        description="Return a value.",
        input_schema=_VALUE_SCHEMA,
        registry=registry,
    )
    def echo(_context, value):
        del _context
        return {"value": value}

    result = registry.dispatch(
        "echo", {"value": "hello"}, SafetyEngine(tmp_path / "workspace")
    )

    assert registry.schemas()[0]["name"] == "echo"
    assert result.content == '{"value": "hello"}'
    assert not result.is_error


def test_dispatch_rejects_invalid_json_schema_arguments(tmp_path):
    registry = ToolRegistry()
    calls = []

    @tool(
        name="validated",
        description="Requires a string value.",
        input_schema=_VALUE_SCHEMA,
        registry=registry,
    )
    def validated(_context, value):
        del _context
        calls.append(value)
        return value

    result = registry.dispatch(
        "validated", {"value": 7}, SafetyEngine(tmp_path / "workspace")
    )

    assert result.is_error
    assert calls == []


def test_confirm_tools_require_explicit_approval(tmp_path):
    registry = ToolRegistry()
    calls = []

    @tool(
        name="confirm_action",
        description="A confirmation-gated test action.",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        risk="CONFIRM",
        registry=registry,
    )
    def confirm_action(_context):
        del _context
        calls.append(True)
        return "approved"

    safety = SafetyEngine(tmp_path / "workspace")
    denied = registry.dispatch("confirm_action", {}, safety)
    approved = registry.dispatch(
        "confirm_action", {}, safety,
        confirmation=lambda definition, arguments: (
            not arguments and definition.name == "confirm_action"
        ),
    )

    assert denied.is_error
    assert approved.content == "approved"
    assert calls == [True]


def test_confirm_callback_keeps_legacy_one_argument_compatibility(tmp_path):
    registry = ToolRegistry()

    @tool(
        name="legacy_confirm",
        description="A legacy one-argument confirmation callback.",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        risk="CONFIRM",
        registry=registry,
    )
    def legacy_confirm(_context):
        del _context
        return "approved"

    result = registry.dispatch(
        "legacy_confirm",
        {},
        SafetyEngine(tmp_path / "workspace"),
        confirmation=lambda definition: definition.name == "legacy_confirm",
    )

    assert result.content == "approved"
    assert not result.is_error


def test_blocked_tools_never_execute(tmp_path):
    registry = ToolRegistry()
    calls = []

    @tool(
        name="blocked_action",
        description="Must never run.",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        risk=RiskClassification.BLOCKED,
        registry=registry,
    )
    def blocked_action(_context):
        del _context
        calls.append(True)

    result = registry.dispatch(
        "blocked_action", {}, SafetyEngine(tmp_path / "workspace"),
        confirmation=lambda definition, arguments: (
            not arguments and definition.name == "blocked_action"
        ),
    )

    assert result.is_error
    assert calls == []


def test_registration_rejects_duplicate_names_and_invalid_schemas():
    registry = ToolRegistry()
    from tools.registry import ToolDefinition

    definition = ToolDefinition(
        "same", "description", {"type": "object"}, RiskClassification.SAFE,
        lambda context: context.safety.workspace.name,
    )
    registry.register(definition)
    with pytest.raises(ToolRegistrationError):
        registry.register(definition)
    with pytest.raises(ToolRegistrationError):
        ToolRegistry().register(
            ToolDefinition(
                "bad", "description", {"type": "not-json-schema"},
                RiskClassification.SAFE,
                lambda context: context.safety.workspace.name,
            )
        )
    with pytest.raises(ToolRegistrationError):
        ToolRegistry().register(
            ToolDefinition(
                "bad-risk", "description", {"type": "object"}, "unexpected",
                lambda context: context.safety.workspace.name,
            )
        )


def test_file_tools_create_read_list_and_never_overwrite(tmp_path):
    registry = get_default_registry()
    safety = SafetyEngine(tmp_path / "workspace")

    created = registry.dispatch(
        "write_file",
        {"path": "hello.py", "content": 'print("hello")\n'},
        safety,
    )
    read = registry.dispatch("read_file", {"path": "hello.py"}, safety)
    listing = registry.dispatch("list_dir", {}, safety)
    repeated = registry.dispatch(
        "write_file", {"path": "hello.py", "content": "changed"}, safety
    )
    folder = registry.dispatch("create_folder", {"path": "src/new"}, safety)

    assert not created.is_error
    assert json.loads(read.content)["content"] == 'print("hello")\n'
    assert "hello.py" in listing.content
    assert repeated.is_error
    assert (safety.workspace / "hello.py").read_text(encoding="utf-8") == (
        'print("hello")\n'
    )
    assert not folder.is_error
    assert (safety.workspace / "src" / "new").is_dir()


def test_file_tools_reject_path_escape_and_do_not_log_file_contents(
    tmp_path, caplog
):
    registry = get_default_registry()
    safety = SafetyEngine(tmp_path / "workspace")
    secret = "never-log-this-file-content"

    with caplog.at_level(logging.INFO):
        result = registry.dispatch(
            "write_file", {"path": "../outside.txt", "content": secret}, safety
        )

    assert result.is_error
    assert secret not in caplog.text
    assert not (tmp_path / "outside.txt").exists()


def test_unknown_or_unregistered_delete_tool_is_rejected(tmp_path):
    registry = get_default_registry()
    result = registry.dispatch(
        "delete_file", {"path": "hello.py"}, SafetyEngine(tmp_path / "workspace")
    )

    assert result.is_error
    assert "delete_file" not in {schema["name"] for schema in registry.schemas()}
    assert not any("delete" in schema["name"] for schema in registry.schemas())


def test_system_information_tools_are_registered(tmp_path):
    registry = get_default_registry()
    names = {schema["name"] for schema in registry.schemas()}

    assert {
        "current_date", "current_time", "cpu_usage", "ram_usage",
        "battery_status", "operating_system_info",
    } <= names

    safety = SafetyEngine(tmp_path / "workspace")
    for name in names.intersection(
        {
            "current_date", "current_time", "cpu_usage", "ram_usage",
            "battery_status", "operating_system_info",
        }
    ):
        result = registry.dispatch(name, {}, safety)
        assert not result.is_error
