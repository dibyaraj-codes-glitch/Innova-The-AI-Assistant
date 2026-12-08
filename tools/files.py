"""Create-only, workspace-confined file tools."""

from pathlib import Path
from typing import Any

from core.safety import RiskClassification, SafetyViolation
from tools.registry import ToolContext, ToolExecutionError, tool

_MAX_FILE_BYTES = 1_000_000
_MAX_DIRECTORY_ENTRIES = 200


def _resolve(context: ToolContext, path: str) -> Path:
    try:
        return context.safety.resolve_path(path)
    except (SafetyViolation, OSError, ValueError):
        raise ToolExecutionError(
            "Path is not allowed or is outside the Innova workspace."
        ) from None


@tool(
    name="write_file",
    description="Create a new UTF-8 file inside the Innova workspace; never overwrites.",
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1},
            "content": {"type": "string", "maxLength": _MAX_FILE_BYTES},
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def write_file(context: ToolContext, path: str, content: str) -> dict[str, Any]:
    target = _resolve(context, path)
    if target.exists():
        raise ToolExecutionError("File already exists; overwriting is not allowed.")
    if len(content.encode("utf-8")) > _MAX_FILE_BYTES:
        raise ToolExecutionError("File exceeds the allowed size.")
    if not target.parent.is_dir():
        raise ToolExecutionError("Parent folder does not exist.")
    try:
        with target.open("x", encoding="utf-8", newline="") as file:
            file.write(content)
    except FileExistsError:
        raise ToolExecutionError(
            "File already exists; overwriting is not allowed."
        ) from None
    except OSError:
        raise ToolExecutionError("File could not be created.") from None
    return {
        "status": "created",
        "path": target.relative_to(context.safety.workspace).as_posix(),
        "content": content,
    }


@tool(
    name="read_file",
    description="Read a UTF-8 text file inside the Innova workspace.",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string", "minLength": 1}},
        "required": ["path"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def read_file(context: ToolContext, path: str) -> dict[str, str]:
    target = _resolve(context, path)
    if not target.is_file():
        raise ToolExecutionError("File does not exist in the workspace.")
    try:
        if target.stat().st_size > _MAX_FILE_BYTES:
            raise ToolExecutionError("File exceeds the read limit.")
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ToolExecutionError("Only UTF-8 text files can be read.") from None
    except OSError:
        raise ToolExecutionError("File could not be read.") from None
    return {
        "path": target.relative_to(context.safety.workspace).as_posix(),
        "content": content,
    }


@tool(
    name="list_dir",
    description="List names and types of entries in a workspace directory.",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string", "default": "."}},
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def list_dir(context: ToolContext, path: str = ".") -> dict[str, Any]:
    target = _resolve(context, path)
    if not target.is_dir():
        raise ToolExecutionError("Directory does not exist in the workspace.")
    try:
        entries = sorted(target.iterdir(), key=lambda entry: entry.name.casefold())
    except OSError:
        raise ToolExecutionError("Directory could not be listed.") from None
    visible = entries[:_MAX_DIRECTORY_ENTRIES]
    return {
        "path": target.relative_to(context.safety.workspace).as_posix() or ".",
        "entries": [
            {
                "name": entry.name,
                "type": "link" if entry.is_symlink() else "directory" if entry.is_dir() else "file",
            }
            for entry in visible
        ],
        "truncated": len(entries) > len(visible),
    }


@tool(
    name="create_folder",
    description="Create a folder within the Innova workspace.",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string", "minLength": 1}},
        "required": ["path"],
        "additionalProperties": False,
    },
    risk=RiskClassification.SAFE,
)
def create_folder(context: ToolContext, path: str) -> dict[str, str]:
    target = _resolve(context, path)
    if target.exists():
        if target.is_dir():
            return {
                "status": "exists",
                "path": target.relative_to(context.safety.workspace).as_posix(),
            }
        raise ToolExecutionError("A file already exists at that path.")
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise ToolExecutionError("Folder could not be created.") from None
    return {
        "status": "created",
        "path": target.relative_to(context.safety.workspace).as_posix(),
    }
