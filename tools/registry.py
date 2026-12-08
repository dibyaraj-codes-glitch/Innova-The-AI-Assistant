"""Tool registration, JSON-schema validation, safety checks, and dispatch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from inspect import signature
import json
import logging
from typing import TYPE_CHECKING, Any, Callable

from jsonschema import Draft202012Validator, ValidationError

from core.safety import RiskClassification, SafetyEngine

if TYPE_CHECKING:
    from core.brain import Brain

logger = logging.getLogger(__name__)


class ToolRegistrationError(ValueError):
    """Raised when a tool definition is invalid or duplicated."""


class ToolExecutionError(Exception):
    """Raised by a tool for an expected, safe-to-report failure."""


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    risk: RiskClassification
    function: Callable[..., Any]


ConfirmationCallback = Callable[..., bool]


def invoke_confirmation(
    callback: ConfirmationCallback | None,
    definition: ToolDefinition,
    arguments: dict[str, Any],
) -> bool:
    """Call new two-argument handlers while retaining legacy one-argument ones."""
    if callback is None:
        return False
    try:
        callback_signature = signature(callback)
    except (TypeError, ValueError):
        return callback(definition)
    try:
        callback_signature.bind(definition, arguments)
    except TypeError:
        return callback(definition)
    return callback(definition, arguments)


@dataclass(frozen=True)
class ToolContext:
    safety: SafetyEngine
    approved: bool = False
    confirmation: ConfirmationCallback | None = None
    brain: Brain | None = None


@dataclass(frozen=True)
class ToolResult:
    name: str
    content: str
    is_error: bool = False


class ToolRegistry:
    """Central registry and dispatcher for explicitly registered tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        if not definition.name or not definition.description:
            raise ToolRegistrationError("Tool name and description are required.")
        if definition.name in self._tools:
            raise ToolRegistrationError("Tool names must be unique.")
        try:
            risk = RiskClassification(definition.risk)
        except (TypeError, ValueError):
            raise ToolRegistrationError("Tool risk classification is invalid.") from None
        if risk is not definition.risk:
            definition = ToolDefinition(
                definition.name,
                definition.description,
                definition.input_schema,
                risk,
                definition.function,
            )
        try:
            Draft202012Validator.check_schema(definition.input_schema)
        except Exception:
            raise ToolRegistrationError("Tool input schema is invalid.") from None
        self._tools[definition.name] = definition

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": item.name,
                "description": item.description,
                "input_schema": deepcopy(item.input_schema),
            }
            for item in self._tools.values()
        ]

    def dispatch(
        self,
        name: str,
        arguments: Any,
        safety: SafetyEngine,
        confirmation: ConfirmationCallback | None = None,
        brain: Brain | None = None,
    ) -> ToolResult:
        definition = self.get(name)
        if definition is None:
            logger.info("Tool invocation requested: unknown")
            return self._reject("unknown", "unknown tool", "Unknown tool.")

        logger.info("Tool invocation started: %s", definition.name)
        if definition.risk is RiskClassification.BLOCKED:
            return self._reject(
                definition.name, "blocked by policy", "Tool is blocked by safety policy."
            )
        try:
            Draft202012Validator(definition.input_schema).validate(arguments)
        except ValidationError:
            return self._reject(
                definition.name, "invalid arguments", "Tool arguments are invalid."
            )

        approved = False
        if definition.risk is RiskClassification.CONFIRM:
            try:
                approved = invoke_confirmation(
                    confirmation, definition, arguments
                )
            except Exception as exc:
                logger.warning(
                    "Tool confirmation failed: %s (%s)",
                    definition.name,
                    type(exc).__name__,
                )
                approved = False
            if not approved:
                return self._reject(
                    definition.name,
                    "approval not granted",
                    "User approval was not granted.",
                )

        try:
            value = definition.function(
                ToolContext(safety, approved, confirmation, brain), **arguments
            )
            content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        except ToolExecutionError as exc:
            logger.info("Tool result: %s status=error", definition.name)
            return ToolResult(definition.name, str(exc), is_error=True)
        except Exception as exc:
            logger.error(
                "Tool result: %s failed (%s)",
                definition.name,
                type(exc).__name__,
            )
            return ToolResult(
                definition.name, "Tool execution failed.", is_error=True
            )

        logger.info(
            "Tool result: %s status=success output_length=%d",
            definition.name,
            len(content),
        )
        return ToolResult(definition.name, content)

    @staticmethod
    def _reject(name: str, reason: str, response: str) -> ToolResult:
        logger.warning("Tool rejected: %s reason=%s", name, reason)
        logger.info("Tool result: %s status=rejected", name)
        return ToolResult(name, response, is_error=True)


DEFAULT_REGISTRY = ToolRegistry()


def tool(
    *,
    name: str,
    description: str,
    input_schema: dict[str, Any],
    risk: RiskClassification | str = RiskClassification.SAFE,
    registry: ToolRegistry | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a function with its provider schema and execution risk."""
    target_registry = registry if registry is not None else DEFAULT_REGISTRY

    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        target_registry.register(
            ToolDefinition(name, description, deepcopy(input_schema), risk, function)
        )
        return function

    return decorate


def get_default_registry() -> ToolRegistry:
    """Load built-ins once and return the shared registry."""
    from importlib import import_module

    import_module("tools.files")
    import_module("tools.system_info")
    import_module("tools.code_runner")
    import_module("tools.debugger")
    import_module("tools.pc_control")
    import_module("tools.vscode")
    import_module("tools.web")
    return DEFAULT_REGISTRY
