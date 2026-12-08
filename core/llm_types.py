"""Shared LLM response types, errors, and provider interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
import time
from typing import Any, Callable, Sequence

from core.prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)
ChatMessage = dict[str, Any]
ToolSchema = dict[str, Any]


class LLMError(Exception):
    """Base class for safe, user-facing LLM failures."""


class LLMConfigurationError(LLMError):
    """Raised when provider configuration is incomplete or invalid."""


class LLMProviderError(LLMError):
    """Raised when a provider rejects or cannot complete a request."""


class LLMTimeoutError(LLMProviderError):
    """Raised after provider request timeouts exhaust the retry limit."""


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool call returned by a provider; never executed here."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    """Provider-independent response shape."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None


def value_of(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class LLMClient(ABC):
    """Common provider interface with bounded transient-error retries."""

    provider = "unknown"

    def __init__(
        self,
        model: str,
        max_tokens: int = 2048,
        request_timeout: float = 60,
        retries: int = 2,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout
        self.retries = min(max(retries, 0), 2)
        self._sleep = sleeper

    def complete(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str = SYSTEM_PROMPT,
        tools: Sequence[ToolSchema] | None = None,
    ) -> LLMResponse:
        if not self.model:
            raise LLMConfigurationError("MODEL must be configured.")

        for attempt in range(self.retries + 1):
            try:
                return self._request(messages, system_prompt, tools)
            except Exception as exc:
                if self._is_retryable(exc) and attempt < self.retries:
                    logger.warning(
                        "%s transient request failure (%s); retry %d of %d",
                        self.provider,
                        type(exc).__name__,
                        attempt + 1,
                        self.retries,
                    )
                    self._sleep(0.25 * (2**attempt))
                    continue
                if "timeout" in type(exc).__name__.lower():
                    logger.error("%s request timed out", self.provider)
                    raise LLMTimeoutError(
                        f"{self.provider} request timed out."
                    ) from None
                logger.error(
                    "%s request failed (%s)", self.provider, type(exc).__name__
                )
                raise LLMProviderError(
                    f"{self.provider} request failed ({type(exc).__name__})."
                ) from None
        raise LLMProviderError(f"{self.provider} request failed.")

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        error_name = type(exc).__name__.lower()
        if any(
            part in error_name
            for part in ("timeout", "connection", "connect", "network")
        ):
            return True
        status_code = getattr(exc, "status_code", None)
        return status_code == 429 or (
            isinstance(status_code, int) and status_code >= 500
        )

    @abstractmethod
    def _request(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
        tools: Sequence[ToolSchema] | None,
    ) -> LLMResponse:
        """Perform one provider request and normalize its response."""
