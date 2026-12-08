"""Anthropic and OpenAI-compatible provider adapters."""

import base64
import json
from typing import Any, Sequence

from core.llm_types import (
    ChatMessage,
    LLMClient,
    LLMConfigurationError,
    LLMResponse,
    ToolCall,
    ToolSchema,
    value_of,
)
from innova.config import Settings


class AnthropicClient(LLMClient):
    """Anthropic Messages API adapter with native tool-call normalization."""

    provider = "anthropic"

    def __init__(self, client: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.client = client

    def _request(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
        tools: Sequence[ToolSchema] | None,
    ) -> LLMResponse:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system_prompt,
            "messages": self._anthropic_messages(messages),
        }
        if tools:
            request["tools"] = list(tools)
        result = self.client.messages.create(**request)
        text: list[str] = []
        calls: list[ToolCall] = []
        for block in value_of(result, "content", []):
            block_type = value_of(block, "type")
            if block_type == "text":
                text.append(value_of(block, "text", ""))
            elif block_type == "tool_use":
                call_id = value_of(block, "id")
                name = value_of(block, "name")
                arguments = value_of(block, "input")
                if not call_id or not name or not isinstance(arguments, dict):
                    raise ValueError("Malformed Anthropic tool call")
                calls.append(ToolCall(call_id, name, arguments))
        return LLMResponse(
            content="".join(text),
            tool_calls=calls,
            finish_reason=value_of(result, "stop_reason"),
        )

    @staticmethod
    def _anthropic_messages(messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        converted: list[ChatMessage] = []
        for message in messages:
            role = message["role"]
            if role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": message["tool_call_id"],
                    "content": message["content"],
                    "is_error": message.get("is_error", False),
                }
                if (
                    converted
                    and converted[-1]["role"] == "user"
                    and isinstance(converted[-1]["content"], list)
                ):
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
                continue
            if role == "assistant" and message.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if message.get("content"):
                    blocks.append({"type": "text", "text": message["content"]})
                for call in message["tool_calls"]:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": value_of(call, "id"),
                            "name": value_of(call, "name"),
                            "input": value_of(call, "arguments", {}),
                        }
                    )
                converted.append({"role": "assistant", "content": blocks})
                continue
            content = message["content"]
            if role == "user" and isinstance(content, list):
                content = AnthropicClient._anthropic_content(content)
            converted.append({"role": role, "content": content})
        return converted

    @staticmethod
    def _anthropic_content(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for block in content:
            if block.get("type") == "image":
                data = block.get("data")
                media_type = block.get("media_type")
                if not isinstance(data, bytes) or not isinstance(media_type, str):
                    raise ValueError("Malformed image content")
                converted.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64.b64encode(data).decode("ascii"),
                        },
                    }
                )
            elif block.get("type") == "text":
                converted.append({"type": "text", "text": block.get("text", "")})
            else:
                raise ValueError("Unsupported message content")
        return converted


class OpenAICompatibleClient(LLMClient):
    """OpenAI chat-completions adapter, also used for Ollama's API."""

    provider = "openai"

    def __init__(self, client: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.client = client

    def _request(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
        tools: Sequence[ToolSchema] | None,
    ) -> LLMResponse:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                *self._openai_messages(messages),
            ],
        }
        if tools:
            request["tools"] = [self._openai_tool(tool) for tool in tools]
        provider_options: dict[str, Any] = {}
        if self.provider == "ollama":
            provider_options["extra_body"] = {"keep_alive": "30m"}
        result = self.client.chat.completions.create(**request, **provider_options)
        choices = value_of(result, "choices", [])
        if not choices:
            raise ValueError("Provider returned no completion choices")
        choice = choices[0]
        message = value_of(choice, "message", {})
        calls = [
            self._normalize_tool_call(call)
            for call in (value_of(message, "tool_calls", None) or [])
        ]
        return LLMResponse(
            content=value_of(message, "content", "") or "",
            tool_calls=calls,
            finish_reason=value_of(choice, "finish_reason"),
        )

    @staticmethod
    def _openai_messages(messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        converted: list[ChatMessage] = []
        for message in messages:
            role = message["role"]
            if role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message["tool_call_id"],
                        "content": message["content"],
                    }
                )
            elif role == "assistant" and message.get("tool_calls"):
                calls = []
                for call in message["tool_calls"]:
                    calls.append(
                        {
                            "id": value_of(call, "id"),
                            "type": "function",
                            "function": {
                                "name": value_of(call, "name"),
                                "arguments": json.dumps(
                                    value_of(call, "arguments", {}),
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    )
                converted.append(
                    {
                        "role": "assistant",
                        "content": message.get("content") or None,
                        "tool_calls": calls,
                    }
                )
            else:
                content = message["content"]
                if role == "user" and isinstance(content, list):
                    content = OpenAICompatibleClient._openai_content(content)
                converted.append({"role": role, "content": content})
        return converted

    @staticmethod
    def _openai_content(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for block in content:
            if block.get("type") == "image":
                data = block.get("data")
                media_type = block.get("media_type")
                if not isinstance(data, bytes) or not isinstance(media_type, str):
                    raise ValueError("Malformed image content")
                image_data = base64.b64encode(data).decode("ascii")
                converted.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{image_data}"
                        },
                    }
                )
            elif block.get("type") == "text":
                converted.append({"type": "text", "text": block.get("text", "")})
            else:
                raise ValueError("Unsupported message content")
        return converted

    @staticmethod
    def _openai_tool(tool: ToolSchema) -> ToolSchema:
        if tool.get("type") == "function":
            return tool
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object"}),
            },
        }

    @staticmethod
    def _normalize_tool_call(call: Any) -> ToolCall:
        function = value_of(call, "function", {})
        call_id = value_of(call, "id")
        name = value_of(function, "name")
        arguments = value_of(function, "arguments", "{}")
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not call_id or not name or not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        return ToolCall(call_id, name, arguments)


class OllamaClient(OpenAICompatibleClient):
    """OpenAI-compatible local Ollama adapter."""

    provider = "ollama"


def create_llm_client(settings: Settings) -> LLMClient:
    """Construct the configured official SDK adapter."""
    provider = settings.provider.lower()
    if not settings.model:
        raise LLMConfigurationError("MODEL must be configured.")
    if provider in {"anthropic", "openai"} and not settings.api_key:
        raise LLMConfigurationError(f"API_KEY is required for {provider}.")

    common = {
        "model": settings.model,
        "max_tokens": settings.max_tokens,
        "request_timeout": settings.request_timeout,
    }
    if provider == "anthropic":
        from anthropic import Anthropic

        options: dict[str, Any] = {
            "api_key": settings.api_key,
            "timeout": settings.request_timeout,
            "max_retries": 0,
        }
        if settings.base_url:
            options["base_url"] = settings.base_url
        return AnthropicClient(Anthropic(**options), **common)

    if provider in {"openai", "ollama"}:
        from openai import OpenAI

        options = {
            "api_key": settings.api_key or "ollama",
            "timeout": settings.request_timeout,
            "max_retries": 0,
        }
        if provider == "ollama":
            options["base_url"] = settings.base_url or "http://localhost:11434/v1"
            return OllamaClient(OpenAI(**options), **common)
        if settings.base_url:
            options["base_url"] = settings.base_url
        return OpenAICompatibleClient(OpenAI(**options), **common)

    raise LLMConfigurationError(f"Unsupported provider: {provider}.")
