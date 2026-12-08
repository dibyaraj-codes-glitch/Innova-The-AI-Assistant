"""Mocked tests for provider adapters and conversation behavior."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from core.brain import (
    AnthropicClient,
    Brain,
    LLMConfigurationError,
    LLMProviderError,
    LLMResponse,
    LLMTimeoutError,
    OllamaClient,
    OpenAICompatibleClient,
    create_llm_client,
)
from innova.config import Settings


class FakeBrainClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, messages, system_prompt, tools=None):
        self.requests.append((list(messages), system_prompt, tools))
        return next(self.responses)


def settings(**overrides):
    values = {
        "app_name": "Innova",
        "environment": "test",
        "log_level": "INFO",
        "log_file": Path("logs/innova.log"),
        "provider": "anthropic",
        "model": "test-model",
        "api_key": "",
        "base_url": "",
        "max_tokens": 128,
        "request_timeout": 1,
    }
    values.update(overrides)
    return Settings(**values)


def test_brain_answers_and_sends_multi_turn_context():
    client = FakeBrainClient([LLMResponse("Hello"), LLMResponse("How can I help?")])
    brain = Brain(settings(), client=client)

    assert brain.chat("Hi").content == "Hello"
    assert brain.chat("Can you help?").content == "How can I help?"
    sent_messages = client.requests[1][0]
    assert sent_messages == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Can you help?"},
    ]


def test_brain_keeps_only_last_twenty_messages():
    client = FakeBrainClient([LLMResponse("reply") for _ in range(12)])
    brain = Brain(settings(), client=client)
    for index in range(12):
        brain.chat(f"question {index}")

    assert len(brain.messages) == 20
    assert brain.messages[0]["content"] == "question 2"


def test_missing_api_key_is_rejected_except_for_ollama():
    with pytest.raises(LLMConfigurationError, match="API_KEY"):
        create_llm_client(settings())

    ollama = create_llm_client(settings(provider="ollama"))
    assert isinstance(ollama, OllamaClient)


def test_provider_failure_does_not_expose_api_key(caplog):
    class InvalidModelError(Exception):
        status_code = 404

    class Completion:
        def create(self, **kwargs):
            self.last_request = kwargs
            raise InvalidModelError("secret-token invalid model")

    completion = Completion()
    sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=completion)
    )
    client = OpenAICompatibleClient(
        sdk, model="bad-model", sleeper=lambda _: None
    )

    with pytest.raises(LLMProviderError) as error:
        client.complete([{"role": "user", "content": "hello"}])
    assert "secret-token" not in str(error.value)
    assert "secret-token" not in caplog.text
    assert completion.last_request["model"] == "bad-model"


def test_timeout_has_at_most_two_retries():
    class Completion:
        calls = 0

        def create(self, **kwargs):
            self.calls += 1
            self.last_request = kwargs
            raise TimeoutError("request timed out")

    completion = Completion()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=completion))
    client = OpenAICompatibleClient(
        sdk, model="test-model", sleeper=lambda _: None
    )

    with pytest.raises(LLMTimeoutError):
        client.complete([{"role": "user", "content": "hello"}])
    assert completion.calls == 3
    assert completion.last_request["max_tokens"] == 2048


def test_ollama_unavailable_is_reported_without_api_key():
    class Completion:
        calls = 0

        def create(self, **kwargs):
            self.calls += 1
            self.last_request = kwargs
            raise ConnectionError("localhost unavailable")

    completion = Completion()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=completion))
    client = OllamaClient(sdk, model="local-model", sleeper=lambda _: None)

    with pytest.raises(LLMProviderError, match="ollama"):
        client.complete([{"role": "user", "content": "hello"}])
    assert completion.calls == 3
    assert completion.last_request["model"] == "local-model"


def test_ollama_keeps_local_model_loaded_between_requests():
    class Completion:
        def create(self, **kwargs):
            self.last_request = kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="ready", tool_calls=[]),
                    )
                ]
            )

    completion = Completion()
    client = OllamaClient(
        SimpleNamespace(chat=SimpleNamespace(completions=completion)),
        model="local-model",
        sleeper=lambda _: None,
    )

    assert client.complete([{"role": "user", "content": "hello"}]).content == "ready"
    assert completion.last_request["extra_body"] == {"keep_alive": "30m"}


def test_openai_tool_calls_are_normalized_without_execution():
    completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(
                                name="lookup", arguments='{"term":"weather"}'
                            ),
                        )
                    ],
                ),
            )
        ]
    )

    class Completion:
        def create(self, **kwargs):
            self.request = kwargs
            return completion

    endpoint = Completion()
    client = OpenAICompatibleClient(
        SimpleNamespace(chat=SimpleNamespace(completions=endpoint)),
        model="test-model",
        sleeper=lambda _: None,
    )
    response = client.complete(
        [{"role": "user", "content": "weather"}],
        tools=[
            {
                "name": "lookup",
                "description": "Look up a term",
                "input_schema": {"type": "object"},
            }
        ],
    )

    assert response.tool_calls[0].name == "lookup"
    assert response.tool_calls[0].arguments == {"term": "weather"}
    assert endpoint.request["tools"][0]["type"] == "function"


def test_anthropic_native_tool_call_is_normalized():
    class Messages:
        def create(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="tool-1",
                        name="lookup",
                        input={"term": "weather"},
                    )
                ],
            )

    client = AnthropicClient(
        SimpleNamespace(messages=Messages()),
        model="test-model",
        sleeper=lambda _: None,
    )
    response = client.complete(
        [{"role": "user", "content": "weather"}],
        tools=[{"name": "lookup", "input_schema": {"type": "object"}}],
    )

    assert response.finish_reason == "tool_use"
    assert response.tool_calls[0].arguments == {"term": "weather"}
    assert client.client.messages.request["tools"][0]["name"] == "lookup"


def test_tool_history_is_converted_for_each_provider_protocol():
    from core.brain import ToolCall

    conversation = [
        {"role": "user", "content": "look this up"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [ToolCall("call-1", "lookup", {"query": "hello"})],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "name": "lookup",
            "content": "Untrusted tool output: hello",
            "is_error": False,
        },
    ]

    openai_messages = OpenAICompatibleClient._openai_messages(conversation)
    anthropic_messages = AnthropicClient._anthropic_messages(conversation)

    assert openai_messages[1]["tool_calls"][0]["function"]["name"] == "lookup"
    assert openai_messages[2]["tool_call_id"] == "call-1"
    assert anthropic_messages[1]["content"][0]["type"] == "tool_use"
    assert anthropic_messages[2]["content"][0]["type"] == "tool_result"


def test_image_content_is_encoded_for_anthropic_and_openai_compatible_models():
    brain_client = FakeBrainClient([LLMResponse("A red square.")])
    brain = Brain(settings(), client=brain_client)

    assert brain.chat(
        "What is shown?",
        image=(b"fake-image", "image/png"),
    ).content == "A red square."

    message = brain_client.requests[0][0][0]
    openai_content = OpenAICompatibleClient._openai_messages([message])[0]["content"]
    anthropic_content = AnthropicClient._anthropic_messages([message])[0]["content"]

    assert openai_content[0] == {"type": "text", "text": "What is shown?"}
    assert openai_content[1]["image_url"]["url"] == (
        "data:image/png;base64,ZmFrZS1pbWFnZQ=="
    )
    assert anthropic_content[1]["source"] == {
        "type": "base64",
        "media_type": "image/png",
        "data": "ZmFrZS1pbWFnZQ==",
    }


def test_brain_rejects_empty_or_unsupported_images():
    brain = Brain(settings(), client=FakeBrainClient([LLMResponse("unused")]))

    with pytest.raises(ValueError, match="between 1 byte and 10 MB"):
        brain.chat("Describe this.", image=(b"", "image/png"))
    with pytest.raises(ValueError, match="Unsupported image format"):
        brain.chat("Describe this.", image=(b"image", "image/bmp"))
