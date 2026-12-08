"""Loopback browser chat tests without external provider requests."""

from concurrent.futures import ThreadPoolExecutor
import errno
import json
from pathlib import Path
from threading import Thread
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from core.agent import Agent
from core.brain import Brain, LLMResponse
from core.memory import MemoryStore
from innova.config import Settings
from ui.web_server import (
    BrowserChatService,
    BrowserChatUnavailable,
    BrowserVoiceError,
    create_chat_service,
    create_local_server,
    run_web_app,
)
from voice.stt import TranscriptionResult


class FakeAgent:
    def respond(self, message):
        return f"Local response: {message}"


class FakeSpeechToText:
    def load_model(self):
        pass

    def transcribe(self, pcm_audio):
        assert pcm_audio
        return TranscriptionResult(text="voice test")


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        app_name="Innova",
        environment="test",
        log_level="INFO",
        log_file=tmp_path / "innova.log",
        provider="ollama",
        model="local-model",
        base_url="http://127.0.0.1:11434/v1",
        app_data_dir=tmp_path / "data",
        workspace_dir=tmp_path / "workspace",
    )


@pytest.fixture
def local_server(tmp_path):
    memory = MemoryStore(tmp_path / "data")
    memory.save_message("user", "Earlier question")
    memory.save_message("assistant", "Earlier answer")
    service = BrowserChatService(
        FakeAgent(),
        FakeSpeechToText,
        memory=memory,
    )
    server = create_local_server(service, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address, port = server.server_address
    try:
        yield f"http://{address}:{port}", port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_browser_page_and_chat_endpoint(local_server):
    base_url, port = local_server
    with urlopen(base_url + "/") as response:
        page = response.read().decode("utf-8")
        assert response.status == 200
        assert "LOCAL BROWSER ASSISTANT" in page
        assert "Paste a website address by itself to open it in a new tab" in page
        assert "Links in replies are clickable" in page
        assert "window.open(url, \"_blank\", \"noopener,noreferrer\")" in page
        assert "Desktop controls and code" in page
        assert "execution are unavailable in browser mode" in page
        assert "Chat setup is incomplete." in page
        assert '"/api/history?after_id="' in page
        assert 'id="new-chat"' in page
        assert 'fetch("/api/new-chat"' in page
        assert "--background: #101112" in page
        assert "background: var(--surface-inset)" in page
        assert "function renderMarkdown(container, text, linkify)" in page
        assert 'block.className = "code-block"' in page
        assert 'id="voice"' in page
        assert "getUserMedia" in page
        assert "function speakResponse(text)" in page
        assert "window.speechSynthesis.speak(utterance)" in page
        assert "Microphone access was denied" in page
        assert response.headers["Content-Security-Policy"]

    with urlopen(base_url + "/api/history") as response:
        assert json.loads(response.read()) == {
            "messages": [
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ]
        }

    new_chat = Request(base_url + "/api/new-chat", method="POST")
    with urlopen(new_chat) as response:
        assert json.loads(response.read()) == {"after_id": 2}

    with urlopen(base_url + "/api/history?after_id=2") as response:
        assert json.loads(response.read()) == {"messages": []}

    with urlopen(base_url + "/api/status") as response:
        assert json.loads(response.read()) == {
            "configured": True,
            "voice_available": True,
        }

    with urlopen(base_url + "/api/health") as response:
        assert json.loads(response.read()) == {"service": "INNOVA", "status": "ok"}
        assert response.headers["Cache-Control"] == "no-store"

    payload = json.dumps({"message": "Explain recursion"}).encode("utf-8")
    request = Request(
        base_url + "/api/chat",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
        },
        method="POST",
    )
    with urlopen(request) as response:
        assert json.loads(response.read()) == {
            "response": "Local response: Explain recursion"
        }


def test_local_voice_endpoint_transcribes_pcm_and_returns_agent_response(local_server):
    base_url, port = local_server
    pcm_audio = b"\x00\x01" * 8000
    request = Request(
        base_url + "/api/voice",
        data=pcm_audio,
        headers={
            "Content-Type": "application/octet-stream",
            "Origin": f"http://127.0.0.1:{port}",
        },
        method="POST",
    )

    with urlopen(request) as response:
        assert json.loads(response.read()) == {
            "transcription": "voice test",
            "response": "Local response: voice test",
            "spoken_response": "Local response: voice test",
        }


def test_local_voice_endpoint_rejects_silence(local_server):
    base_url, port = local_server
    request = Request(
        base_url + "/api/voice",
        data=b"\x00\x00" * 8000,
        headers={
            "Content-Type": "application/octet-stream",
            "Origin": f"http://127.0.0.1:{port}",
        },
        method="POST",
    )

    with pytest.raises(HTTPError) as error:
        urlopen(request)

    assert error.value.code == 422


def test_silent_voice_recording_is_rejected_without_loading_transcriber():
    calls = []

    def create_transcriber():
        calls.append("loaded")
        return FakeSpeechToText()

    service = BrowserChatService(FakeAgent(), create_transcriber)

    with pytest.raises(BrowserVoiceError, match="No speech detected"):
        service.respond_to_audio(b"\x00\x00" * 8000)

    assert calls == []


def test_local_server_rejects_cross_origin_and_invalid_messages(local_server):
    base_url, port = local_server
    history_request = Request(
        base_url + "/api/history",
        headers={"Origin": "http://attacker.example"},
    )
    with pytest.raises(HTTPError) as error:
        urlopen(history_request)
    assert error.value.code == 403

    payload = json.dumps({"message": "hello"}).encode("utf-8")
    request = Request(
        base_url + "/api/chat",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Origin": "http://attacker.example",
        },
        method="POST",
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 403

    oversized_payload = json.dumps({"message": "x" * 4001}).encode("utf-8")
    request = Request(
        base_url + "/api/chat",
        data=oversized_payload,
        headers={
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
        },
        method="POST",
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400


def test_local_server_prevents_a_second_listener_on_the_same_port():
    first = create_local_server(BrowserChatService(FakeAgent()), port=0)
    port = first.server_address[1]
    try:
        with pytest.raises(OSError):
            create_local_server(BrowserChatService(FakeAgent()), port=port)
    finally:
        first.server_close()


def test_port_conflict_reports_the_local_url(monkeypatch, capsys, tmp_path):
    settings = _settings(tmp_path)
    monkeypatch.setattr("ui.web_server.create_chat_service", lambda _settings: object())

    def fail_to_bind(*_args, **_kwargs):
        raise OSError(errno.EADDRINUSE, "address already in use")

    monkeypatch.setattr("ui.web_server.create_local_server", fail_to_bind)

    assert run_web_app(settings) == 1
    assert "127.0.0.1:8765 is already in use" in capsys.readouterr().out


def test_server_cannot_bind_to_a_non_loopback_address():
    with pytest.raises(ValueError, match="127.0.0.1"):
        create_local_server(BrowserChatService(FakeAgent()), host="0.0.0.0")


def test_chat_service_serializes_agent_calls():
    class ConcurrentAgent:
        def __init__(self):
            self.active = 0
            self.maximum_active = 0

        def respond(self, message):
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            try:
                time.sleep(0.03)
                return message
            finally:
                self.active -= 1

    agent = ConcurrentAgent()
    service = BrowserChatService(agent)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(service.respond, ("one", "two")))

    assert results == ["one", "two"]
    assert agent.maximum_active == 1


def test_new_chat_restores_only_messages_after_its_history_marker(tmp_path):
    class CapturingClient:
        def __init__(self):
            self.requests = []

        def complete(self, messages, system_prompt, tools=None):
            del system_prompt, tools
            self.requests.append(list(messages))
            return LLMResponse("Local answer")

    settings = _settings(tmp_path)
    memory = MemoryStore(settings.app_data_dir)
    client = CapturingClient()
    agent = Agent(Brain(settings, client=client), memory=memory)
    service = BrowserChatService(agent, memory=memory)

    service.respond("Previous question")
    marker = service.start_new_chat()
    service.respond("Question in the new chat", after_id=marker)

    assert [message["content"] for message in client.requests[0]] == [
        "Previous question"
    ]
    assert [message["content"] for message in client.requests[1]] == [
        "Question in the new chat"
    ]
    assert [message.content for message in memory.get_recent_messages(after_id=marker)] == [
        "Question in the new chat",
        "Local answer",
    ]


def test_unconfigured_chat_service_reports_provider_setup_required(tmp_path):
    settings = _settings(tmp_path)
    settings = Settings(
        app_name=settings.app_name,
        environment=settings.environment,
        log_level=settings.log_level,
        log_file=settings.log_file,
        provider="anthropic",
        model="",
        api_key="",
        app_data_dir=settings.app_data_dir,
        workspace_dir=settings.workspace_dir,
    )

    service = create_chat_service(settings)

    assert not service.configured
    with pytest.raises(BrowserChatUnavailable, match="provider is not configured"):
        service.respond("Hello")
