"""Loopback-only browser interface for local INNOVA chat."""

from __future__ import annotations

from collections.abc import Callable
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
import ipaddress
import json
import logging
import math
import os
import socket
import struct
from threading import Lock
from typing import Any, Protocol
from urllib.parse import parse_qs, urlsplit

from core.agent import Agent
from core.brain import Brain, LLMError
from core.memory import MemoryStore, MemoryStoreError, StoredMessage
from core.safety import RiskClassification, SafetyEngine
from innova.config import Settings
from tools.registry import ToolRegistry, get_default_registry
from voice.stt import SpeechRecognitionError, SpeechToText, TranscriptionResult
from voice.tts import speech_summary

logger = logging.getLogger(__name__)

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_MESSAGE_LENGTH = 4000
MAX_REQUEST_BYTES = 20_000
VOICE_SAMPLE_RATE = 16_000
VOICE_MAX_SECONDS = 15
VOICE_MAX_BYTES = VOICE_SAMPLE_RATE * 2 * VOICE_MAX_SECONDS
VOICE_MIN_BYTES = VOICE_SAMPLE_RATE * 2 // 4
VOICE_MIN_RMS = 35
_BROWSER_TOOL_NAMES = (
    "current_date",
    "current_time",
    "cpu_usage",
    "ram_usage",
    "battery_status",
    "operating_system_info",
    "write_file",
    "read_file",
    "list_dir",
    "create_folder",
    "web_search",
    "fetch_page",
    "web_research",
)


def _parse_chat_start(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>INNOVA — Local Assistant</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: "Times New Roman", serif;
      font-size: 17px;
      --background: #101112;
      --surface: #1c1d1e;
      --surface-inset: #171818;
      --border: #30302e;
      --ivory: #e9e2d5;
      --stone: #a5a39d;
      --gold: #c5a46d;
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh;
      background: var(--background); color: var(--ivory); }
    main { width: min(1180px, calc(100% - 32px)); min-height: 100vh;
      margin: 0 auto; padding: 24px 0 18px; display: flex; flex-direction: column; }
    header { display: flex; align-items: center; gap: 11px; padding: 0 0 15px;
      border-bottom: 1px solid var(--border); color: var(--ivory); }
    .orb { width: 34px; height: 34px; flex: 0 0 34px; border-radius: 50%;
      background: radial-gradient(circle, #c0f8ff 0 12%, #1685d0 34%, #10213a 72%);
      box-shadow: 0 0 18px #1685d066; }
    h1 { margin: 0; font-size: 18px; letter-spacing: .1em; }
    .subtle { color: #91a7c2; font-size: 15px; line-height: 1.5; }
    .brand-caption { color: #81715b; font-size: 13px; letter-spacing: .04em; }
    .header-actions { margin-left: auto; display: flex; align-items: center; gap: 8px; }
    .local-pill { padding: 5px 9px; border: 1px solid var(--border);
      border-radius: 999px; color: var(--stone); font-size: 12px; letter-spacing: .1em; }
    .notice { margin: 12px 0 0; color: var(--stone); font-size: 13px; line-height: 1.5; }
    #messages { flex: 1; min-height: 220px; max-height: 62vh; overflow-y: auto;
      margin: 14px 0; padding: 0 2px; }
    .message { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.55;
      margin: 10px 0; padding: 12px 15px; border-radius: 13px; }
    .user { max-width: 88%; margin-left: auto; background: #211f1b;
      color: var(--ivory); border: 1px solid var(--border); }
    .assistant { max-width: 100%; color: var(--ivory); }
    .role { color: var(--stone); font-size: 12px; font-weight: 700;
      letter-spacing: .1em; margin-bottom: 3px; }
    .user .role { color: var(--gold); }
    .message a { color: var(--gold); overflow-wrap: anywhere; }
    .markdown-heading { font-size: 1.15em; font-weight: 700; }
    .inline-code { font: inherit; color: var(--gold); background: var(--surface); padding: 1px 3px;
      border-radius: 3px; }
    .code-block { font: inherit; margin: 6px 0; padding: 8px 10px; overflow-x: auto;
      white-space: pre-wrap; overflow-wrap: anywhere; color: var(--ivory);
      background: var(--surface-inset); border-radius: 6px; }
    .composer { display: flex; gap: 8px; align-items: stretch; padding: 9px;
      background: var(--surface); border: 1px solid var(--border); border-radius: 15px; }
    textarea { flex: 1; min-width: 0; min-height: 48px; max-height: 150px; resize: vertical;
      border: 1px solid var(--border); border-radius: 10px; background: var(--surface-inset);
      color: var(--ivory); padding: 13px; font: inherit; }
    textarea::placeholder { color: var(--stone); }
    textarea:focus { outline: 2px solid #c5a46d55; border-color: var(--gold); }
    button { min-width: 70px; border: 0; border-radius: 10px; background: var(--gold);
      color: #171614; font: inherit; font-size: 15px; font-weight: 600; padding: 0 16px;
      cursor: pointer; }
    button:disabled { opacity: .55; cursor: wait; }
    button.secondary { background: transparent; border: 1px solid var(--border);
      color: var(--stone); min-width: 62px; }
    button.recording { background: #a63e2b; color: white; }
    #status { display: none; margin: 0 0 10px; padding: 10px 12px;
      border-radius: 10px; font-size: 14px; line-height: 1.5; }
    #status:not(:empty) { display: block; }
    #status.busy { background: var(--surface); color: var(--ivory); border: 1px solid var(--border); }
    #status.setup-warning, #status.error { background: #352725;
      border: 1px solid #60413b; color: #d99a8f; }
    @media (max-width: 600px) {
      main { padding: 16px 0 12px; }
      #messages { max-height: 58vh; }
      .composer { gap: 6px; }
      textarea { padding: 11px; }
      button { min-width: 58px; padding: 0 11px; }
      button.secondary { min-width: 54px; }
      .user, .assistant { max-width: 96%; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div class="orb" aria-hidden="true"></div>
      <div><h1>INNOVA</h1><div class="brand-caption">LOCAL BROWSER ASSISTANT</div></div>
      <div class="header-actions">
        <button id="new-chat" class="secondary" type="button">New chat</button>
        <div class="local-pill">LOCAL</div>
      </div>
    </header>
    <p class="notice">This page connects only to INNOVA on this computer.
      Paste a website address by itself to open it in a new tab, or ask INNOVA
      to read a link. Links in replies are clickable. Desktop controls and code
      execution are unavailable in browser mode. Don't send secrets.</p>
    <section id="messages" aria-live="polite">
      <div class="message assistant"><div class="role">INNOVA</div>
        <div>Hi. What would you like help with?</div></div>
    </section>
    <div id="status" role="status"></div>
    <form class="composer" id="chat-form">
      <textarea id="message" maxlength="4000" required
        placeholder="Ask INNOVA or paste a website link..." aria-label="Message"></textarea>
      <button id="voice" class="secondary" type="button" disabled
        aria-label="Start local voice chat" aria-pressed="false">Start voice</button>
      <button id="send" type="submit">Send</button>
    </form>
  </main>
  <script>
    const form = document.getElementById("chat-form");
    const input = document.getElementById("message");
    const send = document.getElementById("send");
    const voiceButton = document.getElementById("voice");
    const newChatButton = document.getElementById("new-chat");
    const messages = document.getElementById("messages");
    const status = document.getElementById("status");
    let chatConfigured = false;
    let voiceAvailable = false;
    let activeCapture = null;
    let chatStartId = 0;
    let chatStartStorageAvailable = true;
    try {
      const savedStartId = localStorage.getItem("innova-chat-start-id");
      if (savedStartId !== null) {
        const parsedStartId = Number(savedStartId);
        if (Number.isSafeInteger(parsedStartId) && parsedStartId >= 0) {
          chatStartId = parsedStartId;
        }
      }
    } catch {
      chatStartStorageAvailable = false;
    }
    async function loadHistory() {
      try {
        const response = await fetch(
          "/api/history?after_id=" + encodeURIComponent(chatStartId)
        );
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error || "Conversation history could not be loaded.");
        }
        if (!Array.isArray(result.messages)) {
          throw new Error("INNOVA returned an invalid conversation history.");
        }
        if (result.messages.length) {
          messages.replaceChildren();
          for (const message of result.messages) {
            const role = message.role === "user" ? "You" :
              message.role === "assistant" ? "INNOVA" : null;
            if (!role || typeof message.content !== "string") {
              throw new Error("INNOVA returned an invalid conversation history.");
            }
            addMessage(role, message.content);
          }
        }
      } catch (error) {
        status.className = "error";
        status.textContent =
          error.message || "Conversation history could not be loaded.";
      }
    }
    void loadHistory();
    fetch("/api/status")
      .then(response => response.json())
      .then(result => {
        chatConfigured = Boolean(result.configured);
        voiceAvailable = Boolean(result.voice_available);
        send.disabled = false;
        voiceButton.disabled = !chatConfigured || !voiceAvailable;
        voiceButton.textContent = voiceAvailable ? "Start voice" : "Voice unavailable";
        if (!result.configured) {
          status.className = "setup-warning";
          status.textContent =
            "Chat setup is incomplete. In the project .env file, set PROVIDER and MODEL; " +
            "Anthropic/OpenAI also need API_KEY. For Ollama, set BASE_URL and ensure " +
            "the model is installed. Restart INNOVA after changing settings.";
        } else if (!voiceAvailable) {
          status.className = "setup-warning";
          status.textContent =
            "Text chat is ready. Start INNOVA with .venv311 to enable local voice.";
        }
      })
      .catch(() => {
        send.disabled = false;
        voiceButton.disabled = true;
        status.className = "error";
        status.textContent = "INNOVA status could not be checked.";
      });
    function addMessage(role, text) {
      const card = document.createElement("div");
      card.className = "message " + (role === "You" ? "user" : "assistant");
      const label = document.createElement("div");
      label.className = "role";
      label.textContent = role.toUpperCase();
      const body = document.createElement("div");
      renderMarkdown(body, text, role === "INNOVA");
      card.append(label, body);
      messages.append(card);
      messages.scrollTop = messages.scrollHeight;
    }
    function appendTextWithLinks(container, text, linkify) {
      if (!linkify) {
        container.append(document.createTextNode(text));
        return;
      }
      const pattern = /https?:\/\/[^\s<>"']+/gi;
      let offset = 0;
      for (const match of text.matchAll(pattern)) {
        const rawUrl = match[0];
        let visibleUrl = rawUrl;
        while (/[.,!?;:)\]]$/.test(visibleUrl)) visibleUrl = visibleUrl.slice(0, -1);
        const url = normalizeWebUrl(visibleUrl);
        if (!url) continue;
        const start = match.index;
        container.append(document.createTextNode(text.slice(offset, start)));
        const link = document.createElement("a");
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = visibleUrl;
        container.append(link, document.createTextNode(rawUrl.slice(visibleUrl.length)));
        offset = start + rawUrl.length;
      }
      container.append(document.createTextNode(text.slice(offset)));
    }
    function appendInlineMarkdown(container, line, linkify) {
      const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
      let offset = 0;
      for (const match of line.matchAll(pattern)) {
        appendTextWithLinks(container, line.slice(offset, match.index), linkify);
        const token = match[0];
        const element = document.createElement(
          token.startsWith("`") ? "code" : token.startsWith("**") ? "strong" : "em"
        );
        if (token.startsWith("`")) {
          element.className = "inline-code";
          element.textContent = token.slice(1, -1);
        } else {
          appendTextWithLinks(
            element,
            token.startsWith("**") ? token.slice(2, -2) : token.slice(1, -1),
            linkify
          );
        }
        container.append(element);
        offset = match.index + token.length;
      }
      appendTextWithLinks(container, line.slice(offset), linkify);
    }
    function renderMarkdown(container, text, linkify) {
      let inCodeBlock = false;
      let codeLines = [];
      function appendCodeBlock() {
        const block = document.createElement("pre");
        block.className = "code-block";
        block.textContent = codeLines.join("\\n");
        container.append(block);
        codeLines = [];
      }
      for (const line of text.split(/\\r?\\n/)) {
        if (line.trim().startsWith("```")) {
          if (inCodeBlock) appendCodeBlock();
          inCodeBlock = !inCodeBlock;
          continue;
        }
        if (inCodeBlock) {
          codeLines.push(line);
          continue;
        }
        const heading = /^\s{0,3}#{1,6}\s+(.*)$/.exec(line);
        const lineElement = document.createElement("div");
        if (heading) {
          lineElement.className = "markdown-heading";
          appendInlineMarkdown(lineElement, heading[1], linkify);
        } else {
          appendInlineMarkdown(lineElement, line, linkify);
        }
        container.append(lineElement);
      }
      if (inCodeBlock) appendCodeBlock();
    }
    function speakResponse(text) {
      if (!window.speechSynthesis ||
          typeof window.SpeechSynthesisUtterance !== "function") {
        status.className = "setup-warning";
        status.textContent =
          "Your browser does not support spoken replies. The response is shown in chat.";
        return;
      }
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = navigator.language || "en-US";
      utterance.rate = 1;
      utterance.pitch = 1;
      utterance.onerror = event => {
        if (event.error === "canceled" || event.error === "interrupted") return;
        status.className = "error";
        status.textContent =
          "The response is shown in chat, but the browser could not speak it.";
      };
      window.speechSynthesis.speak(utterance);
    }
    function normalizeWebUrl(value) {
      const candidate = /^[a-z][a-z\d+.-]*:\/\//i.test(value)
        ? value
        : "https://" + value;
      try {
        const url = new URL(candidate);
        if (!["http:", "https:"].includes(url.protocol) ||
            !url.hostname || url.username || url.password) return null;
        return url.href;
      } catch {
        return null;
      }
    }
    function isStandaloneWebAddress(value) {
      if (!value || /\s/.test(value)) return false;
      const url = normalizeWebUrl(value);
      if (!url) return false;
      const parsed = new URL(url);
      return /^[a-z][a-z\d+.-]*:\/\//i.test(value) ||
        parsed.hostname.includes(".") || parsed.hostname === "localhost";
    }
    function showError(error) {
      status.className = "error";
      status.textContent = error.message || "INNOVA could not complete the request.";
    }
    form.addEventListener("submit", async event => {
      event.preventDefault();
      const message = input.value.trim();
      if (!message || send.disabled) return;
      addMessage("You", message);
      input.value = "";
      if (isStandaloneWebAddress(message)) {
        const url = normalizeWebUrl(message);
        window.open(url, "_blank", "noopener,noreferrer");
        addMessage("INNOVA", "Opening " + url + " in a new tab.");
        status.textContent = "";
        status.className = "";
        input.focus();
        return;
      }
      if (!chatConfigured) {
        status.className = "setup-warning";
        status.textContent = "Chat is not configured, but you can still open website addresses.";
        return;
      }
      send.disabled = true;
      voiceButton.disabled = true;
      newChatButton.disabled = true;
      status.className = "busy";
      status.textContent = "INNOVA is thinking…";
      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message, after_id: chatStartId })
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Request failed.");
        addMessage("INNOVA", result.response);
        status.textContent = "";
        status.className = "";
      } catch (error) {
        showError(error);
      } finally {
        send.disabled = false;
        voiceButton.disabled = !chatConfigured || !voiceAvailable;
        newChatButton.disabled = false;
        input.focus();
      }
    });
    async function stopVoiceRecording() {
      const capture = activeCapture;
      if (!capture) return;
      activeCapture = null;
      clearTimeout(capture.timer);
      capture.processor.disconnect();
      capture.source.disconnect();
      capture.stream.getTracks().forEach(track => track.stop());
      await capture.context.close();
      voiceButton.disabled = true;
      send.disabled = true;
      newChatButton.disabled = true;
      voiceButton.textContent = "Start voice";
      voiceButton.classList.remove("recording");
      voiceButton.setAttribute("aria-label", "Start local voice chat");
      voiceButton.setAttribute("aria-pressed", "false");
      status.className = "busy";
      status.textContent =
        "Transcribing locally and waiting for INNOVA… First voice use may take longer while the speech model loads.";
      try {
        if (capture.frameCount < capture.sampleRate * 0.25) {
          throw new Error("Recording was too short. Hold Voice and speak, then stop.");
        }
        const samples = new Float32Array(capture.frameCount);
        let offset = 0;
        for (const frame of capture.frames) {
          samples.set(frame, offset);
          offset += frame.length;
        }
        const targetRate = 16000;
        const targetLength = Math.ceil(samples.length * targetRate / capture.sampleRate);
        const OfflineAudioContextClass =
          window.OfflineAudioContext || window.webkitOfflineAudioContext;
        if (!OfflineAudioContextClass) {
          throw new Error("This browser cannot convert microphone audio for recognition.");
        }
        const offline = new OfflineAudioContextClass(1, targetLength, targetRate);
        const sourceBuffer = offline.createBuffer(1, samples.length, capture.sampleRate);
        sourceBuffer.copyToChannel(samples, 0);
        const source = offline.createBufferSource();
        source.buffer = sourceBuffer;
        source.connect(offline.destination);
        source.start();
        const resampled = (await offline.startRendering()).getChannelData(0);
        const pcm = new Int16Array(resampled.length);
        for (let index = 0; index < resampled.length; index += 1) {
          const sample = Math.max(-1, Math.min(1, resampled[index]));
          pcm[index] = sample < 0 ? sample * 32768 : sample * 32767;
        }
        const response = await fetch("/api/voice", {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-INNOVA-Chat-Start": String(chatStartId)
          },
          body: pcm.buffer
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Voice request failed.");
        addMessage("You", result.transcription);
        addMessage("INNOVA", result.response);
        status.textContent = "";
        status.className = "";
        speakResponse(result.spoken_response || result.response);
      } catch (error) {
        showError(error);
      } finally {
        send.disabled = false;
        voiceButton.disabled = !chatConfigured || !voiceAvailable;
        newChatButton.disabled = false;
        input.focus();
      }
    }
    voiceButton.addEventListener("click", async () => {
      if (activeCapture) {
        await stopVoiceRecording();
        return;
      }
      let stream;
      let context;
      try {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        const OfflineAudioContextClass =
          window.OfflineAudioContext || window.webkitOfflineAudioContext;
        if (!window.isSecureContext) {
          throw new Error("Open INNOVA at http://127.0.0.1:8765/ to enable the microphone.");
        }
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia ||
            !AudioContextClass || !OfflineAudioContextClass) {
          throw new Error("This browser does not support local microphone recording.");
        }
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            autoGainControl: true,
            echoCancellation: true,
            noiseSuppression: true,
            channelCount: 1
          }
        });
        context = new AudioContextClass();
        await context.resume();
        const source = context.createMediaStreamSource(stream);
        const processor = context.createScriptProcessor(4096, 1, 1);
        const capture = {
          stream,
          context,
          source,
          processor,
          sampleRate: context.sampleRate,
          frames: [],
          frameCount: 0,
          timer: null
        };
        processor.onaudioprocess = event => {
          event.outputBuffer.getChannelData(0).fill(0);
          if (activeCapture !== capture) return;
          const frame = event.inputBuffer.getChannelData(0);
          capture.frames.push(new Float32Array(frame));
          capture.frameCount += frame.length;
        };
        source.connect(processor);
        processor.connect(context.destination);
        activeCapture = capture;
        capture.timer = setTimeout(() => {
          if (activeCapture === capture) void stopVoiceRecording();
        }, 15000);
        voiceButton.textContent = "Stop & send";
        voiceButton.setAttribute("aria-label", "Stop recording and send");
        voiceButton.classList.add("recording");
        voiceButton.setAttribute("aria-pressed", "true");
        send.disabled = true;
        newChatButton.disabled = true;
        status.className = "busy";
        status.textContent =
          "Recording locally (up to 15 seconds). Speak, then select Stop & send.";
      } catch (error) {
        if (stream) stream.getTracks().forEach(track => track.stop());
        if (context && context.state !== "closed") await context.close();
        newChatButton.disabled = false;
        if (error.name === "NotAllowedError" || error.name === "SecurityError") {
          showError(new Error(
            "Microphone access was denied. Allow microphone access for 127.0.0.1 in your browser settings."
          ));
        } else if (error.name === "NotFoundError") {
          showError(new Error("No microphone was found. Connect a microphone and try again."));
        } else {
          showError(error);
        }
      }
    });
    newChatButton.addEventListener("click", async () => {
      newChatButton.disabled = true;
      send.disabled = true;
      voiceButton.disabled = true;
      status.className = "busy";
      status.textContent = "Starting a new chat…";
      try {
        const response = await fetch("/api/new-chat", { method: "POST" });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "New chat could not be started.");
        if (!Number.isSafeInteger(result.after_id) || result.after_id < 0) {
          throw new Error("INNOVA returned an invalid new-chat marker.");
        }
        chatStartId = result.after_id;
        if (chatStartStorageAvailable) {
          try {
            localStorage.setItem("innova-chat-start-id", String(chatStartId));
          } catch {
            chatStartStorageAvailable = false;
          }
        }
        messages.replaceChildren();
        addMessage("INNOVA", "Hi. What would you like help with?");
        status.className = chatStartStorageAvailable ? "" : "setup-warning";
        status.textContent = chatStartStorageAvailable
          ? ""
          : "New chat started, but this browser cannot save it for the next visit.";
        input.value = "";
        input.focus();
      } catch (error) {
        showError(error);
      } finally {
        send.disabled = false;
        voiceButton.disabled = !chatConfigured || !voiceAvailable;
        newChatButton.disabled = false;
      }
    });
    window.addEventListener("pagehide", () => {
      if (!activeCapture) return;
      clearTimeout(activeCapture.timer);
      activeCapture.processor.disconnect();
      activeCapture.source.disconnect();
      activeCapture.stream.getTracks().forEach(track => track.stop());
      if (activeCapture.context.state !== "closed") {
        void activeCapture.context.close();
      }
      activeCapture = null;
    });
  </script>
</body>
</html>
"""

class BrowserChatUnavailable(RuntimeError):
    """Raised when local chat cannot use the configured provider."""


class BrowserVoiceError(RuntimeError):
    """Raised when a browser voice recording contains no usable speech."""


class _SpeechRecognizer(Protocol):
    def load_model(self) -> None: ...

    def transcribe(self, pcm_audio: bytes) -> TranscriptionResult: ...


class BrowserChatService:
    """Serialize local text and voice requests through the configured agent."""

    def __init__(
        self,
        agent: Agent | None,
        speech_to_text_factory: Callable[[], _SpeechRecognizer] | None = None,
        *,
        voice_available: bool | None = None,
        memory: MemoryStore | None = None,
    ) -> None:
        self._agent = agent
        self._memory = memory if memory is not None else (
            agent.memory if isinstance(agent, Agent) else None
        )
        self._speech_to_text_factory = speech_to_text_factory
        self._voice_available = (
            speech_to_text_factory is not None
            if voice_available is None
            else voice_available
        )
        self._speech_to_text: _SpeechRecognizer | None = None
        self._lock = Lock()

    @property
    def configured(self) -> bool:
        return self._agent is not None

    @property
    def voice_available(self) -> bool:
        return self._voice_available

    def recent_messages(
        self,
        limit: int = 20,
        *,
        after_id: int = 0,
    ) -> list[StoredMessage]:
        if self._memory is None:
            raise MemoryStoreError("Browser conversation history is unavailable.")
        return self._memory.get_recent_messages(limit, after_id=after_id)

    def start_new_chat(self) -> int:
        with self._lock:
            after_id = (
                self._memory.latest_message_id()
                if self._memory is not None
                else 0
            )
            if isinstance(self._agent, Agent):
                self._agent.brain.restore_history([])
            return after_id

    def _restore_chat_history(self, after_id: int) -> None:
        if not isinstance(self._agent, Agent):
            return
        messages = (
            self._memory.get_recent_messages(
                limit=Brain.MAX_HISTORY_MESSAGES,
                after_id=after_id,
            )
            if self._memory is not None
            else []
        )
        self._agent.brain.restore_history(
            [
                {"role": message.role, "content": message.content}
                for message in messages
                if not MemoryStore.contains_sensitive_information(message.content)
            ]
        )

    def respond(self, message: str, *, after_id: int = 0) -> str:
        if self._agent is None:
            raise BrowserChatUnavailable(
                "INNOVA's provider is not configured. Check the local .env settings."
            )
        with self._lock:
            self._restore_chat_history(after_id)
            return self._agent.respond(message)

    def respond_to_audio(
        self,
        pcm_audio: bytes,
        *,
        after_id: int = 0,
    ) -> tuple[str, str]:
        if self._agent is None:
            raise BrowserChatUnavailable(
                "INNOVA's provider is not configured. Check the local .env settings."
            )
        if not self._voice_available or self._speech_to_text_factory is None:
            raise SpeechRecognitionError(
                "Local voice recognition is unavailable in this Python environment."
            )
        if (
            len(pcm_audio) < VOICE_MIN_BYTES
            or len(pcm_audio) > VOICE_MAX_BYTES
            or len(pcm_audio) % 2
        ):
            raise BrowserVoiceError("Recording must be between 0.25 and 15 seconds.")

        sample_count = len(pcm_audio) // 2
        sum_of_squares = sum(
            sample * sample
            for (sample,) in struct.iter_unpack("<h", pcm_audio)
        )
        rms = math.sqrt(sum_of_squares / sample_count)
        if rms < VOICE_MIN_RMS:
            raise BrowserVoiceError("No speech detected. Try speaking more clearly.")

        with self._lock:
            if self._speech_to_text is None:
                recognizer = self._speech_to_text_factory()
                recognizer.load_model()
                self._speech_to_text = recognizer
            transcription = self._speech_to_text.transcribe(pcm_audio)
            text = transcription.text.strip()
            if not text:
                raise BrowserVoiceError("No words were recognized. Please try again.")
            self._restore_chat_history(after_id)
            return text, self._agent.respond(text)


def create_chat_service(settings: Settings) -> BrowserChatService:
    """Initialize local storage, safe browser tools, and the configured agent."""
    memory = MemoryStore(settings.app_data_dir)
    safety = SafetyEngine(settings.workspace_dir)
    default_registry = get_default_registry()
    browser_registry = ToolRegistry()
    for name in _BROWSER_TOOL_NAMES:
        definition = default_registry.get(name)
        if definition is None or definition.risk is not RiskClassification.SAFE:
            raise RuntimeError(f"Required safe browser tool is unavailable: {name}.")
        browser_registry.register(definition)
    voice_available = (
        find_spec("faster_whisper") is not None and find_spec("numpy") is not None
    )

    def create_speech_to_text() -> SpeechToText:
        return SpeechToText(
            settings.voice_stt_model,
            device=settings.voice_stt_device,
            compute_type=settings.voice_compute_type,
        )

    try:
        agent = Agent(
            Brain(settings),
            memory=memory,
            registry=browser_registry,
            safety=safety,
        )
    except LLMError as exc:
        logger.warning("Browser chat provider unavailable (%s)", type(exc).__name__)
        return BrowserChatService(
            None,
            voice_available=voice_available,
            memory=memory,
        )
    return BrowserChatService(
        agent,
        create_speech_to_text,
        voice_available=voice_available,
        memory=memory,
    )


class LocalWebHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(
        self,
        address: tuple[str, int],
        service: BrowserChatService,
    ) -> None:
        self.service = service
        super().__init__(address, _handler_for_service())

    def server_bind(self) -> None:
        if os.name == "nt":
            self.socket.setsockopt(
                socket.SOL_SOCKET,
                socket.SO_EXCLUSIVEADDRUSE,
                1,
            )
        super().server_bind()


def _handler_for_service() -> type[BaseHTTPRequestHandler]:
    class LocalWebRequestHandler(BaseHTTPRequestHandler):
        server_version = "INNOVA-local"
        sys_version = ""

        @property
        def service(self) -> BrowserChatService:
            if not isinstance(self.server, LocalWebHTTPServer):
                raise RuntimeError("Unexpected local server type.")
            return self.server.service

        def _is_local_request(self) -> bool:
            try:
                remote = ipaddress.ip_address(self.client_address[0])
            except ValueError:
                return False
            port = self.server.server_port
            allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if not remote.is_loopback or self.headers.get("Host", "").casefold() not in allowed_hosts:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin in {
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
            }

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._is_local_request():
                self._send_json(403, {"error": "Local browser access only."})
                return
            path = urlsplit(self.path).path
            if path == "/":
                body = _PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; style-src 'unsafe-inline'; "
                    "script-src 'unsafe-inline'; connect-src 'self'; "
                    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
                )
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                self._send_json(
                    200,
                    {
                        "configured": self.service.configured,
                        "voice_available": self.service.voice_available,
                    },
                )
            elif path == "/api/history":
                query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                raw_after_id = query.get("after_id", ["0"])
                after_id = (
                    _parse_chat_start(raw_after_id[0])
                    if len(raw_after_id) == 1 and set(query) <= {"after_id"}
                    else None
                )
                if after_id is None:
                    self._send_json(400, {"error": "Invalid chat history marker."})
                    return
                try:
                    messages = self.service.recent_messages(
                        limit=20,
                        after_id=after_id,
                    )
                except MemoryStoreError:
                    logger.exception("Could not load browser conversation history.")
                    self._send_json(
                        500,
                        {"error": "Conversation history could not be loaded."},
                    )
                    return
                self._send_json(
                    200,
                    {
                        "messages": [
                            {"role": message.role, "content": message.content}
                            for message in messages
                        ]
                    },
                )
            elif path == "/api/health":
                self._send_json(
                    200,
                    {"service": "INNOVA", "status": "ok"},
                )
            else:
                self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            if not self._is_local_request():
                self._send_json(403, {"error": "Local browser access only."})
                return
            path = urlsplit(self.path).path
            if path == "/api/voice":
                self._handle_voice()
                return
            if path == "/api/new-chat":
                try:
                    after_id = self.service.start_new_chat()
                except MemoryStoreError:
                    logger.exception("Could not start a new browser chat.")
                    self._send_json(500, {"error": "A new chat could not be started."})
                    return
                self._send_json(200, {"after_id": after_id})
                return
            if path != "/api/chat":
                self._send_json(404, {"error": "Not found."})
                return
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0]
            if content_type.strip().casefold() != "application/json":
                self._send_json(415, {"error": "JSON requests are required."})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "Invalid request length."})
                return
            if not 0 < length <= MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Request is empty or too large."})
                return
            try:
                payload = json.loads(self.rfile.read(length))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Invalid JSON request."})
                return
            if (
                not isinstance(payload, dict)
                or set(payload) not in ({"message"}, {"message", "after_id"})
            ):
                self._send_json(400, {"error": "A message is required."})
                return
            message = payload["message"]
            after_id = _parse_chat_start(payload.get("after_id", 0))
            if (
                not isinstance(message, str)
                or not message.strip()
                or len(message) > MAX_MESSAGE_LENGTH
            ):
                self._send_json(400, {"error": "Message must contain 1 to 4000 characters."})
                return
            if after_id is None:
                self._send_json(400, {"error": "Invalid chat history marker."})
                return
            try:
                response = self.service.respond(message.strip(), after_id=after_id)
            except BrowserChatUnavailable as exc:
                self._send_json(503, {"error": str(exc)})
                return
            except (LLMError, MemoryStoreError):
                self._send_json(
                    502,
                    {"error": "INNOVA could not complete the request. Check provider and memory settings."},
                )
                return
            except Exception as exc:
                logger.error("Local browser chat failed (%s)", type(exc).__name__)
                self._send_json(500, {"error": "INNOVA could not complete the request."})
                return
            self._send_json(200, {"response": response})

        def _handle_voice(self) -> None:
            after_id = _parse_chat_start(
                self.headers.get("X-INNOVA-Chat-Start", "0")
            )
            if after_id is None:
                self._send_json(400, {"error": "Invalid chat history marker."})
                return
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0]
            if content_type.strip().casefold() != "application/octet-stream":
                self._send_json(415, {"error": "Raw PCM audio is required."})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "Invalid audio length."})
                return
            if length > VOICE_MAX_BYTES:
                self._send_json(413, {"error": "Voice recording cannot exceed 15 seconds."})
                return
            if length < VOICE_MIN_BYTES or length % 2:
                self._send_json(
                    400,
                    {"error": "Voice recording must contain at least 0.25 seconds of PCM16 audio."},
                )
                return
            pcm_audio = self.rfile.read(length)
            if len(pcm_audio) != length:
                self._send_json(400, {"error": "Incomplete voice recording."})
                return
            try:
                transcription, response = self.service.respond_to_audio(
                    pcm_audio,
                    after_id=after_id,
                )
            except BrowserChatUnavailable as exc:
                self._send_json(503, {"error": str(exc)})
                return
            except BrowserVoiceError as exc:
                self._send_json(422, {"error": str(exc)})
                return
            except SpeechRecognitionError as exc:
                self._send_json(503, {"error": str(exc)})
                return
            except (LLMError, MemoryStoreError):
                self._send_json(
                    502,
                    {"error": "INNOVA could not complete the voice request. Check provider and memory settings."},
                )
                return
            except Exception as exc:
                logger.error("Local browser voice request failed (%s)", type(exc).__name__)
                self._send_json(500, {"error": "INNOVA could not complete the voice request."})
                return
            result = {
                "transcription": transcription,
                "response": response,
                "spoken_response": speech_summary(response),
            }
            self._send_json(
                200,
                result,
            )

        def log_message(self, _format: str, *args: Any) -> None:
            del _format, args
            logger.info("Local browser request from loopback")

    return LocalWebRequestHandler


def create_local_server(
    service: BrowserChatService,
    *,
    host: str = LOOPBACK_HOST,
    port: int = DEFAULT_PORT,
) -> LocalWebHTTPServer:
    if host != LOOPBACK_HOST:
        raise ValueError("INNOVA browser mode must bind to 127.0.0.1 only.")
    return LocalWebHTTPServer((host, port), service)


def run_web_app(settings: Settings, port: int = DEFAULT_PORT) -> int:
    """Serve the browser UI on loopback and stop on Ctrl+C."""
    try:
        service = create_chat_service(settings)
        server = create_local_server(service, port=port)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10048:
            print(
                f"INNOVA browser UI could not start: "
                f"{LOOPBACK_HOST}:{port} is already in use. "
                "If INNOVA is already running, open its local URL; "
                "otherwise close the application using that port and retry."
            )
        else:
            print(f"INNOVA browser UI could not start ({type(exc).__name__}).")
        return 1
    except RuntimeError as exc:
        print(f"INNOVA browser UI could not start: {exc}")
        return 1

    address, actual_port = server.server_address
    print(f"INNOVA local browser UI: http://{address}:{actual_port}/")
    print("Only this computer can connect. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nINNOVA browser UI stopped.")
    except OSError as exc:
        print(f"INNOVA browser UI stopped ({type(exc).__name__}).")
        return 1
    finally:
        server.server_close()
    return 0
