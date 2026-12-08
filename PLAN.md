# Development Plan

The milestones below preserve the original scaffold sequence. Later prompt
phases reused some numbers for wake activation, Windows desktop automation,
web search, and the desktop UI; the current prompt-phase status is recorded at
the end of this file. Desktop UI and PC automation are in scope and implemented,
with hardware-backed acceptance still pending.

## Phase 1: Project scaffold

- **Objective:** Establish an importable, modular Python package for Python 3.11+.
- **Files:** `innova/__init__.py`, `requirements.txt`, `.gitignore`.
- **Dependencies:** Python 3.11+; `python-dotenv` for `.env` loading.
- **Acceptance checks:** Package imports; local virtual environment and
  dependency installation instructions work; secrets and generated files are
  ignored by Git.
- **Status:** Complete.

## Phase 2: Configuration and logging

- **Objective:** Provide validated environment settings and the requested
  `logs/innova.log` default without implementing application/AI behavior.
- **Files:** `innova/config.py`, `innova/logging_config.py`, `.env.example`.
- **Dependencies:** Phase 1.
- **Acceptance checks:** Safe defaults load; unsupported environment and log
  level values raise clear errors; logging creates the configured parent
  directory and writes to the configured log file.
- **Status:** Complete.

## Phase 3: Test and setup documentation

- **Objective:** Make the scaffold straightforward to install and verify.
- **Files:** `pytest.ini`, `tests/test_config.py`, `README.md`.
- **Dependencies:** Phases 1 and 2; pytest.
- **Acceptance checks:** `python -m pytest` discovers and passes the
  configuration tests; README documents Windows virtual-environment activation,
  installation, configuration, and test commands.
- **Status:** Complete.

## Phase 4: Conversational AI engine

- **Objective:** Implement text conversations using Anthropic, OpenAI-compatible,
  or Ollama providers; normalize responses/tool calls, retain bounded context,
  and display responses in the CLI without executing tools.
- **Files:** `core/__init__.py`, `core/brain.py`, `core/prompts.py`,
  `core/agent.py`, `main.py`, `.env.example`, `innova/config.py`,
  `requirements.txt`, `README.md`, `tests/test_brain.py`, `tests/test_agent.py`,
  and `tests/test_config.py`.
- **Dependencies:** Phases 1-3; official `anthropic` and `openai` SDKs.
- **Acceptance checks:** Mocked tests cover question answering, multi-turn
  history, missing keys, provider errors/timeouts, Ollama availability,
  provider selection, and normalized tool calls; `python main.py --text` starts
  with configured credentials and model; errors do not reveal API keys.
- **Status:** Implemented; provider-backed live chat requires user-supplied
  configuration and was not tested with credentials.

## Phase 5: Persistent memory

- **Objective:** Persist recent chat separately from explicitly requested facts,
  provide fact search/update/removal, recover corrupt databases without deleting
  their original files, and restore safe recent history for the agent.
- **Files:** `core/memory.py`, `core/agent.py`, `core/brain.py`,
  `innova/config.py`, `.env.example`, `.gitignore`, `README.md`,
  `tests/test_memory.py`, and `tests/test_agent.py`.
- **Dependencies:** Phase 4; Python standard-library `sqlite3`.
- **Acceptance checks:** Tests cover message history, fact CRUD/search, startup
  persistence, empty databases, corrupt database recovery, explicit fact
  requests, query/forget flows, and exclusion of sensitive content from
  persistent storage.
- **Status:** Implemented.

## Phase 6: Agent tool and safety system

- **Objective:** Register schema-validated tools, enforce risk policies and
  workspace path protection, provide safe file/system-information tools, and
  integrate bounded provider tool-call loops.
- **Files:** `tools/__init__.py`, `tools/registry.py`, `tools/files.py`,
  `tools/system_info.py`, `core/safety.py`, `core/agent.py`, `core/brain.py`,
  `core/llm_types.py`, `core/providers.py`, `core/prompts.py`, `main.py`,
  `innova/config.py`, `.env.example`,
  `.gitignore`, `requirements.txt`, `README.md`, `tests/test_registry.py`,
  `tests/test_safety.py`, `tests/test_agent.py`, and `tests/test_brain.py`.
- **Dependencies:** Phase 5; `jsonschema` for argument validation and `psutil`
  for system metrics.
- **Acceptance checks:** Safe tools execute inside the workspace; paths,
  arguments, confirmations, blocked tools, and tool-result logging are tested;
  tool calls are returned to providers in native message formats; execution
  stops after eight iterations.
- **Status:** Implemented; live provider acceptance was not run without user
  credentials.

## Phase 7: Python coding and debugging

- **Objective:** Run approved Python files from the configured workspace with
  bounded time/output, and offer model-proposed corrections only after
  validation, backup, and explicit user approval.
- **Files:** `tools/code_runner.py`, `tools/debugger.py`, `core/agent.py`,
  `tools/registry.py`, `main.py`, `README.md`, `PLAN.md`,
  `tests/test_code_runner.py`, `tests/test_debugger.py`, and
  `tests/test_registry.py`.
- **Dependencies:** Phase 6; standard-library `subprocess`, `ast`, `pathlib`,
  and `os`; existing `psutil` for stopping timed-out process trees.
- **Acceptance checks:** Tests cover successful output, runtime/syntax errors,
  missing and out-of-workspace files, timeout, output limits, approval gates,
  correction validation, backup-before-replace, denied corrections, and the
  three-attempt cap. The CLI previews source before execution and displays
  proposed corrections before applying them.
- **Safety boundary:** Workspace validation is not an OS sandbox. Approved
  scripts run with the current user's permissions; do not run code you have not
  reviewed and trust. Debugging sends source and traceback to the configured
  provider.
- **Status:** Implemented; provider-backed correction tests use mocks.

## Phase 8: Push-to-talk voice

- **Objective:** Capture bounded 16 kHz mono audio, detect speech and silence,
  transcribe locally with faster-whisper, and speak concise responses offline.
- **Files:** `voice/__init__.py`, `voice/audio_in.py`, `voice/vad.py`,
  `voice/stt.py`, `voice/tts.py`, `main.py`, `innova/config.py`,
  `.env.example`, `requirements.txt`, `README.md`, `PLAN.md`,
  `tests/test_stt.py`, `tests/test_vad.py`, `tests/test_tts.py`,
  `tests/test_voice_cli.py`, and `tests/test_config.py`.
- **Dependencies:** Phase 7; `faster-whisper`, `numpy`, `sounddevice`,
  `webrtcvad-wheels`, and `pyttsx3`.
- **Acceptance checks:** Mocked tests cover audio format, VAD speech/silence
  endpointing, the 15-second cap, transcription text/confidence, model errors,
  non-blocking/interrupted speech, code-block omission, and CLI routing through
  the existing agent. No always-on wake detection is included.
- **Limitations:** Real microphone, local model download/inference, CUDA, and
  audio playback require machine-specific hardware/runtime verification.
  faster-whisper and WebRTC VAD are currently excluded from Python 3.15
  installs because compatible wheels are unavailable in this environment.
- **Status:** Implemented; hardware-backed acceptance remains unverified.

## Current prompt phases

### Phase 6: Wake-up and sleep system

- **Modules:** `voice/triggers.py`, `voice/state_machine.py`, and local VAD/STT.
- **Status:** Implemented; synthetic audio and state-machine tests pass.
- **Limitations:** Live microphone, wake phrase, and audio output were not
  certified on target hardware.

### Phase 7: Windows PC control

- **Modules:** `tools/pc_control.py`, `tools/vscode.py`, and tool registration.
- **Status:** Implemented with mocked automation tests.
- **Limitations:** The requested interactive desktop scenario was not run.

### Phase 8: Web search

- **Modules:** `tools/web.py` and agent web-routing/prompt integration.
- **Status:** Implemented with tests for search, extraction, URL validation,
  redirects, and private-address rejection.
- **Limitations:** A live current-news query was not run as an acceptance demo.

### Phase 9: Desktop UI

- **Modules:** `ui/app_window.py`, `ui/tray.py`, and the default GUI entry point.
- **Status:** Implemented with mocked UI, tray, preferences, and state tests.
- **Limitations:** A live GUI session and hardware voice interaction remain
  unverified.

### Phase 10: Final integration and quality assurance

- **Deliverables:** Default-to-GUI startup, explicit CLI modes, shared VAD
  utterance buffering, Windows Startup-folder install/uninstall script, and
  final setup/troubleshooting documentation.
- **Status:** Implemented; automated suite and isolated autostart lifecycle and
  shortcut-safety checks pass.
- **Limitations:** Provider credentials, voice hardware, and interactive
  Windows demo scenarios require target-machine verification; the repository
  directory is not a Git repository, so Git-history secret scanning was not
  available.
