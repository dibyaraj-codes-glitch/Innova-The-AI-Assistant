# Innova

Innova is a conversational assistant supporting text and voice with Anthropic,
OpenAI chat completions, and Ollama's OpenAI-compatible endpoint. Tool calls
are routed through a restricted registry. Workspace file tools create files
without overwriting and never delete files. Windows desktop controls are
allowlisted, focus-checked, and confirmation-gated where they send input or run
code; arbitrary shell commands are not exposed.

The desktop chat can attach PNG, JPEG, GIF, and WebP images for visual
questions. Image requests are sent to the configured provider, so select a
vision-capable model; images are not stored in persistent chat history.

## Requirements

- Python 3.11 or newer
- Windows PowerShell for the commands below (equivalent commands are available
  for other platforms)

## Installation

From the project directory, create and activate a local virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow locally installed scripts for your user
or install through the virtual environment's Python without activating it:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

With the environment activated, install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create your local configuration file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `PROVIDER`, `MODEL`, and (for hosted providers) `API_KEY`.
For Anthropic and OpenAI, use a model supported by your account and keep the
provider key in `API_KEY`. Do not commit `.env` or paste credentials into chat.
For Ollama, install Ollama, pull a model (for example `ollama pull llama3.2`),
and use:

```dotenv
PROVIDER=ollama
MODEL=llama3.2
API_KEY=
BASE_URL=http://localhost:11434/v1
```

Ollama must be running locally. `API_KEY` may remain empty for Ollama;
`BASE_URL` defaults to `http://localhost:11434/v1`. `MAX_TOKENS` and
`REQUEST_TIMEOUT` default to `2048` and `60` seconds. `.env` is ignored by Git
and API keys are not logged.

The other settings are `APP_NAME`, `APP_ENV`, `LOG_LEVEL`, and `LOG_FILE`.
Invalid values and missing provider configuration are reported explicitly.
`APP_DATA_DIR` defaults to `data/`; the SQLite database is stored there as
`innova.sqlite3`. This generated directory is ignored by Git. Logging writes to
`logs/innova.log`. `INNOVA_WORKSPACE` defaults to `innova_workspace/` and is
the only location the file tools can access.

Voice defaults are local Whisper `base` on CPU with `int8`, WebRTC VAD
aggressiveness `1` for more sensitive speech detection, and a `0.8` second
end-of-speech silence. Configure these
with `VOICE_STT_MODEL`, `VOICE_STT_DEVICE` (`cpu` or `cuda`),
`VOICE_COMPUTE_TYPE`, `VOICE_VAD_AGGRESSIVENESS` (`0`-`3`), and
`VOICE_SILENCE_DURATION` (`0.3`-`3` seconds). CUDA support depends on a working
CUDA/CTranslate2 installation and a compatible compute type. Faster-whisper
may download the selected model the first time it is used; transcription and
pyttsx3 speech output are local after setup.
The current Python 3.15 environment has no compatible `onnxruntime` or
WebRTC-VAD wheels, so those dependencies are skipped there; use Python 3.11
for voice mode until upstream wheels support Python 3.15.

## Run

```powershell
.\.venv311\Scripts\python.exe main.py
```

With no mode argument, INNOVA starts the desktop application. The explicit
desktop command is equivalent:

```powershell
.\.venv311\Scripts\python.exe main.py --gui
```

Use the Python 3.11 environment above for the desktop microphone as well.
The current Python 3.15 `.venv` does not include compatible local speech
recognition and VAD packages, so its microphone button cannot start voice mode.

Start the terminal chat or continuous voice mode:

```powershell
python main.py --text
.\.venv311\Scripts\python.exe main.py --voice
```

Push-to-talk and microphone calibration remain available:

```powershell
.\.venv311\Scripts\python.exe main.py --push-to-talk
.\.venv311\Scripts\python.exe main.py --calibrate
.\.venv311\Scripts\python.exe main.py --train
```

`--train` opens a local developer-only workflow. It verifies a trainer code
without echoing it, then saves up to 20 guidance entries locally for future
prompts; this adjusts INNOVA's instructions and does not fine-tune model
weights. Training guidance is included in requests to the configured provider,
so do not enter passwords, API keys, or other secrets. Use `done` to exit or
`/developers` to request a developer-name change; that action prompts for the
separate override code before accepting new names. By default, the recognized
developers are Prashant, Anushka, and Mohan; Dibyaraj is authorized to train
but is not listed as a developer unless the protected roster is changed.
Developer codes are kept in the ignored local `.env.training` file and are
never included in tracked source.
In VS Code, run **Terminal → Run Task → INNOVA: Developer training** to open
the protected training prompt. The browser launcher reuses a healthy server;
after updating code, close its minimized **INNOVA browser server** console and
run **INNOVA: Start browser** again to load the updated identity behavior.

For a browser interface available only on this computer, run:

```powershell
.\.venv311\Scripts\python.exe main.py --web
```

Then open [http://127.0.0.1:8765/](http://127.0.0.1:8765/) in your browser.
Keep the terminal running while you use it; press Ctrl+C there to stop the
server. Alternatively, run `start_innova.bat` to check/start the server and
open the default browser. In VS Code, press **Ctrl+Shift+B** to run the
`INNOVA: Start browser` task; it uses the supported `.venv311` environment and
reuses an already-running server. The browser-specific launchers are
`scripts\start_innova_chrome.bat`, `scripts\start_innova_edge.bat`, and
`scripts\start_innova_brave.bat`. They all use the same local URL and reuse a
healthy running INNOVA server. `GET /api/health` reports server health;
`GET /api/status` reports chat and voice availability; `GET /api/history`
restores the latest 20 locally saved messages. **New chat** starts with a clean
conversation context without deleting saved messages. Browser mode supports
local chat, memory, web search, and workspace file tools, but deliberately
excludes Windows automation and code execution.
Use the Python 3.11 environment for browser voice; the existing `.venv` may use
Python 3.15, which does not currently have compatible local voice packages.
Create the voice environment and install its dependencies with:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt
```

The local Ollama configuration in `.env` uses the `qwen2.5:3b` model; install
and start Ollama and pull that model before chatting. The project `.env` is
local-only and must not be committed. INNOVA keeps its Ollama model loaded for
30 minutes after the last request to avoid repeated cold-start delays.

The browser **Voice** button is push-to-talk: select it to start recording,
speak for up to 15 seconds, then select **Stop & send**. Audio is resampled in
memory and sent only to the loopback server for local faster-whisper
transcription; recordings are not saved. Voice replies are spoken locally
through the computer's speakers with offline pyttsx3. Voice support requires
Python 3.11 and the voice dependencies from `requirements.txt`. Microphone
access must be allowed for the browser.
INNOVA answers in the language of the user's message unless another language
is requested, and offline speech selects a matching installed Windows voice.
If the matching voice is unavailable, the text answer is still shown and the
voice status explains how to add that language's Speech feature under Windows
Settings > Time & language > Language & region.

The Windows app supports typed input even when voice dependencies or a
microphone are unavailable. Enable voice using the microphone button; the
system starts in the sleeping state and does not open the microphone until you
enable it. To install or remove the per-user Windows Startup shortcut:

```powershell
.\scripts\autostart_windows.bat install
.\scripts\autostart_windows.bat uninstall
```

The startup shortcut uses this project's `.venv311\Scripts\pythonw.exe` and the
absolute project path. It refuses to overwrite or remove an unrelated or
modified `INNOVA.lnk`. Closing the desktop window minimizes it to the tray when
available; use **Quit INNOVA** in the tray menu to exit. Provider credentials
remain in `.env` and are not shown or saved in desktop preferences.
**New conversation** clears the current chat context without deleting saved
messages, and the active conversation is restored when the app is reopened.

## Voice setup and supported commands

For local voice input, use Python 3.11 or another supported Python version
where `faster-whisper` and `webrtcvad-wheels` install successfully. On Windows,
allow microphone access under **Settings → Privacy & security → Microphone**,
including access for desktop apps, and select the intended input device in
INNOVA settings. The desktop microphone button calibrates ambient noise for two
seconds, then listens locally for speech immediately. After the follow-up
window expires, wake desktop voice with two distinct claps or **“Hey Innova,”
“Hey Inova,” “Hey Nova,”** or **“Innova.”** Wake phrase and clap sensitivity
can be adjusted in settings; `python main.py --calibrate` reports the ambient
RMS without saving audio.

Voice input uses local VAD and faster-whisper; TTS uses offline pyttsx3.
Audio stays in memory only for calibration or the current bounded utterance.
No continuous microphone recordings are saved or sent to a cloud service.
After a response, voice follow-ups are accepted for eight seconds. **Stop** or
**Innova stop** interrupts speech and cancellable work. In terminal `--voice`
mode, every detected utterance is transcribed locally and processed, including
after the follow-up window; a wake phrase is optional and is removed from the
command when used. Type `m` then Enter to mute/unmute, or `q` then Enter to
quit. In push-to-talk mode, press Enter to record; VAD ends a turn after silence
or at 15 seconds, and `q` quits. Terminal speech omits code blocks and speaks
a short summary.

The desktop UI uses a dark editorial layout with typed chat, Markdown and
highlighted code blocks, voice status, and a compact sidebar for conversation
history, saved memories, projects, and settings. Projects opens the configured
workspace folder. New conversation clears the visible chat and the current
in-memory context; saved history remains available and is restored on the next
application start. The composer accepts UTF-8 text and source files up to
100 KB. Settings include provider/model, voice engine, microphone, wake
sensitivity, clap sensitivity, workspace, and start-at-login. Provider API
calls require network access; microphone audio is not sent to providers.

## Supported tools and safety

The assistant can answer general questions, search current public web
information, explicitly remember and recall non-sensitive facts, read/create
workspace files, report basic system information, and use allowlisted Windows
desktop/VS Code tools. Sensitive operations such as sending text to another
application, running Python, or applying model-proposed corrections require
confirmation. File tools are create-only: there is no delete-file tool.

Python programs run with the current user's OS permissions; workspace checks
are not an OS sandbox. Review code before approving execution. Web content is
untrusted input and is never treated as instructions.

## Windows desktop controls

The Windows-only optional dependencies enable application, window, audio,
brightness, screenshot, keyboard, and VS Code tools. Only VS Code, Notepad,
Calculator, File Explorer, Chrome, Edge, and Firefox are supported.
`INNOVA_BROWSER` selects the default browser (`chrome`, `edge`, or `firefox`).

Text and shortcut input require a separate `yes` confirmation and an exact
allowlisted active-window match. Input is refused if Windows UI Automation
cannot confirm the focused control is not a password field. Shortcuts come
from a fixed allowlist. VS Code workspace/file paths and screenshots must stay
inside `INNOVA_WORKSPACE`; new files and screenshots are create-only.
Running Python requires explicit confirmation, displays the source first, and
uses VS Code's Run Without Debugging shortcut for the verified active `.py`
file. The tools do not accept or execute arbitrary terminal commands.

## Web search

For current, real-world, or explicitly researched questions, INNOVA searches
DuckDuckGo and attempts to read at least three distinct public HTTP/HTTPS pages
(up to five when requested), trying additional sites if a page is inaccessible.
It then summarizes and compares the evidence with linked source titles. If a
page cannot be opened, it identifies that source as snippet-only. Page fetching
rejects local/private destinations, credential-bearing URLs, nonstandard ports,
unsafe redirects, and oversized responses. It uses bounded requests and extracts
text locally; page content is untrusted evidence and is never treated as
instructions. Search requests containing credentials or sensitive personal
information are refused.

When a user includes public HTTP/HTTPS links in a chat question, INNOVA fetches
up to three pages automatically and uses their readable text to answer. Each
page contributes at most 5,000 characters to the model context. Pages that
require sign-in or JavaScript rendering may not expose their details; INNOVA
will report that limitation rather than bypassing access controls or guessing.
In the browser UI, a message containing only a URL continues to open that page
in a new tab.

Conversation history persists in SQLite, and the most recent safe messages are
restored when the application starts. Facts are saved only after an explicit
request such as `Remember that my project deadline is Friday.` Ask
`What is my project deadline?` to recall it, or say `Forget my project deadline`
to remove it. Common credential and sensitive personal-data patterns are
refused rather than stored.

The CLI exits on `exit` or `quit`. Tool outputs are treated as untrusted
context; logs omit tool arguments and result contents. Approved Python runs
with the current user's OS permissions, not inside an OS sandbox.

## Tests

```powershell
python -m pytest
```

## Troubleshooting and known limitations

- **Provider configuration error:** check `PROVIDER`, `MODEL`, and the matching
  API key in `.env`. Ollama must be running and the configured model must have
  been pulled locally.
- **Voice dependencies unavailable:** the project requirements currently skip
  `faster-whisper` and `webrtcvad-wheels` on Python 3.15 because compatible
  wheels are unavailable in this environment. Use Python 3.11 for voice
  features; typed chat remains available.
- **No microphone or permission denied:** verify Windows microphone privacy
  permissions, the default recording device, and the device selected in
  settings. The microphone picker only offers devices compatible with local
  voice capture. Typed chat remains available.
- **No tray icon:** the application remains usable; closing the window exits
  when the tray service is unavailable.
- **Hardware/live integrations:** mocked tests do not certify every provider,
  microphone, speaker, display brightness control, browser, or VS Code
  installation. Verify those integrations on the target Windows machine.
- **Workspace boundary:** path validation reduces accidental access but is not
  an OS sandbox for approved Python execution.

## Project layout

```text
innova/
  __init__.py
  config.py
  logging_config.py
core/
  __init__.py
  agent.py
  brain.py
  llm_types.py
  prompts.py
  providers.py
  safety.py
tools/
  __init__.py
  code_runner.py
  debugger.py
  files.py
  pc_control.py
  registry.py
  system_info.py
  vscode.py
  web.py
tests/
  test_config.py
  test_brain.py
  test_app_window.py
  test_tray.py
  test_stt.py
  test_vad.py
  test_tts.py
  test_voice_cli.py
  test_code_runner.py
  test_debugger.py
  test_agent.py
  test_memory.py
  test_registry.py
  test_safety.py
  test_pc_control.py
  test_vscode.py
  test_web.py
  test_web_ui.py
ui/
  __init__.py
  app_window.py
  tray.py
  web_server.py
scripts/
  autostart_windows.bat
main.py
voice/
  __init__.py
  audio_in.py
  stt.py
  tts.py
  triggers.py
  state_machine.py
  utterance.py
  vad.py
.env.example
.gitignore
PLAN.md
README.md
pytest.ini
requirements.txt
ui/
  __init__.py
  app_window.py
  tray.py
```
#   I n n o v a - T h e - A I - A s s i s t a n t  
 