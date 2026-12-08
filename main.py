"""INNOVA application entry point."""

import argparse
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from getpass import getpass
from queue import Empty, Queue
from threading import Thread
import time
from typing import Protocol
import os
import sys
from pathlib import Path

from core.agent import Agent
from core.brain import Brain, LLMError
from core.memory import MemoryStore, MemoryStoreError
from core.safety import SafetyEngine
from core.training import (
    authenticate_trainer,
    has_configured_trainer_codes,
    verify_developer_change_code,
)
from innova.config import Settings
from innova.logging_config import configure_logging
from tools.registry import ToolDefinition
from voice.utterance import UtteranceBuffer as _UtteranceBuffer
from voice.vad import FRAME_BYTES, FRAME_DURATION_MS, SAMPLE_RATE


class _WakeAudioStream(Protocol):
    def __enter__(self) -> "_WakeAudioStream": ...

    def __exit__(self, *args: object) -> object: ...

    def read(self, frames: int) -> tuple[bytes, bool]: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...


def _confirm_tool(
    tool: ToolDefinition,
    arguments: dict[str, object],
    workspace: str | None = None,
) -> bool:
    print(f"\nApproval required: {tool.name} — {tool.description}")
    path = arguments.get("path")
    if isinstance(path, str):
        print(f"Workspace path: {path}")
    if tool.name in {
        "run_python_file",
        "debug_file",
        "vscode_run_active_python_file",
    }:
        print(
            "Warning: Python runs with your current user permissions; "
            "the workspace is not an OS sandbox."
        )
    if tool.name == "debug_file":
        print("The source and traceback will be sent to your configured LLM provider.")
    if tool.name in {
        "run_python_file",
        "debug_file",
        "vscode_run_active_python_file",
    } and workspace is not None:
        try:
            target = SafetyEngine(workspace).resolve_path(str(path))
            if not target.exists():
                print("The Python file is missing; no code will execute.")
            elif target.is_file() and target.stat().st_size <= 100_000:
                source = target.read_text(encoding="utf-8")
                print("Review this source before approving execution:")
                print(_safe_console_text(source))
            else:
                print("Source cannot be previewed; execution approval is denied.")
                return False
        except (OSError, UnicodeDecodeError, ValueError):
            print("Source cannot be previewed; execution approval is denied.")
            return False
    content = arguments.get("content")
    if tool.name == "apply_code_correction" and isinstance(content, str):
        print("Proposed replacement source:")
        print(_safe_console_text(content))
    if tool.name == "type_text":
        print(
            f"Target window: {arguments.get('application')} / "
            f"{arguments.get('window_title')}"
        )
        print("Text to send:")
        print(_safe_console_text(str(arguments.get("text", ""))))
    if tool.name in {"press_shortcut", "vscode_open_terminal", "vscode_open_command_palette"}:
        print(
            f"Target window: {arguments.get('application', 'vscode')} / "
            f"{arguments.get('window_title')}"
        )
        print(f"Shortcut/action: {arguments.get('shortcut', tool.name)}")
    if tool.name == "close_application":
        print(
            f"Application window to close: {arguments.get('application')} / "
            f"{arguments.get('window_title')}"
        )
    answer = input("Type yes to approve: ")
    return answer.strip().lower() == "yes"


def _safe_console_text(value: str) -> str:
    return "".join(
        character if character.isprintable() or character in "\r\n\t" else "?"
        for character in value
    )


def _relaunch_supported_runtime(argv: list[str]) -> None:
    if sys.version_info[:2] < (3, 15):
        return
    project_dir = Path(__file__).resolve().parent
    supported_python = project_dir / ".venv311" / "Scripts" / "python.exe"
    if not supported_python.is_file():
        return
    os.execv(
        str(supported_python),
        [str(supported_python), str(project_dir / "main.py"), *argv],
    )


def _run_voice(agent: Agent, settings: Settings) -> int:
    from voice.audio_in import AudioInputError, NoSpeechDetected, record_speech
    from voice.stt import SpeechRecognitionError, SpeechToText
    from voice.tts import SpeechOutputError, SpeechSynthesizer
    from voice.vad import VoiceActivityDetector, VoiceActivityError

    try:
        detector = VoiceActivityDetector(settings.voice_vad_aggressiveness)
        recognizer = SpeechToText(
            settings.voice_stt_model,
            device=settings.voice_stt_device,
            compute_type=settings.voice_compute_type,
        )
        print("Loading the local speech model; first use may download model files.")
        recognizer.load_model()
        synthesizer = SpeechSynthesizer()
    except (
        AudioInputError,
        SpeechOutputError,
        SpeechRecognitionError,
        VoiceActivityError,
        ValueError,
    ) as exc:
        print(f"Voice mode could not start: {exc}")
        return 1

    print("INNOVA voice mode. Press Enter to talk, or type 'q' to quit.")
    try:
        while True:
            try:
                command = input("Press Enter when ready: ").strip().lower()
            except EOFError:
                print("\nGoodbye.")
                return 0
            if command in {"q", "quit", "exit"}:
                print("Goodbye.")
                return 0
            try:
                audio = record_speech(
                    detector, silence_duration=settings.voice_silence_duration
                )
            except NoSpeechDetected:
                print("No speech detected; try again.")
                continue
            except AudioInputError as exc:
                print(f"Microphone error: {exc}")
                return 1
            try:
                transcription = recognizer.transcribe(audio)
            except SpeechRecognitionError as exc:
                print(f"Transcription error: {exc}")
                continue
            if not transcription.text:
                print("No words were recognized; try again.")
                continue
            print(f"You: {transcription.text}")
            if transcription.language_probability is not None:
                print(
                    f"Detected language: {transcription.language or 'unknown'} "
                    f"({transcription.language_probability:.2f} confidence)"
                )
            try:
                response = agent.respond(transcription.text)
            except (LLMError, MemoryStoreError) as exc:
                print(f"INNOVA could not respond: {exc}")
                continue
            print(f"INNOVA: {response}")
            try:
                synthesizer.speak(response)
            except SpeechOutputError as exc:
                print(f"Speech output error: {exc}")
    except KeyboardInterrupt:
        synthesizer.stop()
        print("\nVoice mode stopped.")
        return 0
    finally:
        synthesizer.close()


def _change_developer_roster(memory: MemoryStore, settings: Settings) -> None:
    for _ in range(3):
        try:
            code = getpass("Developer-change code: ")
        except EOFError:
            print("\nDeveloper roster was not changed.")
            return
        if verify_developer_change_code(code, settings):
            break
        print("Invalid code.")
    else:
        print("Developer roster was not changed.")
        return

    try:
        names = input("New developer names, separated by commas: ")
    except EOFError:
        print("\nDeveloper roster was not changed.")
        return
    try:
        memory.set_developer_names([name.strip() for name in names.split(",")])
    except (MemoryStoreError, ValueError) as exc:
        print(f"Developer roster was not changed: {exc}")
        return
    print(f"Developer roster updated: {', '.join(memory.get_developer_names())}")


def _run_training(settings: Settings) -> int:
    if not has_configured_trainer_codes(settings):
        print(
            "Training is unavailable until developer codes are configured "
            "in the private .env.training file."
        )
        return 1
    try:
        memory = MemoryStore(settings.app_data_dir)
    except MemoryStoreError as exc:
        print(f"Training could not start: {exc}")
        return 1

    trainer: str | None = None
    for _ in range(3):
        try:
            code = getpass("Developer training code: ")
        except EOFError:
            print("\nTraining cancelled.")
            return 0
        trainer = authenticate_trainer(code, settings)
        if trainer is not None:
            break
        print("Invalid code.")
    if trainer is None:
        print("Training access denied.")
        return 1

    print(f"Authenticated as {trainer}.")
    print(
        "Enter guidance to save locally, '/developers' to request a protected "
        "developer-name change, or 'done' to exit. Saved guidance is included "
        "in future prompts sent to your configured provider; do not enter secrets."
    )
    while True:
        try:
            instruction = input("Training: ").strip()
        except EOFError:
            print("\nTraining complete.")
            return 0
        if instruction.lower() in {"done", "exit", "quit"}:
            print("Training complete.")
            return 0
        if instruction.lower() == "/developers":
            _change_developer_roster(memory, settings)
            continue
        try:
            added = memory.add_training_instruction(instruction)
        except (MemoryStoreError, ValueError) as exc:
            print(f"Training was not saved: {exc}")
            continue
        if added:
            print("Training guidance saved locally.")
        else:
            print("That guidance is already saved.")


def _run_wake_voice(agent: Agent, settings: Settings) -> int:
    from voice.audio_in import AudioInputError
    from voice.state_machine import (
        VoiceState,
        VoiceStateMachine,
        play_wake_chime,
    )
    from voice.stt import SpeechRecognitionError, SpeechToText
    from voice.triggers import (
        DoubleClapDetector,
        TriggerError,
        WakePhraseDetector,
        calibrate_microphone,
        is_stop_command,
    )
    from voice.tts import SpeechOutputError, SpeechSynthesizer
    from voice.vad import VoiceActivityDetector, VoiceActivityError

    try:
        detector = VoiceActivityDetector(settings.voice_vad_aggressiveness)
        recognizer = SpeechToText(
            settings.voice_stt_model,
            device=settings.voice_stt_device,
            compute_type=settings.voice_compute_type,
        )
        print("Loading the local speech model; first use may download model files.")
        recognizer.load_model()
        synthesizer = SpeechSynthesizer()
        print("Calibrating ambient microphone noise for two seconds.")
        clap_detector = DoubleClapDetector(calibrate_microphone())
        wake_phrase = WakePhraseDetector()
        import sounddevice
    except (
        AudioInputError,
        SpeechOutputError,
        SpeechRecognitionError,
        TriggerError,
        VoiceActivityError,
        ImportError,
        ValueError,
    ) as exc:
        print(f"Wake voice mode could not start: {exc}")
        return 1

    pending_operation: Future[str] | None = None

    def cancel_operation() -> None:
        if pending_operation is not None:
            pending_operation.cancel()

    def show_state(state: VoiceState) -> None:
        print(f"\n[INNOVA] {state.value}")

    machine = VoiceStateMachine(
        on_state_change=show_state,
        stop_speech=synthesizer.stop,
        cancel_operation=cancel_operation,
    )
    stream_factory = sounddevice.RawInputStream
    try:
        stream: _WakeAudioStream = stream_factory(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_BYTES // 2,
        )
    except Exception as exc:
        synthesizer.close()
        print(f"Microphone could not start ({type(exc).__name__}).")
        return 1

    controls: Queue[str] = Queue()

    def read_controls() -> None:
        while True:
            try:
                command = input("Voice control: [m] microphone on/off, [q] quit: ")
            except EOFError:
                controls.put("q")
                return
            command = command.strip().lower()
            controls.put(command)
            if command in {"q", "quit", "exit"}:
                return

    control_thread = Thread(
        target=read_controls,
        name="innova-voice-controls",
        daemon=True,
    )
    utterance = _UtteranceBuffer()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="innova-agent")
    maximum_frames = round(15 * 1000 / FRAME_DURATION_MS)
    silence_frames = max(
        1,
        round(settings.voice_silence_duration * 1000 / FRAME_DURATION_MS),
    )
    speech_started = False
    running = True
    print(
        "INNOVA is listening locally and will transcribe and process each "
        "utterance. A wake phrase is optional. Type 'm' to disable/enable "
        "the microphone or 'q' to quit."
    )
    try:
        with stream:
            control_thread.start()
            while running:
                while True:
                    try:
                        command = controls.get_nowait()
                    except Empty:
                        break
                    if command in {"q", "quit", "exit"}:
                        running = False
                        break
                    if command == "m":
                        enabled = not machine.microphone_enabled
                        machine.set_microphone_enabled(enabled)
                        utterance.reset()
                        clap_detector.reset()
                        if enabled:
                            stream.start()
                            print("\n[INNOVA] Microphone enabled.")
                        else:
                            stream.stop()
                            print("\n[INNOVA] Microphone disabled.")
                    elif command:
                        print("Use 'm' to toggle the microphone or 'q' to quit.")
                if not running:
                    break
                if not machine.microphone_enabled:
                    time.sleep(0.05)
                    continue

                data, overflowed = stream.read(FRAME_BYTES // 2)
                if overflowed:
                    raise AudioInputError("Microphone audio overflowed.")
                frame = bytes(data)
                if len(frame) != FRAME_BYTES:
                    raise AudioInputError("Microphone returned an incomplete audio frame.")

                state = machine.state
                if state is VoiceState.SLEEPING and clap_detector.process_frame(frame):
                    machine.wake()
                    try:
                        play_wake_chime()
                    except Exception as exc:
                        print(f"Wake chime could not play ({type(exc).__name__}).")
                    machine.listen()

                speaking = detector.is_speech(frame)
                active_silence_frames = (
                    min(silence_frames, 15)
                    if machine.state in {VoiceState.THINKING, VoiceState.SPEAKING}
                    else silence_frames
                )
                completed_audio = utterance.process(
                    frame,
                    speaking,
                    active_silence_frames,
                    maximum_frames,
                )
                if completed_audio is not None:
                    try:
                        transcription = recognizer.transcribe(completed_audio)
                    except SpeechRecognitionError as exc:
                        print(f"Transcription error: {exc}")
                        continue
                    text = transcription.text.strip()
                    if not text:
                        continue
                    print(f"You: {text}")
                    state = machine.state
                    if state is VoiceState.SLEEPING:
                        machine.wake()
                        try:
                            play_wake_chime()
                        except Exception as exc:
                            print(f"Wake chime could not play ({type(exc).__name__}).")
                        machine.listen()
                        state = machine.state
                        wake_command = wake_phrase.command_after_wake_phrase(text)
                        if wake_command is not None:
                            text = wake_command
                            if not text:
                                continue
                    if is_stop_command(text) and state in {
                        VoiceState.THINKING,
                        VoiceState.SPEAKING,
                    }:
                        machine.interrupt()
                        pending_operation = None
                        speech_started = False
                        print("\n[INNOVA] Speech/operation stopped.")
                        continue
                    if state not in {VoiceState.LISTENING, VoiceState.FOLLOW_UP}:
                        continue
                    if state is VoiceState.FOLLOW_UP:
                        machine.listen()
                    machine.think()
                    pending_operation = executor.submit(agent.respond, text)

                if machine.state is VoiceState.THINKING and pending_operation is not None:
                    if pending_operation.done():
                        operation = pending_operation
                        pending_operation = None
                        try:
                            response = operation.result()
                        except CancelledError:
                            machine.interrupt()
                        except (LLMError, MemoryStoreError) as exc:
                            print(f"INNOVA could not respond: {exc}")
                            machine.interrupt()
                        else:
                            print(f"INNOVA: {response}")
                            try:
                                synthesizer.speak(response)
                            except SpeechOutputError as exc:
                                print(f"Speech output error: {exc}")
                                machine.interrupt()
                            else:
                                machine.speak()
                                speech_started = False

                if machine.state is VoiceState.SPEAKING:
                    if synthesizer.is_speaking():
                        speech_started = True
                    elif speech_started:
                        machine.finish_speaking()
                        speech_started = False
                machine.poll_timeout()
    except KeyboardInterrupt:
        print("\nWake voice mode stopped.")
    except (AudioInputError, TriggerError, VoiceActivityError) as exc:
        print(f"Wake voice mode stopped: {exc}")
        return 1
    except Exception as exc:
        print(f"Microphone session failed ({type(exc).__name__}).")
        return 1
    finally:
        machine.sleep()
        synthesizer.stop()
        synthesizer.close()
        executor.shutdown(wait=False, cancel_futures=True)
    print("Goodbye.")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        runtime_args = sys.argv[1:]
    else:
        runtime_args = argv
    _relaunch_supported_runtime(runtime_args)
    parser = argparse.ArgumentParser(description="Chat with INNOVA.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--text", action="store_true", help="start text chat")
    modes.add_argument("--voice", action="store_true", help="start continuous voice chat")
    modes.add_argument(
        "--push-to-talk",
        action="store_true",
        help="start push-to-talk voice chat",
    )
    modes.add_argument(
        "--calibrate",
        action="store_true",
        help="calibrate ambient microphone noise for two seconds",
    )
    modes.add_argument(
        "--train",
        action="store_true",
        help="authenticate a developer to save local training guidance",
    )
    modes.add_argument(
        "--gui",
        action="store_true",
        help="start the INNOVA desktop interface",
    )
    modes.add_argument(
        "--web",
        action="store_true",
        help="start the loopback-only browser interface",
    )
    args = parser.parse_args(argv)

    if not any(
        (
            args.text,
            args.voice,
            args.push_to_talk,
            args.calibrate,
            args.train,
            args.gui,
            args.web,
        )
    ):
        args.gui = True

    if args.calibrate:
        from voice.triggers import (
            ClapThresholds,
            DoubleClapDetector,
            TriggerError,
            calibrate_microphone,
        )

        try:
            ambient_rms = calibrate_microphone()
        except TriggerError as exc:
            print(f"Microphone calibration failed: {exc}")
            return 1
        detector = DoubleClapDetector(ambient_rms, ClapThresholds())
        print(f"Ambient RMS: {ambient_rms:.1f}")
        print(f"Clap trigger RMS (default thresholds): {detector.trigger_rms:.1f}")
        return 0

    try:
        settings = Settings.from_env()
        configure_logging(settings)
        if args.train:
            return _run_training(settings)
        if args.web:
            from ui.web_server import run_web_app

            return run_web_app(settings)
        if args.gui:
            from ui.app_window import run_app

            return run_app(settings)
        agent = Agent(
            Brain(settings),
            confirmation=lambda tool, arguments: _confirm_tool(
                tool, arguments, str(settings.workspace_dir)
            ),
        )
    except (LLMError, MemoryStoreError, ValueError, OSError, ImportError) as exc:
        print(f"INNOVA could not start: {exc}")
        return 1

    if args.voice:
        return _run_wake_voice(agent, settings)
    if args.push_to_talk:
        return _run_voice(agent, settings)

    print("Welcome to INNOVA. Type 'exit' or 'quit' to leave.")
    while True:
        try:
            user_text = input("You: ").strip()
            if user_text.lower() in {"exit", "quit"}:
                print("Goodbye.")
                return 0
            if not user_text:
                continue
            print(f"INNOVA: {agent.respond(user_text)}")
        except KeyboardInterrupt:
            print("\nGoodbye.")
            return 0
        except EOFError:
            print("\nGoodbye.")
            return 0
        except LLMError as exc:
            print(f"INNOVA could not respond: {exc}")
        except MemoryStoreError as exc:
            print(f"INNOVA memory error: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
