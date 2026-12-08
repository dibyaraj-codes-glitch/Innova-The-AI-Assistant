"""Confirmation-gated Python execution inside the configured workspace."""

from dataclasses import dataclass
import logging
import os
import subprocess
import sys
from threading import Thread
import time
from typing import BinaryIO

import psutil

from core.safety import RiskClassification, SafetyEngine, SafetyViolation
from innova.config import Settings
from tools.registry import ToolContext, ToolExecutionError, tool

_MAX_TIMEOUT_SECONDS = 30.0
_MAX_OUTPUT_BYTES = 32_768
_RUNNER_BOOTSTRAP = (
    "import os, runpy, sys; "
    "script = sys.argv[1]; "
    "sys.path.insert(0, os.path.dirname(script)); "
    "sys.argv = sys.argv[1:]; "
    "runpy.run_path(script, run_name='__main__')"
)
logger = logging.getLogger(__name__)


class CodeRunnerError(ValueError):
    """Raised when an execution request cannot be safely fulfilled."""


class ExecutionApprovalRequired(CodeRunnerError):
    """Raised when the caller has not explicitly approved code execution."""


@dataclass(frozen=True)
class ExecutionResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    output_truncated: bool = False

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def as_dict(self) -> dict[str, object]:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "output_truncated": self.output_truncated,
        }


def _read_bounded(stream: BinaryIO, limit: int, output: bytearray, flags: list[bool]) -> None:
    total = 0
    while True:
        chunk = stream.read(4096)
        if not chunk:
            return
        remaining = limit - total
        if remaining > 0:
            output.extend(chunk[:remaining])
            total += min(len(chunk), remaining)
        if len(chunk) > remaining:
            flags[0] = True


def _stop_process_tree(process: subprocess.Popen[bytes]) -> None:
    try:
        root = psutil.Process(process.pid)
        processes = root.children(recursive=True) + [root]
    except psutil.Error:
        if process.poll() is None:
            process.kill()
        process.wait()
        return
    for child in processes:
        try:
            child.terminate()
        except psutil.Error:
            continue
    _, alive = psutil.wait_procs(processes, timeout=1)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            continue
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _workspace_safety(safety: SafetyEngine | None) -> SafetyEngine:
    if safety is not None:
        return safety
    try:
        return SafetyEngine(Settings.from_env().workspace_dir)
    except (OSError, ValueError):
        raise CodeRunnerError("The configured workspace is unavailable.") from None


def run_python_file(
    path: str,
    timeout: float = 30,
    *,
    safety: SafetyEngine | None = None,
    approved: bool = False,
) -> ExecutionResult:
    """Run an approved Python file; workspace confinement is not an OS sandbox."""
    if not approved:
        raise ExecutionApprovalRequired(
            "Explicit approval is required; Python runs with current user permissions."
        )
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise CodeRunnerError("Timeout must be a number from 0.1 to 30 seconds.")
    if not 0.1 <= timeout <= _MAX_TIMEOUT_SECONDS:
        raise CodeRunnerError("Timeout must be a number from 0.1 to 30 seconds.")

    workspace_safety = _workspace_safety(safety)
    try:
        target = workspace_safety.resolve_path(path)
    except (SafetyViolation, OSError, ValueError):
        raise CodeRunnerError(
            "Python file must be inside the Innova workspace."
        ) from None
    if target.suffix.lower() != ".py":
        raise CodeRunnerError("Only Python files can be run.")
    if not target.is_file():
        return ExecutionResult(
            2, "", "Python file does not exist in the Innova workspace."
        )

    command = [sys.executable, "-I", "-c", _RUNNER_BOOTSTRAP, str(target)]
    environment = {
        key: os.environ[key]
        for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH")
        if key in os.environ
    }
    environment["PYTHONIOENCODING"] = "utf-8"
    creation_flags = (
        subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    )
    started = time.monotonic()
    logger.info("Python execution started")
    try:
        process = subprocess.Popen(
            command,
            cwd=workspace_safety.workspace,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            creationflags=creation_flags,
        )
    except OSError:
        logger.info("Python execution finished status=launch_error")
        return ExecutionResult(127, "", "Python interpreter could not be started.")

    stdout = bytearray()
    stderr = bytearray()
    stdout_flags = [False]
    stderr_flags = [False]
    stdout_thread = Thread(
        target=_read_bounded,
        args=(process.stdout, _MAX_OUTPUT_BYTES, stdout, stdout_flags),
        daemon=True,
    )
    stderr_thread = Thread(
        target=_read_bounded,
        args=(process.stderr, _MAX_OUTPUT_BYTES, stderr, stderr_flags),
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()
    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _stop_process_tree(process)
    stdout_thread.join()
    stderr_thread.join()
    result = ExecutionResult(
        process.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
        timed_out,
        stdout_flags[0] or stderr_flags[0],
    )
    logger.info(
        "Python execution finished status=%s exit_code=%s timed_out=%s duration_ms=%d",
        "success" if result.succeeded else "error",
        result.exit_code,
        result.timed_out,
        int((time.monotonic() - started) * 1000),
    )
    return result


@tool(
    name="run_python_file",
    description=(
        "Run a Python file in the Innova workspace after approval. "
        "Execution is not OS-sandboxed and uses the current user's permissions."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1},
            "timeout": {
                "type": "number",
                "minimum": 0.1,
                "maximum": _MAX_TIMEOUT_SECONDS,
                "default": 30,
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    risk=RiskClassification.CONFIRM,
)
def run_python_file_tool(
    context: ToolContext, path: str, timeout: float = 30
) -> dict[str, object]:
    try:
        result = run_python_file(
            path, timeout, safety=context.safety, approved=context.approved
        )
    except CodeRunnerError as exc:
        raise ToolExecutionError(str(exc)) from None
    return result.as_dict()
