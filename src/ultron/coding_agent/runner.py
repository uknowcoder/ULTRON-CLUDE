"""Subprocess runner, env scrubbing, cancellation, and output parsing.

Isolates Claude Code in a dedicated child process with no shell, scrubbed
OpenUltron credentials, a single-active-task lock, hard wall-clock timeouts,
process-tree termination on Windows, and secret redaction on every result.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from ultron.coding_agent.permissions import assert_safe_argv
from ultron.server.ultron_safety import redact

logger = logging.getLogger(__name__)

_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_POLL_INTERVAL_S = 0.2

# Remove OpenUltron / cloud / personal secrets from Claude Code's child env.
_SCRUB_SUFFIXES = (
    "_API_KEY",
    "_ENCRYPTION_KEY",
    "_PRIVATE_KEY",
    "_ACCESS_KEY",
    "_SECRET_KEY",
    "_AUTH_KEY",
    "_TOKEN",
    "_PASSWORD",
    "_SECRET",
    "_ICS",
)
_SCRUB_EXACT = frozenset({"STORAGE_ENCRYPTION_KEY"})
_SCRUB_PREFIXES = ("OMNIROUTE_", "GMAIL_", "TELEGRAM_", "ULTRON_API_")


class TaskState(str, Enum):
    """Lifecycle state of the coding agent task runner."""

    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class TaskResult:
    """Structured outcome returned by :meth:`TaskRunner.run_task`."""

    ok: bool
    state: TaskState
    summary: str
    raw_text: str = ""
    session_id: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    duration_s: float = 0.0
    cost_usd: float | None = None


def build_sanitized_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment stripped of OpenUltron/cloud secrets."""
    source = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}
    for key, value in source.items():
        upper = key.upper()
        if upper in _SCRUB_EXACT:
            continue
        if any(upper.endswith(sfx) for sfx in _SCRUB_SUFFIXES):
            continue
        if any(upper.startswith(pfx) for pfx in _SCRUB_PREFIXES):
            continue
        clean[key] = value
    clean["DISABLE_TELEMETRY"] = "1"
    clean["DO_NOT_TRACK"] = "1"
    return clean


def terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate ``proc`` and any child processes it spawned."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(  # nosemgrep
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=_NOWIN,
                shell=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
        except OSError:
            pass


_ERR_AUTH = re.compile(
    r"\b(not logged in|unauthorized|401|403|invalid api key|auth(?:entication)? failed|please run .*login)\b",
    re.I,
)
_ERR_NETWORK = re.compile(
    r"\b(econnrefused|enotfound|etimedout|network|connection refused|connection reset|dns|offline|failed to fetch)\b",
    re.I,
)
_ERR_PERMISSION = re.compile(
    r"\b(permission denied|permission_denied|not permitted|denied by permission)\b",
    re.I,
)
_ERR_PROVIDER = re.compile(
    r"\b(rate limit|429|overloaded|503|502|529|model not found|api error|quota)\b",
    re.I,
)


def classify_error(text: str, returncode: int) -> str:
    """Map error output text / exit code into a clear diagnostic category."""
    if _ERR_AUTH.search(text):
        return "auth_error"
    if _ERR_PERMISSION.search(text):
        return "permission_denied"
    if _ERR_NETWORK.search(text):
        return "network_error"
    if _ERR_PROVIDER.search(text):
        return "provider_error"
    if returncode != 0:
        return "process_crash"
    return "unknown_error"


def parse_claude_json_output(
    stdout: str,
    stderr: str,
    returncode: int,
    *,
    max_output_chars: int = 24000,
) -> tuple[bool, str, str | None, str | None, float | None]:
    """Parse Claude Code ``--output-format json`` output safely and redact secrets.

    Returns ``(ok, text, session_id, error_type, cost_usd)``.
    """
    raw_out = (stdout or "").strip()
    raw_err = (stderr or "").strip()

    if not raw_out and returncode != 0:
        safe_err = redact(raw_err or f"Claude Code exited with code {returncode}.")
        return (
            False,
            safe_err[:max_output_chars],
            None,
            classify_error(safe_err, returncode),
            None,
        )

    data: Any = None
    if raw_out:
        try:
            data = json.loads(raw_out)
        except json.JSONDecodeError:
            # Some CLI versions print a warning line before JSON; try last JSON object.
            lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
            for line in reversed(lines):
                if line.startswith("{") and line.endswith("}"):
                    try:
                        data = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue

    if isinstance(data, dict):
        session_id = (
            str(data["session_id"]) if isinstance(data.get("session_id"), str) else None
        )
        cost_raw = data.get("total_cost_usd")
        cost_usd = float(cost_raw) if isinstance(cost_raw, (int, float)) else None
        is_error = bool(data.get("is_error", False)) or data.get("subtype") == "error"
        result_text = data.get("result")
        if not isinstance(result_text, str):
            errors = data.get("errors")
            if isinstance(errors, list) and errors:
                result_text = "\n".join(str(e) for e in errors)
            else:
                result_text = ""
        safe_text = redact(result_text)[:max_output_chars]
        if is_error or returncode != 0:
            err_context = f"{safe_text}\n{redact(raw_err)}"
            return (
                False,
                safe_text or redact(raw_err)[:max_output_chars],
                session_id,
                classify_error(err_context, returncode),
                cost_usd,
            )
        return True, safe_text, session_id, None, cost_usd

    # Unparseable output
    safe_out = redact(raw_out)[:max_output_chars]
    safe_err = redact(raw_err)[:max_output_chars]
    if returncode != 0:
        return (
            False,
            safe_out or safe_err or f"Claude Code exited with code {returncode}.",
            None,
            classify_error(f"{safe_out}\n{safe_err}", returncode),
            None,
        )
    return False, safe_out, None, "parse_error", None


class TaskRunner:
    """Runs one Claude Code subprocess at a time with timeout & cancellation."""

    def __init__(self, *, max_output_chars: int = 24000) -> None:
        self._max_output_chars = max_output_chars
        self._state_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._state: TaskState = TaskState.IDLE
        self._action: str = ""
        self._project: str = ""
        self._started_at: float = 0.0
        self._finished_at: float = 0.0
        self._last_error: str | None = None

    def is_running(self) -> bool:
        with self._state_lock:
            return self._state == TaskState.RUNNING

    def status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of current or most recent task state."""
        with self._state_lock:
            elapsed = 0.0
            if self._started_at:
                end = (
                    time.monotonic()
                    if self._state == TaskState.RUNNING
                    else self._finished_at
                )
                elapsed = max(0.0, round(end - self._started_at, 1))
            return {
                "state": self._state.value,
                "action": self._action,
                "project": self._project,
                "elapsed_s": elapsed,
                "error_type": self._last_error,
            }

    def stop(self) -> bool:
        """Cancel the currently running Claude Code task, if any."""
        with self._state_lock:
            if self._state != TaskState.RUNNING:
                return False
            self._cancel_event.set()
            proc = self._proc
        if proc is not None:
            terminate_process_tree(proc)
        return True

    def run_task(
        self,
        argv: list[str],
        cwd: Path,
        *,
        action: str,
        project_alias: str,
        timeout_s: int = 120,
        env: dict[str, str] | None = None,
    ) -> TaskResult:
        """Execute ``argv`` inside ``cwd`` with strict safety, lock, and timeout."""
        assert_safe_argv(argv)
        if not cwd.exists() or not cwd.is_dir():
            return TaskResult(
                ok=False,
                state=TaskState.FAILED,
                summary=f"Project directory does not exist: {cwd}",
                error_type="invalid_directory",
                error_message=f"Directory missing: {cwd}",
            )

        with self._state_lock:
            if self._state == TaskState.RUNNING:
                return TaskResult(
                    ok=False,
                    state=TaskState.RUNNING,
                    summary=(
                        f"A coding task ({self._action} on {self._project}) is already "
                        "running. Ask me to stop it first or check its status."
                    ),
                    error_type="duplicate_task",
                    error_message="Another coding task is already running.",
                )
            self._cancel_event.clear()
            self._state = TaskState.RUNNING
            self._action = action
            self._project = project_alias
            self._started_at = time.monotonic()
            self._finished_at = 0.0
            self._last_error = None
            self._proc = None

        child_env = build_sanitized_env() if env is None else env
        start = time.monotonic()
        stdout_buf = ""
        stderr_buf = ""
        returncode = -1
        proc: subprocess.Popen[str] | None = None

        try:
            proc = subprocess.Popen(  # nosemgrep
                argv,
                cwd=str(cwd),
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_NOWIN,
                shell=False,
            )
            with self._state_lock:
                self._proc = proc

            deadline = start + timeout_s
            while True:
                if self._cancel_event.is_set():
                    terminate_process_tree(proc)
                    stdout_buf, stderr_buf = self._drain_pipes(proc)
                    duration = round(time.monotonic() - start, 2)
                    return self._finish(
                        TaskResult(
                            ok=False,
                            state=TaskState.CANCELLED,
                            summary=f"Cancelled the {action} task on {project_alias}.",
                            raw_text=redact(stdout_buf)[: self._max_output_chars],
                            error_type="cancelled",
                            error_message="Task cancelled by user.",
                            duration_s=duration,
                        )
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    terminate_process_tree(proc)
                    stdout_buf, stderr_buf = self._drain_pipes(proc)
                    duration = round(time.monotonic() - start, 2)
                    return self._finish(
                        TaskResult(
                            ok=False,
                            state=TaskState.TIMEOUT,
                            summary=(
                                f"The {action} task on {project_alias} timed out after "
                                f"{timeout_s} seconds and was stopped."
                            ),
                            raw_text=redact(stdout_buf)[: self._max_output_chars],
                            error_type="timeout",
                            error_message=f"Timed out after {timeout_s}s.",
                            duration_s=duration,
                        )
                    )

                try:
                    stdout_buf, stderr_buf = proc.communicate(
                        timeout=min(_POLL_INTERVAL_S, remaining)
                    )
                    returncode = proc.returncode if proc.returncode is not None else -1
                    break
                except subprocess.TimeoutExpired:
                    continue

        except FileNotFoundError as exc:
            return self._finish(
                TaskResult(
                    ok=False,
                    state=TaskState.FAILED,
                    summary="Claude Code executable could not be found.",
                    error_type="not_installed",
                    error_message=redact(str(exc)),
                    duration_s=round(time.monotonic() - start, 2),
                )
            )
        except OSError as exc:
            return self._finish(
                TaskResult(
                    ok=False,
                    state=TaskState.FAILED,
                    summary=f"Failed to start Claude Code: {redact(str(exc))}",
                    error_type="process_crash",
                    error_message=redact(str(exc)),
                    duration_s=round(time.monotonic() - start, 2),
                )
            )

        duration = round(time.monotonic() - start, 2)
        ok, text, session_id, error_type, cost_usd = parse_claude_json_output(
            stdout_buf,
            stderr_buf,
            returncode,
            max_output_chars=self._max_output_chars,
        )
        if ok:
            return self._finish(
                TaskResult(
                    ok=True,
                    state=TaskState.COMPLETED,
                    summary=text,
                    raw_text=text,
                    session_id=session_id,
                    duration_s=duration,
                    cost_usd=cost_usd,
                )
            )

        return self._finish(
            TaskResult(
                ok=False,
                state=TaskState.FAILED,
                summary=self._friendly_error(error_type, text),
                raw_text=text,
                session_id=session_id,
                error_type=error_type,
                error_message=text[:500] if text else f"Exit code {returncode}",
                duration_s=duration,
                cost_usd=cost_usd,
            )
        )

    @staticmethod
    def _drain_pipes(proc: subprocess.Popen[str]) -> tuple[str, str]:
        try:
            out, err = proc.communicate(timeout=2)
            return out or "", err or ""
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return "", ""

    @staticmethod
    def _friendly_error(error_type: str | None, detail: str) -> str:
        messages = {
            "auth_error": (
                "Claude Code authentication failed. Please run 'claude auth login' "
                "in your terminal and try again."
            ),
            "network_error": (
                "Claude Code could not reach its service. Check your internet "
                "connection and try again."
            ),
            "permission_denied": (
                "Claude Code blocked that operation under its permission rules."
            ),
            "provider_error": (
                "The Claude model service returned an error or rate limit. "
                "Please try again shortly."
            ),
            "parse_error": "Claude Code returned an unexpected output format.",
            "process_crash": "Claude Code exited unexpectedly while running the task.",
        }
        base = messages.get(error_type or "", "Claude Code could not complete the task.")
        if detail and len(detail) <= 240:
            return f"{base} ({detail})"
        return base

    def _finish(self, result: TaskResult) -> TaskResult:
        with self._state_lock:
            self._state = result.state
            self._finished_at = time.monotonic()
            self._last_error = result.error_type
            self._proc = None
        return result
