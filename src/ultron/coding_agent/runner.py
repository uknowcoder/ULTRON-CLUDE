"""Subprocess runner, Windows Job Object containment, cancellation, and redaction.

Isolates Claude Code in a dedicated child process with no shell, scrubbed
OpenUltron credentials, a single-active-task lock, monotonic generation fencing,
hard wall-clock timeouts, Windows Job Object kernel-handle termination (zero
PID-reuse TOCTOU), owner-conversation isolation, and secret redaction on every
stored or returned result.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from ultron.coding_agent.permissions import assert_safe_argv
from ultron.server.ultron_safety import redact

logger = logging.getLogger(__name__)

_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
_CREATION_FLAGS = _NOWIN | _NEW_GROUP
_POLL_INTERVAL_S = 0.15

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
    """Authoritative lifecycle state of the coding agent task runner."""

    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class TaskResult:
    """Structured outcome returned by :class:`TaskRunner`."""

    ok: bool
    state: TaskState
    summary: str
    raw_text: str = ""
    session_id: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    duration_s: float = 0.0
    cost_usd: float | None = None
    task_id: str | None = None


@dataclass(frozen=True)
class StopResult:
    """Outcome of a cancellation request.

    ``confirmed`` is ``True`` only when process exit (and Job Object active
    count == 0 when contained) was actually verified. ``__bool__`` returns
    ``stopped`` for backward compatibility with callers checking truthiness.
    """

    stopped: bool
    confirmed: bool
    message: str

    def __bool__(self) -> bool:
        return self.stopped


# -- Windows Job Object containment (stdlib ctypes, zero extra deps) ------------


class _WindowsJob:
    """Owns a single Win32 Job Object kernel handle safely across threads.

    Lifecycle rules:
    - Created with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` so Windows cleans up
      contained descendants even if OpenUltron crashes unexpectedly.
    - Attached via ``subprocess.Popen``'s live kernel ``_handle`` (never a PID).
    - ``terminate()`` never closes the handle, so concurrent ``stop()`` calls
      cannot trigger use-after-close or race with the worker thread.
    - ``close()`` is strictly idempotent and MUST be called by the worker only
      after the child process has exited (or before any process is assigned).
    """

    def __init__(self, handle: Any, kernel32: Any, accounting_cls: Any) -> None:
        self._handle: Any = handle
        self._kernel32 = kernel32
        self._accounting_cls = accounting_cls
        self._lock = threading.Lock()

    def terminate(self, exit_code: int = 1) -> bool:
        with self._lock:
            if self._handle is None:
                return False
            try:
                return bool(self._kernel32.TerminateJobObject(self._handle, exit_code))
            except OSError:
                return False

    def active_processes(self) -> int | None:
        import ctypes

        with self._lock:
            if self._handle is None:
                return None
            info = self._accounting_cls()
            try:
                ok = self._kernel32.QueryInformationJobObject(
                    self._handle,
                    1,  # JobObjectBasicAccountingInformation
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                    None,
                )
            except OSError:
                return None
            if not ok:
                return None
            return int(info.ActiveProcesses)

    def close(self) -> None:
        with self._lock:
            handle = self._handle
            self._handle = None
            if handle is not None:
                try:
                    self._kernel32.CloseHandle(handle)
                except OSError:
                    pass


def _create_windows_job() -> _WindowsJob | None:
    """Create a kill-on-close Windows Job Object using stdlib ``ctypes``."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class _BasicLimitInfo(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _ExtendedLimitInfo(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimitInfo),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _BasicAccountingInfo(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", ctypes.c_int64),
            ("TotalKernelTime", ctypes.c_int64),
            ("ThisPeriodTotalUserTime", ctypes.c_int64),
            ("ThisPeriodTotalKernelTime", ctypes.c_int64),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.CreateJobObjectW(None, None)
    if not handle:
        logger.warning("CreateJobObjectW failed (winerr=%s)", ctypes.get_last_error())
        return None

    info = _ExtendedLimitInfo()
    info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = kernel32.SetInformationJobObject(
        handle,
        9,  # JobObjectExtendedLimitInformation
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        logger.warning(
            "SetInformationJobObject failed (winerr=%s)", ctypes.get_last_error()
        )
        kernel32.CloseHandle(handle)
        return None

    return _WindowsJob(handle, kernel32, _BasicAccountingInfo)


def _assign_process_to_job(job: _WindowsJob, proc: subprocess.Popen[str]) -> bool:
    """Attach ``proc`` to ``job`` using its live kernel handle (no PID lookup)."""
    proc_handle = getattr(proc, "_handle", None)
    if not proc_handle:
        return False
    with job._lock:
        if job._handle is None:
            return False
        try:
            ok = bool(job._kernel32.AssignProcessToJobObject(job._handle, int(proc_handle)))
            if not ok:
                import ctypes

                logger.warning(
                    "AssignProcessToJobObject failed (winerr=%s); falling back to direct handle.",
                    ctypes.get_last_error(),
                )
            return ok
        except (OSError, ValueError, TypeError):
            return False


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


def _wait_job_empty(
    job: _WindowsJob, *, timeout_s: float = 2.0, poll_s: float = 0.02
) -> bool:
    """Poll a Windows Job Object until ``ActiveProcesses == 0`` or timeout.

    Returns ``False`` if the Job state is unavailable (``None``) or processes
    remain active when the deadline expires.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        active = job.active_processes()
        if active == 0:
            return True
        if active is None:
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_s)


def terminate_process_tree(
    proc: subprocess.Popen[str],
    *,
    job: _WindowsJob | None = None,
) -> bool:
    """Terminate ``proc`` (and its Job Object tree when contained) using handles.

    Never issues PID-based ``taskkill`` calls (eliminating PID-reuse TOCTOU).
    Returns ``True`` only when exit is actually confirmed.
    """
    if proc.poll() is not None:
        if job is not None:
            active = job.active_processes()
            if active == 0:
                return True
            if active is None:
                # Unavailable Job state must never be treated as confirmed exit.
                return False
            # Parent exited while descendants are still active in the Job.
            job.terminate(1)
            return _wait_job_empty(job, timeout_s=2.0)
        # Without Job containment on Windows, descendant exit cannot be confirmed
        # even after the parent process has exited.
        return os.name != "nt"

    if job is not None:
        job.terminate(1)
        try:
            proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        exited = proc.poll() is not None
        return exited and _wait_job_empty(job, timeout_s=2.0)

    # Fallback when no Job Object is attached (e.g. non-Windows or restricted parent Job):
    # terminate via Popen's live kernel handle only.
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if os.name == "nt":
        # Without Job containment on Windows, descendant exit cannot be confirmed.
        return False
    return proc.poll() is not None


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
    """Authoritative single-task subprocess manager with generation fencing."""

    def __init__(self, *, max_output_chars: int = 24000) -> None:
        self._max_output_chars = max_output_chars
        self._state_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._generation: int = 0
        self._task_id: str | None = None
        self._owner_conv: str = ""
        self._proc: subprocess.Popen[str] | None = None
        self._job: _WindowsJob | None = None
        self._state: TaskState = TaskState.IDLE
        self._action: str = ""
        self._project: str = ""
        self._started_at: float = 0.0
        self._finished_at: float = 0.0
        self._finished_wall: float = 0.0
        self._last_error: str | None = None
        self._last_summary: str = ""
        self._on_terminal: Callable[[dict[str, Any]], None] | None = None

    def set_on_terminal(
        self, callback: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Register a listener invoked when the active task transitions terminally."""
        with self._state_lock:
            self._on_terminal = callback

    def is_running(self) -> bool:
        with self._state_lock:
            return self._state == TaskState.RUNNING

    def is_owned_by(self, conv: str) -> bool:
        """Return True if the current/last task belongs to ``conv``."""
        if not conv:
            return False
        with self._state_lock:
            return bool(self._owner_conv) and self._owner_conv == conv

    def status(
        self,
        requesting_conv: str | None = None,
        *,
        include_summary: bool = True,
    ) -> dict[str, Any]:
        """Return a thread-safe, owner-isolated snapshot of task state.

        When ``requesting_conv`` is supplied and does not match ``owner_conv``,
        no summary, project alias, or error detail from another conversation is
        exposed.
        """
        with self._state_lock:
            state = self._state
            if state == TaskState.IDLE:
                return {
                    "state": state.value,
                    "task_id": None,
                    "action": "",
                    "project": "",
                    "elapsed_s": 0.0,
                    "error_type": None,
                    "summary": "",
                    "isolated": False,
                }
            if requesting_conv is not None and requesting_conv != self._owner_conv:
                return {
                    "state": "busy" if state == TaskState.RUNNING else TaskState.IDLE.value,
                    "task_id": None,
                    "action": "",
                    "project": "",
                    "elapsed_s": 0.0,
                    "error_type": None,
                    "summary": "",
                    "isolated": True,
                }
            elapsed = 0.0
            if self._started_at:
                end = (
                    time.monotonic()
                    if state == TaskState.RUNNING
                    else self._finished_at
                )
                elapsed = max(0.0, round(end - self._started_at, 1))
            return {
                "state": state.value,
                "task_id": self._task_id,
                "action": self._action,
                "project": self._project,
                "elapsed_s": elapsed,
                "error_type": self._last_error,
                "summary": self._last_summary if include_summary else "",
                "isolated": False,
            }

    def event_snapshot(
        self,
        requesting_conv: str | None = None,
        *,
        owner_verified: bool = False,
    ) -> dict[str, Any]:
        """Return strictly scoped task metadata for globally polled HUD events.

        Never includes ``summary`` or ``prompt``. When ``owner_verified`` is
        ``False`` or ``requesting_conv`` does not match a non-empty
        ``owner_conv``, returns **only** ``{"state": "busy" | "idle"}``.
        """
        with self._state_lock:
            state = self._state
            authorized_owner = (
                owner_verified
                and bool(requesting_conv)
                and bool(self._owner_conv)
                and requesting_conv == self._owner_conv
            )
            if not authorized_owner:
                return {
                    "state": "busy" if state == TaskState.RUNNING else TaskState.IDLE.value
                }
            elapsed = 0.0
            if self._started_at:
                end = (
                    time.monotonic()
                    if state == TaskState.RUNNING
                    else self._finished_at
                )
                elapsed = max(0.0, round(end - self._started_at, 1))
            return {
                "state": state.value,
                "task_id": self._task_id,
                "action": self._action,
                "elapsed_s": elapsed,
                "error_type": self._last_error,
                "finished_at": self._finished_wall,
                "project": self._project,
            }

    def stop(self, requesting_conv: str | None = None) -> StopResult:
        """Cancel the currently running task using handle/Job Object termination.

        Sets ``_cancel_event`` immediately (closing pre-spawn races) and waits
        for confirmed exit before reporting ``confirmed=True``.
        """
        with self._state_lock:
            if self._state != TaskState.RUNNING:
                return StopResult(
                    stopped=False,
                    confirmed=False,
                    message="No coding task is currently running.",
                )
            if requesting_conv is not None and (
                not self._owner_conv or requesting_conv != self._owner_conv
            ):
                return StopResult(
                    stopped=False,
                    confirmed=False,
                    message="You cannot stop a coding task started by another conversation.",
                )
            target_gen = self._generation
            self._cancel_event.set()
            proc = self._proc
            job = self._job

        if proc is None:
            # Pre-spawn or during Popen: wait briefly for worker to observe cancel
            # and commit CANCELLED (or register proc for immediate termination).
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with self._state_lock:
                    if self._generation != target_gen or self._state != TaskState.RUNNING:
                        return StopResult(
                            stopped=True,
                            confirmed=True,
                            message="Cancelled the coding task before it started.",
                        )
                    proc = self._proc
                    job = self._job
                if proc is not None:
                    break
                time.sleep(0.02)
            if proc is None:
                return StopResult(
                    stopped=True,
                    confirmed=False,
                    message=(
                        "Cancellation requested, but process termination could not "
                        "be confirmed yet."
                    ),
                )

        confirmed = terminate_process_tree(proc, job=job)
        if not confirmed:
            # If the worker already verified ActiveProcesses == 0 (or cancelled
            # pre-spawn before Popen), committed CANCELLED ("cancelled"), and then
            # closed the Job handle in finally:, active_processes() returns None
            # strictly due to teardown ordering. When no Job containment exists on
            # Windows, terminate_process_tree() returns False so the worker commits
            # error_type == "cancel_unconfirmed" and this check stays False.
            with self._state_lock:
                confirmed = (
                    self._generation == target_gen
                    and self._state == TaskState.CANCELLED
                    and self._last_error == "cancelled"
                )
        if confirmed:
            return StopResult(
                stopped=True,
                confirmed=True,
                message="Stopped the current coding task.",
            )
        return StopResult(
            stopped=True,
            confirmed=False,
            message=(
                "Cancellation requested, but process termination could not be "
                "confirmed yet."
            ),
        )

    def _reserve_slot(
        self,
        *,
        action: str,
        project_alias: str,
        owner_conv: str,
    ) -> tuple[int, str] | TaskResult:
        """Atomically claim the single RUNNING slot and clear prior task state."""
        with self._state_lock:
            if self._state == TaskState.RUNNING:
                if owner_conv and self._owner_conv and owner_conv != self._owner_conv:
                    msg = "Another coding task is already running. Ask me to check status or stop it first."
                else:
                    msg = (
                        f"A coding task ({self._action} on {self._project}) is already "
                        "running. Ask me to stop it first or check its status."
                    )
                return TaskResult(
                    ok=False,
                    state=TaskState.RUNNING,
                    summary=msg,
                    error_type="duplicate_task",
                    error_message="Another coding task is already running.",
                    task_id=self._task_id if owner_conv == self._owner_conv else None,
                )
            self._generation += 1
            gen = self._generation
            tid = str(uuid.uuid4())
            self._cancel_event.clear()
            self._task_id = tid
            self._owner_conv = owner_conv
            self._proc = None
            self._job = None
            self._state = TaskState.RUNNING
            self._action = action
            self._project = project_alias
            self._started_at = time.monotonic()
            self._finished_at = 0.0
            self._finished_wall = 0.0
            self._last_error = None
            self._last_summary = ""
            return gen, tid

    def run_task(
        self,
        argv: list[str],
        cwd: Path,
        *,
        action: str,
        project_alias: str,
        timeout_s: int = 120,
        env: dict[str, str] | None = None,
        owner_conv: str = "",
    ) -> TaskResult:
        """Execute ``argv`` synchronously inside ``cwd``."""
        assert_safe_argv(argv)
        if not cwd.exists() or not cwd.is_dir():
            return TaskResult(
                ok=False,
                state=TaskState.FAILED,
                summary=f"Project directory does not exist: {cwd}",
                error_type="invalid_directory",
                error_message=f"Directory missing: {cwd}",
            )
        reserved = self._reserve_slot(
            action=action, project_alias=project_alias, owner_conv=owner_conv
        )
        if isinstance(reserved, TaskResult):
            return reserved
        gen, tid = reserved
        return self._execute_reserved(
            gen=gen,
            tid=tid,
            argv=argv,
            cwd=cwd,
            action=action,
            project_alias=project_alias,
            timeout_s=timeout_s,
            env=env,
        )

    def start_background(
        self,
        argv: list[str],
        cwd: Path,
        *,
        action: str,
        project_alias: str,
        timeout_s: int = 120,
        env: dict[str, str] | None = None,
        owner_conv: str = "",
        on_complete: Callable[[TaskResult], None] | None = None,
    ) -> tuple[bool, TaskResult]:
        """Atomically reserve the RUNNING slot and launch ``argv`` in a daemon thread.

        Returns ``(accepted, immediate_result)``. ``accepted`` is ``True`` ONLY
        when the task actually entered ``RUNNING``.
        """
        assert_safe_argv(argv)
        if not cwd.exists() or not cwd.is_dir():
            return False, TaskResult(
                ok=False,
                state=TaskState.FAILED,
                summary=f"Project directory does not exist: {cwd}",
                error_type="invalid_directory",
                error_message=f"Directory missing: {cwd}",
            )
        reserved = self._reserve_slot(
            action=action, project_alias=project_alias, owner_conv=owner_conv
        )
        if isinstance(reserved, TaskResult):
            return False, reserved
        gen, tid = reserved

        def _worker() -> None:
            res = self._execute_reserved(
                gen=gen,
                tid=tid,
                argv=argv,
                cwd=cwd,
                action=action,
                project_alias=project_alias,
                timeout_s=timeout_s,
                env=env,
            )
            with self._state_lock:
                still_current = gen == self._generation
            if on_complete is not None and still_current:
                try:
                    on_complete(res)
                except Exception:
                    logger.warning("Coding agent on_complete callback failed", exc_info=True)

        thread = threading.Thread(
            target=_worker,
            name=f"ultron-coding-{tid[:8]}",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as exc:
            failed = self._finish(
                gen,
                TaskResult(
                    ok=False,
                    state=TaskState.FAILED,
                    summary=f"Could not start background coding task: {redact(str(exc))}",
                    error_type="process_crash",
                    error_message=redact(str(exc)),
                    task_id=tid,
                ),
            )
            return False, failed

        return True, TaskResult(
            ok=True,
            state=TaskState.RUNNING,
            summary=(
                f"Started {action} on '{project_alias}' in read-only mode. "
                "Ask for task status anytime, or say stop to cancel."
            ),
            task_id=tid,
        )

    def _is_cancelled(self, gen: int) -> bool:
        with self._state_lock:
            return gen != self._generation or self._cancel_event.is_set()

    def _execute_reserved(
        self,
        *,
        gen: int,
        tid: str,
        argv: list[str],
        cwd: Path,
        action: str,
        project_alias: str,
        timeout_s: int,
        env: dict[str, str] | None,
    ) -> TaskResult:
        child_env = build_sanitized_env() if env is None else env
        start = time.monotonic()
        stdout_buf = ""
        stderr_buf = ""
        returncode = -1
        proc: subprocess.Popen[str] | None = None
        job: _WindowsJob | None = None

        try:
            # Re-check cancellation BEFORE calling Popen (closes pre-spawn race).
            if self._is_cancelled(gen):
                return self._finish(
                    gen,
                    TaskResult(
                        ok=False,
                        state=TaskState.CANCELLED,
                        summary=f"Cancelled the {action} task on {project_alias} before start.",
                        error_type="cancelled",
                        error_message="Task cancelled before process start.",
                        duration_s=round(time.monotonic() - start, 2),
                        task_id=tid,
                    ),
                )

            job = _create_windows_job()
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
                creationflags=_CREATION_FLAGS,
                shell=False,
            )

            # Attach to Job Object via live kernel handle immediately after spawn.
            # If assignment fails, close the empty job immediately so it never lingers.
            if job is not None and not _assign_process_to_job(job, proc):
                job.close()
                job = None

            with self._state_lock:
                cancelled_during_spawn = (
                    gen != self._generation or self._cancel_event.is_set()
                )
                if not cancelled_during_spawn:
                    self._proc = proc
                    self._job = job

            if cancelled_during_spawn:
                confirmed = terminate_process_tree(proc, job=job)
                self._drain_pipes(proc)
                msg = (
                    f"Cancelled the {action} task on {project_alias}."
                    if confirmed
                    else (
                        f"Cancellation requested for {action} on {project_alias}, "
                        "but termination could not be confirmed."
                    )
                )
                return self._finish(
                    gen,
                    TaskResult(
                        ok=False,
                        state=TaskState.CANCELLED,
                        summary=msg,
                        error_type="cancelled" if confirmed else "cancel_unconfirmed",
                        error_message="Task cancelled during startup.",
                        duration_s=round(time.monotonic() - start, 2),
                        task_id=tid,
                    ),
                )

            deadline = start + timeout_s
            while True:
                if self._is_cancelled(gen):
                    confirmed = terminate_process_tree(proc, job=job)
                    stdout_buf, stderr_buf = self._drain_pipes(proc)
                    duration = round(time.monotonic() - start, 2)
                    msg = (
                        f"Cancelled the {action} task on {project_alias}."
                        if confirmed
                        else (
                            f"Cancellation requested for {action} on {project_alias}, "
                            "but termination could not be confirmed."
                        )
                    )
                    return self._finish(
                        gen,
                        TaskResult(
                            ok=False,
                            state=TaskState.CANCELLED,
                            summary=msg,
                            raw_text=redact(stdout_buf)[: self._max_output_chars],
                            error_type="cancelled" if confirmed else "cancel_unconfirmed",
                            error_message="Task cancelled by user.",
                            duration_s=duration,
                            task_id=tid,
                        ),
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    confirmed = terminate_process_tree(proc, job=job)
                    stdout_buf, stderr_buf = self._drain_pipes(proc)
                    duration = round(time.monotonic() - start, 2)
                    msg = (
                        f"The {action} task on {project_alias} timed out after "
                        f"{timeout_s} seconds and was stopped."
                        if confirmed
                        else (
                            f"The {action} task on {project_alias} timed out after "
                            f"{timeout_s} seconds; termination could not be confirmed."
                        )
                    )
                    return self._finish(
                        gen,
                        TaskResult(
                            ok=False,
                            state=TaskState.TIMEOUT,
                            summary=msg,
                            raw_text=redact(stdout_buf)[: self._max_output_chars],
                            error_type="timeout" if confirmed else "timeout_unconfirmed",
                            error_message=f"Timed out after {timeout_s}s.",
                            duration_s=duration,
                            task_id=tid,
                        ),
                    )

                try:
                    stdout_buf, stderr_buf = proc.communicate(
                        timeout=min(_POLL_INTERVAL_S, remaining)
                    )
                    returncode = proc.returncode if proc.returncode is not None else -1
                    if self._is_cancelled(gen):
                        # Process exited because stop() terminated it.
                        confirmed = terminate_process_tree(proc, job=job)
                        duration = round(time.monotonic() - start, 2)
                        msg = (
                            f"Cancelled the {action} task on {project_alias}."
                            if confirmed
                            else (
                                f"Cancellation requested for {action} on {project_alias}, "
                                "but termination could not be confirmed."
                            )
                        )
                        return self._finish(
                            gen,
                            TaskResult(
                                ok=False,
                                state=TaskState.CANCELLED,
                                summary=msg,
                                raw_text=redact(stdout_buf)[: self._max_output_chars],
                                error_type="cancelled" if confirmed else "cancel_unconfirmed",
                                error_message="Task cancelled by user.",
                                duration_s=duration,
                                task_id=tid,
                            ),
                        )
                    break
                except subprocess.TimeoutExpired:
                    continue

        except FileNotFoundError as exc:
            return self._finish(
                gen,
                TaskResult(
                    ok=False,
                    state=TaskState.FAILED,
                    summary="Claude Code executable could not be found.",
                    error_type="not_installed",
                    error_message=redact(str(exc)),
                    duration_s=round(time.monotonic() - start, 2),
                    task_id=tid,
                ),
            )
        except OSError as exc:
            return self._finish(
                gen,
                TaskResult(
                    ok=False,
                    state=TaskState.FAILED,
                    summary=f"Failed to start Claude Code: {redact(str(exc))}",
                    error_type="process_crash",
                    error_message=redact(str(exc)),
                    duration_s=round(time.monotonic() - start, 2),
                    task_id=tid,
                ),
            )
        finally:
            # Close the Job handle ONLY after the process has exited / been handled
            # and detached from runner state, preventing premature tree termination.
            with self._state_lock:
                if self._generation == gen:
                    self._proc = None
                    self._job = None
            if job is not None:
                job.close()

        duration = round(time.monotonic() - start, 2)
        ok, text, session_id, error_type, cost_usd = parse_claude_json_output(
            stdout_buf,
            stderr_buf,
            returncode,
            max_output_chars=self._max_output_chars,
        )
        if ok:
            return self._finish(
                gen,
                TaskResult(
                    ok=True,
                    state=TaskState.COMPLETED,
                    summary=text,
                    raw_text=text,
                    session_id=session_id,
                    duration_s=duration,
                    cost_usd=cost_usd,
                    task_id=tid,
                ),
            )

        return self._finish(
            gen,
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
                task_id=tid,
            ),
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

    def _finish(self, gen: int, result: TaskResult) -> TaskResult:
        """Commit terminal transition ONLY if ``gen`` still owns the runner."""
        callback: Callable[[dict[str, Any]], None] | None = None
        snapshot: dict[str, Any] | None = None
        with self._state_lock:
            if gen != self._generation or self._state != TaskState.RUNNING:
                # Stale worker/timeout/cancel — never overwrite another task's state.
                return result
            self._state = result.state
            self._finished_at = time.monotonic()
            self._finished_wall = time.time()
            self._last_error = result.error_type
            self._last_summary = redact(result.summary or "")[: self._max_output_chars]
            self._proc = None
            callback = self._on_terminal
            if callback is not None:
                snapshot = {
                    "state": self._state.value,
                    "task_id": self._task_id,
                    "action": self._action,
                    "error_type": self._last_error,
                    "finished_at": self._finished_wall,
                }
        if callback is not None and snapshot is not None:
            try:
                callback(snapshot)
            except Exception:
                logger.warning("TaskRunner terminal callback failed", exc_info=True)
        return result
