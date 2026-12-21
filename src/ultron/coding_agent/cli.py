"""Claude Code CLI executable discovery, auth probe, and safe argv builder.

Uses ONLY officially documented flags verified against ``claude.exe 2.1.353 --help``:
    -p, --output-format json, --restricted, --permission-mode plan,
    --permission-prompts none, --tools Read,Grep,Glob, --strict-mcp-config,
    --session-id / --resume, --append-system-prompt, --max-budget-usd.

Never emits ``--dangerously-skip-permissions``,
``--allow-dangerously-skip-permissions``, or ``--permission-mode bypassPermissions``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from ultron.coding_agent.config import DEFAULT_CLAUDE_PATH
from ultron.coding_agent.permissions import (
    LEVEL_2_TOOLS,
    LEVEL_3_BASE_TOOLS,
    READ_ONLY_TOOLS,
    PermissionLevel,
    assert_safe_argv,
    validate_level_3_command,
    validate_prompt_safety,
    validate_target_file_spec,
)

_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_SHIM_SUFFIXES = {".cmd", ".bat", ".ps1"}


class ClaudeCLIError(RuntimeError):
    """Base error for Claude Code CLI discovery, auth, or invocation."""


class ClaudeNotInstalledError(ClaudeCLIError):
    """Raised when the native Claude Code executable cannot be found."""


class ClaudeAuthError(ClaudeCLIError):
    """Raised when Claude Code is not authenticated or auth cannot be checked."""


class ClaudeInvocationError(ClaudeCLIError):
    """Raised when CLI arguments fail safety validation."""


@dataclass(frozen=True)
class AuthStatus:
    """Non-secret snapshot returned by ``claude auth status``."""

    logged_in: bool
    auth_method: str
    api_provider: str
    error: str = ""


def _is_native_executable(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    if os.name == "nt" and path.suffix.lower() in _SHIM_SUFFIXES:
        return False
    return True


def resolve_claude_executable(configured_path: str | None = None) -> Path:
    """Locate the native Claude Code executable, rejecting shell shims."""
    candidates: list[Path] = []
    if configured_path and configured_path.strip():
        candidates.append(Path(configured_path.strip()))
    candidates.append(DEFAULT_CLAUDE_PATH)

    for candidate in candidates:
        if _is_native_executable(candidate):
            return Path(os.path.realpath(str(candidate)))

    which = shutil.which("claude")
    if which:
        p = Path(which)
        if _is_native_executable(p):
            return Path(os.path.realpath(str(p)))
        # Reject .cmd/.bat/.ps1 shims on Windows so cmd.exe never parses prompts.
        raise ClaudeNotInstalledError(
            f"Found shell wrapper '{which}', which is rejected for security. "
            f"Configure the native claude.exe path (expected {DEFAULT_CLAUDE_PATH})."
        )

    raise ClaudeNotInstalledError(
        f"Claude Code executable not found. Expected at '{DEFAULT_CLAUDE_PATH}'."
    )


def check_auth_status(
    claude_exe: Path,
    *,
    env: dict[str, str] | None = None,
    timeout_s: int = 15,
) -> AuthStatus:
    """Inspect ``claude auth status`` without reading or logging any credentials."""
    argv = [str(claude_exe), "auth", "status"]
    assert_safe_argv(argv)
    try:
        proc = subprocess.run(  # nosemgrep
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=_NOWIN,
            shell=False,
        )
    except FileNotFoundError as exc:
        raise ClaudeNotInstalledError(
            f"Claude Code executable not found at '{claude_exe}'."
        ) from exc
    except subprocess.TimeoutExpired:
        return AuthStatus(
            logged_in=False,
            auth_method="unknown",
            api_provider="unknown",
            error="Timed out checking Claude Code authentication status.",
        )

    raw = (proc.stdout or "").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return AuthStatus(
            logged_in=False,
            auth_method="unknown",
            api_provider="unknown",
            error="Could not parse Claude Code authentication status output.",
        )

    if not isinstance(data, dict):
        return AuthStatus(
            logged_in=False,
            auth_method="unknown",
            api_provider="unknown",
            error="Unexpected authentication status format.",
        )

    logged_in = bool(data.get("loggedIn", False))
    auth_method = str(data.get("authMethod", "none"))
    api_provider = str(data.get("apiProvider", "unknown"))
    error = ""
    if not logged_in:
        error = (
            "Claude Code is not logged in. Run 'claude auth login' in your "
            "terminal before using coding agent tasks."
        )
    return AuthStatus(
        logged_in=logged_in,
        auth_method=auth_method,
        api_provider=api_provider,
        error=error,
    )


def _validate_uuid(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except (ValueError, AttributeError) as exc:
        raise ClaudeInvocationError(f"Invalid session UUID: '{value}'.") from exc


def build_read_only_argv(
    claude_exe: Path,
    prompt: str,
    *,
    session_id: str | None = None,
    resume: bool = False,
    append_system_prompt: str = "",
    max_budget_usd: float | None = None,
) -> list[str]:
    """Construct a strict Level 1 read-only Claude Code CLI argument list.

    Enforces:
    - Non-interactive single-shot print mode (``-p``) with JSON output.
    - ``--restricted`` (removes shell/code execution tools, ignores untrusted
      project settings/hooks, confines file tools to working directory).
    - ``--permission-mode plan`` (read-only analysis & planning).
    - ``--permission-prompts none`` (auto-denies anything that would prompt).
    - ``--tools Read,Grep,Glob`` (explicit read-only tool allowlist).
    - ``--strict-mcp-config`` (ignores arbitrary MCP servers).
    """
    validate_prompt_safety(prompt)
    if resume and not session_id:
        raise ClaudeInvocationError("session_id is required when resume=True.")
    if max_budget_usd is not None and (max_budget_usd <= 0 or max_budget_usd > 50):
        raise ClaudeInvocationError("max_budget_usd must be > 0 and <= 50.")

    argv: list[str] = [
        str(claude_exe),
        "-p",
        prompt,
        "--output-format",
        "json",
        "--restricted",
        "--permission-mode",
        "plan",
        "--permission-prompts",
        "none",
        "--tools",
        READ_ONLY_TOOLS,
        "--strict-mcp-config",
    ]
    if session_id:
        sid = _validate_uuid(session_id)
        if resume:
            argv.extend(["--resume", sid])
        else:
            argv.extend(["--session-id", sid])
    if append_system_prompt and append_system_prompt.strip():
        argv.extend(["--append-system-prompt", append_system_prompt.strip()])
    if max_budget_usd is not None:
        argv.extend(["--max-budget-usd", f"{max_budget_usd:.2f}"])

    assert_safe_argv(argv)
    return argv


def build_approved_argv(
    claude_exe: Path,
    prompt: str,
    *,
    level: PermissionLevel,
    target_file: str | None = None,
    command_allowlist: tuple[str, ...] = (),
    session_id: str | None = None,
    resume: bool = False,
    append_system_prompt: str = "",
    max_budget_usd: float | None = None,
) -> list[str]:
    """Construct a scoped Claude Code CLI argv for an explicitly approved task.

    - Level 2 (``MODIFY_FILES``): ``--restricted --permission-mode dontAsk``
      with ``--allowedTools Read Grep Glob Edit(<target>) Write(<target>)`` so
      Claude Code's own permission boundary enforces the single approved file
      (no Bash/PowerShell/WebFetch, and edits to any other file are auto-denied).
    - Level 3 (``SENSITIVE_OPS``): ``--restricted --permission-mode dontAsk``
      with ``--allowedTools`` strictly limited to allowlisted exact commands.
    - Level 1 / Level 4: rejected here (use ``build_read_only_argv`` for Level 1).
    """
    validate_prompt_safety(prompt)
    if resume and not session_id:
        raise ClaudeInvocationError("session_id is required when resume=True.")
    if max_budget_usd is not None and (max_budget_usd <= 0 or max_budget_usd > 50):
        raise ClaudeInvocationError("max_budget_usd must be > 0 and <= 50.")

    if level == PermissionLevel.MODIFY_FILES:
        rel_target = validate_target_file_spec(target_file or "")
        argv: list[str] = [
            str(claude_exe),
            "-p",
            prompt,
            "--output-format",
            "json",
            "--restricted",
            "--permission-mode",
            "dontAsk",
            "--permission-prompts",
            "none",
            "--tools",
            LEVEL_2_TOOLS,
            "--allowedTools",
            "Read",
            "Grep",
            "Glob",
            f"Edit({rel_target})",
            f"Write({rel_target})",
            "--strict-mcp-config",
        ]
    elif level == PermissionLevel.SENSITIVE_OPS:
        if not command_allowlist:
            raise ClaudeInvocationError(
                "Level 3 execution requires at least one validated command."
            )
        scoped_tools = [
            f"Bash({validate_level_3_command(cmd)})" for cmd in command_allowlist
        ]
        argv = [
            str(claude_exe),
            "-p",
            prompt,
            "--output-format",
            "json",
            "--restricted",
            "--permission-mode",
            "dontAsk",
            "--permission-prompts",
            "none",
            "--tools",
            LEVEL_3_BASE_TOOLS,
            "--allowedTools",
            *scoped_tools,
            "--strict-mcp-config",
        ]
    else:
        raise ClaudeInvocationError(
            f"build_approved_argv only supports Level 2 or Level 3 (got {level})."
        )

    if session_id:
        sid = _validate_uuid(session_id)
        if resume:
            argv.extend(["--resume", sid])
        else:
            argv.extend(["--session-id", sid])
    if append_system_prompt and append_system_prompt.strip():
        argv.extend(["--append-system-prompt", append_system_prompt.strip()])
    if max_budget_usd is not None:
        argv.extend(["--max-budget-usd", f"{max_budget_usd:.2f}"])

    assert_safe_argv(argv)
    return argv
