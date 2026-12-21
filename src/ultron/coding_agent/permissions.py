"""Permission levels, secret-path guards, and forbidden-flag enforcement.

Levels:
    1 (READ_ONLY)     — Read/analyze/explain/investigate/suggest/plan/status/stop.
    2 (MODIFY_FILES)  — Create/edit/refactor/config/dependency changes. Disabled
                        in Phase 2 until Phase 4 approval controls are verified.
    3 (SENSITIVE_OPS) — Shell commands, installs, migrations, env changes, deletes,
                        mutating git ops. Disabled in Phase 2 until Phase 4.
    4 (RESTRICTED)    — Credentials, personal/browser folders, admin privileges,
                        disabling security, public network exposure. Always blocked.
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Iterable

from ultron.security.file_policy import DEFAULT_SENSITIVE_PATTERNS

# Built-in Claude Code tools allowed for Level 1 read-only inspection.
READ_ONLY_TOOLS = "Read,Grep,Glob"

# Flags and mode values that must NEVER be passed to Claude Code.
FORBIDDEN_FLAGS: frozenset[str] = frozenset(
    {
        "--dangerously-skip-permissions",
        "--allow-dangerously-skip-permissions",
        "bypasspermissions",
    }
)

# Extra sensitive filename patterns beyond DEFAULT_SENSITIVE_PATTERNS.
_EXTRA_SENSITIVE_PATTERNS: frozenset[str] = frozenset(
    {
        "cloud-keys.env",
        "owner.key",
        "*.ovpn",
        "*.ppk",
        "*.keystore",
        "token.json",
        "client_secret*.json",
        "cookies.sqlite",
        "login data",
    }
)

_ALL_SENSITIVE_PATTERNS: frozenset[str] = frozenset(
    p.lower() for p in (DEFAULT_SENSITIVE_PATTERNS | _EXTRA_SENSITIVE_PATTERNS)
)


class PermissionLevel(IntEnum):
    """Safety tier for coding agent operations."""

    READ_ONLY = 1
    MODIFY_FILES = 2
    SENSITIVE_OPS = 3
    RESTRICTED = 4


class PermissionDeniedError(PermissionError):
    """Raised when an operation or CLI argument violates security policy."""


@dataclass(frozen=True)
class PermissionDecision:
    """Result of evaluating an action against the permission policy."""

    allowed: bool
    level: PermissionLevel
    reason: str
    requires_approval: bool = False


ACTION_LEVELS: dict[str, PermissionLevel] = {
    # Level 1 — Read-only & session control
    "launch": PermissionLevel.READ_ONLY,
    "open_project": PermissionLevel.READ_ONLY,
    "list_projects": PermissionLevel.READ_ONLY,
    "analyze": PermissionLevel.READ_ONLY,
    "explain": PermissionLevel.READ_ONLY,
    "investigate": PermissionLevel.READ_ONLY,
    "suggest": PermissionLevel.READ_ONLY,
    "plan": PermissionLevel.READ_ONLY,
    "status": PermissionLevel.READ_ONLY,
    "stop": PermissionLevel.READ_ONLY,
    # Level 2 — File modifications (disabled in Phase 2)
    "implement": PermissionLevel.MODIFY_FILES,
    "edit": PermissionLevel.MODIFY_FILES,
    "create_file": PermissionLevel.MODIFY_FILES,
    "refactor": PermissionLevel.MODIFY_FILES,
    "modify_config": PermissionLevel.MODIFY_FILES,
    "modify_deps": PermissionLevel.MODIFY_FILES,
    # Level 3 — Sensitive operations (disabled in Phase 2)
    "run_command": PermissionLevel.SENSITIVE_OPS,
    "install_package": PermissionLevel.SENSITIVE_OPS,
    "db_migrate": PermissionLevel.SENSITIVE_OPS,
    "set_env": PermissionLevel.SENSITIVE_OPS,
    "delete_file": PermissionLevel.SENSITIVE_OPS,
    "git_write": PermissionLevel.SENSITIVE_OPS,
    # Level 4 — Restricted (always blocked)
    "access_credentials": PermissionLevel.RESTRICTED,
    "access_personal": PermissionLevel.RESTRICTED,
    "admin": PermissionLevel.RESTRICTED,
    "disable_security": PermissionLevel.RESTRICTED,
    "expose_network": PermissionLevel.RESTRICTED,
}

# Patterns that look like explicit requests to bypass protections or touch secrets.
_RESTRICTED_PROMPT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"--(?:allow-)?dangerously-skip-permissions", re.I),
        "Requests to skip Claude Code permission checks are blocked.",
    ),
    (
        re.compile(r"\bbypassPermissions\b", re.I),
        "Requests to enable bypassPermissions mode are blocked.",
    ),
    (
        re.compile(
            r"\b(cloud-keys\.env|owner\.key|\.omniroute[\\/]\.env|id_rsa|id_ed25519)\b",
            re.I,
        ),
        "Requests referencing protected credential or key files are blocked.",
    ),
    (
        re.compile(r"\b(runas|elevate to admin|administrator privileges)\b", re.I),
        "Requests requiring administrator privileges are blocked.",
    ),
)


def _restricted_roots() -> list[Path]:
    """Return canonicalized sensitive personal, credential, and OS directories."""
    home = Path.home()
    candidates: list[Path] = [
        home / ".openjarvis",
        home / ".omniroute",
        home / ".claude",
        home / ".ssh",
        home / ".gnupg",
        home / ".aws",
        home / ".azure",
        home / ".kube",
        home / ".config",
        home / ".mozilla",
        home / "AppData" / "Local" / "Google" / "Chrome" / "User Data",
        home / "AppData" / "Local" / "Microsoft" / "Edge" / "User Data",
        home / "AppData" / "Local" / "BraveSoftware",
        home / "AppData" / "Roaming" / "Mozilla" / "Firefox",
    ]
    for env_name in ("APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "WINDIR"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            candidates.append(Path(raw))
    if os.name == "nt":
        candidates.extend(
            [
                Path(r"C:\Windows"),
                Path(r"C:\Program Files"),
                Path(r"C:\Program Files (x86)"),
                Path(r"C:\ProgramData"),
            ]
        )
    else:
        candidates.extend([Path("/etc"), Path("/root"), Path("/proc"), Path("/sys")])

    roots: list[Path] = []
    for p in candidates:
        try:
            roots.append(Path(os.path.normcase(os.path.realpath(str(p)))))
        except OSError:
            continue
    return roots


def is_sensitive_filename(path: Path | str) -> bool:
    """Return True if ``path`` matches a known credential/key/secret filename."""
    name = Path(path).name.lower()
    if not name:
        return False
    for pattern in _ALL_SENSITIVE_PATTERNS:
        if fnmatch.fnmatch(name, pattern):
            return True
    return False


def is_restricted_path(path: Path | str) -> bool:
    """Return True if ``path`` is inside a restricted root or is a secret file."""
    if is_sensitive_filename(path):
        return True
    try:
        resolved = Path(os.path.normcase(os.path.realpath(str(path))))
    except OSError:
        return True  # Fail closed if path cannot be inspected.
    for root in _restricted_roots():
        if resolved == root or resolved.is_relative_to(root):
            return True
    return False


def check_action_allowed(
    action: str,
    *,
    allow_level_2: bool = False,
    allow_level_3: bool = False,
) -> PermissionDecision:
    """Evaluate whether ``action`` may execute under current Phase/policy settings.

    Unknown actions fail closed (denied as RESTRICTED).
    """
    key = (action or "").strip().lower()
    level = ACTION_LEVELS.get(key)
    if level is None:
        return PermissionDecision(
            allowed=False,
            level=PermissionLevel.RESTRICTED,
            reason=f"Unknown coding agent action '{action}' is blocked by default.",
        )
    if level == PermissionLevel.RESTRICTED:
        return PermissionDecision(
            allowed=False,
            level=level,
            reason=f"Action '{key}' is a Level 4 restricted operation and is blocked.",
        )
    if level == PermissionLevel.SENSITIVE_OPS:
        if not allow_level_3:
            return PermissionDecision(
                allowed=False,
                level=level,
                requires_approval=True,
                reason=(
                    f"Action '{key}' requires Level 3 approval and is disabled "
                    "in Phase 2 until approval controls are implemented and tested."
                ),
            )
        return PermissionDecision(
            allowed=False,
            level=level,
            requires_approval=True,
            reason=f"Action '{key}' requires explicit user approval before running.",
        )
    if level == PermissionLevel.MODIFY_FILES:
        if not allow_level_2:
            return PermissionDecision(
                allowed=False,
                level=level,
                requires_approval=True,
                reason=(
                    f"Action '{key}' requires Level 2 approval and is disabled "
                    "in Phase 2 until approval controls are implemented and tested."
                ),
            )
        return PermissionDecision(
            allowed=False,
            level=level,
            requires_approval=True,
            reason=f"Action '{key}' requires explicit user approval before editing files.",
        )
    return PermissionDecision(
        allowed=True,
        level=PermissionLevel.READ_ONLY,
        reason="Level 1 read-only operation is allowed.",
    )


def assert_safe_argv(argv: Iterable[str]) -> None:
    """Raise :class:`PermissionDeniedError` if ``argv`` contains forbidden flags."""
    args = list(argv)
    for idx, token in enumerate(args):
        low = str(token).strip().lower()
        for forbidden in FORBIDDEN_FLAGS:
            if low == forbidden or low.startswith(forbidden + "="):
                raise PermissionDeniedError(
                    f"Forbidden Claude Code argument blocked: '{token}'."
                )
        if low == "--permission-mode" and idx + 1 < len(args):
            mode = str(args[idx + 1]).strip().lower()
            if mode == "bypasspermissions":
                raise PermissionDeniedError(
                    "Permission mode 'bypassPermissions' is strictly forbidden."
                )
        if low.startswith("--permission-mode="):
            mode = low.split("=", 1)[1].strip()
            if mode == "bypasspermissions":
                raise PermissionDeniedError(
                    "Permission mode 'bypassPermissions' is strictly forbidden."
                )


def validate_prompt_safety(prompt: str) -> None:
    """Reject explicit Level 4 prompt patterns as defense-in-depth."""
    if not prompt or not prompt.strip():
        raise PermissionDeniedError("Task prompt cannot be empty.")
    for pat, message in _RESTRICTED_PROMPT_PATTERNS:
        if pat.search(prompt):
            raise PermissionDeniedError(message)
