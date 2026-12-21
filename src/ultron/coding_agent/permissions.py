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

# Built-in Claude Code tools allowed per permission level.
READ_ONLY_TOOLS = "Read,Grep,Glob"
# Level 2 permits scoped file edits only — never Bash, PowerShell, or WebFetch.
LEVEL_2_TOOLS = "Read,Grep,Glob,Edit,Write"
# Level 3 permits Bash ONLY alongside an explicit, validated --allowedTools pattern.
LEVEL_3_BASE_TOOLS = "Read,Grep,Glob,Bash"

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
    approved: bool = False,
) -> PermissionDecision:
    """Evaluate whether ``action`` may execute under current policy & approval state.

    Unknown actions and Level 4 actions always fail closed — even if ``approved=True``.
    Level 2 and Level 3 require BOTH config opt-in AND an explicit consumed approval.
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
                    f"Action '{key}' is a Level 3 sensitive operation and is disabled "
                    "by default (allow_level_3=false)."
                ),
            )
        if not approved:
            return PermissionDecision(
                allowed=False,
                level=level,
                requires_approval=True,
                reason=f"Action '{key}' requires explicit user approval before running.",
            )
        return PermissionDecision(
            allowed=True,
            level=level,
            requires_approval=True,
            reason="Level 3 sensitive operation approved for this exact action.",
        )
    if level == PermissionLevel.MODIFY_FILES:
        if not allow_level_2:
            return PermissionDecision(
                allowed=False,
                level=level,
                requires_approval=True,
                reason=(
                    f"Action '{key}' is a Level 2 file modification and is disabled "
                    "by default (allow_level_2=false)."
                ),
            )
        if not approved:
            return PermissionDecision(
                allowed=False,
                level=level,
                requires_approval=True,
                reason=f"Action '{key}' requires explicit user approval before editing files.",
            )
        return PermissionDecision(
            allowed=True,
            level=level,
            requires_approval=True,
            reason="Level 2 file modification approved for this exact action.",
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


_FORBIDDEN_CMD_CHARS = re.compile(r"[;&|`<>(){}\[\]*?~#^!,'\"\\\r\n\x00$%]")
_DRIVE_LETTER = re.compile(r"^[A-Za-z]:")

# Strict allowlist of executables and their permitted subcommands/flags.
# Unknown executables, shell wrappers, interpreters (except `python -m unittest`),
# network tools, and package installers fail closed by default.
_GIT_READ_ONLY_SUBCOMMANDS = frozenset(
    {"status", "diff", "log", "show", "rev-parse", "ls-files", "grep"}
)
_GIT_SAFE_BRANCH_FLAGS = frozenset(
    {"--list", "-l", "--show-current", "-v", "-vv", "-a", "--all", "-r", "--remotes"}
)
_GIT_SAFE_TAG_FLAGS = frozenset({"--list", "-l"})
_GIT_DANGEROUS_FLAGS = re.compile(
    r"^(--force|-f|--delete|-d|-D|--move|-m|-M|--hard|--global|--system|--local|"
    r"--config-env|--exec-path|--git-dir|--work-tree|--upload-pack|--receive-pack|"
    r"--output|--ext-diff|--textconv|--format=.*)",
    re.I,
)
_PYTEST_SAFE_EXACT_FLAGS = frozenset(
    {
        "-q",
        "-v",
        "-vv",
        "-x",
        "-s",
        "--co",
        "--collect-only",
        "--no-header",
        "--strict-markers",
        "--lf",
        "--last-failed",
        "--ff",
        "--failed-first",
    }
)
_PYTEST_SAFE_PREFIX_FLAGS = ("--tb=", "--maxfail=")
_PYTEST_VALUE_FLAGS = frozenset({"-k", "-m"})
_UNITTEST_SAFE_EXACT_FLAGS = frozenset({"-v", "-q", "-f", "--verbose", "--failfast"})
_UNITTEST_VALUE_FLAGS = frozenset({"-s", "-p", "-t"})
_RUFF_SAFE_FLAGS = frozenset({"--output-format=concise", "--output-format=full", "--statistics", "--diff"})
_MYPY_SAFE_FLAGS = frozenset({"--strict", "--no-error-summary", "--show-error-codes"})
_GLOB_OR_PATTERN_CHARS = re.compile(r"[,(){}\[\]*?]")
_WIN_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def _is_safe_relative_arg_path(token: str) -> bool:
    """Validate that a CLI path argument is a safe, non-sensitive relative path."""
    if not token or token.startswith("-") or token.startswith("/") or token.startswith("\\"):
        return False
    if _DRIVE_LETTER.match(token):
        return False
    if ".." in token.replace("\\", "/").split("/"):
        return False
    if is_sensitive_filename(token):
        return False
    return True


def _validate_pytest_args(args: list[str]) -> None:
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in _PYTEST_SAFE_EXACT_FLAGS or tok.startswith(_PYTEST_SAFE_PREFIX_FLAGS):
            i += 1
            continue
        if tok in _PYTEST_VALUE_FLAGS:
            if i + 1 >= len(args) or not args[i + 1] or args[i + 1].startswith("-"):
                raise PermissionDeniedError(f"Invalid argument for pytest flag '{tok}'.")
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", args[i + 1]):
                raise PermissionDeniedError(
                    f"Unsafe expression in pytest flag '{tok}': '{args[i + 1]}'."
                )
            i += 2
            continue
        if tok.startswith("-"):
            raise PermissionDeniedError(f"pytest flag '{tok}' is not in the allowlist.")
        if not _is_safe_relative_arg_path(tok):
            raise PermissionDeniedError(f"Unsafe pytest path argument: '{tok}'.")
        i += 1


def _validate_git_args(args: list[str]) -> None:
    if not args:
        raise PermissionDeniedError("git requires an allowlisted read-only subcommand.")
    sub = args[0].lower()
    rest = args[1:]
    if sub.startswith("-"):
        raise PermissionDeniedError("Global git flags before subcommand are not allowed.")
    if sub == "branch":
        for tok in rest:
            if tok not in _GIT_SAFE_BRANCH_FLAGS:
                raise PermissionDeniedError(
                    f"git branch argument '{tok}' is not allowlisted (read-only only)."
                )
        return
    if sub == "tag":
        for tok in rest:
            if tok not in _GIT_SAFE_TAG_FLAGS:
                raise PermissionDeniedError(
                    f"git tag argument '{tok}' is not allowlisted (read-only only)."
                )
        return
    if sub not in _GIT_READ_ONLY_SUBCOMMANDS:
        raise PermissionDeniedError(
            f"git subcommand '{sub}' is not in the read-only allowlist."
        )
    for tok in rest:
        if _GIT_DANGEROUS_FLAGS.match(tok):
            raise PermissionDeniedError(f"git flag '{tok}' is not allowed.")
        if tok.startswith("--"):
            if tok not in (
                "--stat",
                "--short",
                "--oneline",
                "--decorate",
                "--name-only",
                "--name-status",
                "--cached",
                "--staged",
                "--check",
                "--abbrev-ref",
                "--graph",
                "--all",
                "--no-pager",
                "--porcelain",
            ) and not re.fullmatch(r"--max-count=\d+|-n\d+", tok):
                raise PermissionDeniedError(f"git flag '{tok}' is not allowlisted.")
        elif tok.startswith("-"):
            if not re.fullmatch(r"-[n]\d*|-s|-b|-p|-u|--", tok):
                raise PermissionDeniedError(f"git flag '{tok}' is not allowlisted.")
        else:
            if not re.fullmatch(r"[A-Za-z0-9_./:~@-]+", tok) or ".." in tok.split("/"):
                if not re.fullmatch(r"HEAD(?:~\d+)?|main|origin/main|[0-9a-f]{7,40}", tok):
                    raise PermissionDeniedError(f"Unsafe git argument: '{tok}'.")
            # Inspect the complete path portion for Git ref:path and :stage:path syntax.
            candidates = [tok]
            if ":" in tok:
                stage_match = re.fullmatch(r":[0-3]:(.*)", tok)
                if stage_match:
                    git_path = stage_match.group(1)
                else:
                    _, git_path = tok.split(":", 1)
                if not git_path:
                    raise PermissionDeniedError(
                        f"Empty path in git ref:path argument is not allowed: '{tok}'."
                    )
                if ":" in git_path:
                    raise PermissionDeniedError(
                        f"Unexpected ':' in git path argument is blocked: '{tok}'."
                    )
                candidates.append(git_path)
                git_parts = [p for p in git_path.replace("\\", "/").split("/") if p and p != "."]
                if ".." in git_parts:
                    raise PermissionDeniedError(
                        f"Traversal in git path argument is blocked: '{tok}'."
                    )
                if any(p.lower() == ".git" for p in git_parts):
                    raise PermissionDeniedError(
                        f"Access to '.git' internals is blocked: '{tok}'."
                    )
                candidates.extend(git_parts)
            for cand in candidates:
                if is_sensitive_filename(cand):
                    raise PermissionDeniedError(
                        f"Sensitive file '{cand}' is blocked in git arguments."
                    )


def _validate_unittest_args(args: list[str]) -> None:
    if len(args) < 2 or args[0] != "-m" or args[1] != "unittest":
        raise PermissionDeniedError(
            "Only 'python -m unittest' is allowlisted for python execution."
        )
    i = 2
    while i < len(args):
        tok = args[i]
        if tok == "discover" and i == 2:
            i += 1
            continue
        if tok in _UNITTEST_SAFE_EXACT_FLAGS:
            i += 1
            continue
        if tok in _UNITTEST_VALUE_FLAGS:
            if i + 1 >= len(args) or not args[i + 1]:
                raise PermissionDeniedError(f"Missing value for unittest flag '{tok}'.")
            val = args[i + 1]
            if not _is_safe_relative_arg_path(val) and not re.fullmatch(
                r"[A-Za-z0-9_.-]+", val
            ):
                raise PermissionDeniedError(f"Unsafe unittest value: '{val}'.")
            i += 2
            continue
        if tok.startswith("-"):
            raise PermissionDeniedError(f"unittest flag '{tok}' is not allowlisted.")
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", tok) or ".." in tok.split("/"):
            raise PermissionDeniedError(f"Unsafe unittest target: '{tok}'.")
        i += 1


def _validate_ruff_args(args: list[str]) -> None:
    if not args:
        raise PermissionDeniedError("ruff requires 'check' or 'format --check'.")
    sub = args[0].lower()
    if sub == "check":
        rest = args[1:]
    elif sub == "format" and "--check" in args[1:]:
        rest = [t for t in args[1:] if t != "--check"]
    else:
        raise PermissionDeniedError(
            "Only 'ruff check' and 'ruff format --check' are allowlisted."
        )
    for tok in rest:
        if tok.startswith("-"):
            if tok not in _RUFF_SAFE_FLAGS:
                raise PermissionDeniedError(f"ruff flag '{tok}' is not allowlisted.")
        elif not _is_safe_relative_arg_path(tok):
            raise PermissionDeniedError(f"Unsafe ruff path argument: '{tok}'.")


def _validate_mypy_args(args: list[str]) -> None:
    for tok in args:
        if tok.startswith("-"):
            if tok not in _MYPY_SAFE_FLAGS:
                raise PermissionDeniedError(f"mypy flag '{tok}' is not allowlisted.")
        elif not _is_safe_relative_arg_path(tok):
            raise PermissionDeniedError(f"Unsafe mypy path argument: '{tok}'.")


def validate_level_3_command(command: str) -> str:
    """Validate one exact Level 3 command using a strict structural allowlist.

    Rejects shell metacharacters, quoting/escaping tricks, environment variable
    expansion, wildcards, commas, shell wrappers, destructive/network/package
    commands, and any executable or flag not explicitly allowlisted.
    """
    cleaned = (command or "").strip()
    if not cleaned:
        raise PermissionDeniedError("Level 3 action requires an exact command.")
    if len(cleaned) > 240:
        raise PermissionDeniedError("Level 3 command is too long (max 240 chars).")
    if _FORBIDDEN_CMD_CHARS.search(cleaned):
        raise PermissionDeniedError(
            "Command contains disallowed metacharacters, quotes, expansions, "
            "wildcards, or escaping."
        )
    tokens = cleaned.split()
    if not tokens:
        raise PermissionDeniedError("Level 3 action requires an exact command.")

    exe = tokens[0].lower()
    args = tokens[1:]
    # Reject paths/wrappers masquerading as executables (e.g. C:\...\cmd.exe or ./rm).
    if "/" in exe or ":" in exe:
        raise PermissionDeniedError(
            f"Executable paths are not allowed in Level 3 commands: '{tokens[0]}'."
        )
    if exe.endswith(".exe"):
        exe = exe[:-4]

    if exe == "pytest":
        _validate_pytest_args(args)
    elif exe == "git":
        _validate_git_args(args)
    elif exe in ("python", "python3"):
        _validate_unittest_args(args)
    elif exe == "ruff":
        _validate_ruff_args(args)
    elif exe == "mypy":
        _validate_mypy_args(args)
    else:
        raise PermissionDeniedError(
            f"Command '{tokens[0]}' is not in the strict Level 3 allowlist."
        )

    return " ".join(tokens)


def validate_target_file_spec(target_file: str) -> str:
    """Validate a relative target-file path for Claude Code ``Edit()``/``Write()`` rules.

    Returns a normalized POSIX relative path (e.g. ``src/app.py``). Rejects empty
    paths, control/NUL characters, NTFS ADS (``:`` anywhere), absolute paths,
    ``..`` traversal, ``.git`` segments, Windows reserved device names (with or
    without extensions), trailing dots/spaces in any segment, glob/pattern chars,
    and sensitive credential filenames.
    """
    if not isinstance(target_file, str) or not target_file or not target_file.strip():
        raise PermissionDeniedError(
            "Level 2 file modifications require an explicit authorized target_file."
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in target_file):
        raise PermissionDeniedError(
            "target_file cannot contain NUL bytes or control characters."
        )
    if target_file != target_file.strip():
        raise PermissionDeniedError(
            "target_file cannot have leading or trailing whitespace."
        )
    if ":" in target_file:
        raise PermissionDeniedError(
            "target_file cannot contain ':' (drive letters and NTFS streams are blocked)."
        )
    if _GLOB_OR_PATTERN_CHARS.search(target_file):
        raise PermissionDeniedError(
            "target_file cannot contain glob, comma, or pattern characters."
        )
    if target_file.startswith("/") or target_file.startswith("\\"):
        raise PermissionDeniedError(
            "target_file must be a relative path inside the project."
        )

    posix = target_file.replace("\\", "/")
    raw_segments = posix.split("/")
    parts: list[str] = []
    for seg in raw_segments:
        if seg == "":
            continue
        if seg == ".":
            continue
        if seg == "..":
            raise PermissionDeniedError(
                "target_file cannot contain '..' traversal segments."
            )
        if seg.endswith(" ") or seg.endswith("."):
            raise PermissionDeniedError(
                f"target_file segment '{seg}' cannot end with a dot or space."
            )
        if seg.lower() == ".git":
            raise PermissionDeniedError(
                "Modifying '.git' internals is strictly blocked."
            )
        stem = seg.split(".", 1)[0].rstrip(" ").lower()
        if stem in _WIN_RESERVED_NAMES:
            raise PermissionDeniedError(
                f"Windows reserved device name '{seg}' is not allowed in target_file."
            )
        parts.append(seg)

    if not parts:
        raise PermissionDeniedError(
            "Level 2 file modifications require an explicit authorized target_file."
        )
    rel = "/".join(parts)
    if is_sensitive_filename(rel):
        raise PermissionDeniedError(
            f"Modifying sensitive file '{parts[-1]}' is strictly blocked."
        )
    return rel


def validate_prompt_safety(prompt: str) -> None:
    """Reject explicit Level 4 prompt patterns as defense-in-depth."""
    if not prompt or not prompt.strip():
        raise PermissionDeniedError("Task prompt cannot be empty.")
    for pat, message in _RESTRICTED_PROMPT_PATTERNS:
        if pat.search(prompt):
            raise PermissionDeniedError(message)
