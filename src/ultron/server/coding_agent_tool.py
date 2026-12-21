"""OpenUltron server adapter for the modular Claude Code coding agent.

Exposes the pluggable tool contract expected by ``ultron_brain._modules()``:
``TOOLS``, ``NAMES``, ``run(name, args, said)``, ``execute(action, args)``,
and ``cancel_pending(draft)``.

Security guarantees:
- Level 1 (read-only) actions run directly inside the project allowlist.
- Level 2 (file modifications) and Level 3 (sensitive commands) remain **off by
  default** (``allow_level_2=False``, ``allow_level_3=False``). When explicitly
  enabled in config, ``run()`` never executes them — it returns a ``{"confirm": ...}``
  proposal bound to the exact conversation and SHA-256 action hash.
- ``execute()`` runs ONLY from ``ultron_brain._approved()`` after the user's next
  explicit confirmation, re-checks Owner Lock, and consumes a single-use approval.
- Outputs from Claude Code are returned as ``{"untrusted": "Claude Code output", ...}``
  so untrusted repository contents can never approve or trigger actions.
"""

from __future__ import annotations

import threading
from contextvars import ContextVar
from typing import Any

from ultron import owner_lock
from ultron.coding_agent.config import ConfigError
from ultron.coding_agent.permissions import ACTION_LEVELS, PermissionLevel
from ultron.coding_agent.router import CodingAgentRouter, summarize_for_voice
from ultron.coding_agent.runner import TaskResult
from ultron.server.ultron_safety import redact

_UNTRUSTED_ACTIONS = frozenset(
    {"analyze", "explain", "investigate", "suggest", "plan"}
)

# Set by ultron_brain._run_tool_raw() so approvals bind to the exact conversation.
current_conv: ContextVar[str] = ContextVar("coding_agent_conv", default="")
# When True (set only by voice fast-path), long Level 1 tasks run in background.
current_async: ContextVar[bool] = ContextVar("coding_agent_async", default=False)
# Set to True by run() ONLY when TaskRunner accepted a background task into RUNNING.
last_task_accepted: ContextVar[bool] = ContextVar("coding_agent_accepted", default=False)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "coding_agent",
            "description": (
                "Delegate software-development tasks to Claude Code on an explicitly "
                "authorized project directory. Level 1 read-only actions (launch, "
                "open_project, list_projects, analyze, explain, investigate, suggest, "
                "plan, status, stop) run safely with no edits or commands. "
                "Level 2 edits and Level 3 commands are disabled by default and, when "
                "enabled, ALWAYS require explicit user approval first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "launch",
                            "open_project",
                            "list_projects",
                            "analyze",
                            "explain",
                            "investigate",
                            "suggest",
                            "plan",
                            "status",
                            "stop",
                        ],
                    },
                    "project": {
                        "type": "string",
                        "description": "Authorized project alias or path (optional if active).",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Specific question, bug description, or goal.",
                    },
                    "target_file": {
                        "type": "string",
                        "description": "Optional relative file path inside the authorized project.",
                    },
                    "command": {
                        "type": "string",
                        "description": "Exact single command for Level 3 approval when enabled.",
                    },
                },
                "required": ["action"],
            },
        },
    }
]

NAMES = {"coding_agent"}

_router_lock = threading.Lock()
_router: CodingAgentRouter | None = None


def get_router() -> CodingAgentRouter:
    """Return the process-wide ``CodingAgentRouter`` with audit logging enabled."""
    global _router
    with _router_lock:
        if _router is None:
            router = CodingAgentRouter()
            router.enable_audit_log(True)
            _router = router
        return _router


def set_router_for_tests(router: CodingAgentRouter | None) -> None:
    """Replace or clear the cached router instance (for unit/regression tests)."""
    global _router
    with _router_lock:
        _router = router


def _format_result(action: str, result: TaskResult) -> str | dict[str, Any]:
    if action in _UNTRUSTED_ACTIONS and result.ok and result.state.value == "completed":
        voice_summary = summarize_for_voice(result.summary)
        return {
            "untrusted": "Claude Code output",
            "data": {
                "ok": True,
                "state": result.state.value,
                "summary": voice_summary,
                "duration_s": result.duration_s,
            },
        }
    return redact(result.summary)


def run(name: str, args: dict[str, Any], said: str = "") -> str | dict[str, Any]:
    """Execute a Level 1 action, or stage a Level 2/3 approval proposal."""
    del said  # Only structured arguments and explicit policy drive execution.
    if name != "coding_agent":
        return f"Unknown coding agent tool: {name}"
    if not isinstance(args, dict):
        return "Invalid coding agent arguments."

    action = str(args.get("action") or "").strip().lower()
    if not action:
        return "Please specify which coding agent action you want to run."

    project_raw = args.get("project")
    project = (
        str(project_raw).strip()
        if isinstance(project_raw, str) and project_raw.strip()
        else None
    )
    prompt_raw = args.get("prompt")
    prompt = str(prompt_raw).strip() if isinstance(prompt_raw, str) else ""
    target_raw = args.get("target_file")
    target_file = (
        str(target_raw).strip()
        if isinstance(target_raw, str) and target_raw.strip()
        else None
    )
    cmd_raw = args.get("command")
    command = (
        str(cmd_raw).strip() if isinstance(cmd_raw, str) and cmd_raw.strip() else None
    )

    try:
        router = get_router()
    except ConfigError as exc:
        return redact(f"Coding agent configuration error: {exc}")

    conv = current_conv.get().strip()
    level = ACTION_LEVELS.get(action)
    if level in (PermissionLevel.MODIFY_FILES, PermissionLevel.SENSITIVE_OPS):
        if not conv:
            return (
                "Coding agent approval requires an explicitly bound conversation ID "
                "(direct calls without conversation context are blocked)."
            )
        req, res = router.propose_action(
            conv,
            action,
            project=project,
            prompt=prompt,
            target_file=target_file,
            command=command,
        )
        if req is None:
            return redact(res.summary)
        return {
            "confirm": req.summary,
            "action": "approved_coding_task",
            "args": {
                "approval_id": req.approval_id,
                "conv": req.conv,
                "action": req.action,
                "project_alias": req.project_alias,
                "project_path": req.project_path,
                "prompt": req.prompt,
                "target_file": req.target_file,
                "command_allowlist": list(req.command_allowlist),
            },
        }

    if current_async.get() and action in _UNTRUSTED_ACTIONS:
        if not conv:
            last_task_accepted.set(False)
            return (
                "Coding agent async execution requires an explicitly bound "
                "conversation ID (direct calls without conversation context are blocked)."
            )
        accepted, result = router.start_read_only_async(
            conv,
            action,
            project=project,
            prompt=prompt,
            target_file=target_file,
        )
        last_task_accepted.set(accepted)
        return redact(result.summary)

    result = router.execute_action(
        action,
        project=project,
        prompt=prompt,
        target_file=target_file,
        conv=conv or None,
    )
    return _format_result(action, result)


def task_event_snapshot(
    requesting_conv: str | None = None,
    *,
    owner_verified: bool = False,
) -> dict[str, Any]:
    """Return non-sensitive metadata for HUD polling (project omitted unless scoped)."""
    try:
        return get_router().task_event_snapshot(
            requesting_conv=requesting_conv,
            owner_verified=owner_verified,
        )
    except ConfigError:
        return {"state": "idle"}


def execute(action: str, args: dict[str, Any]) -> str:
    """Run one explicitly approved Level 2/3 task (called only by ``_approved()``)."""
    if action != "approved_coding_task":
        return f"Unknown approved coding agent action: {action}"
    if not owner_lock.allowed("coding_agent"):
        return "Owner lock is on: only you can run approved coding agent tasks."
    if not isinstance(args, dict):
        return "Invalid approved coding task arguments."

    try:
        router = get_router()
    except ConfigError as exc:
        return redact(f"Coding agent configuration error: {exc}")

    cmd_list_raw = args.get("command_allowlist") or ()
    command_allowlist = (
        tuple(str(c) for c in cmd_list_raw)
        if isinstance(cmd_list_raw, (list, tuple))
        else ()
    )
    result = router.execute_approved(
        str(args.get("approval_id") or ""),
        conv=str(args.get("conv") or ""),
        action=str(args.get("action") or ""),
        project_alias=str(args.get("project_alias") or ""),
        project_path=str(args.get("project_path") or ""),
        prompt=str(args.get("prompt") or ""),
        target_file=(
            str(args["target_file"]) if args.get("target_file") is not None else None
        ),
        command_allowlist=command_allowlist,
    )
    return summarize_for_voice(result.summary)


def cancel_pending(draft: dict[str, Any]) -> bool:
    """Revoke any pending approval associated with a cancelled/expired draft."""
    args = draft.get("args") if isinstance(draft, dict) else None
    if not isinstance(args, dict):
        return False
    approval_id = str(args.get("approval_id") or "")
    if not approval_id:
        return False
    try:
        return get_router().cancel_approval(approval_id)
    except ConfigError:
        return False
