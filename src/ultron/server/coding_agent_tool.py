"""OpenUltron server adapter for the modular Claude Code coding agent.

Exposes the standard pluggable tool contract expected by ``ultron_brain._modules()``:
``TOOLS``, ``NAMES``, and ``run(name, args, said)``.

Phase 3 remains strictly **Level 1 read-only**:
- Allowed: launch, open_project, list_projects, analyze, explain, investigate,
  suggest, plan, status, stop.
- Level 2 (file modifications), Level 3 (sensitive commands/operations), and
  Level 4 (restricted operations) remain blocked inside ``ultron.coding_agent``.
- Outputs produced by Claude Code are returned wrapped as ``{"untrusted": ...}``
  so untrusted repository contents cannot trigger instructions in OpenUltron.
"""

from __future__ import annotations

import threading
from typing import Any

from ultron.coding_agent.config import ConfigError
from ultron.coding_agent.router import CodingAgentRouter, summarize_for_voice
from ultron.coding_agent.runner import TaskResult
from ultron.server.ultron_safety import redact

_UNTRUSTED_ACTIONS = frozenset(
    {"analyze", "explain", "investigate", "suggest", "plan"}
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "coding_agent",
            "description": (
                "Delegate software-development analysis tasks to Claude Code on an "
                "explicitly authorized project directory. Currently strictly read-only "
                "(Level 1): never modifies files or runs shell commands. "
                "Actions: launch (check Claude Code + auth + project), "
                "open_project (select an authorized project), "
                "list_projects (list allowed projects), "
                "analyze (architecture/code overview), "
                "explain (explain a file, class, or function), "
                "investigate (find likely causes of a bug without editing), "
                "suggest (suggest improvements without editing), "
                "plan (step-by-step implementation plan without editing), "
                "status (check current/last coding task), "
                "stop (cancel the running coding task)."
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
    if action in _UNTRUSTED_ACTIONS and result.ok:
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
    """Execute a ``coding_agent`` tool call via :class:`CodingAgentRouter`."""
    del said  # Only structured tool arguments and explicit policy drive execution.
    if name != "coding_agent":
        return f"Unknown coding agent tool: {name}"
    if not isinstance(args, dict):
        return "Invalid coding agent arguments."

    action = str(args.get("action") or "").strip().lower()
    if not action:
        return "Please specify which coding agent action you want to run."

    project_raw = args.get("project")
    project = str(project_raw).strip() if isinstance(project_raw, str) and project_raw.strip() else None
    prompt_raw = args.get("prompt")
    prompt = str(prompt_raw).strip() if isinstance(prompt_raw, str) else ""
    target_raw = args.get("target_file")
    target_file = (
        str(target_raw).strip() if isinstance(target_raw, str) and target_raw.strip() else None
    )

    try:
        router = get_router()
    except ConfigError as exc:
        return redact(f"Coding agent configuration error: {exc}")

    result = router.execute_action(
        action,
        project=project,
        prompt=prompt,
        target_file=target_file,
    )
    return _format_result(action, result)
