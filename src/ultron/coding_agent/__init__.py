"""Modular, security-first Claude Code CLI integration for OpenUltron.

Phase 2 implements Level 1 (read-only) operations only. Level 2 (file edits)
and Level 3 (sensitive commands/operations) remain disabled until explicit
approval flows are implemented and tested in Phase 4. Level 4 (restricted
operations) is always blocked.
"""

from __future__ import annotations

from ultron.coding_agent.approvals import (
    DEFAULT_APPROVAL_TTL_S,
    ApprovalError,
    ApprovalExpiredError,
    ApprovalMismatchError,
    ApprovalMissingError,
    ApprovalReplayError,
    ApprovalRequest,
    ApprovalStore,
    compute_action_hash,
)
from ultron.coding_agent.cli import (
    AuthStatus,
    ClaudeAuthError,
    ClaudeCLIError,
    ClaudeInvocationError,
    ClaudeNotInstalledError,
    build_approved_argv,
    build_read_only_argv,
    check_auth_status,
    resolve_claude_executable,
)
from ultron.coding_agent.config import (
    CONFIG_FILE,
    DEFAULT_CLAUDE_PATH,
    DEFAULT_TEST_PROJECT,
    CodingAgentConfig,
    ProjectEntry,
    load_config,
)
from ultron.coding_agent.intents import (
    VoiceIntent,
    normalize_voice_text,
    parse_voice_intent,
)
from ultron.coding_agent.permissions import (
    FORBIDDEN_FLAGS,
    LEVEL_2_TOOLS,
    LEVEL_3_BASE_TOOLS,
    READ_ONLY_TOOLS,
    PermissionDecision,
    PermissionDeniedError,
    PermissionLevel,
    assert_safe_argv,
    check_action_allowed,
    is_restricted_path,
    is_sensitive_filename,
    validate_level_3_command,
    validate_target_file_spec,
)
from ultron.coding_agent.projects import (
    AmbiguousProjectError,
    ProjectError,
    ProjectManager,
    ProjectNotFoundError,
    TraversalError,
    UnauthorizedProjectError,
    UnsafeLinkError,
)
from ultron.coding_agent.router import CodingAgentRouter, summarize_for_voice
from ultron.coding_agent.runner import (
    TaskResult,
    TaskRunner,
    TaskState,
    build_sanitized_env,
    parse_claude_json_output,
)

__all__ = [
    "AmbiguousProjectError",
    "ApprovalError",
    "ApprovalExpiredError",
    "ApprovalMismatchError",
    "ApprovalMissingError",
    "ApprovalReplayError",
    "ApprovalRequest",
    "ApprovalStore",
    "AuthStatus",
    "CONFIG_FILE",
    "DEFAULT_APPROVAL_TTL_S",
    "ClaudeAuthError",
    "ClaudeCLIError",
    "ClaudeInvocationError",
    "ClaudeNotInstalledError",
    "CodingAgentConfig",
    "CodingAgentRouter",
    "DEFAULT_CLAUDE_PATH",
    "DEFAULT_TEST_PROJECT",
    "FORBIDDEN_FLAGS",
    "LEVEL_2_TOOLS",
    "LEVEL_3_BASE_TOOLS",
    "PermissionDecision",
    "PermissionDeniedError",
    "PermissionLevel",
    "ProjectEntry",
    "ProjectError",
    "ProjectManager",
    "ProjectNotFoundError",
    "READ_ONLY_TOOLS",
    "TaskResult",
    "TaskRunner",
    "TaskState",
    "TraversalError",
    "UnauthorizedProjectError",
    "UnsafeLinkError",
    "VoiceIntent",
    "assert_safe_argv",
    "build_approved_argv",
    "build_read_only_argv",
    "build_sanitized_env",
    "check_action_allowed",
    "check_auth_status",
    "compute_action_hash",
    "is_restricted_path",
    "is_sensitive_filename",
    "load_config",
    "normalize_voice_text",
    "parse_claude_json_output",
    "parse_voice_intent",
    "resolve_claude_executable",
    "summarize_for_voice",
    "validate_level_3_command",
    "validate_target_file_spec",
]
