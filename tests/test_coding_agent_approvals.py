"""Phase 4 tests for the single-use, hash-bound approval and permission system.

Runs with the Python standard library (zero extra dependencies):
    .venv\\Scripts\\python.exe -m unittest discover -s tests -p "test_coding_agent*.py" -t . -v
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ultron import owner_lock
from ultron.coding_agent import (
    FORBIDDEN_FLAGS,
    LEVEL_2_TOOLS,
    LEVEL_3_BASE_TOOLS,
    ApprovalExpiredError,
    ApprovalMismatchError,
    ApprovalMissingError,
    ApprovalReplayError,
    ApprovalStore,
    AuthStatus,
    ClaudeInvocationError,
    CodingAgentConfig,
    CodingAgentRouter,
    PermissionDeniedError,
    PermissionLevel,
    ProjectEntry,
    TaskResult,
    TaskState,
    build_approved_argv,
    check_action_allowed,
    validate_level_3_command,
)
from ultron.server import coding_agent_tool, ultron_brain


class _Phase4Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.proj = Path(self._tmp.name) / "UltronTest"

        from ultron.coding_agent import permissions as _perms

        real_roots = _perms._restricted_roots()
        proj_norm = Path(os.path.normcase(os.path.realpath(str(self.proj))))
        filtered_roots = [
            r for r in real_roots if not (proj_norm == r or proj_norm.is_relative_to(r))
        ]
        self._roots_patch = mock.patch(
            "ultron.coding_agent.permissions._restricted_roots",
            return_value=filtered_roots,
        )
        self._roots_patch.start()

        self.proj.mkdir()
        (self.proj / "app.py").write_text("x = 1\n", encoding="utf-8")
        self.cfg_l2 = CodingAgentConfig(
            projects=(ProjectEntry("ultron-test", str(self.proj)),),
            default_project="ultron-test",
            allow_level_2=True,
            allow_level_3=True,
        )
        self.router = CodingAgentRouter(self.cfg_l2)
        self.router.enable_audit_log(False)
        coding_agent_tool.set_router_for_tests(self.router)
        ultron_brain._DRAFTS.clear()

    def tearDown(self) -> None:
        ultron_brain._DRAFTS.clear()
        coding_agent_tool.set_router_for_tests(None)
        self._roots_patch.stop()
        self._tmp.cleanup()


class TestApprovalStore(unittest.TestCase):
    def test_single_use_and_replay_blocked(self) -> None:
        store = ApprovalStore()
        req = store.propose(
            conv="c1",
            action="edit",
            level=PermissionLevel.MODIFY_FILES,
            project_alias="ultron-test",
            project_path=r"C:\Projects\UltronTest",
            prompt="Add docstring",
            summary="Approve edit?",
        )
        consumed = store.consume(
            req.approval_id,
            conv="c1",
            action="edit",
            level=PermissionLevel.MODIFY_FILES,
            project_alias="ultron-test",
            project_path=r"C:\Projects\UltronTest",
            prompt="Add docstring",
        )
        self.assertEqual(consumed.approval_id, req.approval_id)
        with self.assertRaises(ApprovalReplayError):
            store.consume(
                req.approval_id,
                conv="c1",
                action="edit",
                level=PermissionLevel.MODIFY_FILES,
                project_alias="ultron-test",
                project_path=r"C:\Projects\UltronTest",
                prompt="Add docstring",
            )

    def test_tampered_action_or_wrong_conv_invalidates_approval(self) -> None:
        store = ApprovalStore()
        req = store.propose(
            conv="c1",
            action="edit",
            level=PermissionLevel.MODIFY_FILES,
            project_alias="ultron-test",
            project_path=r"C:\Projects\UltronTest",
            prompt="Fix typo",
            target_file="app.py",
            summary="Approve edit?",
        )
        with self.assertRaises(ApprovalMismatchError):
            store.consume(
                req.approval_id,
                conv="c1",
                action="edit",
                level=PermissionLevel.MODIFY_FILES,
                project_alias="ultron-test",
                project_path=r"C:\Projects\UltronTest",
                prompt="Delete everything instead",
                target_file="app.py",
            )
        # Tampering invalidates the approval permanently (cannot retry even with original args).
        with self.assertRaises(ApprovalReplayError):
            store.consume(
                req.approval_id,
                conv="c1",
                action="edit",
                level=PermissionLevel.MODIFY_FILES,
                project_alias="ultron-test",
                project_path=r"C:\Projects\UltronTest",
                prompt="Fix typo",
                target_file="app.py",
            )

        req2 = store.propose(
            conv="c1",
            action="run_command",
            level=PermissionLevel.SENSITIVE_OPS,
            project_alias="ultron-test",
            project_path=r"C:\Projects\UltronTest",
            prompt="Run tests",
            command_allowlist=("pytest -q",),
            summary="Approve cmd?",
        )
        with self.assertRaises(ApprovalMismatchError):
            store.consume(
                req2.approval_id,
                conv="other-conv",
                action="run_command",
                level=PermissionLevel.SENSITIVE_OPS,
                project_alias="ultron-test",
                project_path=r"C:\Projects\UltronTest",
                prompt="Run tests",
                command_allowlist=("pytest -q",),
            )

    def test_expired_and_cancelled_approvals_rejected(self) -> None:
        store = ApprovalStore(default_ttl_s=10.0)
        with mock.patch("ultron.coding_agent.approvals.time.monotonic", return_value=100.0):
            req = store.propose(
                conv="c1",
                action="edit",
                level=PermissionLevel.MODIFY_FILES,
                project_alias="ultron-test",
                project_path=r"C:\Projects\UltronTest",
                prompt="Add comment",
                summary="Approve?",
            )
        with mock.patch("ultron.coding_agent.approvals.time.monotonic", return_value=200.0):
            with self.assertRaises((ApprovalExpiredError, ApprovalMissingError)):
                store.consume(
                    req.approval_id,
                    conv="c1",
                    action="edit",
                    level=PermissionLevel.MODIFY_FILES,
                    project_alias="ultron-test",
                    project_path=r"C:\Projects\UltronTest",
                    prompt="Add comment",
                )

        req2 = store.propose(
            conv="c1",
            action="edit",
            level=PermissionLevel.MODIFY_FILES,
            project_alias="ultron-test",
            project_path=r"C:\Projects\UltronTest",
            prompt="Add comment",
            summary="Approve?",
        )
        self.assertTrue(store.cancel(req2.approval_id))
        with self.assertRaises(ApprovalReplayError):
            store.consume(
                req2.approval_id,
                conv="c1",
                action="edit",
                level=PermissionLevel.MODIFY_FILES,
                project_alias="ultron-test",
                project_path=r"C:\Projects\UltronTest",
                prompt="Add comment",
            )


class TestPermissionsAndCLI(_Phase4Base):
    def test_level_4_and_unknown_stay_blocked_even_if_approved(self) -> None:
        for action in ("admin", "access_credentials", "disable_security", "unknown"):
            d = check_action_allowed(
                action, allow_level_2=True, allow_level_3=True, approved=True
            )
            self.assertFalse(d.allowed, action)

    def test_level_2_and_3_require_both_opt_in_and_approval(self) -> None:
        self.assertFalse(check_action_allowed("edit").allowed)
        self.assertFalse(
            check_action_allowed("edit", allow_level_2=True, approved=False).allowed
        )
        self.assertFalse(
            check_action_allowed("edit", allow_level_2=False, approved=True).allowed
        )
        self.assertTrue(
            check_action_allowed("edit", allow_level_2=True, approved=True).allowed
        )
        self.assertFalse(
            check_action_allowed(
                "run_command", allow_level_3=True, approved=False
            ).allowed
        )
        self.assertTrue(
            check_action_allowed(
                "run_command", allow_level_3=True, approved=True
            ).allowed
        )

    def test_level_3_command_validator(self) -> None:
        for good in ("pytest -q", "git status", "python -m unittest"):
            self.assertEqual(validate_level_3_command(good), good)
        for bad in (
            "",
            "*",
            "Bash(*)",
            "git status && rm -rf /",
            "echo hi | findstr h",
            "pytest; whoami",
            "rm -rf src",
            "runas /user:admin cmd",
            "type cloud-keys.env",
            "powershell -enc AAA",
        ):
            with self.assertRaises(PermissionDeniedError, msg=bad):
                validate_level_3_command(bad)

    def test_build_approved_argv_scopes_tools_strictly(self) -> None:
        argv2 = build_approved_argv(
            Path("claude.exe"),
            "Add docstring to app.py",
            level=PermissionLevel.MODIFY_FILES,
        )
        self.assertIn("--restricted", argv2)
        self.assertIn("--strict-mcp-config", argv2)
        self.assertEqual(argv2[argv2.index("--permission-mode") + 1], "acceptEdits")
        self.assertEqual(argv2[argv2.index("--permission-prompts") + 1], "none")
        self.assertEqual(argv2[argv2.index("--tools") + 1], LEVEL_2_TOOLS)
        self.assertNotIn("Bash", argv2[argv2.index("--tools") + 1])

        argv3 = build_approved_argv(
            Path("claude.exe"),
            "Run unit tests",
            level=PermissionLevel.SENSITIVE_OPS,
            command_allowlist=("pytest -q",),
        )
        self.assertIn("--restricted", argv3)
        self.assertEqual(argv3[argv3.index("--permission-mode") + 1], "dontAsk")
        self.assertEqual(argv3[argv3.index("--tools") + 1], LEVEL_3_BASE_TOOLS)
        self.assertIn("Bash(pytest -q)", argv3)

        with self.assertRaises(ClaudeInvocationError):
            build_approved_argv(
                Path("claude.exe"),
                "Run anything",
                level=PermissionLevel.SENSITIVE_OPS,
                command_allowlist=(),
            )
        with self.assertRaises(ClaudeInvocationError):
            build_approved_argv(
                Path("claude.exe"),
                "Bad level",
                level=PermissionLevel.RESTRICTED,
            )

        for argv in (argv2, argv3):
            low = " ".join(argv).lower()
            for forbidden in FORBIDDEN_FLAGS:
                self.assertNotIn(forbidden, low)


class TestEndToEndApprovalFlow(_Phase4Base):
    def test_brain_confirm_yes_executes_once_and_blocks_replay(self) -> None:
        captured: dict = {}

        def fake_run(argv, cwd, *, action, project_alias, timeout_s=120, env=None):
            captured["argv"] = argv
            captured["action"] = action
            return TaskResult(
                ok=True,
                state=TaskState.COMPLETED,
                summary="Added docstring to app.py.",
            )

        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ), mock.patch(
            "ultron.coding_agent.router.resolve_claude_executable",
            return_value=Path("claude.exe"),
        ), mock.patch(
            "ultron.coding_agent.router.check_auth_status",
            return_value=AuthStatus(
                logged_in=True, auth_method="claude_ai", api_provider="firstParty"
            ),
        ), mock.patch.object(self.router.runner, "run_task", side_effect=fake_run):
            staged = ultron_brain._run_tool_raw(
                "conv-42",
                "coding_agent",
                {
                    "action": "edit",
                    "project": "ultron-test",
                    "prompt": "Add docstring",
                    "target_file": "app.py",
                },
            )
            self.assertIn("NOT done yet", staged)
            self.assertIn("conv-42", ultron_brain._DRAFTS)
            self.assertNotIn("argv", captured)

            draft = ultron_brain._DRAFTS.pop("conv-42")
            reply = ultron_brain._approved("conv-42", draft, "yes")
            self.assertIn("Added docstring", str(reply))
            self.assertIn("--restricted", captured["argv"])
            self.assertEqual(captured["action"], "edit")

            # Replaying the exact same draft fails closed.
            replay = ultron_brain._approved("conv-42", draft, "yes")
            self.assertIn("already used", str(replay).lower())

    def test_brain_confirm_no_cancels_pending_approval(self) -> None:
        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ):
            ultron_brain._run_tool_raw(
                "conv-no",
                "coding_agent",
                {
                    "action": "run_command",
                    "project": "ultron-test",
                    "command": "pytest -q",
                },
            )
            self.assertEqual(self.router.approvals.pending_count(), 1)
            draft = ultron_brain._DRAFTS.pop("conv-no")
            reply = ultron_brain._approved("conv-no", draft, "no")
            self.assertEqual(reply, "Okay, cancelled.")
            self.assertEqual(self.router.approvals.pending_count(), 0)

    def test_owner_lock_blocks_approved_execution_and_cancels_draft(self) -> None:
        with mock.patch.object(owner_lock, "locked", return_value=False):
            ultron_brain._run_tool_raw(
                "conv-lock",
                "coding_agent",
                {
                    "action": "edit",
                    "project": "ultron-test",
                    "prompt": "Update app.py",
                },
            )
            draft = ultron_brain._DRAFTS.pop("conv-lock")

        with mock.patch.object(owner_lock, "locked", return_value=True):
            tok = owner_lock.owner_ok.set(False)
            try:
                reply = ultron_brain._approved("conv-lock", draft, "yes")
                self.assertIn("Owner lock is on", str(reply))
                self.assertEqual(self.router.approvals.pending_count(), 0)
            finally:
                owner_lock.owner_ok.reset(tok)


if __name__ == "__main__":
    unittest.main()
