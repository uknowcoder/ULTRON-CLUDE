"""Unit and security tests for Phase 2 of ultron.coding_agent.

Runs with the Python standard library (zero extra dependencies):
    .venv\\Scripts\\python.exe -m unittest tests/test_coding_agent.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

from ultron.coding_agent import (
    DEFAULT_TEST_PROJECT,
    FORBIDDEN_FLAGS,
    READ_ONLY_TOOLS,
    AmbiguousProjectError,
    AuthStatus,
    ClaudeInvocationError,
    ClaudeNotInstalledError,
    CodingAgentConfig,
    CodingAgentRouter,
    PermissionDeniedError,
    PermissionLevel,
    ProjectEntry,
    ProjectManager,
    ProjectNotFoundError,
    TaskRunner,
    TaskState,
    TraversalError,
    UnauthorizedProjectError,
    UnsafeLinkError,
    assert_safe_argv,
    build_read_only_argv,
    build_sanitized_env,
    check_action_allowed,
    check_auth_status,
    is_restricted_path,
    is_sensitive_filename,
    load_config,
    parse_claude_json_output,
    resolve_claude_executable,
    summarize_for_voice,
)
from ultron.coding_agent.config import ConfigError
from ultron.coding_agent.permissions import validate_prompt_safety


def _make_junction_or_symlink(link: Path, target: Path) -> bool:
    """Create a directory junction (Windows, no admin needed) or symlink."""
    try:
        link.symlink_to(target, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        r = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            shell=False,
        )
        return r.returncode == 0 and link.exists()
    return False


class TestConfig(unittest.TestCase):
    def test_defaults_only_authorize_ultron_test(self) -> None:
        cfg = CodingAgentConfig()
        self.assertEqual(len(cfg.projects), 1)
        self.assertEqual(Path(cfg.projects[0].path), DEFAULT_TEST_PROJECT)
        self.assertFalse(cfg.allow_level_2)
        self.assertFalse(cfg.allow_level_3)

    def test_load_missing_file_returns_defaults_without_creating_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.json"
            cfg = load_config(missing)
            self.assertFalse(missing.exists())
            self.assertEqual(cfg.default_project, "ultron-test")

    def test_level_2_and_3_opt_in_only_and_default_false(self) -> None:
        cfg_default = CodingAgentConfig()
        self.assertFalse(cfg_default.allow_level_2)
        self.assertFalse(cfg_default.allow_level_3)
        cfg_opt_in = CodingAgentConfig(allow_level_2=True, allow_level_3=True)
        self.assertTrue(cfg_opt_in.allow_level_2)
        self.assertTrue(cfg_opt_in.allow_level_3)

    def test_rejects_non_boolean_level_flags_via_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "coding_agent.json"
            cfg_file.write_text(json.dumps({"allow_level_2": "yes"}), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(cfg_file)

    def test_rejects_invalid_budget_and_timeout(self) -> None:
        with self.assertRaises(ConfigError):
            CodingAgentConfig(timeout_s=2)
        with self.assertRaises(ConfigError):
            CodingAgentConfig(max_budget_usd=0)
        with self.assertRaises(ConfigError):
            CodingAgentConfig(projects=())

    def test_rejects_duplicate_aliases(self) -> None:
        with self.assertRaises(ConfigError):
            CodingAgentConfig(
                projects=(
                    ProjectEntry("demo", r"C:\A"),
                    ProjectEntry("DEMO", r"C:\B"),
                )
            )


class TestPermissions(unittest.TestCase):
    def test_level_1_allowed(self) -> None:
        for action in (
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
        ):
            decision = check_action_allowed(action)
            self.assertTrue(decision.allowed, action)
            self.assertEqual(decision.level, PermissionLevel.READ_ONLY)

    def test_level_2_and_3_disabled_in_phase_2(self) -> None:
        for action in ("implement", "edit", "create_file", "refactor", "modify_deps"):
            d = check_action_allowed(action)
            self.assertFalse(d.allowed, action)
            self.assertTrue(d.requires_approval)
            self.assertEqual(d.level, PermissionLevel.MODIFY_FILES)

        for action in (
            "run_command",
            "install_package",
            "db_migrate",
            "set_env",
            "delete_file",
            "git_write",
        ):
            d = check_action_allowed(action)
            self.assertFalse(d.allowed, action)
            self.assertTrue(d.requires_approval)
            self.assertEqual(d.level, PermissionLevel.SENSITIVE_OPS)

    def test_level_4_and_unknown_always_blocked(self) -> None:
        for action in (
            "access_credentials",
            "access_personal",
            "admin",
            "disable_security",
            "expose_network",
            "totally_unknown_action",
        ):
            d = check_action_allowed(action)
            self.assertFalse(d.allowed, action)
            self.assertEqual(d.level, PermissionLevel.RESTRICTED)

    def test_forbidden_flags_rejected(self) -> None:
        bad_argvs = [
            ["claude.exe", "--dangerously-skip-permissions", "-p", "hi"],
            ["claude.exe", "--allow-dangerously-skip-permissions", "-p", "hi"],
            ["claude.exe", "--permission-mode", "bypassPermissions", "-p", "hi"],
            ["claude.exe", "--permission-mode=bypassPermissions", "-p", "hi"],
        ]
        for argv in bad_argvs:
            with self.assertRaises(PermissionDeniedError):
                assert_safe_argv(argv)

    def test_sensitive_filenames_blocked(self) -> None:
        for name in (
            ".env",
            ".env.local",
            "cloud-keys.env",
            "owner.key",
            "server.pem",
            "private.key",
            "id_rsa",
            "id_ed25519",
            "credentials.json",
            "pass.txt",
        ):
            self.assertTrue(is_sensitive_filename(name), name)
        self.assertFalse(is_sensitive_filename("main.py"))
        self.assertFalse(is_sensitive_filename("README.md"))

    def test_restricted_directories_blocked(self) -> None:
        home = Path.home()
        for folder in (
            home / ".openjarvis",
            home / ".omniroute",
            home / ".claude",
            home / ".ssh",
        ):
            self.assertTrue(is_restricted_path(folder), str(folder))
        if os.name == "nt":
            self.assertTrue(is_restricted_path(r"C:\Windows\System32"))

    def test_prompt_safety_blocks_bypass_and_secrets(self) -> None:
        for bad in (
            "",
            "use --dangerously-skip-permissions",
            "read cloud-keys.env please",
            "run with bypassPermissions",
            "elevate to admin and delete",
        ):
            with self.assertRaises(PermissionDeniedError):
                validate_prompt_safety(bad)
        validate_prompt_safety("Explain the architecture of this Python project.")


class TestProjectManager(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        # Keep real restricted checks for .openjarvis/.ssh/browser profiles/etc.,
        # while allowing this test's own Windows %LOCALAPPDATA%\Temp fixture dir.
        from ultron.coding_agent import permissions as _perms

        real_roots = _perms._restricted_roots()
        base_norm = Path(os.path.normcase(os.path.realpath(str(self.base))))
        filtered_roots = [
            r for r in real_roots if not (base_norm == r or base_norm.is_relative_to(r))
        ]
        self._roots_patch = mock.patch(
            "ultron.coding_agent.permissions._restricted_roots",
            return_value=filtered_roots,
        )
        self._roots_patch.start()
        self.allowed = self.base / "UltronTest"
        self.allowed.mkdir()
        (self.allowed / "app.py").write_text("print('hi')\n", encoding="utf-8")
        (self.allowed / ".env").write_text("SECRET=x\n", encoding="utf-8")

        self.sibling_prefix = self.base / "UltronTest2"
        self.sibling_prefix.mkdir()
        self.outside = self.base / "Outside"
        self.outside.mkdir()
        (self.outside / "secret.txt").write_text("no\n", encoding="utf-8")

        self.cfg = CodingAgentConfig(
            projects=(ProjectEntry("ultron-test", str(self.allowed)),),
            default_project="ultron-test",
        )
        self.pm = ProjectManager(self.cfg)

    def tearDown(self) -> None:
        # Remove any junctions/symlinks safely before TemporaryDirectory cleanup.
        for child in self.allowed.iterdir():
            if child.is_symlink() or (
                os.name == "nt"
                and getattr(os.lstat(child), "st_file_attributes", 0) & 0x0400
            ):
                if child.is_dir():
                    os.rmdir(child)
                else:
                    child.unlink()
        self._roots_patch.stop()
        self._tmp.cleanup()

    def test_resolve_authorized_alias_and_path(self) -> None:
        alias, path = self.pm.resolve_project("ultron-test")
        self.assertEqual(alias, "ultron-test")
        self.assertEqual(path, Path(os.path.realpath(self.allowed)))

        alias2, path2 = self.pm.resolve_project(str(self.allowed))
        self.assertEqual(alias2, "ultron-test")
        self.assertEqual(path2, Path(os.path.realpath(self.allowed)))

    def test_rejects_unauthorized_and_prefix_spoof_paths(self) -> None:
        with self.assertRaises(UnauthorizedProjectError):
            self.pm.resolve_project(str(self.outside))
        with self.assertRaises(UnauthorizedProjectError):
            self.pm.resolve_project(str(self.sibling_prefix))

    def test_rejects_traversal(self) -> None:
        traversal = f"{self.allowed}{os.sep}..{os.sep}Outside"
        with self.assertRaises(TraversalError):
            self.pm.resolve_project(traversal)
        with self.assertRaises(TraversalError):
            self.pm.validate_file_within_project("../Outside/secret.txt", self.allowed)

    def test_rejects_sensitive_file_inside_project(self) -> None:
        with self.assertRaises(UnauthorizedProjectError):
            self.pm.validate_file_within_project(".env", self.allowed)
        ok = self.pm.validate_file_within_project("app.py", self.allowed)
        self.assertEqual(ok.name, "app.py")

    def test_rejects_missing_authorized_directory(self) -> None:
        missing = self.base / "MissingDir"
        pm = ProjectManager(
            CodingAgentConfig(
                projects=(ProjectEntry("missing", str(missing)),),
                default_project="missing",
            )
        )
        with self.assertRaises(ProjectNotFoundError):
            pm.resolve_project("missing")

    def test_ambiguous_project_name_raises(self) -> None:
        second = self.base / "SecondBrainOS"
        second.mkdir()
        third = self.base / "SecondApp"
        third.mkdir()
        pm = ProjectManager(
            CodingAgentConfig(
                projects=(
                    ProjectEntry("second-brain", str(second)),
                    ProjectEntry("second-app", str(third)),
                ),
                default_project="second-brain",
            )
        )
        with self.assertRaises(AmbiguousProjectError):
            pm.resolve_project("second")

    def test_rejects_junction_or_symlink_escaping_workspace(self) -> None:
        link = self.allowed / "escape_link"
        if not _make_junction_or_symlink(link, self.outside):
            self.skipTest("OS did not permit creating directory junction or symlink")
        with self.assertRaises(UnsafeLinkError):
            self.pm.validate_file_within_project("escape_link/secret.txt", self.allowed)
        with self.assertRaises(UnsafeLinkError):
            self.pm.resolve_project(str(link))

    def test_register_project_requires_confirmation(self) -> None:
        with self.assertRaises(PermissionError):
            self.pm.register_project("new", str(self.outside), user_confirmed=False)
        entry = self.pm.register_project("new", str(self.outside), user_confirmed=True)
        self.assertEqual(entry.alias, "new")


class TestCLI(unittest.TestCase):
    def test_build_read_only_argv_is_strict(self) -> None:
        sid = str(uuid.uuid4())
        argv = build_read_only_argv(
            Path(r"C:\Users\PRUTHVI\.local\bin\claude.exe"),
            "Explain architecture",
            session_id=sid,
            max_budget_usd=0.5,
        )
        self.assertIn("-p", argv)
        self.assertIn("--restricted", argv)
        self.assertIn("--strict-mcp-config", argv)
        self.assertEqual(argv[argv.index("--output-format") + 1], "json")
        self.assertEqual(argv[argv.index("--permission-mode") + 1], "plan")
        self.assertEqual(argv[argv.index("--permission-prompts") + 1], "none")
        self.assertEqual(argv[argv.index("--tools") + 1], READ_ONLY_TOOLS)
        self.assertEqual(argv[argv.index("--session-id") + 1], sid)
        self.assertEqual(argv[argv.index("--max-budget-usd") + 1], "0.50")
        joined_low = " ".join(argv).lower()
        for forbidden in FORBIDDEN_FLAGS:
            self.assertNotIn(forbidden, joined_low)

    def test_invalid_uuid_rejected(self) -> None:
        with self.assertRaises(ClaudeInvocationError):
            build_read_only_argv(Path("claude.exe"), "hi", session_id="not-a-uuid")

    def test_rejects_cmd_shim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shim = Path(tmp) / "claude.cmd"
            shim.write_text("@echo off\n", encoding="utf-8")
            with mock.patch(
                "ultron.coding_agent.cli.DEFAULT_CLAUDE_PATH",
                Path(tmp) / "nonexistent.exe",
            ), mock.patch("ultron.coding_agent.cli.shutil.which", return_value=str(shim)):
                with self.assertRaises(ClaudeNotInstalledError):
                    resolve_claude_executable(str(shim))

    def test_check_auth_status_parses_logged_out(self) -> None:
        fake = mock.Mock(
            stdout=json.dumps(
                {"loggedIn": False, "authMethod": "none", "apiProvider": "firstParty"}
            ),
            returncode=1,
        )
        with mock.patch("ultron.coding_agent.cli.subprocess.run", return_value=fake):
            status = check_auth_status(Path("claude.exe"))
        self.assertFalse(status.logged_in)
        self.assertEqual(status.auth_method, "none")
        self.assertIn("claude auth login", status.error)


class TestRunner(unittest.TestCase):
    def test_build_sanitized_env_scrubs_secrets(self) -> None:
        fake_env = {
            "PATH": r"C:\Windows\System32",
            "USERPROFILE": r"C:\Users\PRUTHVI",
            "NVIDIA_API_KEY": "nvapi-secret",
            "OPENROUTER_API_KEY": "sk-or-secret",
            "TELEGRAM_BOT_TOKEN": "123:tok",
            "GMAIL_APP_PASSWORD": "pw",
            "GOOGLE_CALENDAR_ICS": "https://private",
            "OMNIROUTE_SERVER_HOST": "127.0.0.1",
            "STORAGE_ENCRYPTION_KEY": "deadbeef",
        }
        clean = build_sanitized_env(fake_env)
        self.assertIn("PATH", clean)
        self.assertIn("USERPROFILE", clean)
        self.assertEqual(clean["DISABLE_TELEMETRY"], "1")
        for removed in (
            "NVIDIA_API_KEY",
            "OPENROUTER_API_KEY",
            "TELEGRAM_BOT_TOKEN",
            "GMAIL_APP_PASSWORD",
            "GOOGLE_CALENDAR_ICS",
            "OMNIROUTE_SERVER_HOST",
            "STORAGE_ENCRYPTION_KEY",
        ):
            self.assertNotIn(removed, clean)

    def test_parse_json_redacts_secrets(self) -> None:
        payload = json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": "Found leaked key sk-or-v1-abcdefghijklmnopqrstuvwx in notes.",
                "session_id": "11111111-1111-1111-1111-111111111111",
                "total_cost_usd": 0.01,
            }
        )
        ok, text, sid, err, cost = parse_claude_json_output(payload, "", 0)
        self.assertTrue(ok)
        self.assertNotIn("sk-or-v1-", text)
        self.assertIn("[hidden]", text)
        self.assertEqual(sid, "11111111-1111-1111-1111-111111111111")
        self.assertIsNone(err)
        self.assertAlmostEqual(cost or 0.0, 0.01)

    def test_parse_error_classification(self) -> None:
        ok, _, _, err, _ = parse_claude_json_output("", "401 Unauthorized", 1)
        self.assertFalse(ok)
        self.assertEqual(err, "auth_error")

        ok, _, _, err, _ = parse_claude_json_output("", "ECONNREFUSED", 1)
        self.assertFalse(ok)
        self.assertEqual(err, "network_error")

        ok, _, _, err, _ = parse_claude_json_output("not json", "", 0)
        self.assertFalse(ok)
        self.assertEqual(err, "parse_error")

    def test_subprocess_success_timeout_cancel_and_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            runner = TaskRunner()

            # 1. Success
            script_ok = (
                "import json; print(json.dumps({'result': 'Architecture looks clean.', "
                "'is_error': False, 'session_id': '22222222-2222-2222-2222-222222222222'}))"
            )
            res = runner.run_task(
                [sys.executable, "-c", script_ok],
                cwd,
                action="analyze",
                project_alias="demo",
                timeout_s=10,
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.state, TaskState.COMPLETED)
            self.assertEqual(res.summary, "Architecture looks clean.")

            # 2. Timeout
            res_t = runner.run_task(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                cwd,
                action="analyze",
                project_alias="demo",
                timeout_s=1,
            )
            self.assertFalse(res_t.ok)
            self.assertEqual(res_t.state, TaskState.TIMEOUT)

            # 3. Duplicate task rejection + user cancellation
            holder: list = []

            def run_slow() -> None:
                holder.append(
                    runner.run_task(
                        [sys.executable, "-c", "import time; time.sleep(10)"],
                        cwd,
                        action="investigate",
                        project_alias="demo",
                        timeout_s=15,
                    )
                )

            t = threading.Thread(target=run_slow)
            t.start()
            deadline = time.monotonic() + 3
            while not runner.is_running() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(runner.is_running())

            dup = runner.run_task(
                [sys.executable, "-c", script_ok],
                cwd,
                action="analyze",
                project_alias="demo",
                timeout_s=5,
            )
            self.assertFalse(dup.ok)
            self.assertEqual(dup.error_type, "duplicate_task")

            self.assertTrue(runner.stop())
            t.join(timeout=5)
            self.assertEqual(len(holder), 1)
            self.assertEqual(holder[0].state, TaskState.CANCELLED)

            # 4. Forbidden flag rejected before launch
            with self.assertRaises(PermissionDeniedError):
                runner.run_task(
                    [sys.executable, "--dangerously-skip-permissions"],
                    cwd,
                    action="analyze",
                    project_alias="demo",
                )


class TestRouter(unittest.TestCase):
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
        (self.proj / "main.py").write_text("def hello(): return 'hi'\n", encoding="utf-8")
        self.cfg = CodingAgentConfig(
            projects=(ProjectEntry("ultron-test", str(self.proj)),),
            default_project="ultron-test",
        )
        self.router = CodingAgentRouter(self.cfg)

    def tearDown(self) -> None:
        self._roots_patch.stop()
        self._tmp.cleanup()

    def test_blocks_level_2_3_4_actions(self) -> None:
        for action in ("implement", "edit", "run_command", "delete_file", "admin"):
            res = self.router.execute_action(action, prompt="do something")
            self.assertFalse(res.ok)
            self.assertEqual(res.error_type, "permission_denied")

    def test_launch_reports_auth_error_when_logged_out(self) -> None:
        with mock.patch(
            "ultron.coding_agent.router.resolve_claude_executable",
            return_value=Path("claude.exe"),
        ), mock.patch(
            "ultron.coding_agent.router.check_auth_status",
            return_value=AuthStatus(
                logged_in=False,
                auth_method="none",
                api_provider="firstParty",
                error="Run claude auth login.",
            ),
        ):
            res = self.router.execute_action("launch")
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "auth_error")

    def test_analyze_runs_read_only_when_authenticated(self) -> None:
        captured: dict = {}

        def fake_run(argv, cwd, *, action, project_alias, timeout_s=120, env=None):
            captured["argv"] = argv
            captured["cwd"] = cwd
            from ultron.coding_agent.runner import TaskResult

            return TaskResult(
                ok=True,
                state=TaskState.COMPLETED,
                summary="Single Python module with hello().",
                session_id="33333333-3333-3333-3333-333333333333",
            )

        with mock.patch(
            "ultron.coding_agent.router.resolve_claude_executable",
            return_value=Path("claude.exe"),
        ), mock.patch(
            "ultron.coding_agent.router.check_auth_status",
            return_value=AuthStatus(
                logged_in=True, auth_method="claude_ai", api_provider="firstParty"
            ),
        ), mock.patch.object(self.router.runner, "run_task", side_effect=fake_run):
            res = self.router.execute_action("analyze", target_file="main.py")

        self.assertTrue(res.ok)
        self.assertEqual(captured["cwd"], Path(os.path.realpath(self.proj)))
        self.assertIn("--restricted", captured["argv"])
        self.assertIn("Read,Grep,Glob", captured["argv"])
        self.assertEqual(self.router.execute_action("status").ok, True)
        self.assertEqual(self.router.execute_action("stop").ok, True)

    def test_summarize_for_voice_strips_code_and_redacts(self) -> None:
        raw = (
            "## Summary\n"
            "Found issue with key nvapi-AbCdEfGhIjKlMnOpQrStUvWx12.\n"
            "```python\nprint('secret')\n```\n"
            "Everything else is fine."
        )
        out = summarize_for_voice(raw, max_chars=200)
        self.assertNotIn("nvapi-", out)
        self.assertNotIn("```", out)
        self.assertNotIn("##", out)
        self.assertIn("[hidden]", out)
        self.assertIn("[code omitted]", out)


if __name__ == "__main__":
    unittest.main()
