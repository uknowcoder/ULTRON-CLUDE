"""Phase 5.2 tests for voice interaction, Windows Job Objects, and safe handoff.

Runs with the Python standard library (zero extra dependencies):
    .venv\\Scripts\\python.exe -m unittest discover -s tests -p "test_coding_agent*.py" -t . -v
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
from pathlib import Path
from unittest import mock

from ultron import owner_lock
from ultron.coding_agent import (
    CLARIFICATION_TTL_S,
    AuthStatus,
    ClarificationState,
    CodingAgentConfig,
    CodingAgentRouter,
    ProjectEntry,
    StopResult,
    TaskResult,
    TaskRunner,
    TaskState,
    is_cancel_phrase,
    is_status_query,
    parse_voice_intent,
    resolve_clarification_reply,
)
from ultron.coding_agent.runner import (
    _WindowsJob,
    _create_windows_job,
    terminate_process_tree,
)
from ultron.server import coding_agent_tool, ultron_brain


def _filter_temp_roots(proj: Path):
    from ultron.coding_agent import permissions as _perms

    real_roots = _perms._restricted_roots()
    proj_norm = Path(os.path.normcase(os.path.realpath(str(proj))))
    filtered = [
        r for r in real_roots if not (proj_norm == r or proj_norm.is_relative_to(r))
    ]
    return mock.patch(
        "ultron.coding_agent.permissions._restricted_roots",
        return_value=filtered,
    )


def _sleep_script_argv(seconds: float = 30.0) -> list[str]:
    return [sys.executable, "-c", f"import time; time.sleep({seconds})"]


class TestWindowsJobObjectAndLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.proj = Path(self._tmp.name) / "UltronTest"
        self.proj.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @unittest.skipUnless(os.name == "nt", "Windows Job Object test")
    def test_job_object_kills_parent_and_child_and_confirms_exit(self) -> None:
        pid_file = self.proj / "child.pid"
        code = (
            "import pathlib, subprocess, sys, time; "
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"pathlib.Path(r'{pid_file}').write_text(str(p.pid), encoding='utf-8'); "
            "time.sleep(60)"
        )
        runner = TaskRunner()
        accepted, _ = runner.start_background(
            [sys.executable, "-c", code],
            self.proj,
            action="analyze",
            project_alias="ultron-test",
            timeout_s=30,
            owner_conv="conv-a",
        )
        self.assertTrue(accepted)

        # Wait until child process has actually spawned and written its PID.
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(pid_file.exists(), "Child process did not spawn in time")
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())

        # Job handle MUST remain open while task is running.
        self.assertIsNotNone(runner._job)
        self.assertIsNotNone(runner._job._handle)

        outcome = runner.stop(requesting_conv="conv-a")
        self.assertIsInstance(outcome, StopResult)
        self.assertTrue(outcome.stopped)
        self.assertTrue(outcome.confirmed)

        # Wait for runner state machine to finalize CANCELLED.
        deadline = time.monotonic() + 5.0
        while runner.is_running() and time.monotonic() < deadline:
            time.sleep(0.05)
        snap = runner.status(requesting_conv="conv-a")
        self.assertEqual(snap["state"], TaskState.CANCELLED.value)

        # Verify grandchild is actually dead (using psutil already in lockfile).
        import psutil

        deadline = time.monotonic() + 3.0
        while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
            try:
                if psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE:
                    break
            except psutil.NoSuchProcess:
                break
            time.sleep(0.05)
        self.assertFalse(psutil.pid_exists(child_pid), "Child process survived Job termination")

    @unittest.skipUnless(os.name == "nt", "Windows Job Object lifecycle test")
    def test_job_object_close_is_idempotent_and_terminate_keeps_handle(self) -> None:
        job = _create_windows_job()
        self.assertIsInstance(job, _WindowsJob)
        assert job is not None
        try:
            self.assertIsNotNone(job._handle)
            job.terminate(1)
            # terminate() must NOT close the handle prematurely.
            self.assertIsNotNone(job._handle)
        finally:
            job.close()
            self.assertIsNone(job._handle)
            # Calling close() again is a safe no-op.
            job.close()
            self.assertIsNone(job._handle)

    @unittest.skipUnless(os.name == "nt", "Windows fallback honesty test")
    def test_assign_job_failure_reports_unconfirmed_honestly(self) -> None:
        runner = TaskRunner()
        with mock.patch(
            "ultron.coding_agent.runner._assign_process_to_job", return_value=False
        ):
            accepted, _ = runner.start_background(
                _sleep_script_argv(30.0),
                self.proj,
                action="analyze",
                project_alias="ultron-test",
                timeout_s=30,
                owner_conv="conv-a",
            )
            self.assertTrue(accepted)
            deadline = time.monotonic() + 3.0
            while runner._proc is None and time.monotonic() < deadline:
                time.sleep(0.02)
            outcome = runner.stop(requesting_conv="conv-a")
            self.assertTrue(outcome.stopped)
            self.assertFalse(outcome.confirmed)
            self.assertIn("could not be confirmed", outcome.message.lower())

        deadline = time.monotonic() + 5.0
        while runner.is_running() and time.monotonic() < deadline:
            time.sleep(0.05)

    def test_pre_spawn_cancel_never_calls_popen(self) -> None:
        runner = TaskRunner()
        reserved = runner._reserve_slot(
            action="analyze", project_alias="ultron-test", owner_conv="conv-a"
        )
        self.assertIsInstance(reserved, tuple)
        gen, tid = reserved
        # Cancel before _execute_reserved reaches Popen.
        runner._cancel_event.set()
        with mock.patch("ultron.coding_agent.runner.subprocess.Popen") as mock_popen:
            res = runner._execute_reserved(
                gen=gen,
                tid=tid,
                argv=_sleep_script_argv(5.0),
                cwd=self.proj,
                action="analyze",
                project_alias="ultron-test",
                timeout_s=10,
                env=None,
            )
        mock_popen.assert_not_called()
        self.assertEqual(res.state, TaskState.CANCELLED)
        self.assertEqual(runner.status("conv-a")["state"], TaskState.CANCELLED.value)

    def test_cancel_during_spawn_kills_process_immediately(self) -> None:
        runner = TaskRunner()
        real_popen = subprocess.Popen
        spawned_holder: list[subprocess.Popen[str]] = []

        def slow_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            spawned_holder.append(proc)
            # Simulate cancel arriving right as Popen returns, before registration.
            runner._cancel_event.set()
            return proc

        with mock.patch("ultron.coding_agent.runner.subprocess.Popen", side_effect=slow_popen):
            res = runner.run_task(
                _sleep_script_argv(30.0),
                self.proj,
                action="analyze",
                project_alias="ultron-test",
                timeout_s=30,
                owner_conv="conv-a",
            )
        self.assertEqual(res.state, TaskState.CANCELLED)
        self.assertEqual(len(spawned_holder), 1)
        self.assertIsNotNone(spawned_holder[0].poll())

    def test_stale_generation_finish_cannot_overwrite_or_fire_callback(self) -> None:
        events: list[dict] = []
        runner = TaskRunner()
        runner.set_on_terminal(events.append)

        r1 = runner._reserve_slot(
            action="analyze", project_alias="proj-1", owner_conv="conv-a"
        )
        assert isinstance(r1, tuple)
        gen1, _ = r1
        runner._finish(
            gen1,
            TaskResult(ok=True, state=TaskState.COMPLETED, summary="First done."),
        )
        self.assertEqual(len(events), 1)

        r2 = runner._reserve_slot(
            action="explain", project_alias="proj-2", owner_conv="conv-b"
        )
        assert isinstance(r2, tuple)
        gen2, _ = r2

        # Stale finish for gen1 MUST be ignored completely.
        runner._finish(
            gen1,
            TaskResult(ok=False, state=TaskState.FAILED, summary="Stale failure!"),
        )
        self.assertEqual(len(events), 1)
        snap_b = runner.status("conv-b")
        self.assertEqual(snap_b["state"], TaskState.RUNNING.value)
        self.assertEqual(snap_b["project"], "proj-2")

        # Real finish for gen2 commits cleanly.
        runner._finish(
            gen2,
            TaskResult(ok=True, state=TaskState.COMPLETED, summary="Second done."),
        )
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1]["task_id"], r2[1])

    def test_five_thread_concurrent_start_accepts_exactly_one(self) -> None:
        runner = TaskRunner()
        results: list[tuple[bool, TaskResult]] = []
        lock = threading.Lock()
        barrier = threading.Barrier(5)

        def worker(idx: int) -> None:
            barrier.wait()
            accepted, res = runner.start_background(
                [sys.executable, "-c", "import time; time.sleep(0.6)"],
                self.proj,
                action="analyze",
                project_alias="ultron-test",
                timeout_s=10,
                owner_conv=f"conv-{idx}",
            )
            with lock:
                results.append((accepted, res))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        accepted_count = sum(1 for ok, _ in results if ok)
        dup_count = sum(
            1 for ok, res in results if not ok and res.error_type == "duplicate_task"
        )
        self.assertEqual(accepted_count, 1)
        self.assertEqual(dup_count, 4)

        deadline = time.monotonic() + 5.0
        while runner.is_running() and time.monotonic() < deadline:
            time.sleep(0.05)

    def test_timeout_vs_cancel_race_commits_single_terminal_state(self) -> None:
        events: list[dict] = []
        runner = TaskRunner()
        runner.set_on_terminal(events.append)
        accepted, _ = runner.start_background(
            _sleep_script_argv(10.0),
            self.proj,
            action="analyze",
            project_alias="ultron-test",
            timeout_s=1,
            owner_conv="conv-a",
        )
        self.assertTrue(accepted)
        time.sleep(0.95)
        runner.stop(requesting_conv="conv-a")

        deadline = time.monotonic() + 5.0
        while runner.is_running() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(len(events), 1)
        self.assertIn(
            runner.status("conv-a")["state"],
            (TaskState.CANCELLED.value, TaskState.TIMEOUT.value),
        )


class TestIsolationRedactionAndOwnerLock(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.proj = Path(self._tmp.name) / "UltronTest"
        self.proj2 = Path(self._tmp.name) / "SecondBrain"
        self._roots_patch = _filter_temp_roots(Path(self._tmp.name))
        self._roots_patch.start()
        self.proj.mkdir()
        self.proj2.mkdir()
        (self.proj / "app.py").write_text("x = 1\n", encoding="utf-8")
        (self.proj2 / "main.py").write_text("y = 2\n", encoding="utf-8")
        self.cfg = CodingAgentConfig(
            projects=(
                ProjectEntry("ultron-test", str(self.proj)),
                ProjectEntry("second-brain", str(self.proj2)),
            ),
            default_project="ultron-test",
            allow_level_2=True,
            allow_level_3=True,
        )
        self.router = CodingAgentRouter(self.cfg)
        self.router.enable_audit_log(False)
        coding_agent_tool.set_router_for_tests(self.router)
        ultron_brain._DRAFTS.clear()
        ultron_brain._CLARIFY.clear()

    def tearDown(self) -> None:
        ultron_brain._DRAFTS.clear()
        ultron_brain._CLARIFY.clear()
        coding_agent_tool.set_router_for_tests(None)
        self._roots_patch.stop()
        self._tmp.cleanup()

    def test_owner_lock_blocks_start_clarification_status_and_stop_without_bypass(self) -> None:
        # First start a task as authenticated owner in conv-a.
        with mock.patch.object(owner_lock, "locked", return_value=True):
            tok_ok = owner_lock.owner_ok.set(True)
            try:
                r = self.router.runner._reserve_slot(
                    action="analyze", project_alias="ultron-test", owner_conv="conv-a"
                )
                assert isinstance(r, tuple)
            finally:
                owner_lock.owner_ok.reset(tok_ok)

            # Now revoke Owner Lock auth — even matching conv-a MUST be blocked on ALL paths!
            tok_no = owner_lock.owner_ok.set(False)
            try:
                for phrase in (
                    "check app.py",
                    "check this file",
                    "show the task status",
                    "stop the current coding task",
                ):
                    reply = "".join(
                        ultron_brain.reply_events(
                            "conv-a", [{"role": "user", "content": phrase}]
                        )
                    )
                    self.assertIn("Owner lock is on", reply, phrase)
                # Task MUST still be running (stop did NOT bypass Owner Lock).
                self.assertTrue(self.router.runner.is_running())
                # No clarification slot was planted either.
                self.assertNotIn("conv-a", ultron_brain._CLARIFY)
            finally:
                owner_lock.owner_ok.reset(tok_no)

            # Authenticated owner in DIFFERENT conv-b cannot stop conv-a's task.
            tok_ok2 = owner_lock.owner_ok.set(True)
            try:
                res_b = ultron_brain._instant("conv-b", "stop the current coding task")
                self.assertIn("another conversation", str(res_b).lower())
                self.assertTrue(self.router.runner.is_running())
            finally:
                owner_lock.owner_ok.reset(tok_ok2)

        # Clean up slot.
        self.router.runner._finish(
            r[0], TaskResult(ok=True, state=TaskState.CANCELLED, summary="cleaned")
        )

    def test_cross_conversation_result_isolation_and_event_project_scoping(self) -> None:
        secret = "sk-or-v1-1234567890abcdefghijklmnop"
        out_json = json.dumps(
            {"result": f"Found secret {secret} in config.", "session_id": "s1"}
        )
        with mock.patch.object(
            self.router,
            "_prepare_read_only",
            return_value=([sys.executable, "-c", f"print({out_json!r})"], "ultron-test", self.proj),
        ):
            accepted, _ = self.router.start_read_only_async(
                "conv-a", "analyze", project="ultron-test"
            )
            self.assertTrue(accepted)
        deadline = time.monotonic() + 5.0
        while self.router.runner.is_running() and time.monotonic() < deadline:
            time.sleep(0.05)

        # conv-a gets redacted summary.
        status_a = self.router.status(requesting_conv="conv-a")
        self.assertNotIn(secret, status_a.summary)
        self.assertIn("[hidden]", status_a.summary)
        self.assertIn("ultron-test", status_a.summary)

        # conv-b CANNOT see conv-a's summary, project alias, or error detail.
        status_b = self.router.status(requesting_conv="conv-b")
        self.assertNotIn("ultron-test", status_b.summary)
        self.assertNotIn("[hidden]", status_b.summary)
        self.assertNotIn(secret, status_b.summary)

        # HUD event_snapshot returns ONLY {"state": "idle" | "busy"} unless BOTH
        # owner_verified=True AND requesting_conv matches the task owner.
        for bad_args in (
            {"requesting_conv": "conv-a", "owner_verified": False},
            {"requesting_conv": "conv-b", "owner_verified": True},
            {"requesting_conv": None, "owner_verified": True},
            {"requesting_conv": "", "owner_verified": True},
        ):
            ev = self.router.task_event_snapshot(**bad_args)
            self.assertEqual(ev, {"state": "idle"}, bad_args)

        ev_owner_ok = self.router.task_event_snapshot(
            requesting_conv="conv-a", owner_verified=True
        )
        self.assertEqual(ev_owner_ok.get("project"), "ultron-test")
        self.assertNotIn("summary", ev_owner_ok)

        # Verify FastAPI route ultron_events enforces strict minimal metadata.
        fake_req = mock.MagicMock()
        fake_req.headers = {"host": "127.0.0.1:8000", "x-ultron-owner": "forged"}
        with mock.patch.object(owner_lock, "locked", return_value=True), mock.patch.object(
            owner_lock, "verify", return_value=False
        ):
            payload = ultron_brain.ultron_events(fake_req, conv="conv-a")
            self.assertEqual(payload["coding_task"], {"state": "idle"})

        with mock.patch.object(owner_lock, "locked", return_value=True), mock.patch.object(
            owner_lock, "verify", return_value=True
        ):
            payload_ok = ultron_brain.ultron_events(fake_req, conv="conv-a")
            self.assertEqual(payload_ok["coding_task"].get("project"), "ultron-test")
            payload_other = ultron_brain.ultron_events(fake_req, conv="conv-b")
            self.assertEqual(payload_other["coding_task"], {"state": "idle"})

        # While running, unauthenticated and cross-conv callers receive ONLY {"state": "busy"}.
        r_run = self.router.runner._reserve_slot(
            action="analyze", project_alias="ultron-test", owner_conv="conv-a"
        )
        assert isinstance(r_run, tuple)
        try:
            self.assertEqual(
                self.router.task_event_snapshot("conv-a", owner_verified=False),
                {"state": "busy"},
            )
            self.assertEqual(
                self.router.task_event_snapshot("conv-b", owner_verified=True),
                {"state": "busy"},
            )
            self.assertEqual(
                self.router.task_event_snapshot("conv-a", owner_verified=True).get("project"),
                "ultron-test",
            )
        finally:
            self.router.runner._finish(
                r_run[0], TaskResult(ok=False, state=TaskState.CANCELLED, summary="done")
            )

        # Starting a new task in conv-b clears conv-a's prior summary.
        r2 = self.router.runner._reserve_slot(
            action="explain", project_alias="second-brain", owner_conv="conv-b"
        )
        assert isinstance(r2, tuple)
        self.router.runner._finish(
            r2[0], TaskResult(ok=True, state=TaskState.COMPLETED, summary="b done")
        )
        self.assertNotIn("ultron-test", self.router.status("conv-a").summary)
        self.assertNotIn("second-brain", self.router.status("conv-a").summary)


class TestClarificationConfirmationAndHudEvents(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.proj = Path(self._tmp.name) / "UltronTest"
        self.proj2 = Path(self._tmp.name) / "UltronTestTwo"
        self._roots_patch = _filter_temp_roots(Path(self._tmp.name))
        self._roots_patch.start()
        self.proj.mkdir()
        self.proj2.mkdir()
        (self.proj / "app.py").write_text("x = 1\n", encoding="utf-8")
        self.cfg = CodingAgentConfig(
            projects=(
                ProjectEntry("ultron-test", str(self.proj)),
                ProjectEntry("ultron-test-two", str(self.proj2)),
            ),
            default_project="ultron-test",
            allow_level_2=True,
            allow_level_3=True,
        )
        self.router = CodingAgentRouter(self.cfg)
        self.router.enable_audit_log(False)
        coding_agent_tool.set_router_for_tests(self.router)
        ultron_brain._DRAFTS.clear()
        ultron_brain._CLARIFY.clear()

    def tearDown(self) -> None:
        ultron_brain._DRAFTS.clear()
        ultron_brain._CLARIFY.clear()
        coding_agent_tool.set_router_for_tests(None)
        self._roots_patch.stop()
        self._tmp.cleanup()

    def test_comma_compound_destructive_intent_rejected(self) -> None:
        self.assertIsNone(parse_voice_intent("explain app.py, delete it"))
        self.assertIsNone(parse_voice_intent("check app.py, edit it"))
        self.assertIsNone(parse_voice_intent("open my project, run rm -rf /"))

    def test_clarification_lifecycle_all_five_cases(self) -> None:
        now = 1000.0
        state = ClarificationState(
            conv="c1",
            action="explain",
            question="Which file?",
            expires_at=now + CLARIFICATION_TTL_S,
        )
        # 1. Valid answer -> resolved Level 1
        out, intent, _ = resolve_clarification_reply(state, "app.py", now=now + 5)
        self.assertEqual(out, "resolved")
        self.assertIsNotNone(intent)
        self.assertEqual(intent.action, "explain")
        self.assertEqual(intent.target_file, "app.py")

        # 2. Cancel -> cleared
        out, intent, msg = resolve_clarification_reply(state, "cancel", now=now + 5)
        self.assertEqual(out, "cancelled")
        self.assertIsNone(intent)
        self.assertTrue(is_cancel_phrase("never mind"))

        # 3. New recognized command -> supersedes old clarification
        out, intent, _ = resolve_clarification_reply(
            state, "show the task status", now=now + 5
        )
        self.assertEqual(out, "new_intent")
        self.assertIsNotNone(intent)
        self.assertEqual(intent.action, "status")

        # 4. Unsafe / Level 2-3 / secret reply -> refused & cleared
        for bad in ("edit app.py", "run pytest", ".env", "app.py; whoami", "don't check app.py"):
            out, intent, _ = resolve_clarification_reply(state, bad, now=now + 5)
            self.assertEqual(out, "unsafe", bad)
            self.assertIsNone(intent)

        # 4b. Unrelated reply -> cleared and falls through
        out, intent, _ = resolve_clarification_reply(
            state, "what is the weather today", now=now + 5
        )
        self.assertEqual(out, "unrelated")
        self.assertIsNone(intent)

        # 5. Expired -> cleared and asks user to repeat
        out, intent, msg = resolve_clarification_reply(
            state, "app.py", now=now + CLARIFICATION_TTL_S + 1
        )
        self.assertEqual(out, "expired")
        self.assertIsNone(intent)
        self.assertIn("expired", msg.lower())

        # Level 2/3 actions cannot even construct ClarificationState.
        for bad_act in ("edit", "run_command", "delete_file"):
            with self.assertRaises(ValueError):
                ClarificationState(
                    conv="c1", action=bad_act, question="?", expires_at=now + 10
                )

    def test_ambiguous_project_reply_seeds_clarification_in_brain(self) -> None:
        p_alpha = Path(self._tmp.name) / "DemoAlpha"
        p_beta = Path(self._tmp.name) / "DemoBeta"
        p_alpha.mkdir()
        p_beta.mkdir()
        amb_router = CodingAgentRouter(
            CodingAgentConfig(
                projects=(
                    ProjectEntry("demo-alpha", str(p_alpha)),
                    ProjectEntry("demo-beta", str(p_beta)),
                ),
                default_project=None,
            )
        )
        amb_router.enable_audit_log(False)
        coding_agent_tool.set_router_for_tests(amb_router)
        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ):
            items = list(
                ultron_brain.reply_events(
                    "conv-amb", [{"role": "user", "content": "open project demo"}]
                )
            )
        joined = " ".join(x for x in items if isinstance(x, str))
        self.assertIn("ambiguous", joined.lower())
        self.assertIn("conv-amb", ultron_brain._CLARIFY)
        self.assertEqual(ultron_brain._CLARIFY["conv-amb"].action, "open_project")

    def test_ambiguous_affirmatives_never_approve_and_revoke_draft(self) -> None:
        for phrase in (
            "yes maybe",
            "yeah if you want",
            "ok wait",
            "yes, actually no",
            "sure, don't edit it",
            "yes a",
        ):
            with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
                ultron_brain, "log_action"
            ), mock.patch.object(self.router.runner, "run_task") as mock_run:
                ultron_brain._run_tool_raw(
                    "conv-aff",
                    "coding_agent",
                    {
                        "action": "edit",
                        "project": "ultron-test",
                        "prompt": "Update app.py",
                        "target_file": "app.py",
                    },
                )
                draft = ultron_brain._DRAFTS.pop("conv-aff")
                res = ultron_brain._approved("conv-aff", draft, phrase)
                self.assertIsNone(res, repr(phrase))
                self.assertEqual(self.router.approvals.pending_count(), 0, repr(phrase))
                mock_run.assert_not_called()

    def test_status_query_preserves_pending_draft(self) -> None:
        self.assertTrue(is_status_query("show the task status"))
        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ):
            ultron_brain._run_tool_raw(
                "conv-st",
                "coding_agent",
                {
                    "action": "edit",
                    "project": "ultron-test",
                    "prompt": "Update app.py",
                    "target_file": "app.py",
                },
            )
            self.assertIn("conv-st", ultron_brain._DRAFTS)
            items = list(
                ultron_brain.reply_events(
                    "conv-st", [{"role": "user", "content": "show the task status"}]
                )
            )
            joined = " ".join(x for x in items if isinstance(x, str))
            self.assertIn("no coding task", joined.lower())
            self.assertIn("still waiting", joined.lower())
            # Draft and underlying approval MUST remain intact!
            self.assertIn("conv-st", ultron_brain._DRAFTS)
            self.assertEqual(self.router.approvals.pending_count(), 1)

    def test_reply_events_emits_start_only_on_acceptance_and_never_premature_end(self) -> None:
        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ), mock.patch.object(
            self.router,
            "_prepare_read_only",
            return_value=([sys.executable, "-c", "import time; time.sleep(0.5)"], "ultron-test", self.proj),
        ):
            items = list(
                ultron_brain.reply_events(
                    "conv-hud", [{"role": "user", "content": "check app.py"}]
                )
            )
        events = [x for x in items if isinstance(x, dict)]
        texts = [x for x in items if isinstance(x, str)]
        self.assertEqual(
            events, [{"type": "tool", "name": "coding_agent", "phase": "start"}]
        )
        self.assertTrue(any("started explain" in t.lower() for t in texts))

        # A second overlapping request MUST NOT emit tool/start.
        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ), mock.patch.object(
            self.router,
            "_prepare_read_only",
            return_value=([sys.executable, "-c", "import time; time.sleep(0.5)"], "ultron-test", self.proj),
        ):
            items2 = list(
                ultron_brain.reply_events(
                    "conv-hud", [{"role": "user", "content": "analyze my project"}]
                )
            )
        events2 = [x for x in items2 if isinstance(x, dict)]
        self.assertEqual(events2, [])

        deadline = time.monotonic() + 5.0
        while self.router.runner.is_running() and time.monotonic() < deadline:
            time.sleep(0.05)


class TestPhase521Hardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.proj = Path(self._tmp.name) / "UltronTest"
        self._roots_patch = _filter_temp_roots(Path(self._tmp.name))
        self._roots_patch.start()
        self.proj.mkdir()
        (self.proj / "app.py").write_text("x = 1\n", encoding="utf-8")
        self.router = CodingAgentRouter(
            CodingAgentConfig(
                projects=(ProjectEntry("ultron-test", str(self.proj)),),
                default_project="ultron-test",
                allow_level_2=True,
                allow_level_3=True,
            )
        )
        self.router.enable_audit_log(False)
        coding_agent_tool.set_router_for_tests(self.router)
        ultron_brain._DRAFTS.clear()
        ultron_brain._CLARIFY.clear()

    def tearDown(self) -> None:
        ultron_brain._DRAFTS.clear()
        ultron_brain._CLARIFY.clear()
        coding_agent_tool.set_router_for_tests(None)
        self._roots_patch.stop()
        self._tmp.cleanup()

    def test_terminate_process_tree_polls_job_and_handles_edge_cases(self) -> None:
        # 1. Parent still running, ActiveProcesses drains [2, 1, 0] asynchronously.
        proc1 = mock.MagicMock()
        proc1.poll.side_effect = [None, 1, 1]
        job1 = mock.MagicMock()
        job1.active_processes.side_effect = [2, 1, 0]
        self.assertTrue(terminate_process_tree(proc1, job=job1))
        job1.terminate.assert_called_once_with(1)
        self.assertEqual(job1.active_processes.call_count, 3)

        # 2. Parent already exited while 2 descendants linger -> invokes job.terminate(1).
        proc2 = mock.MagicMock()
        proc2.poll.return_value = 0
        job2 = mock.MagicMock()
        job2.active_processes.side_effect = [2, 1, 0]
        self.assertTrue(terminate_process_tree(proc2, job=job2))
        job2.terminate.assert_called_once_with(1)

        # 3. Unavailable Job state (None) MUST return False (never confirmed=True).
        proc3 = mock.MagicMock()
        proc3.poll.return_value = 0
        job3 = mock.MagicMock()
        job3.active_processes.return_value = None
        self.assertFalse(terminate_process_tree(proc3, job=job3))

        # 4. Parent exited while Job state never drains -> returns False after polling.
        proc4 = mock.MagicMock()
        proc4.poll.return_value = 0
        job4 = mock.MagicMock()
        job4.active_processes.return_value = 1
        with mock.patch(
            "ultron.coding_agent.runner.time.monotonic", side_effect=[0.0, 0.5, 2.5]
        ):
            self.assertFalse(terminate_process_tree(proc4, job=job4))
        job4.terminate.assert_called_once_with(1)

    def test_multi_sentence_destructive_intents_rejected(self) -> None:
        for bad in (
            "explain app.py. Delete everything",
            "explain app.py.DELETE everything",
            "explain app.py!delete everything",
            "explain app.py?run pytest",
            "explain app.py. Please run pytest",
            "check app.py. Edit main.py",
            "open my project. Delete app.py",
            "analyze my project. Remove temp files",
            "suggest improvements. Install requests",
            "explain app.py. Drop the database",
            "explain app.py. Shutdown PC",
            "explain app.py. Reboot now",
            "explain app.py. Move app.py to temp",
        ):
            self.assertIsNone(parse_voice_intent(bad), repr(bad))

        # Legitimate single-sentence read-only requests remain intact.
        self.assertEqual(parse_voice_intent("explain app.py").action, "explain")
        self.assertEqual(parse_voice_intent("check src/app.py").action, "explain")
        self.assertEqual(
            parse_voice_intent("investigate the delete button bug").action,
            "investigate",
        )
        self.assertEqual(
            parse_voice_intent("open my ultron-test project and explain its architecture").action,
            "analyze",
        )

    def test_clarification_rejects_unsafe_paths_and_preserves_ultron_alias(self) -> None:
        exp_state = ClarificationState(
            conv="c1", action="explain", question="Which file?", expires_at=2000.0
        )
        for bad in (
            "../secret.py",
            "  ../secret.py  ",
            "src/../../secret.py",
            "/etc/passwd",
            r"\windows\system32\config",
            r"C:\Windows\win.ini",
            "C:app.py",
            "app.py:stream",
            r"\\server\share\app.py",
            ".env",
            "src/.env.local",
        ):
            out, intent, _ = resolve_clarification_reply(exp_state, bad, now=1000.0)
            self.assertEqual(out, "unsafe", repr(bad))
            self.assertIsNone(intent)

        # Valid project alias starting with "ultron-" MUST stay intact.
        open_state = ClarificationState(
            conv="c1", action="open_project", question="Which project?", expires_at=2000.0
        )
        for phrase in ("ultron-test", "hey ultron, ultron-test", "Ultron, ultron-test."):
            out, intent, _ = resolve_clarification_reply(open_state, phrase, now=1000.0)
            self.assertEqual(out, "resolved", repr(phrase))
            self.assertIsNotNone(intent)
            self.assertEqual(intent.project, "ultron-test", repr(phrase))

        # Investigate clarification rejects ADS syntax while preserving natural-language colons.
        inv_state = ClarificationState(
            conv="c1", action="investigate", question="Which bug?", expires_at=2000.0
        )
        for bad_inv in ("app.py:stream", "src/app.py::$DATA", "  ../secret.py  "):
            out, intent, _ = resolve_clarification_reply(inv_state, bad_inv, now=1000.0)
            self.assertEqual(out, "unsafe", repr(bad_inv))
            self.assertIsNone(intent)
        out_ok, intent_ok, _ = resolve_clarification_reply(
            inv_state, "error: timeout on login", now=1000.0
        )
        self.assertEqual(out_ok, "resolved")
        self.assertIsNotNone(intent_ok)
        self.assertEqual(intent_ok.action, "investigate")

    @unittest.skipUnless(os.name == "nt", "Windows uncontained fallback test")
    def test_terminate_process_tree_exited_without_job_returns_false_on_windows(self) -> None:
        proc = mock.MagicMock()
        proc.poll.return_value = 0
        self.assertFalse(terminate_process_tree(proc, job=None))

    def test_empty_conv_async_rejected_and_unowned_task_stop_blocked(self) -> None:
        t1 = coding_agent_tool.current_conv.set("")
        t2 = coding_agent_tool.current_async.set(True)
        t3 = coding_agent_tool.last_task_accepted.set(True)
        try:
            with mock.patch.object(self.router, "start_read_only_async") as mock_start:
                out = coding_agent_tool.run("coding_agent", {"action": "analyze"})
            self.assertIn("explicitly bound conversation", str(out).lower())
            self.assertFalse(coding_agent_tool.last_task_accepted.get())
            mock_start.assert_not_called()
        finally:
            coding_agent_tool.last_task_accepted.reset(t3)
            coding_agent_tool.current_async.reset(t2)
            coding_agent_tool.current_conv.reset(t1)

        # Task with missing owner metadata cannot be stopped by a specific conversation.
        runner = TaskRunner()
        r = runner._reserve_slot(
            action="analyze", project_alias="ultron-test", owner_conv=""
        )
        assert isinstance(r, tuple)
        try:
            stop_b = runner.stop(requesting_conv="conv-b")
            self.assertFalse(stop_b.stopped)
            self.assertIn("another conversation", stop_b.message.lower())
            self.assertTrue(runner.is_running())
        finally:
            runner._finish(r[0], TaskResult(ok=False, state=TaskState.CANCELLED, summary="done"))

    def test_llm_tool_stop_clears_pending_draft_and_approval(self) -> None:
        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ):
            ultron_brain._run_tool_raw(
                "conv-llm",
                "coding_agent",
                {
                    "action": "edit",
                    "project": "ultron-test",
                    "prompt": "Update app.py",
                    "target_file": "app.py",
                },
            )
            ultron_brain._CLARIFY["conv-llm"] = ClarificationState(
                conv="conv-llm",
                action="explain",
                question="Which file?",
                expires_at=time.time() + 60,
            )
            self.assertIn("conv-llm", ultron_brain._DRAFTS)
            self.assertEqual(self.router.approvals.pending_count(), 1)
            self.assertIn("conv-llm", ultron_brain._CLARIFY)

            ultron_brain._run_tool_raw("conv-llm", "coding_agent", {"action": "stop"})
            self.assertNotIn("conv-llm", ultron_brain._DRAFTS)
            self.assertEqual(self.router.approvals.pending_count(), 0)
            self.assertNotIn("conv-llm", ultron_brain._CLARIFY)

    def test_stale_on_complete_callback_suppressed_when_superseded(self) -> None:
        runner = TaskRunner()
        completed_calls: list[str] = []

        def fake_exec(**kwargs):
            # Simulate a newer task reserving gen=2 before gen=1's callback runs.
            with runner._state_lock:
                runner._generation = 2
            return TaskResult(
                ok=True,
                state=TaskState.COMPLETED,
                summary="stale ok",
                session_id="stale-sid",
                task_id=kwargs["tid"],
            )

        with mock.patch.object(runner, "_execute_reserved", side_effect=fake_exec):
            accepted, _ = runner.start_background(
                _sleep_script_argv(1.0),
                self.proj,
                action="analyze",
                project_alias="ultron-test",
                timeout_s=5,
                owner_conv="conv-a",
                on_complete=lambda res: completed_calls.append(res.session_id or ""),
            )
            self.assertTrue(accepted)
            deadline = time.monotonic() + 3.0
            while runner._generation == 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(0.1)
        self.assertEqual(completed_calls, [])


if __name__ == "__main__":
    unittest.main()
