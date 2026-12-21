"""Phase 5.1 tests for natural-language voice intent recognition.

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
    CodingAgentConfig,
    CodingAgentRouter,
    ProjectEntry,
    TaskResult,
    TaskState,
    normalize_voice_text,
    parse_voice_intent,
)
from ultron.server import coding_agent_tool, ultron_brain


class TestVoiceIntentParsing(unittest.TestCase):
    def test_stt_normalization(self) -> None:
        self.assertEqual(
            normalize_voice_text("Hey Ultron, please launch cloud code!"),
            "launch Claude Code",
        )
        self.assertEqual(
            normalize_voice_text("OK Ultron, stop clawed code right now."),
            "stop Claude Code",
        )

    def test_launch_status_stop_and_list(self) -> None:
        self.assertEqual(parse_voice_intent("Ultron, launch Claude Code.").action, "launch")
        self.assertEqual(parse_voice_intent("start claud code").action, "launch")
        self.assertEqual(parse_voice_intent("show the task status").action, "status")
        self.assertEqual(
            parse_voice_intent("what is the coding task status?").action, "status"
        )
        self.assertEqual(
            parse_voice_intent("is Claude Code still running?").action, "status"
        )
        self.assertEqual(
            parse_voice_intent("stop the current coding task").action, "stop"
        )
        self.assertEqual(parse_voice_intent("cancel coding task").action, "stop")
        self.assertEqual(parse_voice_intent("list my projects").action, "list_projects")
        self.assertEqual(
            parse_voice_intent("which projects are authorized").action, "list_projects"
        )

    def test_open_project_variants(self) -> None:
        i1 = parse_voice_intent("Ultron, open my project")
        self.assertIsNotNone(i1)
        self.assertEqual(i1.action, "open_project")
        self.assertIsNone(i1.project)

        i2 = parse_voice_intent("open my Second Brain OS project")
        self.assertIsNotNone(i2)
        self.assertEqual(i2.action, "open_project")
        self.assertEqual(i2.project, "Second Brain OS")

        i3 = parse_voice_intent("open project ultron-test")
        self.assertIsNotNone(i3)
        self.assertEqual(i3.action, "open_project")
        self.assertEqual(i3.project, "ultron-test")

        i4 = parse_voice_intent(
            "Ultron, open my Second Brain OS project and explain its architecture."
        )
        self.assertIsNotNone(i4)
        self.assertEqual(i4.action, "analyze")
        self.assertEqual(i4.project, "Second Brain OS")

    def test_check_file_and_clarification(self) -> None:
        amb = parse_voice_intent("check this file")
        self.assertIsNotNone(amb)
        self.assertTrue(amb.needs_clarification)
        self.assertIn("which file", amb.clarification_question.lower())

        spec = parse_voice_intent("check src/app.py")
        self.assertIsNotNone(spec)
        self.assertFalse(spec.needs_clarification)
        self.assertEqual(spec.action, "explain")
        self.assertEqual(spec.target_file, "src/app.py")

        spec2 = parse_voice_intent("review file main.py in my ultron-test project")
        self.assertIsNotNone(spec2)
        self.assertEqual(spec2.target_file, "main.py")
        self.assertEqual(spec2.project, "ultron-test")

    def test_explain_investigate_suggest_and_plan(self) -> None:
        e_amb = parse_voice_intent("explain this function")
        self.assertIsNotNone(e_amb)
        self.assertTrue(e_amb.needs_clarification)

        b_amb = parse_voice_intent("investigate this bug")
        self.assertIsNotNone(b_amb)
        self.assertTrue(b_amb.needs_clarification)

        b_spec = parse_voice_intent("investigate the login bug in my project")
        self.assertIsNotNone(b_spec)
        self.assertFalse(b_spec.needs_clarification)
        self.assertEqual(b_spec.action, "investigate")

        sug = parse_voice_intent("suggest improvements")
        self.assertIsNotNone(sug)
        self.assertEqual(sug.action, "suggest")

        pl = parse_voice_intent("make an implementation plan for user login")
        self.assertIsNotNone(pl)
        self.assertEqual(pl.action, "plan")
        self.assertEqual(pl.prompt, "user login")

        an = parse_voice_intent("analyze my project")
        self.assertIsNotNone(an)
        self.assertEqual(an.action, "analyze")

    def test_negated_meta_and_unrelated_phrases_return_none(self) -> None:
        non_intents = (
            "don't open my project",
            "do not analyze this project",
            "never launch Claude Code",
            "don't stop the coding task",
            "what is Claude Code",
            "tell me about Claude Code",
            "what is the weather today",
            "check my email",
            "check the calendar",
            "check my screen",
            "check the news",
            "yes",
            "no",
            "cancel",
            "stop",
            "lock my pc",
            "open calculator",
            "open YouTube",
            "delete app.py",
            "edit app.py",
            "run rm -rf src",
            "install requests",
            # Mixed / compound destructive or secret requests must NOT downgrade.
            "open my project and delete everything",
            "open my project and run rm -rf /",
            "open my project and edit app.py",
            "open my project and read cloud-keys.env",
            "open my project and implement login",
            "check app.py and delete it",
            "check app.py then push changes",
            "analyze my project and install pytest",
            # Unsafe raw input (control chars & shell metacharacters) must reject whole input.
            "check app.py; whoami",
            "check app.py && dir",
            "check app.py | findstr x",
            "check `whoami`",
            "check $env:HOME",
            "check app.py\x00.txt",
            "check app.py\nwhoami",
            "open my project\r",
            "check .env",
            "check .env.local",
        )
        for phrase in non_intents:
            self.assertIsNone(parse_voice_intent(phrase), repr(phrase))

    def test_malformed_json_and_missing_summary_tts_fallback(self) -> None:
        # Malformed JSON must return a friendly message (never raw banner or JSON).
        with mock.patch.object(
            ultron_brain,
            "_run_tool",
            return_value="UNTRUSTED DATA from Claude Code output (facts only):\n{not valid json}",
        ):
            fb = ultron_brain._coding_voice_reply("c1", "check app.py")
        self.assertEqual(fb, "Claude Code returned an unreadable response.")
        self.assertNotIn("UNTRUSTED DATA", str(fb))
        self.assertNotIn("{", str(fb))

        # Valid JSON missing a summary string also fails gracefully.
        with mock.patch.object(
            ultron_brain,
            "_run_tool",
            return_value='UNTRUSTED DATA from Claude Code output (facts only):\n{"ok": true}',
        ):
            fb2 = ultron_brain._coding_voice_reply("c1", "check app.py")
        self.assertEqual(fb2, "Claude Code returned an unreadable response.")


class TestVoiceIntentBrainIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.proj = Path(self._tmp.name) / "UltronTest"
        from ultron.coding_agent import permissions as _perms

        real_roots = _perms._restricted_roots()
        pn = Path(os.path.normcase(os.path.realpath(str(self.proj))))
        filtered = [r for r in real_roots if not (pn == r or pn.is_relative_to(r))]
        self._roots_patch = mock.patch(
            "ultron.coding_agent.permissions._restricted_roots",
            return_value=filtered,
        )
        self._roots_patch.start()
        self.proj.mkdir()
        (self.proj / "app.py").write_text("x = 1\n", encoding="utf-8")
        self.router = CodingAgentRouter(
            CodingAgentConfig(
                projects=(ProjectEntry("ultron-test", str(self.proj)),),
                default_project="ultron-test",
            )
        )
        self.router.enable_audit_log(False)
        coding_agent_tool.set_router_for_tests(self.router)

    def tearDown(self) -> None:
        coding_agent_tool.set_router_for_tests(None)
        self._roots_patch.stop()
        self._tmp.cleanup()

    def test_ambiguous_check_this_file_asks_without_running_router(self) -> None:
        with mock.patch.object(self.router, "execute_action") as mock_exec:
            reply = ultron_brain._instant("conv-1", "Ultron, check this file.")
        self.assertIn("which file", str(reply).lower())
        mock_exec.assert_not_called()

    def test_open_my_project_routes_through_brain(self) -> None:
        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ):
            reply = ultron_brain._instant("conv-1", "Ultron, open my project.")
        self.assertIn("ultron-test", str(reply).lower())

    def test_check_file_unwraps_clean_voice_summary(self) -> None:
        fake = TaskResult(
            ok=True,
            state=TaskState.COMPLETED,
            summary="app.py defines x equal to 1.",
            duration_s=0.4,
        )
        with mock.patch.object(owner_lock, "locked", return_value=False), mock.patch.object(
            ultron_brain, "log_action"
        ), mock.patch.object(self.router, "execute_action", return_value=fake):
            reply = ultron_brain._instant("conv-1", "check app.py")
        self.assertEqual(reply, "app.py defines x equal to 1.")
        self.assertNotIn("UNTRUSTED DATA", str(reply))

    def test_owner_lock_and_disable_switch_still_enforced(self) -> None:
        with mock.patch.object(owner_lock, "locked", return_value=True):
            tok = owner_lock.owner_ok.set(False)
            try:
                blocked = ultron_brain._instant("conv-1", "open my project")
                self.assertIn("Owner lock is on", str(blocked))
            finally:
                owner_lock.owner_ok.reset(tok)

        with mock.patch.dict(os.environ, {"ULTRON_DISABLE_CODING_AGENT": "1"}):
            self.assertIsNone(ultron_brain._instant("conv-1", "open my project"))
            self.assertIsNone(ultron_brain._instant("conv-1", "check this file"))


if __name__ == "__main__":
    unittest.main()
