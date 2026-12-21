"""Deterministic voice-intent recognition for OpenUltron's Claude Code agent.

Converts natural-language speech transcripts (e.g. ``"open my project"``,
``"check this file"``, ``"investigate the login bug in my project"``) into a
structured :class:`VoiceIntent` — or ``None`` when the phrase is unrelated,
negated, or should go to normal OpenUltron chat.

Safety design:
- Pure and side-effect-free: never executes commands, never modifies files, and
  never creates or approves Level 2/3 requests.
- Rejects negated phrases (``"don't open my project"``, ``"do not analyze"``).
- Rejects meta-questions (``"what is Claude Code"``, ``"tell me about ..."``).
- Asks for clarification when a demonstrative target (``"this file"``,
  ``"this function"``, ``"this bug"``) is ambiguous instead of guessing.
- Leaves all authorization, path containment, Owner Lock, and permission checks
  to ``CodingAgentRouter`` and ``ultron_brain._run_tool_raw()``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Common Whisper / browser STT mishearings of "Claude Code".
_STT_CLAUDE = re.compile(r"\b(?:claud|cloud|clawed|clod|clode)\s+code\b", re.I)

# Leading/trailing wake-word & politeness filler.
_LEAD_FILLER = re.compile(
    r"^\W*(?:(?:hey|ok|okay|hi)\s+)?(?:ultron\W+)?(?:please\s+|can you\s+|could you\s+|would you\s+)?",
    re.I,
)
_TRAIL_FILLER = re.compile(r"[\s.?!,]+(?:please|ultron|sir|for me|right now|now)?[\s.?!,]*$", re.I)

# Explicit negation before an action verb prevents accidental triggering.
_NEGATED = re.compile(
    r"^\s*(?:don'?t|do not|never|stop trying to|please don'?t|no don'?t)\b",
    re.I,
)

# Informational questions about Claude Code / concepts belong to normal chat.
_META_QUESTION = re.compile(
    r"^\s*(?:what|who|why|when|where|tell me about|explain what|define)\b",
    re.I,
)

_SENTENCE_SPLIT = re.compile(
    r"[?!]+(?:\s+|$|(?=[A-Za-z]))|\.(?:\s+|$)|(?<=[A-Za-z0-9])\.(?=[A-Z](?:[a-z]{1,}|[A-Z]{2,}))"
)
_TRAVERSAL_OR_ABS_PATH = re.compile(
    r"(?:^|[\\/])\.\.(?:[\\/]|$)|^\s*[\\/]|(?:^|[\s'\"])[A-Za-z]:[\\/]?|\\\\"
)
_INVESTIGATE_ADS = re.compile(r"[A-Za-z0-9_.-]:[A-Za-z0-9_$:]")
_WAKE_PREFIX_ONLY = re.compile(
    r"^\s*(?:(?:hey|ok|okay|hi)\s+)?ultron[\s,!]+",
    re.I,
)


def _has_disallowed_extra_sentence(text: str) -> bool:
    """Return True if any sentence after the first contains a destructive/L2/L3 verb."""
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text.strip()) if p.strip()]
    if len(parts) <= 1:
        return False
    return any(_DISALLOWED_CLAUSE_VERBS.search(part) for part in parts[1:])


def _clean_clarification_project(text: str) -> str | None:
    """Strip wake-word/polite filler without mangling aliases like ``ultron-test``."""
    raw = text.strip().strip(".?!,")
    raw = _WAKE_PREFIX_ONLY.sub("", raw, count=1).strip()
    raw = re.sub(
        r"^(?:please|open|use|the|my)\s+|[\s,]+(?:project|please|sir|ultron)$",
        "",
        raw,
        flags=re.I,
    ).strip()
    if not raw:
        return None
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.-]*", raw):
        return raw
    return _clean_project_name(normalize_voice_text(text))


# Recognizable source file token (e.g. "app.py", "src/main.ts", "tests\a.py").
_FILE_TOKEN = re.compile(
    r"(?:[A-Za-z0-9_.-]+[\\/])*[A-Za-z0-9_.-]+\.(?:py|js|mjs|ts|tsx|jsx|json|toml|yaml|yml|md|rs|go|java|cs|cpp|c|h|html|css|sh|cmd|ps1|sql|txt)\b",
    re.I,
)

# Unsafe raw voice input (checked BEFORE normalization so no prefix is parsed).
_UNSAFE_RAW_INPUT = re.compile(r"[;&|`$<>]")

# Protected credential filenames that must never pass through voice routing.
_PROTECTED_SECRET_REF = re.compile(
    r"(?:cloud-keys\.env|owner\.key|\.omniroute|\.ssh|id_rsa|id_ed25519|\.env(?:\.[A-Za-z0-9_-]+)?)\b",
    re.I,
)

# Destructive or Level 2/3 action verbs after "and"/"then" or at the start of a
# compound clause must NOT be downgraded into read-only analyze/explain intents.
_DISALLOWED_CLAUSE_VERBS = re.compile(
    r"\b(?:delete|remove|rm|erase|edit|modify|update|overwrite|create|write|"
    r"refactor|run|exec|execute|install|uninstall|push|reset|clean|commit|"
    r"implement|patch|migrate|deploy|sudo|runas|chmod|chown|kill|"
    r"drop|shutdown|reboot|move)\b",
    re.I,
)
_DISALLOWED_COMPOUND_CLAUSE = re.compile(
    r"(?:\b(?:and|then)\b|,)[^.?!]*\b(?:delete|remove|rm|erase|edit|modify|update|"
    r"overwrite|create|write|refactor|run|exec|execute|install|uninstall|"
    r"push|reset|clean|commit|implement|patch|migrate|deploy|sudo|runas|"
    r"chmod|chown|kill|drop|shutdown|reboot|move)\b",
    re.I,
)

# Explicit coding-domain non-project nouns to avoid hijacking "check my email", etc.
_NON_CODING_CHECK = re.compile(
    r"\b(email|mail|inbox|gmail|weather|calendar|meeting|reminders?|clipboard|screen|news|battery|volume|brightness|time|date|timer|alarm)\b",
    re.I,
)

_TRAILING_CODE_CLAUSE = re.compile(
    r"\s+(?:and|to)\s+(?:explain|analyze|analyse|review|check|describe|summarize|summarise)\b.*$",
    re.I,
)
_IN_MY_PROJECT = re.compile(r"\s+in\s+(?:my|the)\s+(?:(?P<proj>.+?)\s+)?project$", re.I)
_TRAILING_PROJECT_WORDS = re.compile(r"^(?:my|the)\s+|\s+project$", re.I)


@dataclass(frozen=True)
class VoiceIntent:
    """Structured coding-agent intent recognized from a voice transcript."""

    action: str
    project: str | None = None
    prompt: str = ""
    target_file: str | None = None
    needs_clarification: bool = False
    clarification_question: str = ""

    def to_tool_args(self) -> dict[str, Any]:
        """Convert this intent into ``coding_agent`` tool arguments."""
        args: dict[str, Any] = {"action": self.action}
        if self.project:
            args["project"] = self.project
        if self.prompt:
            args["prompt"] = self.prompt
        if self.target_file:
            args["target_file"] = self.target_file
        return args


def normalize_voice_text(text: str) -> str:
    """Strip wake-word/politeness filler and normalize common STT mishearings."""
    cleaned = _STT_CLAUDE.sub("Claude Code", (text or "").strip())
    cleaned = _LEAD_FILLER.sub("", cleaned)
    cleaned = _TRAIL_FILLER.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _clean_project_name(raw: str) -> str | None:
    name = _TRAILING_PROJECT_WORDS.sub("", raw.strip()).strip(" .,'\"")
    if not name or name.lower() in ("my", "the", "this", "that", "current", "active", "a"):
        return None
    return name


def _extract_file_token(text: str) -> str | None:
    m = _FILE_TOKEN.search(text)
    if not m:
        return None
    return m.group(0).strip()


def _parse_open_project(text: str) -> VoiceIntent | None:
    # Split optional follow-up clause after "project" so "switch to my project"
    # keeps working and "and explain its architecture" is never swallowed.
    split_m = re.match(
        r"^(?P<head>.+?\bproject(?:\s+(?!and\b|to\b)[A-Za-z0-9_.-]+)?)\s+(?:and|to)\s+(?P<tail>.+)$",
        text,
        re.I,
    )
    head = split_m.group("head").strip() if split_m else text
    tail = split_m.group("tail").strip() if split_m else ""

    m = re.fullmatch(
        r"(?:open|switch to|load)(?:\s+(?:my|the))?\s+(?:(?P<before>[A-Za-z0-9][A-Za-z0-9 _.-]{0,60}?)\s+)?project(?:\s+(?P<after>[A-Za-z0-9][A-Za-z0-9 _.-]{0,60}?))?",
        head,
        re.I,
    )
    if not m:
        return None

    raw_name = (m.group("before") or m.group("after") or "").strip()
    # Guard against "open my project" combined with unrelated, secret, or L2/L3 requests.
    if tail and (
        _NON_CODING_CHECK.search(tail)
        or _PROTECTED_SECRET_REF.search(tail)
        or _DISALLOWED_CLAUSE_VERBS.search(tail)
    ):
        return None

    project = _clean_project_name(raw_name) if raw_name else None
    if tail:
        if re.search(
            r"\b(?:architecture|structure|overview|analyze|analyse|review|explain)\b",
            tail,
            re.I,
        ):
            return VoiceIntent(action="analyze", project=project, prompt=tail)
        if re.search(r"\b(?:bug|issue|error|crash|investigate|debug)\b", tail, re.I):
            return VoiceIntent(action="investigate", project=project, prompt=tail)
        return VoiceIntent(action="analyze", project=project, prompt=tail)

    return VoiceIntent(action="open_project", project=project)


def parse_voice_intent(text: str) -> VoiceIntent | None:
    """Parse a user voice transcript into a safe :class:`VoiceIntent` or ``None``.

    Returns ``None`` for unrelated utterances, negated commands, meta-questions,
    or Level 2/3 modification/shell requests (which must never auto-execute from
    a fast-path voice intent).
    """
    if not isinstance(text, str) or not text:
        return None
    # Reject control/NUL chars and shell metacharacters on RAW input so no safe
    # prefix (e.g. "check app.py; whoami") is partially parsed.
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return None
    if _UNSAFE_RAW_INPUT.search(text):
        return None

    norm = normalize_voice_text(text)
    if not norm:
        return None

    # Never trigger on negated commands, secret refs, or mixed destructive compounds.
    if _NEGATED.search(norm):
        return None
    if _PROTECTED_SECRET_REF.search(text) or _PROTECTED_SECRET_REF.search(norm):
        return None
    if _DISALLOWED_COMPOUND_CLAUSE.search(norm) or _has_disallowed_extra_sentence(text):
        return None
    if re.fullmatch(r"(?:yes|yeah|yep|yup|no|nope|nah|ok|okay|sure|cancel|stop)", norm, re.I):
        return None

    # 1. Status (allow "what is the coding task status" before meta-question guard)
    if re.fullmatch(
        r"(?:show|check|what(?:'?s| is)|get)(?:\s+(?:the|my))?(?:\s+current)?\s+(?:coding|claude code)\s+(?:agent\s+|task\s+)?status"
        r"|(?:show|check|what(?:'?s| is))(?:\s+(?:the|my))?(?:\s+current)?\s+task status"
        r"|coding\s+(?:agent\s+|task\s+)?status|claude code status"
        r"|is\s+(?:claude code|the coding task|the coding agent)\s+(?:still\s+)?running",
        norm,
        re.I,
    ):
        return VoiceIntent(action="status")

    # 2. Stop / cancel
    if re.fullmatch(
        r"(?:stop|cancel|abort|kill|halt)(?:\s+(?:the|my))?(?:\s+current)?\s+(?:coding(?:\s+agent)?\s+task|claude code(?:\s+task)?)",
        norm,
        re.I,
    ):
        return VoiceIntent(action="stop")

    # 3. Launch Claude Code
    if re.fullmatch(
        r"(?:launch|start|open|boot)(?:\s+the)?\s+claude code",
        norm,
        re.I,
    ):
        return VoiceIntent(action="launch")

    # Block informational questions after status/stop/launch checks.
    if _META_QUESTION.search(norm):
        return None

    # 4. List authorized projects
    if re.fullmatch(
        r"(?:list|show)(?:\s+my|\s+the)?(?:\s+(?:authorized|allowed|coding))?\s+projects"
        r"|which projects are (?:authorized|allowed)",
        norm,
        re.I,
    ):
        return VoiceIntent(action="list_projects")

    # 5. Open project (with optional follow-up read-only clause, e.g. "open my X project and explain its architecture")
    opened = _parse_open_project(norm)
    if opened is not None:
        return opened

    # 6. Check / inspect / review a file ("check this file", "check app.py", "review src/main.py")
    if re.fullmatch(
        r"(?:check|inspect|review|read|scan|look at)(?:\s+(?:this|that|the))?\s+(?:file|source file|code file|script|module)",
        norm,
        re.I,
    ):
        return VoiceIntent(
            action="explain",
            needs_clarification=True,
            clarification_question="Which file in your project would you like me to check?",
        )

    m_check = re.fullmatch(
        r"(?:check|inspect|review|scan|read)(?:\s+(?:the\s+)?file)?\s+(?P<rest>.+)",
        norm,
        re.I,
    )
    if m_check:
        rest = m_check.group("rest").strip()
        if _NON_CODING_CHECK.search(rest):
            return None
        file_tok = _extract_file_token(rest)
        if file_tok:
            proj_match = _IN_MY_PROJECT.search(rest)
            proj = _clean_project_name(proj_match.group("proj") or "") if proj_match else None
            return VoiceIntent(
                action="explain",
                project=proj,
                target_file=file_tok,
                prompt=f"Check and explain {file_tok} without modifying any files.",
            )

    # 7. Analyze project / architecture
    m_analyze = re.fullmatch(
        r"(?:analyze|analyse|review|summarize|summarise|inspect)(?:\s+(?:this|that|the|my))?(?:\s+(?P<proj>[A-Za-z0-9][A-Za-z0-9 _.-]{0,60}?))?\s+(?:project|codebase|repo|repository)(?P<tail>\s+.+)?",
        norm,
        re.I,
    )
    if m_analyze:
        proj = _clean_project_name(m_analyze.group("proj") or "")
        tail = (m_analyze.group("tail") or "").strip()
        return VoiceIntent(
            action="analyze",
            project=proj,
            prompt=tail or "Explain the project structure and architecture.",
        )

    # 8. Explain function / class / file
    if re.fullmatch(
        r"explain(?:\s+(?:this|that|the))?\s+(?:function|method|class|file|code|module|bug|error)",
        norm,
        re.I,
    ):
        return VoiceIntent(
            action="explain",
            needs_clarification=True,
            clarification_question="Which file, function, or class should I explain?",
        )

    m_explain = re.fullmatch(
        r"explain(?:\s+(?:the\s+)?(?:file|function|method|class|module))?\s+(?P<target>.+)",
        norm,
        re.I,
    )
    if m_explain:
        target = m_explain.group("target").strip()
        file_tok = _extract_file_token(target)
        proj_match = _IN_MY_PROJECT.search(target)
        proj = _clean_project_name(proj_match.group("proj") or "") if proj_match else None
        if file_tok or re.search(r"\b(?:function|method|class|module|architecture|codebase|repo)\b", norm, re.I):
            return VoiceIntent(
                action="explain" if file_tok else "analyze",
                project=proj,
                target_file=file_tok,
                prompt=norm,
            )

    # 9. Investigate bug / issue
    if re.fullmatch(
        r"(?:investigate|debug|diagnose|find)(?:\s+(?:this|that|the))?\s+(?:bug|issue|error|problem|crash)",
        norm,
        re.I,
    ):
        return VoiceIntent(
            action="investigate",
            needs_clarification=True,
            clarification_question="Which bug or error in your project should I investigate?",
        )

    m_bug = re.fullmatch(
        r"(?:investigate|debug|diagnose)\s+(?P<issue>.+)",
        norm,
        re.I,
    )
    if m_bug:
        issue = m_bug.group("issue").strip()
        proj_match = _IN_MY_PROJECT.search(issue)
        proj = _clean_project_name(proj_match.group("proj") or "") if proj_match else None
        file_tok = _extract_file_token(issue)
        return VoiceIntent(
            action="investigate",
            project=proj,
            target_file=file_tok,
            prompt=norm,
        )

    # 10. Suggest improvements
    if re.fullmatch(
        r"(?:suggest|recommend)(?:\s+some)?\s+improvements(?:\s+(?:for|to|in)\s+(?P<target>.+))?"
        r"|how can i improve(?:\s+(?:this|that|my|the))?(?:\s+(?P<proj>[A-Za-z0-9 _.-]{1,50}))?\s+(?:project|code|codebase)",
        norm,
        re.I,
    ):
        m_sug = re.search(
            r"(?:for|to|in)\s+(?P<target>.+)$", norm, re.I
        )
        target = m_sug.group("target").strip() if m_sug else ""
        file_tok = _extract_file_token(target) if target else None
        proj = (
            _clean_project_name(target)
            if target and not file_tok and "project" in target.lower()
            else None
        )
        return VoiceIntent(
            action="suggest",
            project=proj,
            target_file=file_tok,
            prompt=norm,
        )

    # 11. Read-only implementation plan
    m_plan = re.fullmatch(
        r"(?:make|create|write|generate)(?:\s+(?:an|a))?\s+(?:implementation\s+)?plan\s+(?:for|to)\s+(?P<goal>.+)"
        r"|plan\s+(?:how\s+to\s+|out\s+)(?P<goal2>.+)",
        norm,
        re.I,
    )
    if m_plan:
        goal = (m_plan.group("goal") or m_plan.group("goal2") or "").strip()
        if goal and not _NON_CODING_CHECK.search(goal):
            return VoiceIntent(action="plan", prompt=goal)

    return None


# -- Multi-turn Level 1 clarification state (strictly separate from approvals) --

CLARIFICATION_TTL_S = 60.0
CLARIFICATION_ACTIONS = frozenset({"explain", "investigate", "open_project"})

_CANCEL_PHRASE = re.compile(
    r"^\s*(?:no|nope|nah|cancel|stop|never ?mind|forget it|abort|nahi|mat|rehne do)"
    r"(?:\s+(?:please|ultron|sir|that|it))?\W*$",
    re.I,
)


@dataclass(frozen=True)
class ClarificationState:
    """In-memory pending clarification bound to one conversation (Level 1 only)."""

    conv: str
    action: str
    question: str
    expires_at: float
    project: str | None = None

    def __post_init__(self) -> None:
        if self.action not in CLARIFICATION_ACTIONS:
            raise ValueError(
                f"Clarification only supports Level 1 actions {sorted(CLARIFICATION_ACTIONS)}."
            )


def is_cancel_phrase(text: str) -> bool:
    """Return True if ``text`` is a clear cancellation/rejection utterance."""
    if not isinstance(text, str) or not text:
        return False
    return bool(_CANCEL_PHRASE.match(normalize_voice_text(text)))


def is_status_query(text: str) -> bool:
    """Return True if ``text`` is a read-only coding-agent status query."""
    intent = parse_voice_intent(text)
    return intent is not None and intent.action == "status"


def resolve_clarification_reply(
    pending: ClarificationState,
    text: str,
    *,
    now: float,
) -> tuple[str, VoiceIntent | None, str]:
    """Classify the user's reply to a pending Level 1 clarification prompt.

    Returns ``(outcome, intent, message)`` where ``outcome`` is one of:
    - ``"expired"``   : TTL passed; clear slot, ask user to repeat.
    - ``"cancelled"`` : user cancelled; clear slot, do nothing.
    - ``"new_intent"``: user gave a new recognized command; clear slot & run new intent.
    - ``"resolved"``  : valid Level 1 answer; clear slot & dispatch ``intent``.
    - ``"unsafe"``    : unsafe/secret/L2-L3 reply; clear slot & refuse clearly.
    - ``"unrelated"`` : unrelated reply; clear slot & fall through to normal chat.
    """
    if now > pending.expires_at:
        return (
            "expired",
            None,
            "Your previous question expired. Please repeat what you'd like me to check.",
        )

    if not isinstance(text, str) or not text.strip():
        return ("unrelated", None, "")

    # Unsafe raw input clears clarification immediately and refuses.
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text) or _UNSAFE_RAW_INPUT.search(text):
        return (
            "unsafe",
            None,
            "I cancelled that question because the input contained disallowed characters.",
        )

    # Reject traversal, absolute, drive-qualified, UNC, and ADS path syntax
    # on stripped raw input BEFORE normalization or filename extraction so
    # leading whitespace or unsafe prefixes are never stripped into safe names.
    raw = text.strip()
    if _TRAVERSAL_OR_ABS_PATH.search(raw):
        return (
            "unsafe",
            None,
            "I cancelled that question because the path is not allowed.",
        )
    if pending.action in ("explain", "open_project") and ":" in raw:
        return (
            "unsafe",
            None,
            "I cancelled that question because the path is not allowed.",
        )
    if pending.action == "investigate" and _INVESTIGATE_ADS.search(raw):
        return (
            "unsafe",
            None,
            "I cancelled that question because the path is not allowed.",
        )

    if is_cancel_phrase(text):
        return ("cancelled", None, "Okay, cancelled.")

    norm = normalize_voice_text(text)
    if not norm:
        return ("unrelated", None, "")

    if (
        _PROTECTED_SECRET_REF.search(text)
        or _PROTECTED_SECRET_REF.search(norm)
        or _NEGATED.search(norm)
    ):
        return (
            "unsafe",
            None,
            "I cancelled that question and won't access protected files or negated requests.",
        )

    # A brand-new recognized coding intent supersedes the old clarification cleanly.
    new_intent = parse_voice_intent(text)
    if new_intent is not None:
        return ("new_intent", new_intent, "")

    # Never allow a clarification answer to smuggle Level 2/3 actions.
    if _DISALLOWED_CLAUSE_VERBS.search(norm) or _DISALLOWED_COMPOUND_CLAUSE.search(norm):
        return (
            "unsafe",
            None,
            "I cancelled that question. File edits and commands cannot be triggered from a clarification reply.",
        )

    if _META_QUESTION.search(norm) or _NON_CODING_CHECK.search(norm):
        return ("unrelated", None, "")

    if pending.action == "explain":
        file_tok = _extract_file_token(norm)
        if file_tok:
            return (
                "resolved",
                VoiceIntent(
                    action="explain",
                    project=pending.project,
                    target_file=file_tok,
                    prompt=f"Check and explain {file_tok} without modifying any files.",
                ),
                "",
            )
        # Accept a short identifier name (e.g. "greet", "handle_login") for "explain this function".
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{1,60}", norm):
            return (
                "resolved",
                VoiceIntent(
                    action="explain",
                    project=pending.project,
                    prompt=f"Explain the function or symbol '{norm}' without modifying any files.",
                ),
                "",
            )
        return ("unrelated", None, "")

    if pending.action == "investigate":
        if 2 <= len(norm) <= 120 and len(norm.split()) <= 12:
            return (
                "resolved",
                VoiceIntent(
                    action="investigate",
                    project=pending.project,
                    target_file=_extract_file_token(norm),
                    prompt=f"Investigate this bug without modifying any files: {norm}",
                ),
                "",
            )
        return ("unrelated", None, "")

    if pending.action == "open_project":
        proj = _clean_clarification_project(text)
        if proj and len(proj) <= 64 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.-]*", proj):
            return ("resolved", VoiceIntent(action="open_project", project=proj), "")
        return ("unrelated", None, "")

    return ("unrelated", None, "")
