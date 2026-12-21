"""Configuration schema and loader for OpenUltron's Claude Code integration.

Uses safe in-memory defaults when ``~/.openjarvis/coding_agent.json`` does not
exist, so Phase 2 never modifies or creates user configuration files silently.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultron.core.paths import get_config_dir

CONFIG_FILE = get_config_dir() / "coding_agent.json"
DEFAULT_TEST_PROJECT = Path.home() / "Projects" / "UltronTest"
DEFAULT_CLAUDE_PATH = (
    Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude")
)


class ConfigError(ValueError):
    """Raised when coding agent configuration is invalid or unsafe."""


@dataclass(frozen=True)
class ProjectEntry:
    """An explicitly allowlisted project directory."""

    alias: str
    path: str

    def __post_init__(self) -> None:
        if not self.alias or not self.alias.strip():
            raise ConfigError("Project alias cannot be empty.")
        if not self.path or not self.path.strip():
            raise ConfigError(f"Project path for '{self.alias}' cannot be empty.")


@dataclass(frozen=True)
class CodingAgentConfig:
    """Validated runtime configuration for the coding agent package.

    Level 2 (file edits) and Level 3 (sensitive operations) are hard-locked to
    ``False`` in Phase 2 until explicit approval flows are implemented and
    verified in Phase 4.
    """

    claude_path: str = str(DEFAULT_CLAUDE_PATH)
    projects: tuple[ProjectEntry, ...] = (
        ProjectEntry(alias="ultron-test", path=str(DEFAULT_TEST_PROJECT)),
    )
    default_project: str = "ultron-test"
    timeout_s: int = 120
    max_budget_usd: float | None = 1.0
    max_output_chars: int = 24000
    allow_level_2: bool = False
    allow_level_3: bool = False

    def __post_init__(self) -> None:
        if not self.projects:
            raise ConfigError("At least one project must be in the allowlist.")
        seen: set[str] = set()
        for entry in self.projects:
            key = entry.alias.strip().lower()
            if key in seen:
                raise ConfigError(f"Duplicate project alias: '{entry.alias}'.")
            seen.add(key)
        if self.timeout_s < 10 or self.timeout_s > 600:
            raise ConfigError("timeout_s must be between 10 and 600 seconds.")
        if self.max_budget_usd is not None and (
            self.max_budget_usd <= 0 or self.max_budget_usd > 50
        ):
            raise ConfigError("max_budget_usd must be > 0 and <= 50 when set.")
        if self.max_output_chars < 500 or self.max_output_chars > 200000:
            raise ConfigError("max_output_chars must be between 500 and 200000.")
        if self.allow_level_2:
            raise ConfigError(
                "allow_level_2 cannot be enabled yet: Level 2 approval controls "
                "are not implemented until Phase 4."
            )
        if self.allow_level_3:
            raise ConfigError(
                "allow_level_3 cannot be enabled yet: Level 3 approval controls "
                "are not implemented until Phase 4."
            )


def _parse_projects(raw: Any) -> tuple[ProjectEntry, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("'projects' must be a non-empty list of {alias, path} items.")
    entries: list[ProjectEntry] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ConfigError("Each project entry must be an object with alias & path.")
        alias = item.get("alias")
        path = item.get("path")
        if not isinstance(alias, str) or not isinstance(path, str):
            raise ConfigError("Project 'alias' and 'path' must be strings.")
        entries.append(ProjectEntry(alias=alias.strip(), path=path.strip()))
    return tuple(entries)


def load_config(path: Path | None = None) -> CodingAgentConfig:
    """Load coding agent settings from disk, or return safe defaults if absent.

    Never writes to disk and never logs or reads unrelated config files.
    """
    target = path if path is not None else CONFIG_FILE
    if not target.exists():
        return CodingAgentConfig()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Failed to read coding agent config: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("Coding agent config root must be a JSON object.")

    projects = (
        _parse_projects(data["projects"])
        if "projects" in data
        else CodingAgentConfig().projects
    )
    timeout_raw = data.get("timeout_s", 120)
    if not isinstance(timeout_raw, int) or isinstance(timeout_raw, bool):
        raise ConfigError("'timeout_s' must be an integer.")
    budget_raw = data.get("max_budget_usd", 1.0)
    if budget_raw is not None and (
        not isinstance(budget_raw, (int, float)) or isinstance(budget_raw, bool)
    ):
        raise ConfigError("'max_budget_usd' must be a positive number or null.")
    max_out_raw = data.get("max_output_chars", 24000)
    if not isinstance(max_out_raw, int) or isinstance(max_out_raw, bool):
        raise ConfigError("'max_output_chars' must be an integer.")

    allow_l2 = data.get("allow_level_2", False)
    allow_l3 = data.get("allow_level_3", False)
    if not isinstance(allow_l2, bool) or not isinstance(allow_l3, bool):
        raise ConfigError("'allow_level_2' and 'allow_level_3' must be booleans.")

    claude_path = data.get("claude_path", str(DEFAULT_CLAUDE_PATH))
    if not isinstance(claude_path, str) or not claude_path.strip():
        raise ConfigError("'claude_path' must be a non-empty string.")
    default_project = data.get("default_project", projects[0].alias)
    if not isinstance(default_project, str):
        raise ConfigError("'default_project' must be a string.")

    return CodingAgentConfig(
        claude_path=claude_path.strip(),
        projects=projects,
        default_project=default_project.strip(),
        timeout_s=timeout_raw,
        max_budget_usd=float(budget_raw) if budget_raw is not None else None,
        max_output_chars=max_out_raw,
        allow_level_2=allow_l2,
        allow_level_3=allow_l3,
    )
