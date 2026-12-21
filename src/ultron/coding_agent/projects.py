"""Project directory allowlist, path canonicalization, and symlink/junction guards.

Ensures Claude Code can only run inside explicitly authorized project folders.
Rejects directory traversal (``..``), restricted credential/personal folders,
and symlinks or NTFS reparse points pointing outside the allowlisted workspace.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from ultron.coding_agent.config import CodingAgentConfig, ProjectEntry
from ultron.coding_agent.permissions import is_restricted_path, is_sensitive_filename

_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


class ProjectError(Exception):
    """Base error for project resolution and directory validation."""


class ProjectNotFoundError(ProjectError):
    """Raised when an authorized project directory does not exist on disk."""


class UnauthorizedProjectError(ProjectError, PermissionError):
    """Raised when a requested directory is outside the allowlist or restricted."""


class AmbiguousProjectError(ProjectError):
    """Raised when a project name matches multiple allowlisted projects."""

    def __init__(self, query: str, candidates: list[str]) -> None:
        self.query = query
        self.candidates = candidates
        joined = ", ".join(candidates)
        super().__init__(
            f"Project name '{query}' is ambiguous. Matching projects: {joined}."
        )


class TraversalError(UnauthorizedProjectError):
    """Raised when a path contains directory traversal segments."""


class UnsafeLinkError(UnauthorizedProjectError):
    """Raised when a symlink or NTFS junction escapes an authorized directory."""


def _canonical(path: Path | str) -> Path:
    return Path(os.path.normcase(os.path.realpath(str(path))))


def _is_within(child: Path, parent: Path) -> bool:
    c = _canonical(child)
    p = _canonical(parent)
    return c == p or c.is_relative_to(p)


def _has_traversal(raw: str) -> bool:
    normalized = raw.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    return ".." in parts


def _looks_like_path(query: str) -> bool:
    return any(sep in query for sep in ("\\", "/", ":")) or _has_traversal(query)


def _is_reparse_point(path: Path) -> bool:
    """Detect POSIX symlinks and Windows NTFS junctions/reparse points."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _check_reparse_escape(target: Path, allowed_root: Path) -> None:
    """Reject any symlink or NTFS junction along ``target`` escaping ``allowed_root``."""
    raw_abs = Path(os.path.abspath(str(target)))
    root_real = _canonical(allowed_root)
    if _is_reparse_point(allowed_root):
        if not _is_within(allowed_root, root_real):
            raise UnsafeLinkError(
                f"Authorized root '{allowed_root}' links outside its resolved path."
            )

    current = raw_abs
    checked: set[str] = set()
    while True:
        key = os.path.normcase(str(current))
        if key in checked:
            break
        checked.add(key)

        if _is_reparse_point(current):
            resolved = _canonical(current)
            if not (resolved == root_real or resolved.is_relative_to(root_real)):
                raise UnsafeLinkError(
                    f"Blocked link/junction '{current}' pointing outside '{allowed_root}'."
                )

        if _canonical(current) == root_real:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent


def _normalize_alias(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


class ProjectManager:
    """Validates and resolves project directories strictly against the allowlist."""

    def __init__(self, config: CodingAgentConfig) -> None:
        self._config = config
        self._projects: list[ProjectEntry] = list(config.projects)
        self._active_alias: str | None = config.default_project or None

    @property
    def active_alias(self) -> str | None:
        return self._active_alias

    def list_projects(self) -> list[ProjectEntry]:
        """Return a copy of the explicitly allowlisted project entries."""
        return list(self._projects)

    def _allowed_roots(self) -> list[tuple[ProjectEntry, Path]]:
        roots: list[tuple[ProjectEntry, Path]] = []
        for entry in self._projects:
            raw = Path(entry.path)
            if is_restricted_path(raw):
                continue
            roots.append((entry, _canonical(raw)))
        return roots

    def _validate_entry_dir(self, entry: ProjectEntry) -> Path:
        raw = Path(entry.path)
        if _has_traversal(entry.path):
            raise TraversalError(
                f"Configured path for '{entry.alias}' contains traversal segments."
            )
        if is_restricted_path(raw):
            raise UnauthorizedProjectError(
                f"Project '{entry.alias}' points to a restricted location."
            )
        if _is_reparse_point(raw):
            raise UnsafeLinkError(
                f"Project root '{entry.alias}' cannot be a symlink or junction."
            )
        if not raw.exists():
            raise ProjectNotFoundError(
                f"Project '{entry.alias}' directory does not exist: {raw}"
            )
        if not raw.is_dir():
            raise ProjectNotFoundError(
                f"Project '{entry.alias}' path is not a directory: {raw}"
            )
        return Path(os.path.realpath(str(raw)))

    def resolve_project(
        self, query: str | None = None, *, set_active: bool = False
    ) -> tuple[str, Path]:
        """Resolve an alias or path to an authorized ``(alias, canonical_path)``.

        Never allows access outside the configured project allowlist.
        """
        if not self._projects:
            raise UnauthorizedProjectError("No project directories are authorized.")

        raw_query = (query or "").strip()
        if not raw_query:
            target_alias = self._active_alias or self._config.default_project
            if not target_alias:
                if len(self._projects) == 1:
                    target_alias = self._projects[0].alias
                else:
                    raise AmbiguousProjectError(
                        "", [p.alias for p in self._projects]
                    )
            entry = self._match_alias(target_alias)
            path = self._validate_entry_dir(entry)
            if set_active:
                self._active_alias = entry.alias
            return entry.alias, path

        if _looks_like_path(raw_query):
            if _has_traversal(raw_query):
                raise TraversalError(
                    f"Rejected path with directory traversal ('..'): '{raw_query}'."
                )
            candidate = Path(raw_query)
            if is_restricted_path(candidate):
                raise UnauthorizedProjectError(
                    f"Access to restricted path is blocked: '{raw_query}'."
                )
            matched_entry: ProjectEntry | None = None
            matched_root: Path | None = None
            raw_abs = Path(os.path.normcase(os.path.abspath(str(candidate))))
            for entry, root in self._allowed_roots():
                if _is_within(candidate, root):
                    matched_entry = entry
                    matched_root = root
                    break
                # Detect junctions/symlinks located under an allowed root that
                # resolve outside it, so callers get a clear UnsafeLinkError.
                entry_abs = Path(os.path.normcase(os.path.abspath(entry.path)))
                if raw_abs == entry_abs or raw_abs.is_relative_to(entry_abs):
                    _check_reparse_escape(candidate, Path(entry.path))
            if matched_entry is None or matched_root is None:
                raise UnauthorizedProjectError(
                    f"Directory is not in the authorized project allowlist: '{raw_query}'."
                )
            _check_reparse_escape(candidate, Path(matched_entry.path))
            # Verify root itself exists and is a directory first
            self._validate_entry_dir(matched_entry)
            resolved_cand = Path(os.path.realpath(str(candidate)))
            if not resolved_cand.exists():
                raise ProjectNotFoundError(
                    f"Authorized path does not exist: '{resolved_cand}'."
                )
            if not resolved_cand.is_dir():
                raise ProjectNotFoundError(
                    f"Authorized path is not a directory: '{resolved_cand}'."
                )
            if not _is_within(resolved_cand, matched_root):
                raise UnsafeLinkError(
                    f"Resolved path escapes authorized project '{matched_entry.alias}'."
                )
            if set_active:
                self._active_alias = matched_entry.alias
            return matched_entry.alias, resolved_cand

        entry = self._match_alias(raw_query)
        path = self._validate_entry_dir(entry)
        if set_active:
            self._active_alias = entry.alias
        return entry.alias, path

    def _match_alias(self, query: str) -> ProjectEntry:
        q_low = query.strip().lower()
        q_norm = _normalize_alias(query)
        # 1. Exact alias match
        for entry in self._projects:
            if entry.alias.lower() == q_low or _normalize_alias(entry.alias) == q_norm:
                return entry
        # 2. Exact directory basename match
        for entry in self._projects:
            base = Path(entry.path).name
            if base.lower() == q_low or _normalize_alias(base) == q_norm:
                return entry
        # 3. Unambiguous substring match
        matches = [
            entry
            for entry in self._projects
            if q_norm
            and (
                q_norm in _normalize_alias(entry.alias)
                or q_norm in _normalize_alias(Path(entry.path).name)
            )
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise AmbiguousProjectError(query, [m.alias for m in matches])
        raise UnauthorizedProjectError(
            f"Project '{query}' is not in the authorized project allowlist."
        )

    def validate_file_within_project(
        self, file_path: str | Path, project_root: Path
    ) -> Path:
        """Ensure a requested file lies inside ``project_root`` and isn't a secret."""
        raw_str = str(file_path).strip()
        if not raw_str:
            raise ProjectNotFoundError("File path cannot be empty.")
        if _has_traversal(raw_str):
            raise TraversalError(f"Rejected file path with traversal: '{raw_str}'.")

        raw = Path(raw_str)
        joined = raw if raw.is_absolute() else (project_root / raw)
        if is_sensitive_filename(joined):
            raise UnauthorizedProjectError(
                f"Access to sensitive file '{joined.name}' is blocked."
            )
        if is_restricted_path(joined):
            raise UnauthorizedProjectError(
                f"Access to restricted path '{joined}' is blocked."
            )
        _check_reparse_escape(joined, project_root)
        resolved = Path(os.path.realpath(str(joined)))
        if not _is_within(resolved, project_root):
            raise UnauthorizedProjectError(
                f"File '{file_path}' is outside authorized project '{project_root}'."
            )
        if is_sensitive_filename(resolved):
            raise UnauthorizedProjectError(
                f"Access to sensitive file '{resolved.name}' is blocked."
            )
        return resolved

    def register_project(
        self, alias: str, path: str, *, user_confirmed: bool = False
    ) -> ProjectEntry:
        """Add a new project directory only after explicit user confirmation."""
        if not user_confirmed:
            raise PermissionError(
                "Registering an additional project requires explicit user confirmation."
            )
        entry = ProjectEntry(alias=alias.strip(), path=path.strip())
        canonical_path = self._validate_entry_dir(entry)
        norm_entry = ProjectEntry(alias=entry.alias, path=str(canonical_path))
        if any(p.alias.lower() == norm_entry.alias.lower() for p in self._projects):
            raise ProjectError(f"Project alias '{norm_entry.alias}' already exists.")
        self._projects.append(norm_entry)
        return norm_entry
