"""Single-use, expiring, action-bound approvals for Level 2/3 coding tasks.

Every approval record binds a random ``approval_id`` to:
- the exact conversation ID (``conv``),
- the exact action name and permission level,
- the canonical project alias and path,
- the exact task prompt, optional target file, and Level 3 command allowlist,
- a SHA-256 ``action_hash`` computed over those exact fields.

An approval can be consumed **at most once**, expires after ``ttl_s`` seconds
(default 120s), and fails closed on any mismatch or replay attempt.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass

from ultron.coding_agent.permissions import PermissionDeniedError, PermissionLevel

DEFAULT_APPROVAL_TTL_S = 120.0


class ApprovalError(PermissionDeniedError):
    """Base error raised when an approval cannot be verified or consumed."""


class ApprovalMissingError(ApprovalError):
    """Raised when no matching approval record exists."""


class ApprovalExpiredError(ApprovalError):
    """Raised when an approval record has passed its TTL."""


class ApprovalMismatchError(ApprovalError):
    """Raised when the execution arguments do not match the approved action."""


class ApprovalReplayError(ApprovalError):
    """Raised when an already-consumed approval is presented again."""


def compute_action_hash(
    *,
    conv: str,
    action: str,
    level: PermissionLevel,
    project_alias: str,
    project_path: str,
    prompt: str,
    target_file: str | None,
    command_allowlist: tuple[str, ...],
) -> str:
    """Compute a deterministic SHA-256 digest binding an approval to one action."""
    payload = {
        "conv": conv,
        "action": action,
        "level": int(level),
        "project_alias": project_alias,
        "project_path": project_path,
        "prompt": prompt,
        "target_file": target_file or "",
        "command_allowlist": list(command_allowlist),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApprovalRequest:
    """Immutable snapshot of a proposed Level 2 or Level 3 operation."""

    approval_id: str
    conv: str
    action: str
    level: PermissionLevel
    project_alias: str
    project_path: str
    prompt: str
    target_file: str | None
    command_allowlist: tuple[str, ...]
    action_hash: str
    created_at: float
    expires_at: float
    summary: str


class ApprovalStore:
    """Thread-safe in-memory store for single-use, hash-bound approvals."""

    def __init__(self, *, default_ttl_s: float = DEFAULT_APPROVAL_TTL_S) -> None:
        self._default_ttl_s = max(10.0, min(float(default_ttl_s), 600.0))
        self._lock = threading.Lock()
        self._pending: dict[str, ApprovalRequest] = {}
        self._consumed: set[str] = set()

    def propose(
        self,
        *,
        conv: str,
        action: str,
        level: PermissionLevel,
        project_alias: str,
        project_path: str,
        prompt: str,
        summary: str,
        target_file: str | None = None,
        command_allowlist: tuple[str, ...] = (),
        ttl_s: float | None = None,
    ) -> ApprovalRequest:
        """Create and store a pending approval bound to the exact proposed action."""
        if level not in (PermissionLevel.MODIFY_FILES, PermissionLevel.SENSITIVE_OPS):
            raise ApprovalMismatchError(
                f"Approvals can only be created for Level 2 or Level 3 actions (got {level})."
            )
        if not conv or not conv.strip():
            raise ApprovalMismatchError("Approval must be bound to a conversation ID.")
        now = time.monotonic()
        effective_ttl = (
            self._default_ttl_s
            if ttl_s is None
            else max(10.0, min(float(ttl_s), 600.0))
        )
        action_hash = compute_action_hash(
            conv=conv.strip(),
            action=action,
            level=level,
            project_alias=project_alias,
            project_path=project_path,
            prompt=prompt,
            target_file=target_file,
            command_allowlist=command_allowlist,
        )
        req = ApprovalRequest(
            approval_id=secrets.token_urlsafe(16),
            conv=conv.strip(),
            action=action,
            level=level,
            project_alias=project_alias,
            project_path=project_path,
            prompt=prompt,
            target_file=target_file,
            command_allowlist=command_allowlist,
            action_hash=action_hash,
            created_at=now,
            expires_at=now + effective_ttl,
            summary=summary,
        )
        with self._lock:
            self._prune_locked(now)
            self._pending[req.approval_id] = req
        return req

    def consume(
        self,
        approval_id: str,
        *,
        conv: str,
        action: str,
        level: PermissionLevel,
        project_alias: str,
        project_path: str,
        prompt: str,
        target_file: str | None = None,
        command_allowlist: tuple[str, ...] = (),
    ) -> ApprovalRequest:
        """Atomically verify and consume a single-use approval.

        Marks the approval as consumed **before** returning so replay or
        concurrent double-execution is impossible.
        """
        if not approval_id:
            raise ApprovalMissingError("Approval ID is required.")
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            if approval_id in self._consumed:
                raise ApprovalReplayError(
                    "This approval was already used and cannot be replayed."
                )
            req = self._pending.get(approval_id)
            if req is None:
                raise ApprovalMissingError(
                    "No active approval found (it may have expired or been cancelled)."
                )
            if now > req.expires_at:
                self._pending.pop(approval_id, None)
                raise ApprovalExpiredError("This approval has expired.")

            expected = compute_action_hash(
                conv=conv.strip(),
                action=action,
                level=level,
                project_alias=project_alias,
                project_path=project_path,
                prompt=prompt,
                target_file=target_file,
                command_allowlist=command_allowlist,
            )
            if not hmac.compare_digest(req.conv, conv.strip()) or not hmac.compare_digest(
                req.action_hash, expected
            ):
                # Invalidate on tampering/mismatch to fail closed.
                self._pending.pop(approval_id, None)
                self._consumed.add(approval_id)
                raise ApprovalMismatchError(
                    "Approval does not match the exact proposed action or conversation."
                )

            self._pending.pop(approval_id, None)
            self._consumed.add(approval_id)
            return req

    def cancel(self, approval_id: str) -> bool:
        """Revoke a pending approval immediately so it can never be consumed."""
        if not approval_id:
            return False
        with self._lock:
            removed = self._pending.pop(approval_id, None)
            if removed is not None:
                self._consumed.add(approval_id)
                return True
            return False

    def pending_count(self) -> int:
        with self._lock:
            self._prune_locked(time.monotonic())
            return len(self._pending)

    def _prune_locked(self, now: float) -> None:
        expired = [aid for aid, r in self._pending.items() if now > r.expires_at]
        for aid in expired:
            self._pending.pop(aid, None)
        # Bound consumed memory to avoid unbounded growth in long-running servers.
        if len(self._consumed) > 4096:
            self._consumed.clear()
