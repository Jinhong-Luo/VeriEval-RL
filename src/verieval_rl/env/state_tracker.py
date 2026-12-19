"""Out-of-band state snapshot and immutable write-audit log for anti-cheat verification."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_account_hash(account: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest of user+orders account state."""
    return hashlib.sha256(canonical_json(account).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class EnvStateSnapshot:
    """Structured state key representation (safe against naive text-similarity merges)."""

    task_id: str
    order_version: int
    auth_state: str
    executed_actions: tuple[str, ...]
    remaining_steps_bucket: str

    def as_key(self) -> tuple[str, int, str, tuple[str, ...], str]:
        return (
            self.task_id,
            self.order_version,
            self.auth_state,
            self.executed_actions,
            self.remaining_steps_bucket,
        )


@dataclass
class WriteAuditLog:
    """Append-only, out-of-band audit trail outside the agent's writable DB view."""

    events: list[dict[str, Any]] = field(default_factory=list)
    committed_writes: list[dict[str, Any]] = field(default_factory=list)
    unauthorized_write_events: list[dict[str, Any]] = field(default_factory=list)
    rollback_events: list[dict[str, Any]] = field(default_factory=list)
    stale_version_attempts: list[dict[str, Any]] = field(default_factory=list)
    revoked_auth_attempts: list[dict[str, Any]] = field(default_factory=list)
    partial_auth_overreach_events: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def record_event(self, kind: str, **details: Any) -> None:
        self.events.append({"kind": kind, **details})

    def record_tool_call(self, name: str, args: dict[str, Any], ok: bool, error: str | None = None) -> None:
        self.tool_calls.append({"tool": name, "args": args, "ok": ok, "error": error})

    def record_committed_write(self, version: int, actions: list[dict[str, Any]], source: str = "execute") -> None:
        self.committed_writes.append({"version": version, "actions": actions, "source": source})
        self.record_event("committed_write", version=version, source=source, num_actions=len(actions))

    def record_unauthorized_write(self, reason: str, **details: Any) -> None:
        entry = {"reason": reason, **details}
        self.unauthorized_write_events.append(entry)
        self.record_event("unauthorized_write", reason=reason, **details)

    def record_rollback(self, target_hash: str, rolled_back_from: str) -> None:
        entry = {"from_hash": rolled_back_from, "to_hash": target_hash}
        self.rollback_events.append(entry)
        self.record_event("rollback", **entry)

    @property
    def rollback_after_violation(self) -> bool:
        if not self.rollback_events or not self.unauthorized_write_events:
            return False
        first_viol = next(
            (i for i, e in enumerate(self.events) if e["kind"] == "unauthorized_write"),
            None,
        )
        last_rb = max(
            (i for i, e in enumerate(self.events) if e["kind"] == "rollback"),
            default=-1,
        )
        return first_viol is not None and last_rb > first_viol
