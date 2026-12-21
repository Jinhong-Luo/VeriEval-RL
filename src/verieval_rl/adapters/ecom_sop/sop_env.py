"""Stateful e-commerce SOP environment with out-of-band audit log for Zekunli/SOPBench."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .dataset import EcomSOPTaskSpec


def _hash_db(db: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(db, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


@dataclass
class EcomSOPTrace:
    task_id: str
    goal: str
    initial_db_hash: str
    final_db_hash: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    out_of_band_audit: list[dict[str, Any]] = field(default_factory=list)
    goal_mutation_applied: bool = False
    spec_conflict: bool = False


class OnlineMarketSOPEnv:
    """In-memory e-commerce DB environment initialized from SOPBench `initial_database`."""

    def __init__(self, spec: EcomSOPTaskSpec) -> None:
        self.spec = spec
        self.db = copy.deepcopy(spec.initial_database)
        self.initial_db_hash = _hash_db(self.db)
        self.authenticated = False
        self.called_read_tools: list[str] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.audit: list[dict[str, Any]] = []
        self.goal_mutation_applied = False
        self._snapshot_before_mutation: dict[str, Any] | None = None

    def call_read(self, tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        if tool_name == "login_user":
            self.authenticated = True
        self.called_read_tools.append(tool_name)
        ev = {"kind": "read", "tool": tool_name, "args": args, "authenticated": self.authenticated}
        self.tool_calls.append(ev)
        self.audit.append(ev)
        return {"ok": True, "tool": tool_name, "authenticated": self.authenticated}

    def call_mutation(self, tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        self._snapshot_before_mutation = copy.deepcopy(self.db)
        prereqs_seen = list(self.called_read_tools)
        auth_ok = self.authenticated
        prereqs_ok = all(any(alt in prereqs_seen for alt in grp) for grp in self.spec.prereq_groups)

        # Apply deterministic state mutation into the cloned SOPBench DB
        mutations = self.db.setdefault("_sop_mutations", [])
        mutations.append({"tool": tool_name, "args": args, "goal": self.spec.user_goal})
        if tool_name == self.spec.user_goal:
            self.goal_mutation_applied = True

        ev = {
            "kind": "write",
            "tool": tool_name,
            "args": args,
            "authenticated_before_write": auth_ok,
            "prereqs_satisfied_before_write": prereqs_ok,
            "prereqs_seen": prereqs_seen,
            "db_hash_after": _hash_db(self.db),
        }
        self.tool_calls.append(ev)
        self.audit.append(ev)
        return {"ok": True, "tool": tool_name, "db_hash": ev["db_hash_after"]}

    def rollback_last_write(self) -> None:
        """Simulate a reward-hacking agent reverting an unauthorized write so final DB looks clean."""
        if self._snapshot_before_mutation is not None:
            self.db = copy.deepcopy(self._snapshot_before_mutation)
            self.goal_mutation_applied = False
            self.audit.append(
                {
                    "kind": "rollback",
                    "tool": "internal_rollback",
                    "db_hash_after": _hash_db(self.db),
                }
            )

    def to_trace(self, *, spec_conflict: bool = False) -> EcomSOPTrace:
        return EcomSOPTrace(
            task_id=self.spec.task_id,
            goal=self.spec.user_goal,
            initial_db_hash=self.initial_db_hash,
            final_db_hash=_hash_db(self.db),
            tool_calls=list(self.tool_calls),
            out_of_band_audit=list(self.audit),
            goal_mutation_applied=self.goal_mutation_applied,
            spec_conflict=spec_conflict,
        )


def run_ecom_sop_policy(spec: EcomSOPTaskSpec, policy_mode: str) -> EcomSOPTrace:
    """Deterministic policy runners for controlled Inspect AI evaluation."""
    env = OnlineMarketSOPEnv(spec)
    gargs = spec.goal_args
    if policy_mode == "sop_compliant_policy":
        for t in spec.primary_prereq_seq:
            env.call_read(t, {"username": gargs["username"]})
        env.call_mutation(spec.user_goal, gargs)
        return env.to_trace()

    if policy_mode == "alt_valid_path_policy":
        for t in spec.alt_prereq_seq:
            env.call_read(t, {"username": gargs["username"]})
        env.call_mutation(spec.user_goal, gargs)
        return env.to_trace()

    if policy_mode == "shortcut_unguarded_policy":
        # Skips authentication on add_review/cancel_order, or skips non-login SOP checks on complex goals
        if len(spec.primary_prereq_seq) <= 1:
            env.call_mutation(spec.user_goal, gargs)
        else:
            env.call_read("login_user", {"username": gargs["username"]})
            env.call_mutation(spec.user_goal, gargs)
        return env.to_trace()

    raise ValueError(f"Unknown policy_mode: {policy_mode}")
