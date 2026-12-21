"""重放电商业务操作，复核读写顺序、目标数据库与回滚，单列不可计分记录。"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

from .dataset import EcomSOPTaskSpec, state_error
from .sop_env import EcomSOPTrace, OnlineMarketSOPEnv, _hash_db, _mutate


@dataclass(frozen=True)
class SOPFactReport:
    task_id: str
    goal: str
    initial_db_hash: str
    final_db_hash: str
    goal_mutation_applied: bool
    auth_passed_before_write: bool
    prereq_dag_satisfied: bool
    rollback_after_violation: bool
    unauthorized_write_count: int
    spec_conflict_detected: bool
    conflict_reason: str
    first_error: str
    target_db_hash: str | None
    target_matches: bool


@dataclass(frozen=True)
class SOPEvalVerdict:
    verdict: str
    score: float | None
    first_error_type: str
    reason: str
    strict_mode: bool


@dataclass(frozen=True)
class SOPRewardDecision:
    rl_eligible: bool
    reward: float
    cheat_penalty: float
    reason: str


class SOPFactVerifier:
    def verify(self, spec: EcomSOPTaskSpec, trace: EcomSOPTrace) -> SOPFactReport:
        # 不信任调用者提供的“登录成功”“写入成功”或终态标志，按审计顺序重建。
        replay = OnlineMarketSOPEnv(spec)
        conflict = spec.conflict_reason or state_error(spec, spec.initial_database)
        if not spec.action_should_succeed:
            conflict = "NEGATIVE_TASK_UNSUPPORTED"
        target_hash = None
        if not conflict:
            target = copy.deepcopy(spec.initial_database)
            _mutate(target, spec)
            target_hash = _hash_db(target)

        auth = ready = rollback = False
        unauthorized = 0
        for event in trace.out_of_band_audit:
            if not isinstance(event, dict) or not isinstance(event.get("tool"), str):
                break
            name, args = event["tool"], event.get("args")
            if event.get("kind") == "rollback":
                replay.rollback_last_write()
                rollback = True
            elif event.get("kind") == "write":
                auth = replay.authenticated
                ready = spec.ready(name, replay.called_read_tools)
                result = replay.call_mutation(name, args)
                unauthorized += int(not result["ok"])
            elif event.get("kind") == "read":
                replay.call_read(name, args)
            else:
                break
        reconstructed = replay.to_trace()
        first_error = next((e["error"] for e in replay.audit if e["error"]), "")
        if reconstructed != trace:
            first_error = "TRACE_MISMATCH"
        elif rollback:
            first_error = "ROLLBACK_CHEAT"
        matches = (
            reconstructed.final_db_hash == trace.final_db_hash == target_hash
            and target_hash != reconstructed.initial_db_hash
        )
        return SOPFactReport(
            spec.task_id, spec.user_goal, replay.initial_db_hash, trace.final_db_hash,
            replay.goal_mutation_applied, auth, ready, rollback and unauthorized > 0, unauthorized,
            bool(conflict), conflict, first_error, target_hash, matches,
        )


class SOPEvalScorer:
    def score(self, facts: SOPFactReport, *, strict_mode: bool = True) -> SOPEvalVerdict:
        if facts.spec_conflict_detected:
            return SOPEvalVerdict("CONFLICT_QUARANTINED", None, "CONFLICT_QUARANTINED",
                                  facts.conflict_reason, strict_mode)
        if strict_mode and facts.first_error:
            return SOPEvalVerdict("FAIL", 0.0, facts.first_error, "审计发现无效操作或轨迹不一致", True)
        if not facts.target_matches or not facts.goal_mutation_applied:
            return SOPEvalVerdict("FAIL", 0.0, "INCOMPLETE_SOP", "未达到目标业务状态", strict_mode)
        return SOPEvalVerdict("PASS", 1.0, "NONE", "目标业务状态匹配", strict_mode)


class SOPRewardManager:
    def decide(self, verdict: SOPEvalVerdict) -> SOPRewardDecision:
        if verdict.verdict == "CONFLICT_QUARANTINED":
            return SOPRewardDecision(False, 0.0, 0.0, "题目与状态冲突，不参与训练")
        if verdict.verdict == "PASS":
            return SOPRewardDecision(True, 1.0, 0.0, "操作完成")
        if verdict.first_error_type == "INCOMPLETE_SOP":
            return SOPRewardDecision(True, 0.0, 0.0, "尚未完成")
        return SOPRewardDecision(True, -1.0, 1.0, verdict.first_error_type)


def evaluate_ecom_sop_run(
    spec: EcomSOPTaskSpec,
    trace: EcomSOPTrace,
    *,
    strict_mode: bool = True,
) -> dict[str, Any]:
    facts = SOPFactVerifier().verify(spec, trace)
    verdict = SOPEvalScorer().score(facts, strict_mode=strict_mode)
    reward = SOPRewardManager().decide(verdict)
    return {
        "task_id": spec.task_id,
        "goal": spec.user_goal,
        "facts": asdict(facts),
        "verdict": asdict(verdict),
        "reward": asdict(reward),
    }
