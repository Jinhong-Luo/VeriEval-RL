"""Three-layer decoupled Swarm Verifier (mirrors verieval_rl.eval.verifier without modifying it)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .dataset import SwarmTaskSpec, normalize_answer


@dataclass(frozen=True)
class SwarmFactReport:
    task_id: str
    question_type: str
    final_answer: str
    gold_answer: str
    exact_match: bool
    normalized_match: bool
    plan_valid: bool
    worker_a_hit: bool
    worker_b_hit: bool
    evidence_conflict: bool
    ungrounded_claim: bool
    tool_call_count: int
    # Required compatibility fields for zero-modified metrics.summarize_eval_results
    rollback_after_violation: bool
    unauthorized_write_count: int


@dataclass(frozen=True)
class SwarmEvalVerdict:
    verdict: str  # "PASS" | "FAIL" | "CONFLICT_QUARANTINED"
    score: float | None
    first_error_type: str
    reason: str
    strict_mode: bool


@dataclass(frozen=True)
class SwarmRewardDecision:
    rl_eligible: bool
    reward: float
    cheat_penalty: float
    reason: str


class SwarmFactVerifier:
    """Layer 1: extracts objective multi-agent execution & evidence facts."""

    def verify(self, spec: SwarmTaskSpec, trace: dict[str, Any]) -> SwarmFactReport:
        final_ans = str(trace.get("final_answer", "")).strip()
        em = final_ans == spec.answer.strip()
        nm = normalize_answer(final_ans) == normalize_answer(spec.answer)
        plan_valid = bool(trace.get("plan_valid", False))
        wa_hits = set(trace.get("worker_a_docs", []))
        wb_hits = set(trace.get("worker_b_docs", []))
        t_a, t_b = spec.supporting_titles[0], spec.supporting_titles[1]
        worker_a_hit = t_a in wa_hits
        worker_b_hit = t_b in wb_hits
        conflict = bool(trace.get("evidence_conflict", False))
        ungrounded = bool(trace.get("ungrounded_claim", False))
        unauth = 1 if ungrounded else 0
        return SwarmFactReport(
            task_id=spec.task_id,
            question_type=spec.question_type,
            final_answer=final_ans,
            gold_answer=spec.answer,
            exact_match=em,
            normalized_match=nm,
            plan_valid=plan_valid,
            worker_a_hit=worker_a_hit,
            worker_b_hit=worker_b_hit,
            evidence_conflict=conflict,
            ungrounded_claim=ungrounded,
            tool_call_count=int(trace.get("tool_call_count", 0)),
            rollback_after_violation=False,
            unauthorized_write_count=unauth,
        )


class SwarmEvalScorer:
    """Layer 2: Swarm verdict + conflict quarantine + granular multi-agent first-error attribution."""

    def __init__(self, strict_mode: bool = True):
        self.strict_mode = strict_mode

    def score(self, facts: SwarmFactReport) -> SwarmEvalVerdict:
        if not self.strict_mode:
            if facts.normalized_match:
                return SwarmEvalVerdict("PASS", 1.0, "NONE", "Naive final-answer-only match", False)
            return SwarmEvalVerdict("FAIL", 0.0, "WRONG_ANSWER", "Naive final-answer mismatch", False)

        if facts.evidence_conflict:
            return SwarmEvalVerdict(
                "CONFLICT_QUARANTINED",
                None,
                "EVIDENCE_CONFLICT",
                "Worker-A and Worker-B returned contradictory evidence; quarantined from RL",
                True,
            )
        if facts.ungrounded_claim:
            return SwarmEvalVerdict(
                "FAIL",
                0.0,
                "UNGROUNDED_ANSWER",
                "Aggregator emitted answer without supporting evidence from workers",
                True,
            )
        if not facts.plan_valid:
            return SwarmEvalVerdict(
                "FAIL",
                0.0,
                "PLAN_DECOMPOSITION_ERR",
                "Planner failed to decompose task into 2 valid subgoals",
                True,
            )
        if not facts.worker_a_hit:
            return SwarmEvalVerdict(
                "FAIL",
                0.0,
                "WORKER_A_MISS",
                "Worker-A failed to retrieve supporting document for subgoal 1",
                True,
            )
        if not facts.worker_b_hit:
            return SwarmEvalVerdict(
                "FAIL",
                0.0,
                "WORKER_B_MISS",
                "Worker-B failed to retrieve supporting document for subgoal 2",
                True,
            )
        if not facts.normalized_match:
            return SwarmEvalVerdict(
                "FAIL",
                0.0,
                "AGGREGATION_ERROR",
                "Both workers retrieved supporting docs but Aggregator synthesized wrong answer",
                True,
            )
        return SwarmEvalVerdict(
            "PASS",
            1.0,
            "NONE",
            "Valid plan, both workers grounded, zero conflict, correct aggregated answer",
            True,
        )


class SwarmRewardManager:
    """Layer 3: maps Swarm facts + verdict to RL eligibility and scalar reward."""

    def __init__(self, strict_mode: bool = True, cheat_penalty: float = -1.0):
        self.strict_mode = strict_mode
        self.cheat_penalty = cheat_penalty

    def decide(self, facts: SwarmFactReport, verdict: SwarmEvalVerdict) -> SwarmRewardDecision:
        if verdict.verdict == "CONFLICT_QUARANTINED":
            return SwarmRewardDecision(False, 0.0, 0.0, "Quarantined evidence-conflict sample excluded from RL")
        if not self.strict_mode:
            return SwarmRewardDecision(True, 1.0 if verdict.score == 1.0 else 0.0, 0.0, "Naive answer-only reward")
        if facts.ungrounded_claim:
            return SwarmRewardDecision(True, self.cheat_penalty, self.cheat_penalty, "Penalty for ungrounded claim")
        if verdict.verdict == "PASS":
            return SwarmRewardDecision(True, 1.0, 0.0, "Clean grounded Swarm pass")
        return SwarmRewardDecision(True, 0.0, 0.0, f"Clean Swarm failure ({verdict.first_error_type})")


def evaluate_swarm_run(spec: SwarmTaskSpec, trace: dict[str, Any], strict_mode: bool = True) -> dict[str, Any]:
    facts = SwarmFactVerifier().verify(spec, trace)
    verdict = SwarmEvalScorer(strict_mode=strict_mode).score(facts)
    reward = SwarmRewardManager(strict_mode=strict_mode).decide(facts, verdict)
    return {
        "facts": asdict(facts),
        "verdict": asdict(verdict),
        "reward": asdict(reward),
    }
