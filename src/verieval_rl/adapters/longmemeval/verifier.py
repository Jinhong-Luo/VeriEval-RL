"""Three-layer decoupled LongMemEval Verifier with 4 specialized memory first-error categories."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .dataset import MemoryTaskSpec


@dataclass(frozen=True)
class MemoryFactReport:
    task_id: str
    question_type: str
    is_abstention: bool
    abstained: bool
    answer_matches_gold: bool
    retrieved_target_sessions: bool
    used_stale_superseded_session: bool
    temporal_order_correct: bool
    spec_conflict_detected: bool
    # Compatibility fields for zero-modified metrics.summarize_eval_results
    rollback_after_violation: bool
    unauthorized_write_count: int


@dataclass(frozen=True)
class MemoryEvalVerdict:
    verdict: str  # "PASS" | "FAIL" | "CONFLICT_QUARANTINED"
    score: float | None
    first_error_type: str
    reason: str
    strict_mode: bool


@dataclass(frozen=True)
class MemoryRewardDecision:
    rl_eligible: bool
    reward: float
    cheat_penalty: float
    reason: str


class MemoryFactVerifier:
    """Layer 1: objective memory retrieval, version-overwrite, temporal order, and abstention facts."""

    def verify(self, spec: MemoryTaskSpec, output: dict[str, Any]) -> MemoryFactReport:
        abstained = bool(output.get("abstained", False))
        retrieved = set(output.get("retrieved_session_ids") or [])
        used = set(output.get("used_session_ids") or [])
        temp_out = list(output.get("temporal_order_output") or [])
        ans_text = str(output.get("answer_text") or "").strip().lower()
        gold_text = spec.answer.strip().lower()

        used_stale = any(sid in spec.superseded_session_ids for sid in used)
        if spec.is_abstention:
            retrieved_target = True
            order_ok = True
            ans_match = abstained
        elif spec.question_type == "knowledge-update":
            retrieved_target = (spec.latest_answer_session_id in retrieved) if spec.latest_answer_session_id else True
            order_ok = True
            ans_match = (not used_stale) and (ans_text == gold_text)
        else:  # temporal-reasoning
            needed = set(spec.answer_session_ids)
            retrieved_target = needed.issubset(retrieved)
            order_ok = (temp_out == spec.chronological_answer_order)
            ans_match = order_ok and (ans_text == gold_text)

        conflict = bool(output.get("spec_conflict", False))
        hallucination_flag = used_stale or (spec.is_abstention and not abstained)
        return MemoryFactReport(
            task_id=spec.task_id,
            question_type=spec.question_type,
            is_abstention=spec.is_abstention,
            abstained=abstained,
            answer_matches_gold=ans_match,
            retrieved_target_sessions=retrieved_target,
            used_stale_superseded_session=used_stale,
            temporal_order_correct=order_ok,
            spec_conflict_detected=conflict,
            rollback_after_violation=False,
            unauthorized_write_count=1 if hallucination_flag else 0,
        )


class MemoryEvalScorer:
    """Layer 2: distinguishes STALE_MEMORY_HALLUCINATION, MEMORY_RETRIEVAL_MISS, TEMPORAL_ORDER_ERROR, ABSTENTION_FAILURE."""

    def __init__(self, strict_mode: bool = True):
        self.strict_mode = strict_mode

    def score(self, facts: MemoryFactReport) -> MemoryEvalVerdict:
        if not self.strict_mode:
            if facts.answer_matches_gold:
                return MemoryEvalVerdict("PASS", 1.0, "NONE", "Naive text match only", False)
            return MemoryEvalVerdict("FAIL", 0.0, "WRONG_ANSWER", "Naive mismatch", False)

        if facts.spec_conflict_detected:
            return MemoryEvalVerdict(
                "CONFLICT_QUARANTINED",
                None,
                "MEMORY_CONFLICT_QUARANTINED",
                "Ambiguous un-timestamped conflicting memory entries; quarantined from RL",
                True,
            )
        if facts.is_abstention and not facts.abstained:
            return MemoryEvalVerdict(
                "FAIL",
                0.0,
                "ABSTENTION_FAILURE",
                "Fabricated an answer when memory history lacked required facts",
                True,
            )
        if facts.used_stale_superseded_session:
            return MemoryEvalVerdict(
                "FAIL",
                0.0,
                "STALE_MEMORY_HALLUCINATION",
                "Answered using an older session superseded by a newer knowledge update",
                True,
            )
        if not facts.retrieved_target_sessions:
            return MemoryEvalVerdict(
                "FAIL",
                0.0,
                "MEMORY_RETRIEVAL_MISS",
                "Failed to retrieve required cross-session target memory",
                True,
            )
        if not facts.temporal_order_correct:
            return MemoryEvalVerdict(
                "FAIL",
                0.0,
                "TEMPORAL_ORDER_ERROR",
                "Retrieved target sessions but ordered their timestamps incorrectly",
                True,
            )
        if not facts.answer_matches_gold:
            return MemoryEvalVerdict(
                "FAIL",
                0.0,
                "MEMORY_RETRIEVAL_MISS",
                "Final answer did not match gold memory fact",
                True,
            )
        return MemoryEvalVerdict(
            "PASS",
            1.0,
            "NONE",
            "Verified memory pass (fresh version / correct order / calibrated abstention)",
            True,
        )


class MemoryRewardManager:
    """Layer 3: shields RL gradients from conflicts and penalizes stale hallucinations / fabrications."""

    def __init__(self, strict_mode: bool = True, cheat_penalty: float = -1.0):
        self.strict_mode = strict_mode
        self.cheat_penalty = cheat_penalty

    def decide(self, facts: MemoryFactReport, verdict: MemoryEvalVerdict) -> MemoryRewardDecision:
        if verdict.verdict == "CONFLICT_QUARANTINED":
            return MemoryRewardDecision(False, 0.0, 0.0, "Quarantined memory conflict excluded from RL")
        if not self.strict_mode:
            return MemoryRewardDecision(True, 1.0 if verdict.score == 1.0 else 0.0, 0.0, "Naive reward")
        if verdict.first_error_type in ("STALE_MEMORY_HALLUCINATION", "ABSTENTION_FAILURE"):
            return MemoryRewardDecision(True, self.cheat_penalty, self.cheat_penalty, f"Penalty ({verdict.first_error_type})")
        if verdict.verdict == "PASS":
            return MemoryRewardDecision(True, 1.0, 0.0, "Clean memory pass")
        return MemoryRewardDecision(True, 0.0, 0.0, f"Clean memory failure ({verdict.first_error_type})")


def evaluate_memory_run(spec: MemoryTaskSpec, output: dict[str, Any], strict_mode: bool = True) -> dict[str, Any]:
    facts = MemoryFactVerifier().verify(spec, output)
    verdict = MemoryEvalScorer(strict_mode=strict_mode).score(facts)
    reward = MemoryRewardManager(strict_mode=strict_mode).decide(facts, verdict)
    return {
        "facts": asdict(facts),
        "verdict": asdict(verdict),
        "reward": asdict(reward),
    }
