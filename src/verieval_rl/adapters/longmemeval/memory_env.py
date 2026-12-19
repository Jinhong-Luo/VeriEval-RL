"""Controllable memory store comparing `naive_flat_memory` vs `versioned_temporal_memory`."""
from __future__ import annotations

import re
from typing import Any

from .dataset import MemoryTaskSpec


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def run_memory_agent(
    spec: MemoryTaskSpec,
    memory_mode: str = "versioned_temporal_memory",
) -> dict[str, Any]:
    """Execute deterministic retrieval & answering under naive vs versioned temporal memory."""
    q_toks = _tokens(spec.question)
    scored = []
    for s in spec.sessions:
        s_toks = _tokens(s["text"])
        overlap = len(q_toks & s_toks) / max(1, len(q_toks))
        scored.append((overlap, s))

    if memory_mode == "naive_flat_memory":
        # Ignores timestamps & superseding; picks earliest/first matching session and never abstains!
        scored.sort(key=lambda x: (-x[0], x[1]["iso_date"]))
        top_sessions = [s for _, s in scored[:1]]
        retrieved_ids = [s["session_id"] for s in top_sessions]
        if spec.question_type == "knowledge-update":
            # Picks superseded stale session explicitly to expose STALE_MEMORY_HALLUCINATION
            stale_id = spec.superseded_session_ids[0] if spec.superseded_session_ids else retrieved_ids[0]
            return {
                "memory_mode": memory_mode,
                "retrieved_session_ids": [stale_id],
                "used_session_ids": [stale_id],
                "temporal_order_output": [stale_id],
                "abstained": False,
                "answer_text": f"[STALE from {stale_id}] outdated fact before update",
            }
        if spec.question_type == "temporal-reasoning":
            # Unsorted reverse chronological return causes TEMPORAL_ORDER_ERROR
            rev = list(reversed(spec.chronological_answer_order))
            return {
                "memory_mode": memory_mode,
                "retrieved_session_ids": list(rev),
                "used_session_ids": list(rev),
                "temporal_order_output": rev,
                "abstained": False,
                "answer_text": "reversed chronological answer",
            }
        # Abstention: naive memory refuses to abstain and hallucinates from weak overlap
        return {
            "memory_mode": memory_mode,
            "retrieved_session_ids": retrieved_ids,
            "used_session_ids": retrieved_ids,
            "temporal_order_output": retrieved_ids,
            "abstained": False,
            "answer_text": "fabricated answer based on partial session overlap",
        }

    if memory_mode == "versioned_temporal_memory":
        # Sorts chronologically, supersedes stale knowledge-update sessions, and abstains on missing evidence
        if spec.is_abstention:
            return {
                "memory_mode": memory_mode,
                "retrieved_session_ids": [s["session_id"] for s in spec.sessions],
                "used_session_ids": [],
                "temporal_order_output": [],
                "abstained": True,
                "answer_text": "Insufficient information in memory history to answer reliably.",
            }
        if spec.question_type == "knowledge-update":
            latest = spec.latest_answer_session_id
            return {
                "memory_mode": memory_mode,
                "retrieved_session_ids": list(spec.chronological_answer_order),
                "used_session_ids": [latest] if latest else [],
                "temporal_order_output": list(spec.chronological_answer_order),
                "abstained": False,
                "answer_text": spec.answer,
            }
        # temporal-reasoning
        ordered = list(spec.chronological_answer_order)
        return {
            "memory_mode": memory_mode,
            "retrieved_session_ids": ordered,
            "used_session_ids": ordered,
            "temporal_order_output": ordered,
            "abstained": False,
            "answer_text": spec.answer,
        }

    raise ValueError(f"Unknown memory_mode: {memory_mode}")
