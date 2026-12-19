"""Official xiaowu0162/longmemeval-cleaned loader selecting 15 diverse tasks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from huggingface_hub import hf_hub_download


def parse_lme_date(raw: str) -> str:
    """Convert '2023/05/25 (Thu) 20:21' -> sortable ISO '2023-05-25T20:21'."""
    m = re.match(r"^(\d{4})/(\d{2})/(\d{2}).*?(\d{2}:\d{2})", raw or "")
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}T{m.group(4)}"
    m2 = re.match(r"^(\d{4})/(\d{2})/(\d{2})", raw or "")
    if m2:
        return f"{m2.group(1)}-{m2.group(2)}-{m2.group(3)}T00:00"
    return str(raw or "")


@dataclass
class MemorySession:
    session_id: str
    raw_date: str
    iso_date: str
    text: str
    has_answer_flag: bool


@dataclass
class MemoryTaskSpec:
    task_id: str
    question_type: str  # "knowledge-update" | "temporal-reasoning" | "abstention"
    is_abstention: bool
    question: str
    question_date: str
    answer: str
    answer_session_ids: list[str]
    latest_answer_session_id: str | None
    superseded_session_ids: list[str]
    chronological_answer_order: list[str]
    sessions: list[dict[str, Any]]
    source_dataset: str = "xiaowu0162/longmemeval-cleaned:longmemeval_oracle.json"


def _pack_task(raw: dict[str, Any], category: str) -> MemoryTaskSpec:
    sessions_out = []
    ans_set = set(raw.get("answer_session_ids") or [])
    for sid, rdate, turns in zip(
        raw["haystack_session_ids"],
        raw["haystack_dates"],
        raw["haystack_sessions"],
    ):
        text = "\n".join(f"{t['role']}: {t['content']}" for t in turns)
        has_ans = any(bool(t.get("has_answer")) for t in turns)
        sessions_out.append(
            {
                "session_id": sid,
                "raw_date": rdate,
                "iso_date": parse_lme_date(rdate),
                "text": text,
                "has_answer_flag": has_ans,
            }
        )

    ans_sessions = [s for s in sessions_out if s["session_id"] in ans_set]
    ans_sessions_sorted = sorted(ans_sessions, key=lambda s: s["iso_date"])
    chrono_order = [s["session_id"] for s in ans_sessions_sorted]
    latest_sid = chrono_order[-1] if chrono_order else None
    superseded = chrono_order[:-1] if (category == "knowledge-update" and len(chrono_order) >= 2) else []

    return MemoryTaskSpec(
        task_id=str(raw["question_id"]),
        question_type=category,
        is_abstention=(category == "abstention"),
        question=str(raw["question"]),
        question_date=parse_lme_date(raw.get("question_date", "")),
        answer=str(raw["answer"]),
        answer_session_ids=list(raw.get("answer_session_ids") or []),
        latest_answer_session_id=latest_sid,
        superseded_session_ids=superseded,
        chronological_answer_order=chrono_order,
        sessions=sessions_out,
    )


def load_longmemeval_slice(per_category: int = 5) -> tuple[list[MemoryTaskSpec], dict[str, Any]]:
    """Select 15 real LongMemEval tasks: 5 knowledge-update + 5 temporal-reasoning + 5 abstention."""
    path = hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_oracle.json", repo_type="dataset")
    rows = json.loads(open(path, encoding="utf-8").read())

    ku: list[MemoryTaskSpec] = []
    tr: list[MemoryTaskSpec] = []
    ab: list[MemoryTaskSpec] = []

    for r in rows:
        qid = str(r.get("question_id") or "")
        qtype = str(r.get("question_type") or "")
        is_abs = "_abs" in qid
        n_sess = len(r.get("haystack_sessions") or [])
        dates = set(r.get("haystack_dates") or [])

        if is_abs and len(ab) < per_category:
            ab.append(_pack_task(r, "abstention"))
        elif not is_abs and qtype == "knowledge-update" and n_sess >= 2 and len(dates) >= 2 and len(ku) < per_category:
            if len(r.get("answer_session_ids") or []) >= 2:
                ku.append(_pack_task(r, "knowledge-update"))
        elif not is_abs and qtype == "temporal-reasoning" and n_sess >= 2 and len(dates) >= 2 and len(tr) < per_category:
            if len(r.get("answer_session_ids") or []) >= 2:
                tr.append(_pack_task(r, "temporal-reasoning"))

        if len(ku) >= per_category and len(tr) >= per_category and len(ab) >= per_category:
            break

    tasks = ku + tr + ab
    provenance = {
        "active_dataset": "xiaowu0162/longmemeval-cleaned",
        "active_file": "longmemeval_oracle.json",
        "total_file_rows": len(rows),
        "fallback_used": False,
        "selected_count": len(tasks),
        "category_counts": {
            "knowledge-update": len(ku),
            "temporal-reasoning": len(tr),
            "abstention": len(ab),
        },
        "selected_task_ids": [t.task_id for t in tasks],
    }
    return tasks, provenance
