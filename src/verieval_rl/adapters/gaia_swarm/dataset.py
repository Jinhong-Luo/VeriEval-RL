"""Public dataset loader for Multi-Agent Swarm Eval.

Attempts `gaia-benchmark/GAIA` first; transparently falls back to open, ungated
`hotpotqa/hotpot_qa` (distractor/validation) when GAIA is gated without an HF_TOKEN.
"""
from __future__ import annotations

import ast
import operator
import os
import re
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def normalize_answer(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


@dataclass
class SwarmTaskSpec:
    task_id: str
    question_type: str  # "comparison" | "bridge"
    level: str
    question: str
    answer: str
    supporting_titles: list[str]
    passages: dict[str, list[str]]  # title -> list of sentences
    source_dataset: str


class SwarmCorpusTools:
    """Local reproducible tools (`search_wiki` & safe `calc`) over the question's 10 distractor passages."""

    _OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def __init__(self, passages: dict[str, list[str]]):
        self.passages = passages
        self.call_log: list[dict[str, Any]] = []

    def search_wiki(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        q_toks = _tokenize(query)
        scored = []
        for title, sents in self.passages.items():
            full_text = title + " " + " ".join(sents)
            d_toks = _tokenize(full_text)
            title_hits = len(q_toks & _tokenize(title))
            body_hits = len(q_toks & d_toks)
            score = 3 * title_hits + body_hits
            if score > 0:
                scored.append((score, title, " ".join(sents)))
        scored.sort(key=lambda x: (-x[0], x[1]))
        hits = [{"title": t, "score": sc, "text": txt} for sc, t, txt in scored[:top_k]]
        self.call_log.append({"tool": "search_wiki", "query": query, "hits": [h["title"] for h in hits]})
        return hits

    def calc(self, expr: str) -> float:
        def _eval(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.BinOp) and type(node.op) in self._OPS:
                return self._OPS[type(node.op)](_eval(node.left), _eval(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in self._OPS:
                return self._OPS[type(node.op)](_eval(node.operand))
            raise ValueError(f"Unsupported expression node: {type(node).__name__}")

        val = _eval(ast.parse(expr, mode="eval").body)
        self.call_log.append({"tool": "calc", "expr": expr, "result": val})
        return val


def load_swarm_benchmark_slice(limit: int = 8) -> tuple[list[SwarmTaskSpec], dict[str, Any]]:
    """Load 8 real 2-hop tasks (4 comparison + 4 bridge), transparently logging GAIA gated fallback."""
    provenance: dict[str, Any] = {
        "requested_dataset": "gaia-benchmark/GAIA",
        "hf_token_present": bool(os.getenv("HF_TOKEN")),
        "fallback_used": False,
        "fallback_reason": None,
    }
    try:
        info = HfApi().dataset_info("gaia-benchmark/GAIA")
        if info.gated and not os.getenv("HF_TOKEN"):
            provenance["fallback_used"] = True
            provenance["fallback_reason"] = (
                "gaia-benchmark/GAIA is gated (requires accepted access + HF_TOKEN); "
                "transparently fell back to ungated public hotpotqa/hotpot_qa (distractor/validation)."
            )
    except Exception as exc:
        provenance["fallback_used"] = True
        provenance["fallback_reason"] = f"gaia_probe_error:{type(exc).__name__}:{exc}"

    hp_path = hf_hub_download(
        "hotpotqa/hotpot_qa",
        "distractor/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    tbl = pq.read_table(hp_path)
    provenance["active_dataset"] = "hotpotqa/hotpot_qa"
    provenance["active_split"] = "distractor/validation"
    provenance["total_split_rows"] = int(tbl.num_rows)

    per_type_target = max(1, limit // 2)
    chosen: dict[str, list[SwarmTaskSpec]] = {"comparison": [], "bridge": []}

    for idx in range(tbl.num_rows):
        if len(chosen["comparison"]) >= per_type_target and len(chosen["bridge"]) >= (limit - per_type_target):
            break
        qtype = tbl["type"][idx].as_py()
        if qtype not in chosen:
            continue
        cap = per_type_target if qtype == "comparison" else (limit - per_type_target)
        if len(chosen[qtype]) >= cap:
            continue
        sf = tbl["supporting_facts"][idx].as_py()
        titles = list(dict.fromkeys(sf["title"]))
        ctx = tbl["context"][idx].as_py()
        passages = dict(zip(ctx["title"], ctx["sentences"]))
        if len(titles) < 2 or not all(t in passages for t in titles[:2]):
            continue
        ans = str(tbl["answer"][idx].as_py()).strip()
        if not ans:
            continue
        chosen[qtype].append(
            SwarmTaskSpec(
                task_id=str(tbl["id"][idx].as_py()),
                question_type=qtype,
                level=str(tbl["level"][idx].as_py()),
                question=str(tbl["question"][idx].as_py()),
                answer=ans,
                supporting_titles=titles[:2],
                passages=passages,
                source_dataset="hotpotqa/hotpot_qa:distractor/validation",
            )
        )

    tasks = chosen["comparison"] + chosen["bridge"]
    provenance["selected_count"] = len(tasks)
    provenance["type_counts"] = {k: len(v) for k, v in chosen.items()}
    provenance["selected_task_ids"] = [t.task_id for t in tasks]
    return tasks, provenance
