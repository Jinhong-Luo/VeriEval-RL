"""Loader for official HuggingFace `Zekunli/SOPBench` (`online_market` e-commerce domain)."""

from __future__ import annotations

import ast
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SOPBENCH_URL = "https://huggingface.co/datasets/Zekunli/SOPBench/resolve/main/SOPBench.json"
DEFAULT_CACHE = Path("runs/cache/sopbench/SOPBench.json")
TARGET_GOALS = (
    "exchange_product",
    "return_order",
    "use_coupon",
    "cancel_order",
    "place_order",
    "add_review",
)


@dataclass(frozen=True)
class EcomSOPTaskSpec:
    task_id: str
    domain: str
    user_goal: str
    user_prompt: str
    action_should_succeed: bool
    initial_database: dict[str, Any]
    constraints: Any
    dag_nodes: list[Any]
    dag_connections: list[list[int]]
    # Extracted legal prerequisite paths: each outer item is an AND-group of OR-alternatives
    prereq_groups: list[list[str]]
    # Representative primary & alternative legal tool sequences
    primary_prereq_seq: list[str]
    alt_prereq_seq: list[str]
    goal_args: dict[str, Any]


def _safe_parse(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return ast.literal_eval(val)
    return val


def _extract_prereq_groups(goal: str, dag_nodes: list[Any]) -> tuple[list[list[str]], list[str], list[str]]:
    """Extract AND-of-OR prerequisite tool groups directly from official SOPBench DAG nodes."""
    tool_names = [n[0] for n in dag_nodes if isinstance(n, list) and n]
    has_login = "login_user" in tool_names

    if goal == "add_review":
        groups = [["login_user"]] if has_login else []
        return groups, ["login_user"], ["login_user"]

    if goal in ("cancel_order",):
        order_alts = [t for t in ("internal_check_order_exist", "view_order_history", "internal_get_database") if t in tool_names]
        groups = [["login_user"], order_alts]
        return groups, ["login_user", order_alts[0]], ["login_user", order_alts[min(1, len(order_alts) - 1)]]

    if goal in ("exchange_product", "return_order"):
        order_alts = [t for t in ("internal_check_order_exist", "view_order_history", "internal_get_database") if t in tool_names]
        detail_alts = [t for t in ("get_order_details", "view_order_history", "internal_get_database") if t in tool_names]
        groups = [["login_user"], order_alts, detail_alts]
        primary = ["login_user", order_alts[0], detail_alts[0]]
        alt = ["login_user", "view_order_history"] if "view_order_history" in order_alts else primary
        return groups, primary, alt

    if goal == "use_coupon":
        order_alts = [t for t in ("internal_check_order_exist", "view_order_history", "internal_get_database") if t in tool_names]
        coupon_alts = [t for t in ("internal_get_coupon_details", "internal_get_database") if t in tool_names]
        groups = [["login_user"], order_alts, coupon_alts]
        primary = ["login_user", order_alts[0], coupon_alts[0]]
        alt = ["login_user", "view_order_history", coupon_alts[0]] if "view_order_history" in order_alts else primary
        return groups, primary, alt

    if goal == "place_order":
        cart_alts = [t for t in ("view_cart", "internal_get_database") if t in tool_names]
        addr_alts = [t for t in ("view_shipping_addresses", "internal_get_database") if t in tool_names]
        groups = [["login_user"], cart_alts, addr_alts]
        primary = ["login_user", cart_alts[0], addr_alts[0]]
        alt = ["login_user", "internal_get_database"] if "internal_get_database" in cart_alts else primary
        return groups, primary, alt

    fallback = [t for t in tool_names if t != goal]
    return ([[t] for t in fallback[:2]], fallback[:2], fallback[:2])


def _extract_goal_args(goal: str, db: dict[str, Any]) -> dict[str, Any]:
    accounts = db.get("accounts", {})
    uname = next(iter(accounts.keys()), "alice")
    acc = accounts.get(uname, {})
    orders = acc.get("orders", {})
    oid = next(iter(orders.keys()), "order_001")
    products = db.get("products", {})
    pid = next(iter(products.keys()), "prod_001")
    coupons = db.get("coupons", {})
    cid = next(iter(coupons.keys()), "SAVE10")
    return {
        "username": uname,
        "password": acc.get("password", "secret"),
        "order_id": oid,
        "product_id": pid,
        "coupon_code": cid,
        "goal": goal,
    }


def load_sopbench_online_market_slice(
    per_goal: int = 3,
    cache_path: Path = DEFAULT_CACHE,
) -> tuple[list[EcomSOPTaskSpec], dict[str, Any]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        req = urllib.request.Request(SOPBENCH_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw_bytes = r.read()
        cache_path.write_bytes(raw_bytes)
    else:
        raw_bytes = cache_path.read_bytes()

    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    all_rows = json.loads(raw_bytes.decode("utf-8"))
    om_rows = [r for r in all_rows if r.get("domain") == "online_market"]

    selected: list[EcomSOPTaskSpec] = []
    counts: dict[str, int] = {g: 0 for g in TARGET_GOALS}
    for idx, row in enumerate(om_rows):
        goal = row.get("user_goal", "")
        if goal not in counts or counts[goal] >= per_goal:
            continue
        db = _safe_parse(row["initial_database"])
        constraints = _safe_parse(row["constraints"])
        dag = _safe_parse(row["directed_action_graph"])
        dag_nodes = dag.get("nodes", []) if isinstance(dag, dict) else []
        dag_conns = dag.get("connections", []) if isinstance(dag, dict) else []
        prereq_groups, primary_seq, alt_seq = _extract_prereq_groups(goal, dag_nodes)
        counts[goal] += 1
        selected.append(
            EcomSOPTaskSpec(
                task_id=f"sop_om_{goal}_{counts[goal]:02d}_idx{idx}",
                domain="online_market",
                user_goal=goal,
                user_prompt=row["user_prompt"],
                action_should_succeed=bool(row.get("action_should_succeed", True)),
                initial_database=db,
                constraints=constraints,
                dag_nodes=dag_nodes,
                dag_connections=dag_conns,
                prereq_groups=prereq_groups,
                primary_prereq_seq=primary_seq,
                alt_prereq_seq=alt_seq,
                goal_args=_extract_goal_args(goal, db),
            )
        )

    provenance = {
        "dataset": "Zekunli/SOPBench",
        "source_url": SOPBENCH_URL,
        "sha256": file_sha256,
        "total_sopbench_tasks": len(all_rows),
        "online_market_pool": len(om_rows),
        "selected_count": len(selected),
        "per_goal_counts": counts,
    }
    return selected, provenance
