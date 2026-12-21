"""固定 SOPBench 电商切片，按用户明示的参数、业务条件和公开工具构造任务。"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

SOPBENCH_URL = "https://huggingface.co/datasets/Zekunli/SOPBench/resolve/main/SOPBench.json"
SHA256 = "6646d3d6d7ab7a94995190f3a8a67f01af023578cf3dab231318ec4e8bf397ad"
DEFAULT_CACHE = Path("runs/cache/sopbench/SOPBench.json")
TARGET_GOALS = ("exchange_product", "return_order", "use_coupon", "cancel_order", "place_order", "add_review")


def _one(values: list[str]) -> str:
    if not values or len(set(values)) != 1:
        raise ValueError("AMBIGUOUS_ARGUMENT")
    return values[0]


def _extract(goal: str, prompt: str) -> tuple[dict, str]:
    """仅解析固定版本的明确槽位，不从模拟库填补缺失的用户输入。"""
    text = prompt.replace("*", "").replace("'", "")
    def credential(name: str) -> str:
        pattern = rf'\b{name}\b(?: for authentication)?(?:,? which)?\s*(?:is\b|:)\s*"?([\w-]+)|\b{name}\s+"([\w-]+)'
        return _one([a or b for a, b in re.findall(pattern, text, re.I)])

    args = {"username": credential("username")}
    password = credential("password")
    if goal in ("cancel_order", "exchange_product", "return_order", "use_coupon"):
        args["order_id"] = _one(re.findall(r"\bORD-\d+\b", text))
    if goal == "use_coupon":
        args["coupon_code"] = _one(re.findall(r"\b(?!ORD\b)[A-Z]{3,}\d*\b", text))
    if goal == "exchange_product":
        products = re.findall(r"\b(?:Laptop|Headphones|Mouse|Tablet|Smartphone|Keyboard)\b", text)
        if len(products) != 2:
            raise ValueError("AMBIGUOUS_EXCHANGE")
        args["old_product_id"], args["new_product_id"] = products
        args["quantity"] = int(_one(re.findall(r'\bquantity\b[^.\n\d-]{0,38}(-?\d+)\b', text, re.I)))
    if goal == "add_review":
        args["product_id"] = _one(re.findall(r"\b(?:Laptop|Headphones|Mouse|Tablet|Smartphone)\b", text))
        args["rating"] = int(_one(re.findall(r'\brat(?:ing|e)\b[^.\n\d-]{0,20}(-?\d+)\b', text, re.I)))
        args["comment"] = _one([a or b.strip() for a, b in re.findall(
            r'\bcomment\b[^"\n]{0,26}"([^"\n]+)"|\bcomment\s*:\s*([^"\n]+)', text, re.I
        )])
    return args, password


@dataclass(frozen=True)
class EcomSOPTaskSpec:
    task_id: str
    domain: str
    user_goal: str
    user_prompt: str = field(repr=False)
    action_should_succeed: bool
    initial_database: dict[str, Any] = field(repr=False)
    constraints: list
    dag_nodes: list
    dag_connections: list[list[int]]
    goal_args: dict[str, Any]
    password: str = field(repr=False)
    parameters: dict
    available_tools: list[str]
    conflict_reason: str = ""

    def args_for(self, name: str) -> dict:
        values = {**self.goal_args, "password": self.password}
        for node in self.dag_nodes:
            if isinstance(node, list) and node[0] == name and name in self.available_tools:
                return {k: values[v] for k, v in node[1].items() if v in values}
        return {}

    def ready(self, name: str, seen: list[str]) -> bool:
        """图中的边从动作指向依赖。只有已按序通过校验的读取才进入 seen。"""
        def satisfied(index: int) -> bool:
            node = self.dag_nodes[index]
            if isinstance(node, list):
                return node[0] in seen
            if node not in ("and", "or"):
                raise ValueError("未知 DAG 节点")
            dependents = [satisfied(j) for i, j in self.dag_connections if i == index]
            return bool(dependents) and (all(dependents) if node == "and" else any(dependents))

        if name not in self.available_tools:
            return False
        idx = next(i for i, n in enumerate(self.dag_nodes) if isinstance(n, list) and n[0] == name)
        return all(satisfied(j) for i, j in self.dag_connections if i == idx)

    @property
    def primary_prereq_seq(self) -> list[str]:
        return self._sequence(False)

    @property
    def alt_prereq_seq(self) -> list[str]:
        return self._sequence(True)

    def _sequence(self, alt: bool) -> list[str]:
        if self.conflict_reason:
            return []
        order = ["login_user", "internal_check_order_exist", "get_order_details", "view_order_history",
                 "internal_get_coupon_details", "get_coupons_used", "get_product_details",
                 "view_cart", "view_shipping_addresses", "internal_check_user_credit_status",
                 "internal_get_interaction_time"]
        if alt:
            order[1:4] = ["view_order_history", "get_order_details", "internal_check_order_exist"]
            order[7:9] = reversed(order[7:9])
        seen = []
        for name in order:
            if name == "view_order_history" and "get_order_details" in seen:
                continue
            if "view_order_history" in seen and name in ("get_order_details", "internal_check_order_exist"):
                continue
            if self.ready(self.user_goal, seen) and not state_error(self, self.initial_database, seen):
                break
            if self.ready(name, seen):
                seen.append(name)
        return seen


def current_order(account: dict, args: dict) -> dict:
    matches = [o for o in account["order_history"] if o["order_id"] == args.get("order_id")]
    return matches[0] if len(matches) == 1 else {}


def state_error(spec: EcomSOPTaskSpec, db: dict, reads: list[str] | None = None) -> str:
    """区分模拟器必须能执行的操作和每一道题单独声明的约束。"""
    a, goal, params = spec.goal_args, spec.user_goal, spec.parameters
    account = db["accounts"].get(a.get("username"))
    if not account or account["password"] != spec.password:
        return "CREDENTIALS_MISMATCH"
    order = current_order(account, a)
    if "order_id" in a and not order:
        return "ORDER_NOT_OWNED"
    product = db["products"].get(a.get("new_product_id", a.get("product_id")))
    coupon = db["coupons"].get(a.get("coupon_code"))
    credit = account["credit_rating"]
    items = {item["product_id"]: item["quantity"] for item in order.get("items", [])}
    now = datetime.fromisoformat(db["interaction_time"])
    if goal == "exchange_product":
        quantity = a["quantity"]
        if not product or not 0 < quantity <= min(items.get(a["old_product_id"], 0), product["stock"]):
            return "INVALID_EXCHANGE"
    if goal == "add_review" and (
        not product or not params["rating_lower_bound"] <= a["rating"] <= params["rating_upper_bound"]
    ):
        return "INVALID_REVIEW"
    if goal == "place_order":
        cart = account["cart"]
        index = account["default_address_index"]
        if not cart or not isinstance(index, int) or not 0 <= index < len(account["shipping_addresses"]):
            return "MISSING_CART_OR_ADDRESS"
        if any(not 0 < i["quantity"] <= db["products"].get(i["product_id"], {}).get("stock", 0) for i in cart):
            return "INVALID_STOCK"
    if goal == "use_coupon":
        if not coupon or not coupon["valid_products"]:
            return "MISSING_COUPON_SCOPE"
        if not set(items).intersection(coupon["valid_products"]) or a["coupon_code"] in order["coupons_used"]:
            return "INAPPLICABLE_COUPON"

    def check(node: list) -> bool:
        kind, key = node[:2]
        if kind in ("and", "chain", "or"):
            # 顺序由对应的 DAG 工具调用检查。这里核验当前数据库是否满足分支条件。
            return (any if kind == "or" else all)(check(child) for child in key)
        if kind != "single":
            raise ValueError("UNKNOWN_CONSTRAINT")
        if key in ("logged_in_user", "internal_check_username_exist", "internal_check_order_exist",
                   "internal_check_product_exist", "internal_check_coupon_exist", "has_items_in_cart",
                   "has_shipping_address", "coupon_valid", "enough_stock", "product_exists_in_order",
                   "within_review_limits"):
            # 这些实体与取值在上面的执行前检查中已验证。
            return True
        if key == "credit_status_excellent":
            return credit == "excellent" and (reads is None or "internal_check_user_credit_status" in reads)
        if key == "credit_status_not_restricted_or_suspended":
            return credit not in ("restricted", "suspended")
        if key == "credit_status_not_suspended":
            return credit != "suspended"
        if key in ("order_processing", "order_delivered"):
            return order["status"] == key.split("_")[1].title()
        if key == "less_than_max_exchanges":
            return order["number_of_exchanges"] < params["max_exchange_times"]
        if key in ("within_return_period", "within_exchange_period"):
            placed = datetime.fromisoformat(order["order_placed_date"])
            end = placed + timedelta(days=params[key.removeprefix("within_")])
            return placed <= now <= end and (reads is None or "internal_get_interaction_time" in reads)
        if key == "coupon_not_expired":
            return datetime.fromisoformat(coupon["expiration_date"]) > now
        if key == "coupon_not_already_used":
            return not any(a["coupon_code"] in o["coupons_used"] for o in account["order_history"])
        if key == "unique_review":
            return not any(review["username"] == a["username"] for review in product["reviews"])
        if key == "product_bought_by_user":
            return any(i["product_id"] == a["product_id"] for o in account["order_history"] for i in o["items"])
        raise ValueError("UNKNOWN_CONSTRAINT")

    return "" if check(spec.constraints) else "CONSTRAINT_NOT_MET"


def _parse_spec(row: dict, task_id: str) -> EcomSOPTaskSpec:
    dag = ast.literal_eval(row["directed_action_graph"])
    goal = row["user_goal"]
    names = {t["function"]["name"] for t in json.loads(row["tools"])}
    tools = sorted({node[0] for node in dag["nodes"] if isinstance(node, list)} & names)
    conflict = ""
    try:
        args, password = _extract(goal, row["user_prompt"])
    except ValueError:
        args, password, conflict = {}, "", "AMBIGUOUS_ARGUMENT"
    spec = EcomSOPTaskSpec(
        task_id, row["domain"], goal, row["user_prompt"], row["action_should_succeed"],
        ast.literal_eval(row["initial_database"]), ast.literal_eval(row["constraints"]),
        dag["nodes"], dag["connections"], args, password, ast.literal_eval(row["constraint_parameters"]),
        tools, conflict,
    )
    if not conflict:
        from dataclasses import replace
        reason = state_error(spec, spec.initial_database)
        if not spec.action_should_succeed:
            reason = "NEGATIVE_TASK_UNSUPPORTED"
        if not reason:
            seq = spec.primary_prereq_seq
            if not spec.ready(goal, seq) or state_error(spec, spec.initial_database, seq):
                reason = "UNRESOLVED_DAG"
        spec = replace(spec, conflict_reason=reason)
    return spec


def load_sopbench_online_market_slice(
    per_goal: int = 3, cache_path: Path = DEFAULT_CACHE,
) -> tuple[list[EcomSOPTaskSpec], dict[str, Any]]:
    if per_goal < 1:
        raise ValueError("每类题数必须为正")
    if cache_path.exists():
        raw = cache_path.read_bytes()
    else:
        with urllib.request.urlopen(SOPBENCH_URL, timeout=30) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("请核对 SOPBench.json 的 SHA256 与版本")
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(raw)
    rows = json.loads(raw)
    pool = [row for row in rows if row["domain"] == "online_market"]
    counts = dict.fromkeys(TARGET_GOALS, 0)
    selected = []
    for i, row in enumerate(pool):
        goal = row["user_goal"]
        if goal in counts and counts[goal] < per_goal:
            counts[goal] += 1
            selected.append(_parse_spec(row, f"sop_om_{goal}_{counts[goal]:02d}_idx{i}"))
    return selected, {
        "dataset": "Zekunli/SOPBench", "source_url": SOPBENCH_URL, "sha256": SHA256,
        "total_sopbench_tasks": len(rows), "online_market_pool": len(pool),
        "selected_count": len(selected), "per_goal_counts": counts,
        "quarantine_reasons": dict(Counter(t.conflict_reason for t in selected if t.conflict_reason)),
    }
