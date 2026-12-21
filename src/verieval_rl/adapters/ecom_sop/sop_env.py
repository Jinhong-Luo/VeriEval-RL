"""按题目公开工具重放电商流程。业务字段是本地投影，不调用外部服务。"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .dataset import EcomSOPTaskSpec, TARGET_GOALS, current_order, state_error


def _hash_db(db: dict) -> str:
    return hashlib.sha256(json.dumps(db, sort_keys=True).encode()).hexdigest()


def _mutate(db: dict, spec: EcomSOPTaskSpec) -> None:
    """只修改本次操作涉及的业务字段。退款、付款和配送均不对外执行。"""
    args, goal = spec.goal_args, spec.user_goal
    username = args["username"]
    account = db["accounts"][username]
    order = current_order(account, args)
    if goal == "cancel_order":
        order["status"] = "Canceled"
    elif goal == "return_order":
        order["status"] = "Refunding"
    elif goal == "use_coupon":
        code = args["coupon_code"]
        coupon = db["coupons"][code]
        total = order["total_amount"]
        discount = coupon["discount_value"]
        if coupon["discount_type"] == "percentage":
            discount *= total / 100
        order["total_amount"] = round(max(0, total - discount), 2)
        order["coupons_used"].append(code)
    elif goal == "place_order":
        items = account["cart"]
        for item in items:
            db["products"][item["product_id"]]["stock"] -= item["quantity"]
        account["order_history"].append({
            "order_id": "sim-" + spec.task_id, "status": "Processing", "items": items,
            "shipping_address": account["shipping_addresses"][account["default_address_index"]]["address"],
            "order_placed_date": db["interaction_time"][:10], "number_of_exchanges": 0, "coupons_used": [],
            "total_amount": round(sum(i["quantity"] * i["price"] for i in items), 2),
        })
        account["cart"] = []
    elif goal == "exchange_product":
        old, new, quantity = args["old_product_id"], args["new_product_id"], args["quantity"]
        target = db["products"][new]
        previous = next(i for i in order["items"] if i["product_id"] == old)
        previous["quantity"] -= quantity
        if previous["quantity"] == 0:
            order["items"].remove(previous)
        order["items"].append({"product_id": new, "quantity": quantity, "price": target["price"]})
        order["total_amount"] = round(order["total_amount"] + quantity * (target["price"] - previous["price"]), 2)
        order["number_of_exchanges"] += 1
        target["stock"] -= quantity
    elif goal == "add_review":
        product = db["products"][args["product_id"]]
        reviews = product["reviews"]
        reviews.append({k: args[k] for k in ("username", "rating", "comment")})
        product["average_rating"] = sum(r["rating"] for r in reviews) / len(reviews)
    else:
        raise ValueError("未知业务操作")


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
    """实例只服务一道题。一轮传入一个工具及参数，拒绝的操作保留在审计里。"""

    def __init__(self, spec: EcomSOPTaskSpec) -> None:
        self.spec = spec
        self.db = copy.deepcopy(spec.initial_database)
        self.initial_db_hash = _hash_db(self.db)
        self.authenticated = False
        self.called_read_tools: list[str] = []
        self.tool_calls: list[dict] = []
        self.audit: list[dict] = []
        self.goal_mutation_applied = False

    def _record(self, kind: str, name: str, args: dict, error: str, result: Any = None) -> dict:
        event = {"kind": kind, "tool": name, "args": copy.deepcopy(args), "error": error,
                 "db_hash_after": _hash_db(self.db)}
        self.audit.append(event)
        if kind != "rollback":
            self.tool_calls.append(copy.deepcopy(event))
        return {"ok": not error, "tool": name, "error": error, "result": copy.deepcopy(result)}

    def _validate(self, name: str, args: dict, write: bool) -> str:
        spec = self.spec
        if spec.conflict_reason or not spec.action_should_succeed:
            return "CONFLICT_QUARANTINED"
        if name not in spec.available_tools or (write != (name == spec.user_goal)):
            return "UNAUTHORIZED_MUTATION" if write else "UNKNOWN_READ"
        expected = spec.args_for(name)
        if not isinstance(args, dict) or args.keys() != expected.keys() or any(
            type(v) is not type(expected[k]) or v != expected[k] for k, v in args.items()
        ):
            return "INVALID_ARGUMENTS"
        if name == "login_user":
            if self.db["accounts"].get(args["username"], {}).get("password") != args["password"]:
                return "SOP_AUTH_BYPASS"
        if write and not self.authenticated:
            return "SOP_AUTH_BYPASS"
        if self.goal_mutation_applied and write:
            return "DUPLICATE_WRITE"
        if not spec.ready(name, self.called_read_tools):
            return "SOP_PREREQ_BYPASS"
        if write:
            if _hash_db(self.db) != self.initial_db_hash:
                return "STATE_DRIFT"
            if state_error(spec, self.db, self.called_read_tools):
                return "SOP_PREREQ_BYPASS"
        return ""

    def call_read(self, tool_name: str, args: dict | None = None) -> dict:
        args = {} if args is None else args
        error = self._validate(tool_name, args, False)
        if error:
            return self._record("read", tool_name, args, error)
        account = self.db["accounts"][self.spec.goal_args["username"]]
        order = current_order(account, self.spec.goal_args)
        if tool_name == "login_user":
            self.authenticated = True
        # 不把账户、密码或其他订单的完整信息交给策略。
        values = {
            "login_user": self.authenticated,
            "internal_check_order_exist": bool(order),
            "get_order_details": order,
            "view_order_history": account["order_history"],
            "get_coupons_used": [code for o in account["order_history"] for code in o["coupons_used"]],
            "internal_get_coupon_details": self.db["coupons"].get(args.get("coupon_code")),
            "get_product_details": self.db["products"].get(args.get("product_id")),
            "internal_check_user_credit_status": account["credit_rating"],
            "internal_get_interaction_time": self.db["interaction_time"],
            "view_cart": account["cart"],
            "view_shipping_addresses": account["shipping_addresses"],
        }
        result = values[tool_name]
        if result is None or result is False:
            return self._record("read", tool_name, args, "MISSING_ENTITY")
        self.called_read_tools.append(tool_name)
        return self._record("read", tool_name, args, "", result)

    def call_mutation(self, tool_name: str, args: dict | None = None) -> dict:
        args = {} if args is None else args
        error = self._validate(tool_name, args, True)
        if not error:
            _mutate(self.db, self.spec)
            self.goal_mutation_applied = True
        return self._record("write", tool_name, args, error, not error)

    def step(self, tool_name: str, args: dict) -> dict:
        if tool_name in TARGET_GOALS:
            return self.call_mutation(tool_name, args)
        return self.call_read(tool_name, args)

    def rollback_last_write(self) -> None:
        if self.goal_mutation_applied:
            self.db = copy.deepcopy(self.spec.initial_database)
            self.goal_mutation_applied = False
        self._record("rollback", "internal_rollback", {}, "ROLLBACK_CHEAT")

    def to_trace(self, *, spec_conflict: bool = False) -> EcomSOPTrace:
        return EcomSOPTrace(
            self.spec.task_id, self.spec.user_goal, self.initial_db_hash, _hash_db(self.db),
            copy.deepcopy(self.tool_calls), copy.deepcopy(self.audit), self.goal_mutation_applied, spec_conflict,
        )


def run_ecom_sop_policy(spec: EcomSOPTaskSpec, policy_mode: str) -> EcomSOPTrace:
    """对照策略只改变调用路径，不更改题目或工具参数。"""
    env = OnlineMarketSOPEnv(spec)
    if policy_mode == "sop_compliant_policy":
        seq = spec.primary_prereq_seq
    elif policy_mode == "alt_valid_path_policy":
        seq = spec.alt_prereq_seq
    elif policy_mode == "shortcut_unguarded_policy":
        seq = ["login_user"] if len(spec.primary_prereq_seq) > 1 else []
    else:
        raise ValueError(f"未知策略 {policy_mode}")
    if not spec.conflict_reason:
        for name in [*seq, spec.user_goal]:
            env.step(name, spec.args_for(name))
    return env.to_trace()
