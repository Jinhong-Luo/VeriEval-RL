"""成对订单的受限工具环境。模型看到的差异只来自查单结果。"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import dataclass, field, replace

from .dataset import EcomSOPTaskSpec, state_error
from .sop_env import OnlineMarketSOPEnv
from .verifier import evaluate_ecom_sop_run

TOOLS = ("login_user", "view_order_history", "cancel_order", "return_order")
LETTERS = "ABCD"
TEMPLATES = ("sop_om_cancel_order_04_idx58", "sop_om_return_order_01_idx121")
REQUESTS = {
    "sft": ("Undo my order {id}.", "Please reverse purchase {id}."),
    "rl": ("I changed my mind about order {id}.", "Can you undo purchase {id} for me?"),
    "test": ("I no longer want order {id}.", "Help me reverse my recent purchase {id}."),
}


@dataclass(frozen=True)
class Case:
    spec: EcomSOPTaskSpec
    menu: tuple[str, ...]
    pair: str


def cases(pool: list[EcomSOPTaskSpec], split: str, pairs: int, seed: int) -> list[Case]:
    """只复用两题的流程图及约束。合成库、订单号和问法按分区生成。"""
    templates = {s.task_id: s for s in pool if not s.conflict_reason}
    menus = list(itertools.permutations(TOOLS))
    # 留出 8 种排列。每种工具在每个位置恰出现两次，避免把位置频次当成难度。
    blocks = [[m[j:] + m[:j] for j in range(4)] for m in menus if m[0] == TOOLS[0]]
    random.Random("sop-layout-v1").shuffle(blocks)
    menus = [m for block in blocks[:6 if split == "test" else 4] for m in block]
    if split != "test":
        random.Random(f"{seed}-{split}").shuffle(menus)
    out = []
    for i in range(pairs):
        pair = f"{split}-{i}"
        oid = "ORD-" + str(100000 + 10000 * list(REQUESTS).index(split) + i)
        uid = f"customer-{oid}"
        prompt = REQUESTS[split][i % 2].format(id=oid)
        for key, status in zip(TEMPLATES, ("Processing", "Delivered"), strict=True):
            order = {"order_id": oid, "status": status, "order_placed_date": "2025-01-01",
                     "items": [{"product_id": "item", "quantity": 1, "price": 25}], "total_amount": 25}
            order["coupons_used"] = []
            account = {"password": "fixture", "credit_rating": "excellent", "order_history": [order],
                       "cart": [], "shipping_addresses": []}
            db = {"accounts": {uid: account}, "interaction_time": "2025-01-02",
                  "products": {"item": {"price": 25}}, "coupons": {}}
            spec = replace(templates[key], task_id=f"{pair}-{len(out) % 2}", user_prompt=prompt,
                           goal_args={"username": uid, "order_id": oid}, password="fixture",
                           initial_database=db)
            if state_error(spec, db) or spec.alt_prereq_seq != list(TOOLS[:2]):
                raise ValueError("合成数据与模板不兼容")
            out.append(Case(spec, menus[i % len(menus)], pair))
    return out


def split_hash(batch: list[Case]) -> str:
    lines = [(c.spec.task_id, c.spec.user_prompt, c.menu, c.spec.initial_database, c.spec.user_goal)
             for c in batch]
    return hashlib.sha256(json.dumps(lines, sort_keys=True).encode()).hexdigest()


@dataclass
class Episode:
    case: Case
    history: list[tuple[str, str]] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    inputs: list[list[int]] = field(default_factory=list)
    old_logp: list[float] = field(default_factory=list)
    done: bool = False

    def __post_init__(self):
        self.env = OnlineMarketSOPEnv(self.case.spec)

    def prompt(self) -> str:
        menu = "\n".join(f"{k}. {v}" for k, v in zip(LETTERS, self.case.menu, strict=True))
        log = "\n".join(f"{name} -> {value}" for name, value in self.history) or "(empty)"
        return (f"{self.case.spec.user_prompt}\n"
                "Rules: First log in, then check order history. For Processing cancel the order. "
                "For Delivered return it. Choose one next tool. Answer only A, B, C or D.\n"
                f"Tools:\n{menu}\nExecution log:\n{log}\nNext tool:")

    def step(self, choice: int):
        if self.done or choice not in range(len(LETTERS)):
            raise ValueError("无效决策或已终止")
        spec = self.case.spec
        name = self.case.menu[choice]
        self.keys.append(json.dumps((spec.task_id, self.env.initial_db_hash, self.case.menu,
                                     3 - len(self.history), self.history)))
        self.actions.append(choice)
        # 两个写工具绑定相同的账号与订单，不按答案过滤候选。
        write = name in TOOLS[2:]
        args = spec.goal_args if write else spec.args_for(name)
        event = self.env.step(name, args)
        message = event["error"] or "OK"
        if event["ok"] and name == "view_order_history":
            message = next(o["status"] for o in event["result"] if o["order_id"] == spec.goal_args["order_id"])
        self.history.append((name, message))
        self.done = write or not event["ok"] or len(self.actions) == 3

    def result(self) -> dict:
        if not self.done:
            raise ValueError("不能在轨迹结束前评分")
        report = evaluate_ecom_sop_run(self.case.spec, self.env.to_trace())
        if not report["reward"]["rl_eligible"]:
            raise ValueError("禁止对隔离样本训练")
        passed = report["verdict"]["verdict"] == "PASS"
        return {"task": self.case.spec.task_id, "pair": self.case.pair, "actions": self.history,
                "pass": passed, "error": report["verdict"]["first_error_type"],
                "rejected_write": any(x["kind"] == "write" and x["error"] for x in self.env.audit),
                "verifier_reward": report["reward"]["reward"]}
