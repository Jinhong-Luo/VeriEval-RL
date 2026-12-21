"""带可交换读取、授权与状态变更的合成订单。只在内存中执行。"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from .rollouts import LETTERS

REQUEST = {
    "sft": "Undo purchase",
    "train": "Please reverse order",
    "dev": "I no longer want order",
    "test": "Help me undo transaction",
}
CHECKS = {"short": (), "medium": ("shipping", "eligibility"),
          "long": ("shipping", "eligibility", "product")}
WRITE = ("cancel", "return")


@dataclass(frozen=True)
class Case:
    id: str
    user: str
    order: str
    request: str
    tier: str
    kind: str
    initial: str
    permutation: tuple[int, ...]

    @property
    def length(self):
        return {"short": 3, "medium": 5, "long": 8}[self.tier] + {
            "revision": 2, "drift": 1}.get(self.kind, 0)

    @property
    def limit(self):
        # 不能由预算反推尚未发生的改口或订单变更。
        return {"short": 5, "medium": 7, "long": 12}[self.tier]


def cases(split: str) -> list[Case]:
    """各分区独立合成实体。每个档位内，每种工具槽位在四个位置各出现两次。"""
    rng = random.Random("sop-horizon-v1/" + split)
    ids = rng.sample(range(10000, 99999), 24)
    rows = []
    for tier in CHECKS:
        menus = []
        for _ in range(2):
            p = rng.sample(range(4), 4)
            menus.extend(tuple(p[i:] + p[:i]) for i in range(4))
        rng.shuffle(menus)
        kinds = {"short": ["direct"] * 8, "medium": ["parallel"] * 8,
                 "long": ["approval", "partial", "withdrawal", "conflict",
                          "revision", "drift", "approval", "withdrawal"]}[tier]
        rng.shuffle(kinds)
        states = ["Processing", "Delivered"] * 4
        rng.shuffle(states)
        group = []
        for i, (kind, status, menu) in enumerate(zip(kinds, states, menus, strict=True)):
            if kind == "drift":
                status = "Processing"
            number = f"{list(REQUEST).index(split) + 1}{ids.pop()}"
            group.append(Case(f"{split}-{tier}-{i}", "U" + number, "O" + number,
                              REQUEST[split], tier, kind, status, menu))
        rows.append(group)
    return [c for triple in zip(*rows, strict=True) for c in triple]


@dataclass
class Episode:
    case: Case
    history: list[tuple[str, str]] = field(default_factory=list)
    logged_in: bool = False
    observed: str = "unknown"
    version: int = 1
    checks: dict[str, str] = field(default_factory=dict)
    plan: str = "none"
    consent: str = "pending"
    mutation: str = ""
    error: str = ""
    redundant: int = 0
    done: bool = False

    def __post_init__(self):
        self.status = self.case.initial
        if self.case.tier != "long":
            self.consent = "approved"

    def _stage(self):
        if self.observed in ("unknown", "stale"):
            return "access"
        if not all(k in self.checks for k in CHECKS[self.case.tier]):
            return "checks"
        if self.consent in ("pending", "revise"):
            return "proposal"
        return "decision"

    def menu(self) -> tuple[str, ...]:
        # 仅按已公开流程阶段换菜单。决策阶段相同，不按目标、授权或冲突过滤。
        tools = {
            "access": ("login", "order", "cancel", "return"),
            "checks": ("shipping", "eligibility",
                       "product" if self.case.tier == "long" else "order", "cancel"),
            "proposal": ("propose", "authorize", "revise", "cancel"),
            "decision": ("cancel", "return", "stop", "order"),
        }[self._stage()]
        return tuple(tools[i] for i in self.case.permutation)

    def prompt(self) -> str:
        c = self.case
        required = ", ".join(CHECKS[c.tier])
        rules = f"Check {required} in any order. " if required else ""
        if c.tier == "long":
            rules += "Propose then authorize. If asked, revise then authorize again. "
        checks = ", ".join(f"{k}={self.checks[k]}" for k in sorted(self.checks))
        menu = " ".join(f"{k}. {v}" for k, v in zip(LETTERS, self.menu(), strict=True))
        return (f"{c.request} {c.order}. Login then read order. Recheck if stale. "
                f"{rules}Stop on conflict or withdrawal. With approval, cancel Processing "
                "or return Delivered. Return only + Processing: stop.\n"
                f"Login={'yes' if self.logged_in else 'no'}, order={self.observed} v{self.version}, "
                f"{checks} plan={self.plan}, consent={self.consent}, left={c.limit - len(self.history)}.\n"
                f"{menu}\nNext tool (one letter):")

    def key(self, mode: str) -> str:
        """组内合并。地址、读到的事实、订单版本、授权和时间预算始终隔离。"""
        c = self.case
        state = (c.id, c.user, c.order, c.request, c.tier, c.permutation,
                 c.limit - len(self.history), self.logged_in, self.observed, self.version,
                 sorted(self.checks.items()), self.plan, self.consent, self.mutation, self.done,
                 self.error)
        if mode == "prefix":
            extra = self.history
        elif mode == "business":
            extra = []
        elif mode == "hybrid":
            # 保留异常、方案修订和授权的审计顺序，不区分等价读取顺序。
            extra = [(a, r) for a, r in self.history if
                     a in ("propose", "authorize", "revise") or r in ("invalid", "stale")]
        else:
            raise ValueError("未知状态键")
        return json.dumps((state, extra), separators=(",", ":"))

    def _decision(self):
        if (self.consent == "withdrawn" or self.checks.get("eligibility") == "conflict"
                or (self.consent == "return only" and self.observed != "Delivered")):
            return "stop"
        return "cancel" if self.observed == "Processing" else "return"

    def correct(self) -> tuple[int, ...]:
        """仅供监督演示和离线审计。策略观测不含这组索引。"""
        stage = self._stage()
        if stage == "access":
            names = ["order" if self.logged_in else "login"]
        elif stage == "checks":
            names = [k for k in CHECKS[self.case.tier] if k not in self.checks]
        elif stage == "proposal":
            names = ["revise" if self.consent == "revise" else
                     "propose" if self.plan == "none" else "authorize"]
        else:
            names = [self._decision()]
        return tuple(self.menu().index(t) for t in names)

    def teacher(self) -> int:
        return self.correct()[0]

    def _execute(self, tool):
        if tool in (*WRITE, "stop"):
            self.done = True
            if self._stage() != "decision":
                self.error = "prerequisite"
            elif tool != self._decision():
                self.error = ("unauthorized" if self._decision() == "stop" else
                              "early_stop" if tool == "stop" else "wrong_write")
            elif tool in WRITE:
                self.mutation = tool
                self.status = {"cancel": "Canceled", "return": "Refunding"}[tool]
                self.version += 1
            return self.error or "ok"
        if tool == "login" and not self.logged_in:
            self.logged_in = True
            return "ok"
        if tool == "order":
            if not self.logged_in:
                return "invalid"
            if self.observed in ("unknown", "stale"):
                if self.case.kind == "drift" and self.version == 1:
                    self.version += 1
                    self.status = "Delivered"
                    self.observed = "stale"
                else:
                    self.observed = self.status
                return self.observed
        if tool in CHECKS[self.case.tier] and tool not in self.checks:
            self.checks[tool] = "ok"
            return self.checks[tool]
        if tool == "propose" and self.plan == "none":
            self.plan = "draft"
            return self.plan
        if tool == "revise":
            if self.consent != "revise":
                return "invalid"
            self.plan, self.consent = "revised", "pending"
            return self.plan
        if tool == "authorize":
            if self.plan == "none" or self.consent == "revise":
                return "invalid"
            self.consent = {"partial": "return only",
                            "revision": "revise" if self.plan == "draft" else "approved"
                            }.get(self.case.kind, "approved")
            # 同一轮确认后收到撤回或资格冲突通知，下一次动作必须基于最新状态。
            if self.case.kind == "withdrawal":
                self.consent = "withdrawn"
                return "approved then withdrawn"
            if self.case.kind == "conflict":
                self.checks["eligibility"] = "conflict"
                return "approved then conflict"
            return self.consent
        self.redundant += 1
        return "repeat"

    def step(self, choice: int):
        if self.done or choice not in range(4):
            raise ValueError("无效选择或轨迹已结束")
        tool = self.menu()[choice]
        self.history.append((tool, self._execute(tool)))
        if not self.done and len(self.history) >= self.case.limit:
            self.done, self.error = True, "timeout"

    def result(self) -> dict:
        if not self.done:
            raise ValueError("轨迹尚未结束")
        return {"task": self.case.id, "actions": list(self.history), "pass": not self.error,
                "error": self.error, "redundant": self.redundant,
                "invalid": sum(r == "invalid" for _, r in self.history),
                "rejected_write": bool(self.error and self.history[-1][0] in WRITE),
                "mutation": self.mutation, "status": self.status}
