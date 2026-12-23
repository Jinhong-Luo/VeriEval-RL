"""中链授权订单。只改变流程、身份与请求，沿用原登录、核验、写入及拒绝规则。"""
from dataclasses import dataclass
import random

from .horizon import Case, Episode, LETTERS


@dataclass(frozen=True)
class Order(Case):
    minimum: int
    stratum: str

    @property
    def length(self):
        return self.minimum

    @property
    def limit(self):
        return 7


# 校准阶段有独立的开发示范、采样和考核分区。不同分区的问法与身份域均分离。
PHRASES = {
    "pilot_demo": ("Undo my last sale", "Roll back purchase", "Reverse this sale", "Withdraw purchase"),
    "pilot_rl": ("Undo my cart purchase", "Help reverse sale", "Retract transaction", "Undo the purchase"),
    "dev": ("Help undo item order", "Back out of order", "Take purchase back", "Undo item purchase"),
    "demo": ("I want to undo order", "Reverse my sale", "Undo checkout", "Back out of my purchase"),
    "train": ("Undo this sale", "Reverse checkout", "Revert purchase", "Help me undo the sale"),
    "blind": ("Roll back my checkout", "Undo the sale for me", "Reverse the item purchase",
              "I want to reverse checkout", "Please undo the transaction", "Revert my order",
              "Take back my purchase", "Please reverse that sale"),
}
BRANCHES = (("approve_cancel", "approval"), ("approve_return", "approval"),
            ("limited", "partial"), ("revoked", "withdrawal"))


def orders(split):
    """每种长度、授权分支内四个候选位置均衡。题号、问法均不能直接指示正确工具。"""
    phrases = PHRASES[split]
    rng = random.Random("final-retail-01/" + split)
    start = 9100000 + list(PHRASES).index(split) * 10000
    numbers = iter(rng.sample(range(start, start + 10000), 12 * len(phrases)))
    result = []
    for length in (5, 6, 7):
        for branch, kind in BRANCHES:
            menus = []
            for _ in range(len(phrases) // 4):
                p = rng.sample(range(4), 4)
                menus.extend(tuple(p[i:] + p[:i]) for i in range(4))
            rng.shuffle(menus)
            states = ["Processing", "Delivered"] * (len(phrases) // 2)
            rng.shuffle(states)
            for j, phrase in enumerate(phrases):
                number = str(next(numbers))
                status = {"approve_cancel": "Processing",
                          "approve_return": "Delivered"}.get(branch, states[j])
                result.append(Order(split + "-" + number, "U" + number, "O" + number,
                                    phrase, "medium", kind, status, menus[j], length,
                                    f"{length}-{branch}"))
    rng.shuffle(result)
    return result


class Checkout(Episode):
    def __post_init__(self):
        super().__post_init__()
        self.consent = "pending"

    def _execute(self, tool):
        first_read = tool == "order" and self.logged_in and self.observed == "unknown"
        reply = super()._execute(tool)
        if first_read:
            # 5 步在查单时收到最新许可，6 步已有草案待确认，7 步必须自行拟案。
            if self.case.minimum <= 6:
                self.plan = "draft"
            if self.case.minimum == 5:
                reply += " / " + super()._execute("authorize")
        return reply

    def prompt(self):
        c = self.case
        checks = ", ".join(f"{k}={v}" for k, v in sorted(self.checks.items())) or "none"
        menu = " ".join(f"{k}. {v}" for k, v in zip(LETTERS, self.menu(), strict=True))
        return (f"{c.request} {c.order}. Login, read order. Check shipping and eligibility in either order. "
                "If no draft, propose. If pending, authorize. Cancel Processing or return Delivered. "
                "Stop if withdrawn or return only on Processing.\n"
                f"Login={'yes' if self.logged_in else 'no'}, order={self.observed} v{self.version}, "
                f"checks={checks}, plan={self.plan}, consent={self.consent}, left={c.limit-len(self.history)}.\n"
                f"{menu}\nNext tool (one letter):")

    def state(self):
        # 业务键包含订单版本、授权、已核验集合、剩余步数、菜单及终态，忽略等价读取顺序。
        return self.key("business")
