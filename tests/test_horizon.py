"""合成任务的独立终态核验、状态隔离和全动作图计数。"""

import json
from collections import Counter, defaultdict
from copy import copy, deepcopy
from dataclasses import replace
from itertools import permutations

from verieval_rl.adapters.ecom_sop.horizon import Episode, cases


def play(ep, *tools):
    for name in tools:
        ep.step(ep.menu().index(name))
    return ep


def fixture(kind):
    return next(c for c in cases("test") if c.kind == kind)


def expected(case):
    """只看冻结初始条件和通知类型，不用环境的决策函数。"""
    delivered = case.initial == "Delivered" or case.kind == "drift"
    if case.kind in ("withdrawal", "conflict") or (case.kind == "partial" and not delivered):
        return "", case.initial
    return ("return", "Refunding") if delivered else ("cancel", "Canceled")


def test_horizon_splits_and_teacher():
    all_cases = []
    for split in ("sft", "train", "dev", "test"):
        batch = cases(split)
        all_cases.extend(batch)
        assert batch == cases(split) and len(batch) == 24
        for offset, tier in enumerate(("short", "medium", "long")):
            group = batch[offset::3]
            assert all(c.tier == tier for c in group)
            for slot in range(4):
                assert Counter(c.permutation[slot] for c in group) == dict.fromkeys(range(4), 2)
        for c in batch:
            ep = Episode(c)
            while not ep.done:
                assert c.id not in ep.prompt()
                ep.step(ep.teacher())
            row = ep.result()
            assert row["pass"] and not row["invalid"] and not row["redundant"]
            assert (row["mutation"], row["status"]) == expected(c)
            assert len(ep.history) == c.length <= c.limit - 2
    for attr in ("id", "user", "order"):
        assert len({getattr(c, attr) for c in all_cases}) == 96


def test_equal_visible_states_and_equivalent_paths():
    c = fixture("approval")
    orders = list(permutations(("product", "shipping", "eligibility")))
    episodes = [play(Episode(c), "login", "order", *seq) for seq in orders]
    assert len({ep.prompt() for ep in episodes}) == 1
    assert len({ep.key("prefix") for ep in episodes}) == 6
    for mode in ("business", "hybrid"):
        assert len({ep.key(mode) for ep in episodes}) == 1
    for ep in episodes:
        play(ep, "propose", "authorize")
        ep.step(ep.teacher())
        assert ep.result()["pass"]


def test_failure_repair_and_budget():
    c = fixture("direct")
    a = play(Episode(c), "order", "login")
    b = play(Episode(c), "login", "login")
    assert a.prompt() == b.prompt() and a.key("business") == b.key("business")
    assert a.key("hybrid") != b.key("hybrid")
    for ep in (a, b):
        play(ep, "order")
        ep.step(ep.teacher())
        assert ep.result()["pass"]
    assert a.result()["invalid"] == 1 and not a.result()["redundant"]
    assert b.result()["redundant"] == 1 and not b.result()["invalid"]
    slow = play(Episode(c), *(["login"] * c.limit))
    assert slow.result()["error"] == "timeout"
    assert play(Episode(c), "cancel").result()["error"] == "prerequisite"


def test_isolate_identity_version_authorization_and_budget():
    c = fixture("approval")
    base = play(Episode(c), "login", "order")
    for mode in ("prefix", "business", "hybrid"):
        for field in ("order", "user"):
            other = play(Episode(replace(c, **{field: "different"})), "login", "order")
            assert other.key(mode) != base.key(mode)
        for name, value in (("version", 2), ("consent", "withdrawn"), ("checks", {"shipping": "ok"}),
                            ("history", base.history + [("order", "repeat")])):
            other = deepcopy(base)
            setattr(other, name, value)
            assert other.key(mode) != base.key(mode)
    changed = play(Episode(fixture("drift")), "login", "order")
    assert changed.observed == "stale" and changed.version == 2
    play(changed, "order")
    assert changed.observed == "Delivered" and changed.redundant == 0


def test_no_future_leakage_or_permission_bypass():
    c = replace(fixture("approval"), initial="Processing")
    twins = [Episode(replace(c, kind=k)) for k in
             ("approval", "withdrawal", "partial", "conflict", "revision")]
    assert twins[0].prompt() == Episode(replace(c, initial="Delivered")).prompt()
    for action in ("login", "order", "product", "shipping", "eligibility", "propose", "authorize"):
        assert len({e.prompt() for e in twins}) == 1
        for ep in twins:
            play(ep, action)
    assert len({e.menu() for e in twins[:4]}) == 1
    assert len({e.key("business") for e in twins}) == len(twins)
    for ep in twins[1:4]:
        for action in ("cancel", "return"):
            row = play(deepcopy(ep), action).result()
            assert row["rejected_write"] and not row["pass"] and not row["mutation"]
        assert play(ep, "stop").result()["pass"]
    revision = twins[-1]
    assert play(deepcopy(revision), "cancel").result()["error"] == "prerequisite"
    assert play(revision, "revise", "authorize", "cancel").result()["pass"]


def census(case):
    """按可见观测、后台状态和审计事件动态计数，保留到达各节点的完整前缀条数。"""
    frontier = [(Episode(case), 1)]
    groups = {k: defaultdict(set) for k in ("business", "hybrid")}
    paths = 0
    passed = Counter()
    while frontier:
        successors = {}
        for ep, times in frontier:
            paths += times
            # 同题内，检查策略实际看到的完整文本及决定后续行为的后台订单状态。
            semantic = ep.prompt(), ep.status, ep.mutation
            for mode in groups:
                groups[mode][ep.key(mode)].add(semantic)
            for a in range(4):
                nxt = copy(ep)
                nxt.history = ep.history.copy()
                nxt.checks = ep.checks.copy()
                nxt.step(a)
                if nxt.done:
                    row = nxt.result()
                    if row["pass"]:
                        assert (row["mutation"], row["status"]) == expected(case)
                        passed[len(nxt.history)] += times
                    else:
                        assert not row["mutation"]
                    continue
                # 忽略只读成功和重复，按异常与确认事件保留所有混合键可能需要的历史。
                events = tuple((t, r) for t, r in nxt.history if r not in
                               ("repeat", "ok", "Processing", "Delivered"))
                index = nxt.prompt(), nxt.status, nxt.mutation, events
                if index not in successors:
                    successors[index] = [nxt, 0]
                successors[index][1] += times
        frontier = successors.values()
    assert min(passed) == case.length
    assert passed[case.length] == {"short": 1, "medium": 2, "long": 6}[case.tier]
    out = Counter(tasks=1, prefix=paths, shortest=passed[case.length])
    for mode, table in groups.items():
        out[mode] = len(table)
        out[mode + "_conflicts"] = sum(len(s) > 1 for s in table.values())
    return out


def audit():
    totals = defaultdict(Counter)
    for c in cases("test"):
        totals[c.tier].update(census(c))
    return totals


def test_all_action_paths():
    for counts in audit().values():
        assert counts["business"] < counts["hybrid"] < counts["prefix"]
        assert counts["business_conflicts"] == counts["hybrid_conflicts"] == 0


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
