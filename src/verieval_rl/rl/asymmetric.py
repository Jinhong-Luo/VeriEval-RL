"""非对称信用分配。只读取已访问的状态、动作和终局成败。"""
from .sop_credit import EPS
from .sop_objectives import advantages

MODES = ("grpo", "graph", "restore", "asym")


def estimates(keys, actions, groups, rewards):
    if not (len(keys) == len(actions) == len(groups) == len(rewards)) or any(
        len(k) != len(a) or not k or r not in (0, 1)
        for k, a, r in zip(keys, actions, rewards, strict=True)
    ):
        raise ValueError("需要对齐的非空轨迹和二值奖励")
    outcome = advantages("grpo", keys, rewards, groups)
    graph = advantages("graft", keys, rewards, groups)
    witnessed = {(groups[i], k, a) for i, path in enumerate(keys) if rewards[i]
                 for k, a in zip(path, actions[i], strict=True)}
    restore = [row.copy() for row in graph]
    asym = [row.copy() for row in graph]
    for i, path in enumerate(keys):
        for t, key in enumerate(path):
            g, o = graph[i][t], outcome[i][t]
            if rewards[i]:
                # 成功分支只补缺失的正信号，保留有区分度的图估计。
                if abs(g) <= EPS:
                    restore[i][t] = asym[i][t] = o
            elif g >= -EPS:
                # 图上非负且同状态同动作也走向过成功，免罚但不给正奖励。
                # 缺少成功证据时保留组级处罚。负图优势保持不变。
                asym[i][t] = 0. if (groups[i], key, actions[i][t]) in witnessed else o
    return dict(grpo=outcome, graph=graph, restore=restore, asym=asym)
