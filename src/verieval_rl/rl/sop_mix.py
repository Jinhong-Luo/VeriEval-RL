"""基于组内真实访问数、动作分支和非零信号的混合估计器。"""

from .sop_credit import EPS, gigpo, nodes, rms
from .sop_objectives import advantages


def mix(keys, actions, groups, outcome, graph, mode="adaptive", *, balance=True):
    """同一批实际动作上等 RMS。自适应无有效图时保持原 GRPO，不插入伪更新。"""
    if mode not in ("adaptive", "no_visits", "no_coverage", "fixed25", "fixed50", "fixed75"):
        raise ValueError("未知混合规则")
    scale = rms(outcome) / rms(graph) if balance and rms(graph) > EPS else 1.
    result = [row.copy() for row in outcome]
    alphas = []
    for edges in nodes(keys, groups).values():
        n = len({i for i, _ in edges})
        k = len({actions[i][t] for i, t in edges})
        active = sum(abs(graph[i][t]) > EPS for i, t in edges) / len(edges)
        if mode.startswith("fixed"):
            alpha = int(mode[-2:]) / 100
        else:
            confidence = 1. if mode == "no_visits" else n / (n+2)
            support = 1. if mode == "no_coverage" else active
            alpha = confidence * support if k >= 2 and n >= 2 else 0.
        alphas.extend([alpha] * len(edges))
        for i, t in edges:
            result[i][t] = alpha * scale * graph[i][t] + (1-alpha) * outcome[i][t]
    return result, dict(alpha=sum(alphas)/len(alphas), graph_scale=scale)


def credit(mode, keys, actions, groups, rewards):
    if mode in ("grpo", "graft"):
        return advantages(mode, keys, rewards, groups), {}
    if mode == "gigpo":
        return gigpo(keys, rewards, groups), {}
    outcome = advantages("grpo", keys, rewards, groups)
    graph = advantages("graft", keys, rewards, groups)
    return mix(keys, actions, groups, outcome, graph, mode)
