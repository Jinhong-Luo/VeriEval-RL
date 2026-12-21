"""在相同采样组上比较结果监督和状态监督。只读取决策前状态、采样动作和终局回报。"""

from collections import Counter, defaultdict
from math import sqrt
from statistics import fmean

from .sop_objectives import _normalize, advantages

EPS = 1e-7


def nodes(keys, groups):
    visits = defaultdict(list)
    for i, (path, group) in enumerate(zip(keys, groups, strict=True)):
        for t, key in enumerate(path):
            visits[group, key].append((i, t))
    return visits


def gigpo(keys, rewards, groups, gamma=1., omega=1.):
    """末步奖励，按访问实例标准化同状态的折扣回报，再加到整轨优势。"""
    result = advantages("grpo", keys, rewards, groups, gamma=gamma)
    for edges in nodes(keys, groups).values():
        local = _normalize([gamma ** (len(keys[i]) - t - 1) * rewards[i] for i, t in edges])
        for (i, t), a in zip(edges, local, strict=True):
            result[i][t] += omega * a
    return result


def graph_stats(keys, actions, groups, graph):
    visits = nodes(keys, groups)
    sizes = Counter(map(len, visits.values()))
    branches = Counter(len({actions[i][t] for i, t in edges}) for edges in visits.values())
    live = sum(any(abs(graph[i][t]) > EPS for i, t in edges) for edges in visits.values())
    steps = sum(map(len, keys))
    return dict(steps=steps, states=len(visits), visits=dict(sizes), branches=dict(branches),
                merge=1 - len(visits) / steps, singleton=sizes[1] / len(visits),
                one_action=branches[1] / len(visits), informative=live / len(visits))


def rms(matrix):
    return sqrt(fmean(x * x for row in matrix for x in row))
