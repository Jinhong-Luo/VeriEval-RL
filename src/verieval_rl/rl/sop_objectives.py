"""受限工具策略的结果优势、图上步级优势与裁剪损失。

依据 DeepSeekMath §4.1.2 和 GRAFT (arXiv:2609.28963) 式 (3)–(11)。
每步只有一个采样 token，GRPO-C 的步内几何平均就是该 token 的概率比。
两组都按轨迹等权，参考策略 KL 系数为 0。
"""

from __future__ import annotations

from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from math import isfinite, sqrt
from statistics import fmean

import torch


def _normalize(values: list[float], *, on_state: bool = False) -> list[float]:
    # 式 (11) 的单出边特例。GRPO 的单样本组没有可比较的结果。
    center = 0.0 if on_state and len(values) == 1 else fmean(values)
    scale = sqrt(fmean((v - center) ** 2 for v in values))
    if scale < 1e-14:
        return [0.0] * len(values)
    return [(v - center) / (scale + 1e-8) for v in values]


def _future_gae(start, hops, outgoing, target, td, decay):
    """从当前边的终点向外逐层展开，每层中每个原始边实例只算一次。"""
    frontier = {start} if start is not None else set()
    total = 0.0
    for k in range(1, hops + 1):
        if not frontier or not decay:
            break
        edges = [edge for u in frontier for edge in outgoing[u]]
        total += decay**k * fmean(td[edge] for edge in edges)
        frontier = {target[e] for e in edges if target[e] is not None}
    return total


def _graph_group(indices, keys, rewards, gamma, lam, result):
    outgoing = defaultdict(list)
    target = {}
    for i in indices:
        for t, u in enumerate(keys[i]):
            edge = (i, t)
            outgoing[u].append(edge)
            target[edge] = keys[i][t + 1] if t + 1 < len(keys[i]) else None

    # 状态键包含剩余步数，因此可按依赖顺序精确解 Bellman 方程，允许 γ=1。
    deps = {u: {target[e] for e in edges if target[e] is not None}
            for u, edges in outgoing.items()}
    try:
        order = list(TopologicalSorter(deps).static_order())
    except CycleError as exc:
        raise ValueError("状态图有环，请把剩余步数加入状态键") from exc

    value, td = {}, {}
    for u in order:
        # 式 (5)–(7) 的经验概率按原始转移次数加权。每条轨迹有独立终点。
        returns = {e: gamma * (rewards[e[0]] if target[e] is None else value[target[e]])
                   for e in outgoing[u]}
        value[u] = fmean(returns.values())
        td.update({e: v - value[u] for e, v in returns.items()})

    # 若每个可达节点的全部出边均参与精确 Bellman 拟合，逐层残差均值为零。
    # 仍按式 (9)–(10) 计算，避免把单条轨迹后续动作的奖惩带回公共前缀。
    for edges in outgoing.values():
        raw = []
        for e in edges:
            i, t = e
            tail = _future_gae(target[e], len(keys[i]) - t - 1, outgoing, target, td, gamma * lam)
            raw.append(td[e] + tail)
        for (i, t), adv in zip(edges, _normalize(raw, on_state=True), strict=True):
            result[i][t] = adv


def advantages(
    mode: str, keys: list[list[str]], rewards: list[float], groups: list[str],
    *, gamma: float = 1.0, lam: float = 0.95,
) -> list[list[float]]:
    """按同题采样组隔离，keys[i][t] 为执行第 t 个动作前的完整业务状态。"""
    if mode not in ("grpo", "graft"):
        raise ValueError("优势模式应为 grpo 或 graft")
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("gamma 和 lam 应在 [0, 1] 范围内")
    if len(keys) != len(groups) or len(keys) != len(rewards):
        raise ValueError("状态轨迹、奖励和采样组数量不一致")
    if not all(isfinite(r) for r in rewards):
        raise ValueError("终局奖励必须是有限数值")
    by_group = defaultdict(list)
    for i, group in enumerate(groups):
        if keys[i]:
            by_group[group].append(i)
    result = [[0.0] * len(path) for path in keys]
    for indices in by_group.values():
        if mode == "grpo":
            scores = _normalize([rewards[i] for i in indices])
            for i, score in zip(indices, scores, strict=True):
                result[i] = [score] * len(keys[i])
        else:
            _graph_group(indices, keys, rewards, gamma, lam, result)
    return result


def policy_loss(logp, old_logp, adv, mask, clip=0.2) -> torch.Tensor:
    """计算负的裁剪策略目标。每行只平均实际采样的动作，忽略空行。"""
    if logp.ndim != 2 or not (logp.shape == old_logp.shape == adv.shape == mask.shape):
        raise ValueError("策略分数、优势和掩码必须是同形二维张量")
    if not 0 <= clip < 1:
        raise ValueError("clip 应在 [0, 1) 范围内")
    active = mask.bool()
    # 在指数运算前清除填充位，包括可能出现的 -inf。旧分数及优势均视为常数。
    dtype = torch.promote_types(logp.dtype, torch.float32)
    current = logp.to(dtype).masked_fill(~active, 0.0)
    previous = old_logp.detach().to(dtype).masked_fill(~active, 0.0)
    weight = adv.detach().to(dtype).masked_fill(~active, 0.0)
    ratio = (current - previous).exp()
    gain = torch.minimum(ratio * weight, ratio.clamp(1 - clip, 1 + clip) * weight)
    lengths = active.sum(dim=1)
    per_row = gain.sum(dim=1) / lengths.clamp_min(1)
    return -per_row.sum() / (lengths > 0).sum().clamp_min(1)
