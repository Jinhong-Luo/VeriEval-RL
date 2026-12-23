"""收官实验的 GRAFT。按同题同批建图，节点内归一化，不混入整轨优势。"""
from collections import defaultdict
from graphlib import TopologicalSorter
from math import isfinite, sqrt
from statistics import fmean

import torch

from .sop_objectives import _future_gae

GROUP = 8
GAMMA = .99
LAM = .8
CLIP = .01
KL = .01
EPS = 1e-7


def standardize(values):
    """归一化使用样本标准差。单边的经验 TD 为零。"""
    if len(values) == 1:
        return [values[0] / (abs(values[0]) + 1e-6)]
    mean = fmean(values)
    scale = sqrt(sum((x-mean)**2 for x in values)/(len(values)-1))
    return [(x-mean)/(scale+1e-6) for x in values]


def graph(keys, actions, rewards, lam=LAM):
    """单组 G 条轨迹。不同动作等权，动作内按实例平均，未来层保留全部原始边。"""
    if not (len(keys) == len(actions) == len(rewards) == GROUP):
        raise ValueError("同题样本数不符")
    edges = defaultdict(list)
    target = {}
    for i, (path, seq, reward) in enumerate(zip(keys, actions, rewards, strict=True)):
        if not path or len(path) != len(seq) or not isfinite(reward):
            raise ValueError("无效轨迹")
        for t, u in enumerate(path):
            edges[u].append((i, t))
            target[i, t] = path[t+1] if t+1 < len(path) else None
    deps = {u: {target[e] for e in es if target[e] is not None} for u, es in edges.items()}
    value, td = {}, {}
    for u in TopologicalSorter(deps).static_order():
        buckets = defaultdict(list)
        returns = {}
        for i, t in edges[u]:
            v = target[i, t]
            returns[i, t] = GAMMA * (rewards[i] if v is None else value[v])
            buckets[actions[i][t]].append(returns[i, t])
        value[u] = fmean(fmean(v) for v in buckets.values())
        td.update({e: q-value[u] for e, q in returns.items()})
    # 剩余步数在状态键中严格递减。用节点总数作安全上界，不按单条实长截断。
    tails = {v: _future_gae(v, len(edges), edges, target, td, GAMMA*lam)
             for v in set(target.values())}
    raw = {e: td[e] + tails[v] for e, v in target.items()}
    weights = [[0.] * len(path) for path in keys]
    for visits in edges.values():
        z = standardize([raw[e] for e in visits])
        for (i, t), a in zip(visits, z, strict=True):
            weights[i][t] = a
    return weights, raw


def credit(rows, arm):
    if arm not in ("grpo", "graft") or len(rows) % GROUP:
        raise ValueError("算法或组大小不符")
    weights = []
    for start in range(0, len(rows), GROUP):
        g = rows[start:start+GROUP]
        if len({x.env.case.id for x in g}) != 1:
            raise ValueError("禁止跨题建图")
        rewards = [float(x.env.result()["pass"]) for x in g]
        if arm == "graft":
            w, _ = graph([x.keys["business"] for x in g], [x.actions for x in g], rewards)
        else:
            w = [[a]*len(x.actions) for x, a in zip(g, standardize(rewards), strict=True)]
        weights.extend(w)
    return weights


def clone(params):
    return {k: p.detach().clone() for k, p in params.items()}


@torch.no_grad()
def copy_params(params, saved):
    if params.keys() != saved.keys():
        raise ValueError("适配器结构不符")
    for k, p in params.items():
        p.copy_(saved[k])


@torch.no_grad()
def reference_scores(policy, sft, inputs, temp, micro):
    """仅在无计算图时载入本种子的监督快照，算完立即恢复当前策略。"""
    live = clone(policy.params)
    try:
        copy_params(policy.params, sft)
        return torch.cat([policy.scores([list(x) for x in inputs[j:j+micro]], temp)
                          for j in range(0, len(inputs), micro)]).detach().clone()
    finally:
        copy_params(policy.params, live)


def objective(scores, ref, idx, action, old, adv, coeff):
    """在四选一分布上精确计算 KL(当前 || 对应 SFT)。old 只参与 PPO 比率。"""
    now = scores[idx, action]
    ratio = (now - old.detach()).exp()
    a = adv.detach()
    gain = torch.minimum(ratio*a, ratio.clamp(1-CLIP, 1+CLIP)*a)
    kl = (scores.exp()*(scores-ref.detach())).sum(-1)[idx]
    clipped = ((ratio > 1+CLIP) & (a > 0)) | ((ratio < 1-CLIP) & (a < 0))
    return ((KL*kl - gain)*coeff).sum(), (kl.detach()*coeff).sum().item(), int(clipped.sum())


def optimize(policy, batch, optimizer, temp, weights, sft, micro, epochs):
    # 同一时间步内沿采样顺序合并提示，两端采用相同的填充长度与批形状。
    # BF16 下即使权重相同，重排前向也可能使概率比在首次更新前越过 1%。
    chunks = []
    for t in range(max(len(w) for w in weights)):
        parts = defaultdict(list)
        for r, w in zip(batch, weights, strict=True):
            if t < len(w):
                parts[r.inputs[t]].append((r.actions[t], r.old[t], w[t], 1/(len(batch)*len(w))))
        inputs = list(parts)
        ref = reference_scores(policy, sft, inputs, temp, micro)
        for j in range(0, len(inputs), micro):
            xs = inputs[j:j+micro]
            records = [(i, *v) for i, x in enumerate(xs) for v in parts[x]]
            chunks.append((xs, records, ref[j:j+len(xs)]))
    curve = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss_sum, kl_sum, clipped = 0., 0., 0
        max_gap = 0.
        for xs, records, frozen in chunks:
            idx, act, old, adv, coeff = zip(*records, strict=True)
            scores = policy.scores([list(x) for x in xs], temp)
            gap = (scores[list(idx), list(act)].detach()-scores.new_tensor(old)).abs()
            max_gap = max(max_gap, gap.max().item())
            loss, kl, n = objective(scores, frozen, list(idx), list(act),
                                    scores.new_tensor(old), scores.new_tensor(adv),
                                    scores.new_tensor(coeff))
            loss.backward()
            loss_sum += loss.item()
            kl_sum += kl
            clipped += n
        grad = torch.nn.utils.clip_grad_norm_(list(policy.params.values()), 1., error_if_nonfinite=True)
        optimizer.step()
        curve.append(dict(loss=loss_sum, kl=kl_sum, clipped=clipped, grad=grad.item(),
                          max_logp_gap=max_gap))
    return curve
