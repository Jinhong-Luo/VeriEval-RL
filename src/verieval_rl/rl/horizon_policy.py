"""合并同一微批内完全相同的输入前向，保留每次采样和轨迹权重。"""

from dataclasses import dataclass, field

import torch

from verieval_rl.adapters.ecom_sop.horizon import Episode
from .sop_objectives import policy_loss


@dataclass
class Sample:
    env: Episode
    inputs: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    old: list = field(default_factory=list)
    keys: dict = field(default_factory=lambda: {k: [] for k in ("prefix", "business", "hybrid")})


@torch.no_grad()
def collect(policy, tasks, temperature=1., generator=None, teacher=False):
    rows = [Sample(Episode(case)) for case in tasks]
    while active := [r for r in rows if not r.env.done]:
        unique = {}
        for r in active:
            for mode in r.keys:
                r.keys[mode].append(r.env.key(mode))
            prompt = r.env.prompt()
            if prompt not in unique:
                unique[prompt] = tuple(policy.encode(prompt))
            r.inputs.append(unique[prompt])
        if teacher:
            for r in active:
                a = r.env.teacher()
                r.actions.append(a)
                r.env.step(a)
            continue
        prompts = list(unique.values())
        index = {x: i for i, x in enumerate(prompts)}
        scores = torch.cat([policy.scores([list(p) for p in prompts[i:i+24]], temperature)
                            for i in range(0, len(prompts), 24)]).cpu()
        logp = scores[[index[r.inputs[-1]] for r in active]]
        choices = (logp.argmax(-1) if generator is None else
                   torch.multinomial(logp.exp(), 1, generator=generator).flatten())
        for r, a, lp in zip(active, choices.tolist(), logp, strict=True):
            r.actions.append(a)
            r.old.append(lp[a].item())
            r.env.step(a)
    return rows


def update(policy, batch, optimizer, temperature=1., weights=None):
    """每个动作的系数是 1/(轨迹数 × 本轨迹长度)，重复的输入不改变系数。"""
    optimizer.zero_grad(set_to_none=True)
    parts = {}
    for i, r in enumerate(batch):
        for t, (x, a) in enumerate(zip(r.inputs, r.actions, strict=True)):
            parts.setdefault(x, []).append((a, 1/(len(batch)*len(r.actions)),
                                            0 if weights is None else r.old[t],
                                            0 if weights is None else weights[i][t]))
    unique = list(parts)
    total, outside, clipped, count = 0., 0, 0, 0
    for start in range(0, len(unique), 16):
        inputs = unique[start:start+16]
        scores = policy.scores([list(x) for x in inputs], temperature)
        records = [(j, *v) for j, x in enumerate(inputs) for v in parts[x]]
        j, act, coeff, old, adv = zip(*records, strict=True)
        now = scores[list(j), list(act)]
        coeff = now.new_tensor(coeff)
        count += len(records)
        if weights is None:
            loss = -(now * coeff).sum()
        else:
            old, adv = now.new_tensor(old), now.new_tensor(adv)
            ratio = (now.detach()-old).exp()
            outside += int(((ratio > 1.2) | (ratio < .8)).sum())
            clipped += int((((ratio > 1.2) & (adv > 0)) | ((ratio < .8) & (adv < 0))).sum())
            # 复用同一目标。每行一个动作，抵消 policy_loss 的行平均。
            loss = policy_loss(now[:, None], old[:, None], (adv*coeff)[:, None],
                               torch.ones_like(now[:, None])) * len(records)
        loss.backward()
        total += loss.item()
    norm = torch.nn.utils.clip_grad_norm_(list(policy.params.values()), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=total, grad_norm=norm.item(), ratio_outside_clip=outside/count,
                clipped=clipped/count, unique_inputs=len(unique))
