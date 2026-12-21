"""配对的长链纠错示范和包含真实回执的在线采样。"""

from collections import Counter

import torch

from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode
from .horizon_policy import Sample

EVENTS = ("repeat_check", "authorize_without_plan", "repeat_propose")


def example(case, epoch, repair):
    """只在长链插入两个可恢复错误。错误只作上下文，所有监督动作与正常轨迹完全一致。"""
    env = RecoveryEpisode(case)
    prompts, labels, events = [], [], []
    ordinal = int(case.id.split("-")[-1])
    skip = (ordinal + epoch) % 3
    selected = set(EVENTS) - {EVENTS[skip]} if repair and case.tier == "long" else set()
    while not env.done:
        target = env.teacher()
        name = env.menu()[target]
        injection = None
        if name in ("eligibility", "product") and len(env.checks) == 1 + ((epoch + ordinal // 3) % 2):
            injection = ("repeat_check", "shipping" if len(env.checks) == 1 or epoch % 2 else "eligibility")
        elif name == "propose":
            injection = ("authorize_without_plan", "authorize")
        elif name == "authorize" and env.plan == "draft":
            injection = ("repeat_propose", "propose")
        if injection and injection[0] in selected:
            kind, tool = injection
            env.step(env.menu().index(tool))
            if env.done or env.teacher() != target or env.notice() is None:
                raise ValueError("注入动作改变了任务目标或提前终止")
            events.append(kind)
            selected.remove(kind)
        prompts.append(env.prompt())
        labels.append(target)
        env.step(target)
    if selected or not env.result()["pass"] or len(labels) != case.length:
        raise ValueError("纠错后最短监督路径不一致")
    return env, prompts, labels, events


def supervision(schedules, repair, digest):
    """按训练顺序审计菜单、标签、掩码与提示。每一条轨迹的总权重保持不变。"""
    prompts, labels, counts = [], [], Counter()
    for epoch, tasks in enumerate(schedules):
        group = []
        for c in tasks:
            env, xs, ys, injected = example(c, epoch, repair)
            if repair and ys != example(c, epoch, False)[2]:
                raise ValueError("两臂监督目标未对齐")
            if len(env.history) != len(ys) + len(injected):
                raise ValueError("监督掩码长度")
            counts.update(injected)
            group.append((c.id, c.permutation, ys))
            prompts.append(xs)
        labels.append(group)
    return dict(supervision_sha256=digest(labels), supervised_actions=sum(map(len, prompts)),
                prompt_sha256=digest(prompts), injections=dict(counts), demonstrations=len(prompts))


def teach(policy, tasks, epoch, repair):
    batch = []
    for case in tasks:
        env, inputs, labels, _ = example(case, epoch, repair)
        batch.append(Sample(env, [tuple(policy.encode(x)) for x in inputs], labels))
    return batch


@torch.no_grad()
def sample(policy, tasks, temperature=1., generator=None):
    rows = [Sample(RecoveryEpisode(c)) for c in tasks]
    while active := [r for r in rows if not r.env.done]:
        encoded = {}
        for r in active:
            for mode in r.keys:
                r.keys[mode].append(r.env.key(mode))
            prompt = r.env.prompt()
            if prompt not in encoded:
                encoded[prompt] = tuple(policy.encode(prompt))
            r.inputs.append(encoded[prompt])
        xs = list(dict.fromkeys(encoded.values()))
        index = {x: i for i, x in enumerate(xs)}
        scores = torch.cat([policy.scores([list(v) for v in xs[i:i+24]], temperature)
                            for i in range(0, len(xs), 24)]).cpu()
        logp = scores[[index[r.inputs[-1]] for r in active]]
        actions = (logp.argmax(-1) if generator is None else
                   torch.multinomial(logp.exp(), 1, generator=generator).flatten())
        for r, a, lp in zip(active, actions.tolist(), logp, strict=True):
            r.actions.append(a)
            r.old.append(lp[a].item())
            r.env.step(a)
    return rows
