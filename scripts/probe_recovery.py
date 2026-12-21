"""配对观测探测，只用开发分区的独立订单，不产生梯度或执行真实交易。"""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from train_horizon import Policy, check_model, digest, fingerprint, save
from verieval_rl.adapters.ecom_sop.horizon import Episode, cases
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode

ARMS = ("sft", "grpo", "graft_hybrid", "adaptive")
SEEDS = list(range(3101, 3106))
TOOLS = ("shipping", "eligibility", "product")


def templates():
    for missing in TOOLS:
        rest = [k for k in TOOLS if k != missing]
        yield "need_" + missing, rest, rest[0]
    yield "no_plan", list(TOOLS), "authorize"
    yield "draft", [*TOOLS, "propose"], "propose"


def probes():
    # 两种已知订单状态，保持业务字段相同，逐个轮换所有位置。
    for status in ("Processing", "Delivered"):
        case = next(c for c in cases("dev") if c.tier == "long" and c.initial == status and c.kind != "drift")
        for i, perm in enumerate(itertools.permutations(range(4))):
            for stage, seq, mistake in templates():
                env = RecoveryEpisode(replace(case, permutation=perm))
                for name in ("login", "order", *seq):
                    env.step(env.menu().index(name))
                before = env.prompt()
                correct, = env.correct()
                wrong = env.menu().index(mistake)
                bad = [j for j, tool in enumerate(env.menu()) if tool in env.checks] if stage.startswith("need_") else [wrong]
                env.step(wrong)
                after = Episode.prompt(env)
                left = env.case.limit-len(env.history)
                if (not env.notice() or env.correct() != (correct,) or
                        before.replace(f"left={left+1}.", f"left={left}.") != after):
                    raise ValueError("错误改变了可见业务条件")
                prompts = {"before": before, "silent": after,
                           "tool": f"Last call: {mistake}.\n" + after, "receipt": env.prompt()}
                for kind, prompt in prompts.items():
                    yield dict(stage=stage, variant=kind, status=status, permutation=i,
                               correct=correct, bad=bad, wrong=wrong, prompt=prompt)


def summary(rows):
    result = {}
    for stage in sorted({r["stage"] for r in rows}):
        part = [r for r in rows if r["stage"] == stage]
        stats = {}
        for variant in ("before", "silent", "tool", "receipt"):
            selected = [r for r in part if r["variant"] == variant]
            values = defaultdict(list)
            for r in selected:
                p = r["p"]
                pick = p.index(max(p))
                values["p_advance"].append(p[r["correct"]])
                values["p_bad"].append(sum(p[j] for j in r["bad"]))
                values["p_same"].append(p[r["wrong"]])
                values["advance"].append(pick == r["correct"])
                values["same"].append(pick == r["wrong"])
            stats[variant] = {k: fmean(v) for k, v in values.items()}
            stats[variant]["by_position"] = [fmean(r["p"][j] for r in selected if r["correct"] == j)
                                              for j in range(4)]
            stats[variant]["n"] = len(selected)
        result[stage] = stats
    return result


@torch.no_grad()
def probe(model, root, out):
    check_model(model)
    frozen = json.loads((root / "verified.json").read_bytes())
    if frozen["manifest"]["seeds"] != SEEDS or not set(ARMS[1:]) <= set(frozen["manifest"]["arms"]):
        raise ValueError("种子或训练臂不全")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    spec = list(probes())
    policy = Policy(model)
    xs = [policy.encode(r["prompt"]) for r in spec]
    result = dict(spec=digest(spec), source=digest(frozen), temperature=1., arms={})
    for arm in ARMS:
        rows, runs = [], {}
        for seed in SEEDS:
            file = root / str(seed) / arm / "adapter_model.safetensors"
            record = frozen["checks"][str(seed)][arm]
            if hashlib.sha256(file.read_bytes()).hexdigest() != record["file"]:
                raise ValueError("文件指纹不一致")
            set_peft_model_state_dict(policy.model, load_file(str(file)))
            if fingerprint(policy.params) != record["adapter"]:
                raise ValueError("重载参数不一致")
            scores = torch.cat([policy.scores(xs[i:i+24], 1.) for i in range(0, len(xs), 24)]).exp().cpu().tolist()
            cells = [dict(x, p=p) for x, p in zip(spec, scores, strict=True)]
            save(out / f"{seed}_{arm}.json", scores)
            runs[seed] = dict(scores=digest(scores), stats=summary(cells))
            rows.extend(cells)
        result["arms"][arm] = dict(seeds=runs, pooled=summary(rows))
        print(arm, {s: [round(v[t]["p_advance"], 3) for t in ("before", "silent", "tool", "receipt")]
                    for s, v in summary(rows).items()}, flush=True)
    save(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("model", "root", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    probe(args.model, args.root, args.out)
