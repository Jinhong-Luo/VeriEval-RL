"""所有臂训练完成后，重载策略，对新订单自然贪心执行。固定状态只作诊断。"""
import argparse
import time
from pathlib import Path

import torch

from p1_train import (GROUPS, MODES, Policy, SEEDS, check, check_model, digest, orders,
                      read, restore, sample, save)
from p1_validate import validate
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode


def fixed(case):
    env = RecoveryEpisode(case)
    while env._stage() != "decision":
        check(not env.done, "参考前缀不可达")
        env.step(env.teacher())
    return env


@torch.no_grad()
def probe(policy, tasks):
    prompts = [policy.encode(fixed(c).prompt()) for c in tasks]
    logp = torch.cat([policy.scores(prompts[j:j+24], 1.) for j in range(0, len(prompts), 24)])
    return logp.cpu().tolist()


def natural(policy, tasks):
    rows = sample(policy, tasks)
    return [dict(result=r.env.result(), choices=r.actions, logp=r.old) for r in rows]


def project(record):
    decisions = record["fixed"]
    return dict(file=record["file"], raw_sha=digest(record),
                fixed="".join(str(row.index(max(row))) for row in decisions),
                **{split:["".join(map(str, r["choices"])) for r in record[split]]
                   for split in ("dev", "blind")})


def evaluate(model, base, auth, root):
    check_model(model)
    check(all((root/str(s)/"done.json").exists() for s in SEEDS), "尚未完成全部训练")
    checked = {str(s):validate(root, auth, s) for s in SEEDS}
    plan = read(root/"plan.json")
    folder = root/"eval"
    folder.mkdir(mode=0o700, exist_ok=True)
    save(folder/"checked.json", checked)
    verified = read(Path("reports/recovery_repair_verified.json"))["checks"]
    policy = Policy(model)
    cells = {}
    for s in SEEDS:
        seed = str(s)
        queue = [("anchor", base/seed/"sft", verified[seed]["sft"])]
        for group in GROUPS:
            for mode in ("sft", *MODES):
                queue.append((group+"_"+mode, root/seed/group/mode, checked[seed][group][mode]))
        out = cells[seed] = {}
        for key, path, rec in queue:
            start = time.monotonic()
            fp = restore(policy, path, rec["adapter"])
            check(fp == rec["file"], "重载文件错误")
            file = folder/f"{seed}_{key}.json"
            # 恢复中断时只复用相同清单和相同权重的完整记录。
            if file.exists():
                record = read(file)
                check(record["file"] == fp and record["plan"] == digest(plan), "恢复条件")
            else:
                record = dict(file=fp, plan=digest(plan), dev=natural(policy, orders("dev")),
                              blind=natural(policy, orders("blind")), fixed=probe(policy, orders("blind")))
                tmp = file.with_suffix(".part")
                save(tmp, record)
                tmp.replace(file)
            out[key] = project(record)
            print(seed, key, "verified", round(time.monotonic()-start,1), flush=True)
    save(folder/"frozen.json", dict(plan=plan, training=checked, cells=cells))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "base", "auth", "root"):
        p.add_argument("--"+key, type=Path, required=True)
    evaluate(**vars(p.parse_args()))
