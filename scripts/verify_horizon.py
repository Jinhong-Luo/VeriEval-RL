"""重放采样、逐一加载适配器核对开发集，冻结全部测试结果。"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from train_horizon import (Policy, cases, check_model, collect, digest, fingerprint,
                           manifest, sample_stats, save)
from verieval_rl.adapters.ecom_sop.horizon import Episode
from verieval_rl.rl.horizon_policy import Sample


def check(ok, msg):
    if not ok:
        raise ValueError("核验失败 " + msg)


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, data):
    if path.exists():
        check(read(path) == json.loads(json.dumps(data)), "已有输出不同")
    else:
        save(path, data)


def replay(path, arm, train, params, policy, episode_type=Episode):
    tasks = cases("train")
    steps = count = updates = 0
    curve = train["curve"]
    check(len(curve) == params["batches"], "批次数")
    for index, stats in enumerate(curve):
        recorded = read(path / f"{arm}_{index}.json")
        check(stats["sha256"] == digest(recorded), "冻结样本指纹")
        n = params["tasks_per_batch"]
        batch = [Sample(episode_type(c)) for c in tasks[n*index:n*(index+1)] for _ in range(params["group"])]
        for r, row in zip(batch, recorded, strict=True):
            for a, lp in zip(row["choices"], row["logp"], strict=True):
                check(math.isfinite(lp) and lp <= 0, "旧策略概率")
                for key in r.keys:
                    r.keys[key].append(r.env.key(key))
                r.inputs.append(policy.encode(r.env.prompt()))
                r.actions.append(a)
                r.old.append(lp)
                r.env.step(a)
        metrics, rebuilt, _ = sample_stats(batch, arm)
        check(digest(rebuilt) == stats["sha256"], "回包、奖励或优势")
        check(all(json.loads(json.dumps(v)) == stats[k] for k, v in metrics.items()), "逐批统计")
        check(len(stats["updates"]) == (params["epochs"] if metrics["signal"] else 0), "空批更新")
        if index == 0:
            check(digest([(r["task"], r["actions"], r["logp"]) for r in recorded]) == train["first_batch"],
                  "首批指纹")
        steps += metrics["steps"]
        updates += len(stats["updates"])
        count += len(batch)
    check(updates == train["updates"] and (train["delta"] > 0) == bool(updates), "权重变化")
    return dict(episodes=count, actions=steps, updates=updates)


def check_recovery_pair(root):
    """先核对两组所有训练记录，再允许任何一组独立测试。"""
    from train_recovery import GROUPS, SEEDS, description

    check(root.name in GROUPS, "示范组目录")
    initial, configs = {}, {}
    for group in GROUPS:
        folder = root.parent / group
        expected = json.loads(json.dumps(description(group)))
        info = read(folder / "manifest.json")
        check(all(info[k] == v for k, v in expected.items()), "训练环境与源码")
        configs[group] = info
        for seed in SEEDS:
            path = folder / str(seed) / "trained.json"
            check(path.exists(), "两组所有种子训练结束后才能测试")
            train = read(path)
            check(set(train) == {"sft", *info["arms"]}, "算法组")
            warm, sft = read(folder / f"warm_{seed}.json"), train["sft"]
            check(initial.setdefault(seed, warm["initial"]) == warm["initial"], "配对起点")
            check(warm["adapter"] == sft["initial"], "额外监督权重交接")
            spec = info["supervision"][str(seed)]
            check(spec["demonstrations"] == 264
                  and warm["labels"] + sft["labels"] == info["supervised_actions"] == 1441
                  and warm["updates"] == len(warm["curve"]) == 48
                  and sft["updates"] == len(sft["curve"]) == 18
                  and sum(spec["injections"].values()) == (176 if group == "repair" else 0),
                  "监督预算")
    check(configs["clean"]["supervision_sha256"] == configs["repair"]["supervision_sha256"],
          "两组监督标签、菜单和顺序")
    return configs[root.name]


def verify(model, root):
    check_model(model)
    info = read(root / "manifest.json")
    episode_type, collect_fn = Episode, collect
    if "recovery" in info:
        from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode
        from verieval_rl.rl.recovery import sample
        expected = check_recovery_pair(root)
        episode_type, collect_fn = RecoveryEpisode, sample
    else:
        expected = manifest()
        if "warm" in info:
            from train_horizon_warm import warm_manifest
            expected["warm"] = warm_manifest()
    check(all(info[k] == v for k, v in expected.items()), "训练环境与源码")
    check(len(info["seeds"]) == len(set(info["seeds"])), "种子重复")
    for seed in info["seeds"]:
        check((root / str(seed) / "trained.json").exists(), "所有种子训练结束后才能测试")
    policy = Policy(model)
    checks = {}
    for seed in info["seeds"]:
        path = root / str(seed)
        train = read(path / "trained.json")
        if "warm" in info:
            prior = read(root / f"warm_{seed}.json")
            check(prior["adapter"] == train["sft"]["initial"], "额外监督权重交接")
            check(len(prior["curve"]) == info["warm"]["epochs"] * 24 // info["warm"]["batch"],
                  "额外监督步数")
        check(set(train) == {"sft", *expected["arms"]}, "算法组")
        checks[seed] = {}
        for arm, record in train.items():
            state = path / arm / "adapter_model.safetensors"
            set_peft_model_state_dict(policy.model, load_file(str(state)))
            check(fingerprint(policy.params) == record["adapter"], "LoRA 参数")
            audit = dict(file=hashlib.sha256(state.read_bytes()).hexdigest(), adapter=record["adapter"])
            if arm == "sft" and "warm" in info:
                audit["warm_sha256"] = digest(prior)
            if arm != "sft":
                check(record["initial"] == train["sft"]["adapter"], "起点")
                check(record["first_batch"] == train["grpo"]["first_batch"], "首批配对")
                audit.update(replay(path, arm, record, info["params"], policy, episode_type))
            dev = [r.env.result() for r in collect_fn(policy, cases("dev"))]
            check(digest(dev) == digest(read(path / f"{arm}_dev.json")), "开发集逐题重载")
            check(sum(r["pass"] for r in dev) == record["dev"], "开发集计分")
            test = [r.env.result() for r in collect_fn(policy, cases("test"))]
            freeze(path / f"{arm}_test.json", test)
            checks[seed][arm] = dict(audit, dev=digest(dev), test=digest(test), trained=digest(record))
        print(seed, "verified", len(train), flush=True)
    resources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in model.glob("*.json") if p.is_file()}
    result = dict(manifest=info, checks=checks, model_json=resources)
    freeze(root / "verified.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.out, verify(args.model, args.root))
