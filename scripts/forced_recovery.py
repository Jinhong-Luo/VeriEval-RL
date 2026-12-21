"""在同一真实前缀分叉，强制一次失误或不干预，随后由模型自由贪心执行。"""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from summarize_horizon import check, digest, read
from verieval_rl.adapters.ecom_sop.horizon import cases
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode

ARMS = ("sft", "grpo", "graft_hybrid", "adaptive")
GROUPS = ("clean", "repair")
BRANCHES = ("control", "injected")
SEEDS = list(range(3101, 3106))
TOOLS = ("shipping", "eligibility", "product")
STAGES = (*("need_" + t for t in TOOLS), "authorize_without_plan", "repeat_propose")
METRICS = ("next_progress", "next_same", "next_same_tool", "eventual_progress", "passed", "timeout")
DRAW_SEED = 7201


def start(case, spec):
    env = RecoveryEpisode(case)
    for name in spec["prefix"]:
        env.step(env.menu().index(name))
    check(not env.done and not env.notice(), "起点前缀有错误")
    if spec["branch"] == "injected":
        tool = spec["mistake"]
        env.step(env.menu().index(tool))
        reply = "invalid" if tool == "authorize" else "repeat"
        check(env.notice() == (tool, reply) and not env.done, "没有按计划触发错误")
    return env


def design():
    tasks = {c.id: c for c in cases("test") if c.tier == "long"}
    check(list(tasks) == [f"test-long-{i}" for i in range(8)], "测试长链分母或顺序")
    specs = []
    for i, case in enumerate(tasks.values()):
        access = ["login", "order"]
        if start(case, dict(prefix=access, branch="control")).observed == "stale":
            access.append("order")
        for j, stage in enumerate(STAGES):
            if j < 3:
                # 每项缺失核验有两种合法前缀，各四题。重复第一次已经完成的核验。
                checks = [t for t in TOOLS if t != TOOLS[j]]
                if (i + j) % 2:
                    checks.reverse()
                prefix, mistake = access + checks, checks[0]
            elif stage == "authorize_without_plan":
                prefix, mistake = [*access, *TOOLS], "authorize"
            else:
                prefix, mistake = [*access, *TOOLS, "propose"], "propose"
            for branch in BRANCHES:
                specs.append(dict(task=case.id, stage=stage, branch=branch,
                                  mistake=mistake, prefix=prefix))
    return tasks, specs


def assess(case, spec, choices):
    """生成结束后重放，判断是否离开卡住的状态。恢复推进与最终完成分别统计。"""
    env = start(case, spec)
    progress = []
    for a in choices:
        if not progress:
            name = env.menu()[a]
            same_tool = name == spec["mistake"]
            same_class = name in env.checks if spec["stage"].startswith("need_") else same_tool
        progress.append(a in env.correct())
        env.step(a)
    result = env.result()
    return dict(next_progress=progress[0], next_same=same_class, next_same_tool=same_tool,
                eventual_progress=any(progress), passed=result["pass"], timeout=result["error"] == "timeout")


def rollout(policy, tasks, specs):
    # 不重置剩余轮次。固定分叉后不再调用教师或筛掉失败，也不对卡住的轨迹重试。
    envs = [start(tasks[s["task"]], s) for s in specs]
    choices = [[] for _ in envs]
    while active := [i for i, e in enumerate(envs) if not e.done]:
        for k in range(0, len(active), 20):
            batch = active[k:k+20]
            inputs = [policy.encode(envs[i].prompt()) for i in batch]
            picks = policy.scores(inputs, 1.).argmax(-1).tolist()
            for i, a in zip(batch, picks, strict=True):
                choices[i].append(a)
                envs[i].step(a)
    return [dict(**s, choices=a, result=e.result(), metrics=assess(e.case, s, a))
            for s, e, a in zip(specs, envs, choices, strict=True)]


def draw_weights(draws):
    """同一轮所有组共用种子和题目的抽样次数。题内的分叉、菜单和两种干预保持配对。"""
    rng = np.random.default_rng(DRAW_SEED)
    task = rng.multinomial(8, [1/8]*8, size=draws)
    seed = rng.multinomial(5, [1/5]*5, size=draws)
    return (task[:, :, None] * seed[:, None, :]).reshape(draws, 40) / 40


def public_cells(data):
    """各分叉只发布二值指标。位序按 test-long-0 到 7，每题内按五个种子排列。"""
    return {g: {b: {s: {m: "".join(map(str, data[i, j, k, :, :, l].ravel()))
                         for l, m in enumerate(METRICS)} for k, s in enumerate(STAGES)}
                for j, b in enumerate(BRANCHES)} for i, g in enumerate(GROUPS)}


def decode_cells(cells):
    data = np.empty((2, 2, 5, 8, 5, len(METRICS)), dtype=np.int8)
    for i, group in enumerate(GROUPS):
        for j, branch in enumerate(BRANCHES):
            for k, stage in enumerate(STAGES):
                for l, metric in enumerate(METRICS):
                    bits = cells[group][branch][stage][metric]
                    check(len(bits) == 40 and set(bits) <= set("01"), "分叉二值记录")
                    data[i, j, k, :, :, l] = np.array(list(bits), dtype=np.int8).reshape(8, 5)
    check(public_cells(data) == cells, "分叉字段不一致")
    return data


def check_rows(rows, tasks, specs):
    """从落盘的动作独立重放业务状态，检查分叉顺序、终态及每个计数指标。"""
    for row, spec in zip(rows, specs, strict=True):
        check(all(row[k] == v for k, v in spec.items()), "固定分叉不一致")
        case = tasks[spec["task"]]
        env = start(case, spec)
        for action in row["choices"]:
            env.step(action)
        check(env.done and digest(env.result()) == digest(row["result"]), "分叉终态不一致")
        check(assess(case, spec, row["choices"]) == row["metrics"], "分叉计分不一致")


def summarize(data, weights):
    """输入各轴依次是训练组、是否注错、分叉、题目、种子、指标。"""
    check(data.shape == (2, 2, 5, 8, 5, len(METRICS)) and np.isin(data, [0, 1]).all(),
          "续办结果不完整")
    result = {}
    for name, selected in (("repeat_check", data[:, :, :3]),
                           *((stage, data[:, :, i:i+1]) for i, stage in enumerate(STAGES[:3])),
                           ("authorize_without_plan", data[:, :, 3:4]),
                           ("repeat_propose", data[:, :, 4:5]),
                           ("all", data)):
        # 汇总按固定位置计数，重复核验占三种分叉。估计区间时先在题内聚合。
        counts = {g: {b: dict(n=int(selected.shape[2]*40), **dict(zip(
            METRICS, selected[i, j].sum(axis=(0, 1, 2)).tolist(), strict=True)))
                      for j, b in enumerate(BRANCHES)} for i, g in enumerate(GROUPS)}
        diffs = paired(selected.mean(axis=2), weights)
        result[name] = dict(counts=counts, paired=diffs)
    macro = (data[:, :, :3].mean(axis=2) + data[:, :, 3] + data[:, :, 4]) / 3
    result["equal_classes"] = dict(
        rates={g: {b: dict(zip(METRICS, macro[i, j].mean(axis=(0, 1)).tolist(), strict=True))
                   for j, b in enumerate(BRANCHES)} for i, g in enumerate(GROUPS)},
        paired=paired(macro, weights))
    return result


def paired(means, weights):
    clean, repair = means
    base, forced = repair - clean
    effects = dict(repair_minus_clean_injected=forced, repair_minus_clean_control=base,
                   clean_injected_minus_control=clean[1]-clean[0],
                   repair_injected_minus_control=repair[1]-repair[0],
                   interaction=forced-base)
    result = {}
    for key, table in effects.items():
        cells = table.reshape(40, len(METRICS))
        bounds = np.quantile(weights @ cells, [.025, .975], axis=0)
        result[key] = {name: dict(delta=float(cells[:, j].mean()), ci95=bounds[:, j].tolist())
                       for j, name in enumerate(METRICS)}
    return result


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(frozen, base, resources):
    ref = frozen["clean"]["manifest"]
    test = digest([asdict(c) for c in cases("test")])
    for group in GROUPS:
        info = frozen[group]["manifest"]
        check(info["recovery"] == group and info["seeds"] == SEEDS, "训练组或种子不符")
        check(info["base"] == base and frozen[group]["model_json"] == resources, "模型指纹")
        check(info["splits"]["test"] == test, "测试划分指纹")
        check(all(info[k] == ref[k] for k in ("params", "arms", "splits", "versions",
                                              "supervised_actions", "supervision_sha256"))
              and set(info["arms"]) == set(ARMS[1:]), "训练预算或划分")
        check(all(info["warm"][k] == ref["warm"][k] for k in ("epochs", "batch", "lr")),
              "监督预算")


def run(model, clean, repair, out):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from train_horizon import Policy, check_model, fingerprint, save
    from train_sop_lora import MODEL_HASH

    check_model(model)
    roots = dict(clean=clean, repair=repair)
    frozen = {g: read(root / "verified.json") for g, root in roots.items()}
    for g, root in roots.items():
        check(frozen[g]["manifest"] == read(root / "manifest.json"), "验证记录与训练清单不一致")
    validate(frozen, MODEL_HASH, {p.name: file_hash(p) for p in model.glob("*.json") if p.is_file()})
    tasks, specs = design()
    weights = draw_weights(5000)
    summary = dict(spec=digest(specs), source={g: digest(v) for g, v in frozen.items()},
                   script=file_hash(Path(__file__)), seeds=SEEDS, tasks=len(tasks),
                   positions=len(specs), bootstrap=dict(draws=len(weights), seed=DRAW_SEED,
                   method="paired_tasks_x_seeds"), arms={}, cells={}, raw_sha256={})
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    policy = Policy(model)
    for arm in ARMS:
        data = np.full((2, 2, 5, 8, 5, len(METRICS)), -1, dtype=np.int8)
        for i, group in enumerate(GROUPS):
            for j, seed in enumerate(SEEDS):
                state = roots[group] / str(seed) / arm / "adapter_model.safetensors"
                audit = frozen[group]["checks"][str(seed)][arm]
                check(file_hash(state) == audit["file"], "权重文件指纹")
                set_peft_model_state_dict(policy.model, load_file(str(state)))
                check(fingerprint(policy.params) == audit["adapter"], "重载 LoRA 参数")
                with torch.no_grad():
                    rows = rollout(policy, tasks, specs)
                file = out / f"{group}_{seed}_{arm}.json"
                save(file, rows)
                rows = read(file)
                check_rows(rows, tasks, specs)
                summary["raw_sha256"][file.name] = file_hash(file)
                for row in rows:
                    index = (i, BRANCHES.index(row["branch"]), STAGES.index(row["stage"]),
                             list(tasks).index(row["task"]), j)
                    data[index] = [row["metrics"][m] for m in METRICS]
        summary["arms"][arm] = summarize(data, weights)
        summary["cells"][arm] = public_cells(data)
        print(arm, summary["arms"][arm]["all"]["counts"], flush=True)
    save(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("model", "clean", "repair", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
