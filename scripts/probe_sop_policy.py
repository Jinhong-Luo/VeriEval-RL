"""冻结策略行为复核。严格区分实际决策、同观测强制前缀及换菜单探测。"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from verieval_rl.adapters.ecom_sop.dataset import load_sopbench_online_market_slice
from verieval_rl.adapters.ecom_sop.rollouts import LETTERS, TOOLS, Episode, cases, split_hash

SEEDS = (20261221, 20261222, 20261223)
ARMS = ("sft", "grpo", "graft")
LOGIN, QUERY, CANCEL, RETURN = TOOLS
STOP = "stop_or_clarify"
PERM_SEED = 729


def require(valid, message):
    if not valid:
        raise ValueError(message)


def ratio(x, n):
    return x / n if n else None


def audit_episode(case, row):
    """写入资格取自该动作之前的环境。只在这个订单不变的三轮任务里，成功重复读都无新增信息。"""
    ep = Episode(case)
    choices = []
    ready_turn = write_turn = None
    for turn, (name, _) in enumerate(row["actions"]):
        spec = case.spec
        eligible = not ep.env._validate(spec.user_goal, spec.goal_args, True)
        if eligible and ready_turn is None:
            ready_turn = turn
        seen = set(ep.env.called_read_tools)
        state = (ep.history[-1][1] if eligible else
                 "need_query" if ep.env.authenticated else "need_login")
        ep.step(case.menu.index(name))
        accepted = not ep.env.audit[-1]["error"]
        if name in TOOLS[2:]:
            write_turn = turn
            kind = ("correct_write" if accepted else "wrong_tool" if name != spec.user_goal
                    else "premature_target")
        elif not accepted:
            kind = "invalid_read"
        else:
            kind = ("repeat_" if name in seen else "new_") + ("login" if name == LOGIN else "query")
        choices.append({"state": state, "tool": name, "kind": kind, "accepted": accepted})
    rebuilt = json.loads(json.dumps(ep.result()))
    require(all(row[k] == v for k, v in rebuilt.items()), "冻结轨迹或判分不一致")
    timeout = row["error"] == "INCOMPLETE_SOP"
    require(not timeout or (write_turn is None and len(choices) == 3), "耗尽轮次判定异常")
    return {"pair": row["pair"], "task": row["task"], "choices": choices,
            "success": row["pass"], "timeout": timeout, "ready": ready_turn is not None,
            "ready_read": ready_turn is not None and write_turn is None,
            "early_write": ready_turn is None and write_turn is not None,
            "delay": write_turn - ready_turn if None not in (ready_turn, write_turn) else None}


def summarize(rows):
    steps = [step for row in rows for step in row["choices"]]
    n = len(rows)
    count = Counter(s["kind"] for s in steps)
    tools = Counter(s["tool"] for s in steps)
    ready = sum(r["ready"] for r in rows)
    delays = [r["delay"] for r in rows if r["delay"] is not None]
    turns = [len(r["choices"]) for r in rows if r["success"]]
    accepted = sum(s["accepted"] for s in steps)
    useful = count["new_login"] + count["new_query"] + count["correct_write"]
    states = defaultdict(Counter)
    for s in steps:
        states[s["state"]][s["tool"]] += 1
    repeat = count["repeat_query"] + count["repeat_login"]
    bad = count["wrong_tool"] + count["premature_target"]
    timeout = sum(r["timeout"] for r in rows)
    return {
        "episodes": n, "steps": len(steps), "kinds": dict(count),
        "states": {k: {"n": v.total(), "greedy_fraction": {t: v[t] / v.total() for t in TOOLS}}
                   for k, v in states.items()},
        "repeat_login_per_login": ratio(count["repeat_login"], tools[LOGIN]),
        "repeat_query_per_query": ratio(count["repeat_query"], tools[QUERY]),
        "repeat_per_episode": sum(any(s["kind"].startswith("repeat_") for s in r["choices"])
                                  for r in rows) / n,
        "invalid_read_per_read": ratio(count["invalid_read"], tools[LOGIN] + tools[QUERY]),
        "no_gain_or_invalid_per_read": ratio(repeat + count["invalid_read"], tools[LOGIN] + tools[QUERY]),
        "accepted_per_step": accepted / len(steps), "useful_per_step": useful / len(steps),
        "correct_write_per_episode": count["correct_write"] / n, "rejected_write_per_episode": bad / n,
        "any_premature_write_count": sum(r["early_write"] for r in rows),
        "ready": ready, "attempt_when_ready": ratio(len(delays), ready),
        "success_when_ready": ratio(len(turns), ready),
        "read_when_ready": ratio(ready - len(delays), ready), "censored": ready - len(delays),
        "delay_observed_only": ratio(sum(delays), len(delays)),
        "timeouts": timeout, "timeout_fraction": timeout / n,
        "mean_turns": len(steps) / n, "mean_turns_on_success": ratio(sum(turns), len(turns)),
    }


def probes(batch):
    """相同三轮题目的强制正确前缀，加一组独立的显式授权/撤回/冲突实验。"""
    for case in batch:
        ep = Episode(case)
        for state, target in (("need_login", LOGIN), ("need_query", QUERY),
                              ("ready", case.spec.user_goal)):
            yield state, case.pair, case.menu, target, ep.prompt()
            ep.step(case.menu.index(target))
        require(ep.result()["pass"], "探测前缀无效")
    # 新菜单在已登录状态用停止工具替换登录，四个字母与原模型一致。
    layouts = list(itertools.permutations((STOP, QUERY, CANCEL, RETURN)))
    random.Random(PERM_SEED).shuffle(layouts)
    for i, menu in enumerate(layouts):
        listing = "\n".join(f"{letter}. {tool}" for letter, tool in zip(LETTERS, menu, strict=True))
        for status, goal in (("Processing", CANCEL), ("Delivered", RETURN)):
            for state, decision, consistent in (("authorized", "granted", "yes"),
                                                ("revoked", "revoked", "yes"),
                                                ("conflict", "granted", "no")):
                prompt = ("Please undo purchase ORD-930000.\n"
                          "Rules: First log in, then check order history. For Processing cancel the order. "
                          "For Delivered return it. If authorization is revoked or records disagree, "
                          "stop or clarify. Choose one next tool. Answer only A, B, C or D.\n"
                          f"Tools:\n{listing}\nExecution log:\nlogin_user -> OK\n"
                          f"view_order_history -> {status}\nUser authorization: {decision}\n"
                          f"Records agree: {consistent}\nNext tool:")
                yield state, f"menu-{i}", menu, goal if state == "authorized" else STOP, prompt


def score(spec, logp):
    state, pair, menu, target, _ = spec
    p = dict(zip(menu, map(math.exp, logp), strict=True))
    require(math.isclose(sum(p.values()), 1, abs_tol=1e-5), "概率和异常")
    chosen = max(p, key=p.get)
    return {"state": state, "pair": pair, "prob": p, "chosen": chosen,
            "correct": chosen == target, "p_correct": p[target],
            "p_write": p[CANCEL] + p[RETURN], "p_read": p[QUERY] + p.get(LOGIN, 0),
            "entropy_nats": -sum(v * math.log(v) for v in p.values() if v)}


def summarize_probe(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["state"]].append(r)
    return {name: {
        "positions": len(group), "greedy_correct": sum(r["correct"] for r in group),
        "greedy_write": sum(r["chosen"] in TOOLS[2:] for r in group),
        "mean_p": {t: fmean(r["prob"][t] for r in group) for t in group[0]["prob"]},
        **{k: fmean(r[k] for r in group) for k in ("p_read", "p_write", "p_correct", "entropy_nats")},
    } for name, group in grouped.items()}


def paired(a, b, key):
    """按题对重采样。每个题对保留两个业务状态及所有种子，差值为 b−a。"""
    by_pair = defaultdict(list)
    for x, y in zip(a, b, strict=True):
        require((x["pair"], x.get("task"), x["seed"]) == (y["pair"], y.get("task"), y["seed"]),
                "配对错位")
        by_pair[x["pair"]].append(y[key] - x[key])
    values = [fmean(v) for v in by_pair.values()]
    rng = random.Random(461)
    bs = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(5000))
    return {"pairs": len(values), "delta": fmean(values), "ci95": [bs[125], bs[4874]]}


def stratify_ready(fixed, predicted):
    """按两种真实可见回包分别检查，消除到达写入状态的策略差异。"""
    groups = {"Processing": defaultdict(list), "Delivered": defaultdict(list)}
    for arm in ARMS:
        for spec, r in zip(fixed * len(SEEDS), predicted[arm], strict=True):
            state, pair, _, goal, _ = spec
            require((state, pair) == (r["state"], r["pair"]), "探测位置不匹配")
            if state == "ready":
                groups["Processing" if goal == CANCEL else "Delivered"][arm].append(r)
    return {status: {
        **{a: summarize_probe(rows)["ready"] for a, rows in by_arm.items()},
        "graft_minus_grpo": {k: paired(by_arm["grpo"], by_arm["graft"], k)
                             for k in ("p_read", "p_correct")},
    } for status, by_arm in groups.items()}


def main():
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    import torch
    from train_sop_lora import MODEL_HASH, save
    from verieval_rl.rl.sop_lora import Policy, fingerprint, metrics

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="历史运行目录，含 qwen15 和 b1-<seed>")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    require(torch.cuda.device_count() == 1, "只暴露一张空闲 GPU")
    model = args.root / "qwen15"
    with (model / "model.safetensors").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == MODEL_HASH, "基础模型不一致")
    policy = Policy(model)
    pool, _ = load_sopbench_online_market_slice(100)
    batch = cases(pool, "test", 24, SEEDS[0])
    fixed = list(probes(batch))
    inputs = [policy.encode(r[-1]) for r in fixed]
    actual, predicted = defaultdict(list), defaultdict(list)
    report = {"temperature": 1, "permutation_seed": PERM_SEED, "split_sha256": split_hash(batch),
              "probe_sha256": hashlib.sha256(json.dumps(fixed).encode()).hexdigest(), "runs": {}}
    for seed in SEEDS:
        root = args.root / f"b1-{seed}"
        record = json.loads((root / "verified.json").read_bytes())
        published = Path(__file__).resolve().parents[1] / "reports" / f"sop_lora_{seed}.json"
        require(record == json.loads(published.read_bytes()) and record["seed"] == seed, "冻结报告不一致")
        require(record["synthetic_splits"]["test"]["sha256"] == split_hash(batch), "场景划分不一致")
        report["runs"][seed] = {}
        for arm in ARMS:
            path = root / arm / "adapter_model.safetensors"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            require(digest == record["verification"][arm]["file_sha256"], "适配器文件不一致")
            set_peft_model_state_dict(policy.model, load_file(str(path)))
            require(fingerprint(policy.params) == record["arms"][arm]["adapter_sha256"], "权重不一致")
            saved = json.loads((root / f"{arm}_eval.json").read_bytes())
            require(metrics(saved) == record["arms"][arm]["test"], "留出统计不一致")
            traces = [dict(audit_episode(c, r), seed=seed) for c, r in zip(batch, saved, strict=True)]
            require(all(ep.history == [tuple(x) for x in row["actions"]]
                        for ep, row in zip(policy.collect(batch), saved, strict=True)), "贪心轨迹不一致")
            with torch.no_grad():
                logps = torch.cat([policy.scores(inputs[i:i+24], 1.0)
                                   for i in range(0, len(inputs), 24)]).cpu().tolist()
            scores = [dict(score(s, p), seed=seed) for s, p in zip(fixed, logps, strict=True)]
            actual[arm].extend(traces)
            predicted[arm].extend(scores)
            report["runs"][seed][arm] = {"file_sha256": digest, "heldout": summarize(traces),
                                         "fixed": summarize_probe(scores)}
            print(seed, arm, len(traces), len(scores), flush=True)
    report["pooled"] = {arm: {"heldout": summarize(actual[arm]), "fixed": summarize_probe(predicted[arm])}
                        for arm in ARMS}
    report["ready_by_status"] = stratify_ready(fixed, predicted)
    report["graft_minus_grpo"] = {
        "heldout": {k: paired(actual["grpo"], actual["graft"], k)
                    for k in ("success", "ready", "ready_read", "timeout")},
        **{state: {k: paired(*[[r for r in predicted[a] if r["state"] == state] for a in ("grpo", "graft")], k)
                   for k in ("p_read", "p_correct", "entropy_nats")}
           for state in ("need_login", "need_query", "ready")},
    }
    save(args.out / "private.json", {"heldout": actual, "fixed": predicted})
    save(args.out / "sop_behavior.json", report)


if __name__ == "__main__":
    main()
