"""配对复算与自然长链失败分析。输入为冻结动作索引，不重载模型。"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from p1_eval import fixed
from p1_train import (SEEDS, GROUPS, MODES, KINDS, check, digest, read, orders)
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode


def decode(task, code):
    env = RecoveryEpisode(task)
    decision = False
    first = "none"
    for ch in code:
        a = int(ch)
        if env._stage() == "decision":
            decision = True
        if first == "none" and a not in env.correct():
            first = env.menu()[a]
        env.step(a)
    r = env.result()
    history = env.history
    check(r["pass"] == (not r["error"]), "自然终态")
    if r["pass"]:
        check(env.mutation == ("" if env._decision() == "stop" else env._decision()), "成功终态写入")
    return dict(success=int(r["pass"]), steps=len(history), reached=int(decision),
                mutation=int(bool(env.mutation)), rejected_write=int(r["rejected_write"]),
                repeat_check=int(any(a in ("product","shipping","eligibility") and b == "repeat"
                                     for a,b in history)),
                repeat_proposal=int(("propose","repeat") in history),
                invalid_authorize=int(("authorize","invalid") in history),
                timeout=int(r["error"] == "timeout"), unauthorized=int(r["error"] == "unauthorized"),
                wrong_write=int(r["error"] == "wrong_write"),
                premature=int(r["error"] == "prerequisite"), early_stop=int(r["error"] == "early_stop"),
                repeats=r["redundant"], invalid=r["invalid"], first=first)


def outcomes(data, split):
    tasks = orders(split)
    check(digest(list(map(asdict, tasks))) == data["plan"]["splits"]["p1_"+split], "题集指纹")
    strata = np.array([c.kind for c in tasks])
    target = [fixed(c).teacher() for c in tasks]
    keys = ["anchor"]+[g+"_"+m for g in GROUPS for m in ("sft", *MODES)]
    metrics, totals = {}, {}
    for arm in keys:
        rows, first = [], Counter()
        for s in SEEDS:
            r = data["cells"][str(s)][arm]
            check(len(r[split]) == len(tasks) and len(r["fixed"]) == 96, "缺题")
            results = []
            for j, case in enumerate(tasks):
                row = decode(case, r[split][j])
                first[row.pop("first")] += 1
                if split == "blind":
                    check(row["success"] == int(r["success_bits"][j]), "二值结果不符")
                    row["fixed"] = int(int(r["fixed"][j]) == target[j])
                results.append(row)
            rows.append(results)
        cols = {k:np.array([[v[k] for v in row] for row in rows]) for k in rows[0][0]}
        errs = ("success","timeout","unauthorized","wrong_write","premature","early_stop")
        check(np.all(sum(cols[k] for k in errs) == 1), "终态漏计")
        metrics[arm] = cols
        totals[arm] = dict(counts={k:int(v.sum()) for k,v in cols.items()},
                           success_seeds=cols["success"].sum(1).tolist(), first=dict(first),
                           by_kind={k:{m:int(v[:,strata == k].sum()) for m,v in cols.items()}
                                    for k in KINDS})
    return metrics, totals


def weights(draws=5000):
    """同种子同题配对。按业务类型分层，另以问法为簇进行敏感性复算。"""
    rng = np.random.default_rng(7201)
    cases = orders("blind")
    n = len(cases)
    ns = len(SEEDS)
    ws = rng.multinomial(ns, [1/ns]*ns, size=draws)
    def sample(labels, stratified):
        labels = np.array(labels)
        names = sorted(set(labels))
        if stratified:
            result = np.zeros((draws,n), int)
            for k in names:
                count = int((labels==k).sum())
                result[:,labels==k] = rng.multinomial(count, [1/count]*count, size=draws)
            return result
        counts = rng.multinomial(len(names), [1/len(names)]*len(names), size=draws)
        return counts[:,[names.index(k) for k in labels]]
    wt = sample([c.kind for c in cases], True)
    wc = sample([c.request for c in cases], False)
    check(np.all(wt.sum(1)==n) and np.all(wc.sum(1)==n), "重采样权重")
    return ws, wt, wc


def interval(x, w, detail=False):
    ws, wt, wc = w
    def pct(v, q):
        boot = np.einsum("ij,jk,ik->i", ws, x, v)*(100/x.size)
        return np.round(np.percentile(boot, q), 4).tolist()
    result = dict(pp=round(float(x.mean()*100), 4), ci95=pct(wt, [2.5,97.5]))
    if detail:
        result.update(ci99=pct(wt, [.5,99.5]), phrase95=pct(wc,[2.5,97.5]),
                      seed_net=x.sum(1).tolist(), wins=int((x.sum(1)>0).sum()))
    return result


def compare(metrics):
    w = weights()
    fields = ("success","fixed","reached","timeout","rejected_write","unauthorized","repeat_check")
    paired = {}
    def record(name, parts):
        # 同一个种子和题目下先做差，再等权汇总两个监督条件。
        dx = {key:np.mean([metrics[a][key]-metrics[b][key] for a,b in parts], axis=0)
              for key in fields}
        result = paired[name] = {k:interval(v,w,k=="success") for k,v in dx.items()}
        if len(parts)==1:
            a,b = parts[0]
            codes = ["success","timeout","unauthorized","wrong_write","premature","early_stop"]
            result["from_to"] = {i:{j:int((metrics[b][i]*metrics[a][j]).sum()) for j in codes}
                                 for i in codes}
        return dx["success"]
    for a,b in [("restore","graph"),("asym","restore"),("asym","grpo"),("asym","graph"),
                ("graph","grpo"),("asym","sft"),("grpo","sft")]:
        parts = [(g+"_"+a,g+"_"+b) for g in GROUPS]
        record(a+"-"+b, parts)
        for group, pair in zip(GROUPS,parts,strict=True):
            record(group+":"+a+"-"+b, [pair])
    delta = {}
    for mode in ("sft", *MODES):
        delta[mode] = record("prove-ordinary@"+mode, [("prove_"+mode,"ordinary_"+mode)])
    for mode in MODES:
        paired["interaction@"+mode] = {"success":interval(delta[mode]-delta["sft"],w,True)}
    for group in GROUPS:
        record(group+"_sft-anchor", [(group+"_sft","anchor")])
    return paired


def summarize(data):
    check(data["plan"]["seeds"] == SEEDS and set(data["cells"]) == set(map(str, SEEDS)),
          "种子集合")
    check(data["plan"]["groups"] == list(GROUPS) and data["plan"]["arms"] == list(MODES),
          "实验组")
    training = {}
    for g in GROUPS:
        for a in ("sft", *MODES):
            arms = [data["training"][str(s)][g][a] for s in SEEDS]
            for s,r in zip(SEEDS, arms, strict=True):
                runs = data["training"][str(s)]
                check(r["file"] == data["cells"][str(s)][g+"_"+a]["file"], "适配器")
                check(runs["ordinary"]["sft"]["initial"] == runs["prove"]["sft"]["initial"]
                      and runs["ordinary"]["sft"]["schedule"] == runs["prove"]["sft"]["schedule"],
                      "配对监督")
                if a != "sft":
                    check(r["first"] == runs[g]["grpo"]["first"] and
                          r["initial"] == runs[g]["sft"]["adapter"] and len(r["curve"])==8,
                          "同组起点")
                    check(sum(b["updates"] for b in r["curve"]) == r["updates"], "步数")
                else:
                    check(r["labels"] == 382 and r["updates"] == 24, "监督动作")
            v = training[g+"_"+a] = dict(updates=[r["updates"] for r in arms],
                    peak_mib=max(r["peak_mib"] for r in arms),
                    seconds=round(sum(r["seconds"] for r in arms),2))
            if a == "sft":
                v["tokens"] = sum(r["tokens"] for r in arms)
                continue
            batches = [b for r in arms for b in r["curve"]]
            v["tokens"] = sum(b["input_tokens"] for b in batches)
            v["states"] = sum(b["states"] for b in batches)
            counts = Counter()
            for b in batches:
                counts.update({k:n for k,n in b["counts"].items() if k != "advantage_sha"})
            check(counts["sampled"] == 720, "采样总数")
            v["counts"] = dict(counts)
            v["pass_curve"] = [sum(r["curve"][j]["counts"]["passed"] for r in arms)
                               for j in range(8)]
    metrics, test = outcomes(data,"blind")
    return dict(frozen=digest(data), training=training, blind=test, dev=outcomes(data,"dev")[1],
                paired=compare(metrics))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("public", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    result = summarize(read(args.public))
    if args.check:
        check(result == read(args.check), "汇总与复算不一致")
        print("自然长链逐题指标和配对区间一致")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
