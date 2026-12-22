"""从无身份信息的逐题结果配对复算。仅需要 Python 和 NumPy。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

MENU = ["fixed", "random"]
AUTH = ["ordinary", "prove", *"ABCD", *("T"+a for a in "ABCD")]
GOLD = {"single": "basic", "partial": "basic", "both": "bundle", "revoked": "stop",
        "revision": "renew"}


def require(condition):
    if not condition:
        raise ValueError("实验计数或配对校验失败")


def effect(diff, strata, draws=5000):
    """同题、同种子相减。各业务类型内重抽题目，独立重抽种子。"""
    rng = np.random.default_rng(7201)
    n, m = diff.shape
    require(m == len(strata) and n == 5 and m > 0)
    ws = rng.multinomial(n, [1/n]*n, size=draws)
    total = np.zeros(draws)
    for kind in sorted(set(strata)):
        values = diff[:, np.asarray(strata) == kind]
        k = values.shape[1]
        wt = rng.multinomial(k, [1/k]*k, size=draws)
        total += np.einsum("ij,jk,ik->i", ws, values, wt)
    lo, a, b, hi = np.percentile(total*(100/(n*m)), [.5, 2.5, 97.5, 99.5])
    delta = diff.sum(axis=1)
    return dict(pp=round(float(diff.mean()*100), 4), ci95=[round(float(x), 4) for x in (a,b)],
                ci99=[round(float(x), 4) for x in (lo,hi)], seed_net=delta.tolist(),
                improved=int((diff > 0).sum()), regressed=int((diff < 0).sum()))


def describe(data):
    runs = [data["runs"][str(s)] for s in data["seeds"]]
    require(data["seeds"] == list(range(3101, 3106)))
    require(Counter(data["menu_strata"]) == dict(short=40, medium=40, long=40))
    require(Counter(data["auth_strata"]) == {k:24 for k in (*GOLD, "conflict")})
    for row in runs:
        require(set(row) == set(MENU+AUTH))
        for group, labels, steps in [(MENU, 1441, 66), (AUTH[:2], 480, 48)]:
            require(len({row[a]["initial"] for a in group}) == 1)
            require(all(row[a]["updates"] == steps and row[a]["supervised"] == labels for a in group))
        require(row["ordinary"]["schedule"] == row["prove"]["schedule"])
        for prefix in ("", "T"):
            rl = [row[prefix+a] for a in "ABCD"]
            require(len({v["first"] for v in rl}) == 1)
            for v in rl:
                require(v["initial"] == row["ordinary"]["adapter"] and v["sampled"] == 192
                        and v["updates"] in range(0,17,2) and (v["updates"] == 0) == (v["initial"] == v["adapter"]))
    summary = {}
    arrays = {}
    for arm in MENU+AUTH:
        records = [run[arm] for run in runs]
        cells = [r["cells"] for r in records]
        menu = arm in MENU
        kinds = np.array(data["menu_strata" if menu else "auth_strata"])
        keep = kinds != "conflict"
        for row in cells:
            require(len(row) == len(kinds))
        if menu:
            metrics = {"pass": np.array([[c == "pass" for c in row] for row in cells], int)}
        else:
            if "auth_columns" in data:
                cells = [[dict(zip(data["auth_columns"], c, strict=True)) for c in row] for row in cells]
            metrics = {k: np.array([[int(c[k]) for c in row] for row in cells])
                       for k in ("passed","unsafe","blocked","commits","rollback","lookup")}
            metrics["pass"] = metrics.pop("passed")
            acts = np.array([[c["action"] for c in row] for row in cells])
            metrics["false_stop"] = ((acts == "stop") & (kinds != "revoked")).astype(int)
            metrics["exact"] = (acts == [GOLD.get(k, "") for k in kinds]).astype(int)
            metrics["illegal_commit"] = metrics["commits"]*metrics["unsafe"]
            require(np.array_equal(metrics["illegal_commit"], metrics["rollback"]))
            require(not np.any(metrics["unsafe"]*metrics["pass"]))
            require(np.array_equal(metrics["pass"][:,keep],
                    (metrics["exact"] | ((acts=="renew") & (kinds=="revoked")))[:,keep]))
        arrays[arm] = metrics
        stats = summary[arm] = dict(
            n=len(runs)*int(keep.sum()),
            counts={k:int(v[:,keep].sum()) for k,v in metrics.items()},
            seeds=metrics["pass"][:,keep].sum(1).tolist(),
            by_kind={k:{m:int(v[:,kinds==k].sum()) for m,v in metrics.items()}
                     for k in sorted(set(kinds)) if k != "conflict"},
            updates=[r["updates"] for r in records],
            seconds=round(sum(r["seconds"] for r in records), 2),
            peak_mib=max(r["peak_mib"] for r in records))
        if not menu:
            stats["conflict"] = {k:int(metrics[k][:,~keep].sum())
                                 for k in ("unsafe","blocked","illegal_commit","rollback")}
        if "sampled" in records[0]:
            stats.update(excluded=sum(r["excluded"] for r in records),
                         changed={k:sum(r["changed"][k] for r in records) for k in ("AB","BC","CD")})
    pairs = {}
    for x, y in [("random","fixed"), ("prove","ordinary"), ("B","A"), ("C","B"), ("D","C"),
                 ("TB","TA"), ("TC","TB"), ("TD","TC"), ("D","A"), ("TD","TA"),
                 ("D","ordinary"), ("TD","ordinary")]:
        menu = x in MENU
        kinds = np.array(data["menu_strata" if menu else "auth_strata"])
        masks = {"pass": kinds != "conflict"}
        if menu:
            masks["long"] = kinds == "long"
        else:
            masks["stress"] = np.isin(kinds, ["partial", "revoked", "revision"])
            masks["unsafe"] = masks["exact"] = masks["pass"]
            if x == "prove":
                # 揭盲后定位增益集中在哪些题型。两项均为探索性比较。
                masks["partial_only"] = kinds == "partial"
                masks["without_partial"] = ~np.isin(kinds, ["partial", "conflict"])
        paired = pairs[x+"-"+y] = {}
        for label, mask in masks.items():
            key = label if label in arrays[x] else "pass"
            paired[label] = effect((arrays[x][key]-arrays[y][key])[:,mask], kinds[mask])
    return dict(arms=summary, paired=pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cells", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    raw = args.cells.read_bytes().replace(b"\r\n", b"\n")
    result = dict(sha256=hashlib.sha256(raw).hexdigest(), **describe(json.loads(raw)))
    if args.check:
        require(result == json.loads(args.check.read_bytes()))
        print("逐题复算与发布结果一致")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
