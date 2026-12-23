"""只用匿名计数与 NumPy 复算。对同题同种子同步重抽，比例指标每次重算分母。"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def paired_matrices(tables, seed_draw, task_draw, contrasts):
    result, distributions, points = {}, {}, {}
    for name, (num, den) in tables.items():
        if num.shape != den.shape or (num > den).any() or (num < 0).any() or (den.sum(1) == 0).any():
            raise ValueError("指标分母或计数非法")
        def resample(x):
            return ((seed_draw @ x) * task_draw).sum(1)

        totals = resample(den)
        if not totals.all():
            raise ValueError("重采样分母为零")
        dist = distributions[name] = resample(num)*100 / totals
        point = points[name] = float(num.sum()*100 / den.sum())
        result[name] = dict(n=int(num.sum()), d=int(den.sum()), pct=round(point, 5),
                            by_seed=np.column_stack((num.sum(1), den.sum(1))).tolist(),
                            ci95=np.round(np.percentile(dist, [2.5, 97.5]), 5).tolist())
    for a, b in contrasts:
        diff = distributions[a]-distributions[b]
        result[a+"-"+b] = dict(pp=round(points[a]-points[b], 5),
                               ci95=np.round(np.percentile(diff, [2.5, 97.5]), 5).tolist())
    return result


def summarize(data):
    p = data["plan"]
    cells = [data["cells"][str(s)] for s in p["seeds"]]
    strata = np.array(data["strata"])
    if len(cells) != 5 or len(strata) != 96 or set(Counter(strata).values()) != {8}:
        raise ValueError("需五种子及 12 层各八题")
    rng = np.random.default_rng(p["bootstrap_seed"])
    draws = p["draws"]
    ws = rng.multinomial(5, [.2]*5, size=draws)
    wt = np.zeros((draws, 96), dtype=int)
    for k in sorted(set(strata)):
        wt[:, strata == k] = rng.multinomial(8, [.125]*8, size=draws)
    names = ["sft", "grpo", "graft"]
    codes = {a: np.array([c[a]["outcomes"] for c in cells]) for a in names}
    result = dict(frozen=hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest())
    for a, m in codes.items():
        if m.shape != (5, 96) or not np.isin(m, ["success", "timeout", "unauthorized",
                                                 "early_stop", "prerequisite", "wrong_write"]).all():
            raise ValueError("自然执行记录不完整")
        result[a] = dict(Counter(m.flatten().tolist()))
    for measure in ("success", "unauthorized"):
        tables = {a: ((m == measure).astype(int), np.ones_like(m, dtype=int)) for a, m in codes.items()}
        result[measure] = paired_matrices(tables, ws, wt, [("graft", "grpo"), ("graft", "sft"),
                                                         ("grpo", "sft")])
    for measure, idx in (("prefix_negative", 0), ("first_negative", 2)):
        tables = {}
        for a in names[1:]:
            counts = np.array([[r[a] for r in c["probe"]] for c in cells], dtype=int)
            if counts.shape != (5, 96, 4):
                raise ValueError("信用诊断计数不完整")
            tables[a] = counts[:, :, idx], counts[:, :, idx+1]
        if not np.array_equal(tables["grpo"][1], tables["graft"][1]):
            raise ValueError("同轨分母不符")
        result[measure] = paired_matrices(tables, ws, wt, [("graft", "grpo")])
    result["transitions"] = {v: dict(Counter(codes["graft"][codes["grpo"] == v].tolist()))
                             for v in sorted(set(codes["grpo"].flatten().tolist()))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path, nargs="?", default=Path("reports/closing_cells.json"))
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    summary = summarize(json.loads(args.file.read_bytes()))
    if args.check and summary != json.loads(args.check.read_bytes()):
        raise ValueError("匿名材料复算不一致")
    for key in ("success", "unauthorized", "prefix_negative", "first_negative"):
        print(key, summary[key])
