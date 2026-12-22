"""不依赖模型和 GPU。用 NumPy 对匿名通过位图复算五项主比较。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def require(ok):
    if not ok:
        raise ValueError("匿名结果与报告不符")


def verify(folder):
    d = json.loads((folder/"p1_cells.json").read_bytes())
    ref = json.loads((folder/"p1_summary.json").read_bytes())
    require(hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest() == ref["frozen"])
    tasks = np.asarray([k for k,_ in d["blocks"]])
    seed_ids = list(map(str, range(3101,3106)))
    require(set(seed_ids) == set(d["cells"]) and len(set(tasks)) == 6)
    draws = 5000
    rng = np.random.default_rng(7201)
    ws = rng.multinomial(5, [.2]*5, size=draws)
    wt = np.zeros((draws,96), int)
    for k in sorted(set(tasks)):
        idx = np.flatnonzero(tasks == k)
        require(len(idx)==16)
        wt[:,idx] = rng.multinomial(16,[1/16]*16,size=draws)
    raw = {}
    for arm, stats in ref["blind"].items():
        raw[arm] = np.array([list(map(int,d["cells"][s][arm]["success_bits"])) for s in seed_ids])
        require(raw[arm].shape == (5,96) and np.isin(raw[arm],[0,1]).all())
        require(raw[arm].sum(1).tolist() == stats["success_seeds"])
        require(int(raw[arm].sum()) == stats["counts"]["success"])
    for name in d["plan"]["primary"]:
        if name == "prove-ordinary@sft":
            diff = raw["prove_sft"] - raw["ordinary_sft"]
        else:
            x,y = name.split("-")
            diff = sum(raw[g+"_"+x]-raw[g+"_"+y] for g in ("ordinary","prove")) / 2
        v = ref["paired"][name]["success"]
        require(diff.sum(1).tolist() == v["seed_net"])
        require(round(float(diff.mean()*100),4) == v["pp"])
        dist = ((ws @ diff)*wt).sum(1)*(100/480)
        for key,q in [("ci95",[2.5,97.5]), ("ci99",[.5,99.5])]:
            np.testing.assert_allclose(np.percentile(dist,q),v[key],rtol=0,atol=.000051)
        print(name, v["pp"], v["ci95"], v["ci99"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=Path(__file__).resolve().parents[1]/"reports")
    verify(p.parse_args().folder)
