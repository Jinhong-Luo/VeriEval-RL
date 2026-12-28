"""冻结计划后按独立任务原子落盘。每对裁判共用同一个文件。"""
from __future__ import annotations

import argparse
import collections
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import openpyxl

from verieval_rl.office.dataset import DATA_SHA, EVAL_SHA, SEED, archive, dump, sha
from verieval_rl.office.fixtures import LABELS, controls
from verieval_rl.office.judge import Judge, upstream
from verieval_rl.office.recalc import RULES, simulate

METHODS = ("upstream", "strict", "protected", "history")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def command(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def plan(root, selection, name):
    versions = dict(python=sys.version, openpyxl=openpyxl.__version__, os=platform.platform(),
                    office=command("libreoffice", "--version"), cuda=os.getenv("CUDA_VISIBLE_DEVICES"),
                    threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                             "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    return dict(revision=command("git", "rev-parse", "HEAD"), environment=versions,
                inventory=sha((root/"inventory.json").read_bytes()), data=DATA_SHA, evaluator=EVAL_SHA,
                ids=[r["id"] for r in selection], labels=LABELS, methods=list(METHODS),
                phase=name, synthetic_ids=[0, 1] if name == "pilot" else list(range(10, 18)),
                rules=list(RULES), probes=[0, 1, 2], api_calls=0, seed=SEED,
                positions=[[r["id"], case] for r in selection for case in LABELS])


def execute(root, row, pair, compare):
    folder = root / "cases" / row["id"]
    folder.mkdir(exist_ok=True, parents=True)
    before, gold = pair
    if [sha(before), sha(gold)] != [row["initial"], row["golden"]]:
        raise ValueError("文件版本变化")
    initial_path, ref_path = folder/"initial.xlsx", folder/"key.xlsx"
    initial_path.write_bytes(before)
    ref_path.write_bytes(gold)
    judge = Judge(initial_path, ref_path, row["address"], compare)
    if len(judge.guard) != row["stable"]:
        raise ValueError("受保护原信息数变化")
    batch, records = controls(row, pair), []
    if set(batch) != set(LABELS):
        raise ValueError("操作计划不符")
    for case, files in sorted(batch.items(), key=lambda kv: sha((row["id"]+kv[0]).encode())):
        paths = []
        for data in files:
            path = folder / (sha(data) + ".xlsx")
            if not path.exists():
                path.write_bytes(data)
            if sha(path.read_bytes()) != path.stem:
                raise ValueError("回读不一致")
            paths.append(path)
        result = judge.score(paths)
        records.append(dict(id=row["id"], case=case, expected_first=LABELS[case],
                            versions=[p.stem for p in paths], **result))
    dump(folder/"records.json", records)


def aggregate(rows, synthetic):
    matrix = {}
    by_case = collections.defaultdict(collections.Counter)
    for key in METHODS:
        values = collections.Counter()
        for r in rows:
            by_case[r["case"]][key] += int(r[key])
            if r["expected_first"] is None:
                continue
            expected = r["expected_first"] == 0
            values[("tp" if expected else "fp") if r[key] else ("fn" if expected else "tn")] += 1
        matrix[key] = {k: values[k] for k in ("tp", "fp", "tn", "fn")}
    dynamic = {}
    for rule in RULES:
        groups = collections.defaultdict(list)
        for item in synthetic["rows"]:
            if item["rule"] == rule:
                groups[item["id"]].append(item)
        dynamic[rule] = [sum(all(x["ok"] for x in items if x["probe"] <= n) for items in groups.values())
                         for n in range(3)]
    firsts = [r for r in rows if r["expected_first"]]
    timing = [[sum(r["ms"][:j]) for r in rows] for j in (1, 2, 3)]
    return dict(matrix=matrix, by_case=dict(by_case), dynamic=dynamic,
                n=len(rows), first_match=sum(r["first"] == r["expected_first"] for r in firsts),
                errors=len(firsts), reasons=dict(collections.Counter(r["verdict"]["first_error_type"] for r in firsts)),
                lost=sum(r["lost_cached"] > 0 for r in rows if r["case"] == "roundtrip"),
                median_ms=[round(statistics.median(t), 3) for t in timing],
                p95_ms=[round(sorted(t)[int(len(t)*0.95)], 3) for t in timing],
                recalc_s=synthetic["wall_s"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=["pilot", "formal"])
    p.add_argument("--batch", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    root = args.root.resolve()
    out = root / args.batch
    out.mkdir(exist_ok=True, parents=True)
    if (out/"FROZEN.sha256").exists() or command("git", "status", "--porcelain", "--", "src", "scripts", "tests"):
        raise SystemExit("批次已冻结或源码未固定")
    target = read(root/"inventory.json")["split"][args.phase]
    manifest = plan(root, target, args.phase)
    path = out/"plan.json"
    if path.exists() and read(path) != manifest:
        raise SystemExit("配置变化，不允许续写")
    if not path.exists():
        dump(path, manifest)
    compare = upstream(root/"inputs"/"evaluation.py")
    _, data = archive(root/"inputs"/"verified.tar.gz")
    progress = out/"time.jsonl"
    start = time.monotonic()
    count = 0
    print(f"pid={os.getpid()} {args.batch} tasks={len(target)}", flush=True)
    for i, row in enumerate(target, 1):
        f = out/"cases"/row["id"]/"records.json"
        if f.exists():
            if {r["case"] for r in read(f)} != set(LABELS) or len(read(f)) != len(LABELS):
                raise ValueError("断点不完整")
            continue
        execute(out, row, data[row["id"]], compare)
        count += 1
        if i == 1 or i % 8 == 0 or i == len(target):
            print(i, "tasks", i*len(LABELS), "positions", round(time.monotonic()-start, 2), "s", flush=True)
        if args.limit and count >= args.limit:
            break
    complete = all((out/"cases"/r["id"]/"records.json").exists() for r in target)
    if complete:
        synpath = out/"synthetic"/"records.json"
        synthetic = read(synpath) if synpath.exists() else simulate(out/"synthetic", manifest["synthetic_ids"])
        rows = [r for tid in manifest["ids"] for r in read(out/"cases"/tid/"records.json")]
        summary = aggregate(rows, synthetic)
        dump(out/"summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False))
    with progress.open("a", encoding="utf8") as log:
        log.write(json.dumps(dict(new_tasks=count, complete=complete, pid=os.getpid(),
                                 elapsed_s=round(time.monotonic()-start, 3),
                                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)) + "\n")


if __name__ == "__main__":
    main()
