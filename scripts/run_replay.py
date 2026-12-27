"""VE-SHLAB 私有批次。按会话原子落盘，断点绑定代码、源记录与上游资源。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from verieval_rl.replay.cuts import digest, encode
from verieval_rl.replay.retail import FILES, METHODS, REV, TRACE_SHA, preflight, replay


def write(path, obj):
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as stream:
        stream.write(encode(obj) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def locked(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def config(traces, pilot, workers):
    files = sorted(Path("src/verieval_rl/replay").glob("*.py")) + [
        Path(__file__).resolve(), Path("scripts/audit_replay.py")]
    return dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                cpu=platform.processor(), python=platform.python_version(), platform=platform.platform(),
                dependencies={name: version(name) for name in ("pydantic", "loguru")},
                workers=workers, pilot=pilot, methods=METHODS, tau_revision=REV, data=FILES,
                source=TRACE_SHA, jobs=preflight(traces, pilot))


def bind(root, cfg):
    manifest = root / "plan.json"
    if manifest.exists():
        if digest(json.loads(manifest.read_bytes())) != digest(cfg):
            raise RuntimeError("批次配置变化，禁止续写")
    elif list(root.glob("session-*.json")):
        raise RuntimeError("断点缺少配置")
    else:
        write(manifest, cfg)
    return digest(cfg)


def read(root, key, tid, job):
    obj = json.loads((root / f"session-{tid}.json").read_bytes())
    result = obj["result"]
    if (obj["plan"] != key or digest(result) != obj["checksum"] or result["sha"] != job["sha"]
            or result["task"] != tid or result["split"] != job["split"]
            or [(m["cut"], m["group"]) for m in result["rows"]] !=
            sorted((int(k), v) for k, v in job["groups"].items())):
        raise RuntimeError("断点内容冲突")
    return result["rows"]


def summarize(rows):
    def counts(group):
        return {**{name: sum(m[name] == m["gold"] for m in group)
                   for name in ("initial", "final", "restored")},
                "cuts": len(group), "calls": sum(m["group"] for m in group),
                "matched": sum(m["matched"] for m in group),
                "next": sum(m["after"] == m["next_db"] for m in group),
                "writes": sum(m["writes"] for m in group), "errors": sum(m["errors"] for m in group),
                "multi": sum(m["group"] > 1 for m in group)}

    checks = {}
    for kind in sorted({k for m in rows for k in m["checks"]}):
        values = [m["checks"][kind] for m in rows if kind in m["checks"]]
        checks[kind] = dict(n=len(values), **{name: sum(v[i] for v in values)
                                               for i, name in enumerate(METHODS)})
    timing = {}
    for name in rows[0]["ns"]:
        values = sorted(r["ns"][name] for r in rows)
        timing[name] = {"median_us": statistics.median(values) / 1000,
                        "p95_us": values[(95 * len(values) - 1) // 100] / 1000}
    return dict(all=counts(rows), prior_write=counts([m for m in rows if m["prior"]]),
                train=counts([m for m in rows if m["split"] == "train"]),
                test=counts([m for m in rows if m["split"] == "test"]),
                checks=checks, timing=timing)


def worker(traces, tid, job):
    begin = time.monotonic()
    result = replay((traces / f"{tid}.json").read_bytes(), job)
    result.update(pid=os.getpid(), wall_s=time.monotonic() - begin)
    return result


def schedule(root, cfg, traces, interrupt=0):
    key = bind(root, cfg)
    jobs = cfg["jobs"]
    other = {p.name for p in root.glob("session-*.json")} - {f"session-{t}.json" for t in jobs}
    if other:
        raise RuntimeError("存在未知会话")
    todo = []
    for tid, job in jobs.items():
        if (root / f"session-{tid}.json").exists():
            read(root, key, tid, job)
        else:
            todo.append(tid)
    if todo and (root / "summary.json").exists():
        raise RuntimeError("已汇总批次缺失断点，禁止覆盖")
    print(f"reuse={len(jobs)-len(todo)} pending={len(todo)} plan={key}", flush=True)
    if todo:
        pending = iter(todo[:interrupt] if interrupt else todo)
        with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
            active = {}

            def dispatch():
                tid = next(pending, None)
                if tid is not None:
                    active[pool.submit(worker, traces, tid, jobs[tid])] = tid
                    print("dispatch", tid, flush=True)

            for _ in range(cfg["workers"]):
                dispatch()
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    tid = active.pop(future)
                    result = future.result()
                    write(root / f"session-{tid}.json",
                          dict(result=result, checksum=digest(result), plan=key))
                    read(root, key, tid, jobs[tid])
                    print(f"saved {tid} cuts={len(result['rows'])}", flush=True)
                for _ in done:
                    dispatch()
        if interrupt and len(todo) > interrupt:
            print("pilot interruption before next dispatch", flush=True)
            raise SystemExit(75)
    rows = [dict(row, split=job["split"]) for tid, job in jobs.items()
            for row in read(root, key, tid, job)]
    summary = dict(plan=key, sessions=len(jobs), **summarize(rows))
    dest = root / "summary.json"
    if dest.exists():
        if json.loads(dest.read_bytes()) != summary:
            raise RuntimeError("汇总冲突")
    else:
        write(dest, summary)
    print(json.dumps(summary, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--interrupt-after", type=int, default=0)
    args = parser.parse_args()
    if args.interrupt_after and (not args.pilot or args.interrupt_after < 1):
        parser.error("仅小试允许主动中断")
    if args.out.resolve().is_relative_to(args.traces.resolve()):
        parser.error("输出不能写入输入目录")
    from loguru import logger
    logger.disable("tau2")
    os.umask(0o077)
    with locked(args.out):
        cfg = config(args.traces, args.pilot, args.workers)
        schedule(args.out, cfg, args.traces, args.interrupt_after)


if __name__ == "__main__":
    main()
