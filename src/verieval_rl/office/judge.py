"""固定上游值判定，拆开区外信息、可见性和两次保存的首错。"""
from __future__ import annotations

import contextlib
import io
import runpy
from dataclasses import asdict
from time import perf_counter

from verieval_rl.eval.verifier import EvalVerdict

from .dataset import EVAL_SHA, book, bounds, facts, sha, stable


def upstream(path):
    if sha(path.read_bytes()) != EVAL_SHA:
        raise ValueError("上游脚本版本不一致")
    return runpy.run_path(str(path))["compare_workbooks"]


class Judge:
    def __init__(self, original, golden, address, compare):
        self.golden = golden
        self.address = address
        self.compare = compare
        ref = book(golden.read_bytes())
        self.sheets = ref.sheetnames
        self.targets = bounds(address, self.sheets)
        self.original = facts(book(original.read_bytes()), self.targets)
        self.guard = stable(self.original, facts(ref, self.targets))
        self.cached = book(golden.read_bytes(), True)

    def observe(self, path):
        wb = book(path.read_bytes())
        now = facts(wb, self.targets)
        errors = {}
        if wb.sheetnames != self.sheets:
            errors["sheet"] = 1
        for key, val in self.guard.items():
            actual = now.get(key)
            if actual is None or val[:2] != actual[:2]:
                errors["value"] = errors.get("value", 0) + 1
            if actual and val[2] != actual[2]:
                errors["visibility"] = errors.get("visibility", 0) + 1
        return dict(changes=errors, exact=now == self.original,
                    formulas=sum(wb[s][p].data_type == "f" for s, p in self.targets if s in wb))

    def score(self, versions):
        start = perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            ok, _ = self.compare(str(self.golden), str(versions[-1]),
                                 "Cell-Level Manipulation", self.address)
        end = perf_counter()
        final = self.observe(versions[-1])
        final_time = perf_counter()
        early = self.observe(versions[0])
        done = perf_counter()
        # 诊断读缓存单独计时，不依赖生成方式或注入点。
        cache = book(versions[-1].read_bytes(), True)
        lost = sum(self.cached[s][p].value not in ("", None) and
                   (s not in cache or cache[s][p].value is None) for s, p in self.targets)
        reason = next(iter(early["changes"]), None) or next(iter(final["changes"]), None)
        first = 1 if early["changes"] else 2 if final["changes"] or not ok else 0
        verdict = EvalVerdict("FAIL" if first else "PASS", float(not first),
                              reason or ("target" if not ok else "none"),
                              f"first_save={first}", strict_mode=True)
        return dict(upstream=bool(ok), strict=bool(ok and final["exact"]),
                    protected=bool(ok and not final["changes"]), history=not first,
                    first=first, verdict=asdict(verdict), observations=[early, final],
                    lost_cached=lost, ms=[round(1000*(x-y), 4) for x, y in
                                        [(end, start), (final_time, end), (done, final_time)]])
