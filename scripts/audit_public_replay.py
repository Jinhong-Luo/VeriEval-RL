"""从逐题二值表独立复算参考流程，不加载项目实现或上游运行环境。"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

data, source, output = map(Path, sys.argv[1:])
raw = (data / "tasks.json").read_bytes()
if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8":
    raise ValueError("题库版本不符")
tasks = {t["id"]: t["evaluation_criteria"]["actions"] or [] for t in json.loads(raw)}
splits = json.loads((data / "split_tasks.json").read_bytes())
results = [json.loads(line) for line in source.read_text(encoding="utf8").splitlines()]
if len(results) != 114 or len({r["task"] for r in results}) != 114 or set(tasks) != set(splits["base"]):
    raise ValueError("会话重复或缺失")
counts = defaultdict(Counter)
passed = defaultdict(Counter)
cost = []
rows = []
for res in results:
    tid, group = res["task"], res["split"]
    if group not in ("train", "test") or tid not in splits[group]:
        raise ValueError("划分不符")
    if [r["step"] for r in res["rows"]] != list(range(len(tasks[tid]))):
        raise ValueError("动作重复或缺失")
    for name in ["all", group]:
        counts[name].update(tasks=1, empty=int(not tasks[tid]), cuts=len(tasks[tid]))
    for i, r in enumerate(res["rows"]):
        rows.append((tid, r))
        keys = {"clean","equivalent","empty","unanswered","future_group","late_event","label_in_input"}
        if i:
            keys.add("bad_reply")
        if not r["initial"] or not r["final"]:
            keys.add("wrong_db")
        if set(r["checks"]) != keys:
            raise ValueError("注入覆盖不完整")
        for k in ("initial","final","rebuilt","continued","error"):
            if type(r[k]) != bool:
                raise ValueError("状态未决")
            counts["all"][k] += int(r[k])
            counts[group][k] += int(r[k])
        for variant, flags in r["checks"].items():
            if len(flags) != 3 or any(type(b) != bool for b in flags):
                raise ValueError("判定未决")
            for name in [variant, "positive" if variant in ("clean","equivalent") else "injected"]:
                passed[name].update(n=1, pairs=int(flags[0]), time=int(flags[1]), bound=int(flags[2]))
        cost.append(r["us"])
if len(rows) != 550 or sum(map(len,tasks.values())) != 550:
    raise ValueError("总数错误")
out = dict(counts=counts, accepted=passed, median_us=statistics.median(cost),
           p95_us=sorted(cost)[(95*len(cost)-1)//100],
           source_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
           no_actions=[k for k,v in tasks.items() if not v],
           stale_example=next(([tid,r["step"]] for tid,r in rows if not r["initial"]), None),
           future_example=next(([tid,r["step"]] for tid,r in rows if not r["final"]), None))
print(json.dumps(out, sort_keys=True))
with output.open("x", encoding="utf8") as dest:
    json.dump(out, dest, ensure_ascii=False, sort_keys=True, indent=2)
