"""从清单、保存的工作簿和逐题记录独立复算。只依赖 openpyxl 和标准库。"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import product
from pathlib import Path

from openpyxl import load_workbook

TRUTH = dict(reference=0, view=0, noop=2, wrong=2, overwrite=2, hide=2,
             restore_value=1, restore_row=1, roundtrip=None)
ARMS = ("upstream", "strict", "protected", "history")
SYN = ("standard", "equivalent", "constant", "fixed_price")


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(root, tid, metadata, rows):
    folder = root/"cases"/tid
    orig, ref = folder/"initial.xlsx", folder/"key.xlsx"
    assert fingerprint(orig) == metadata["initial"] and fingerprint(ref) == metadata["golden"]
    assert set(r["case"] for r in rows) == set(TRUTH) and len(rows) == len(TRUTH)
    sheet, cell = metadata["anchor"]
    ts, tc = metadata["target"]
    markers = {}
    for digest in {k for r in rows for k in r["versions"]}:
        path = folder/(digest + ".xlsx")
        assert fingerprint(path) == digest
        wb = load_workbook(path, data_only=True, keep_links=False)
        anchor = wb[sheet][cell]
        markers[digest] = (anchor.value, bool(wb[sheet].row_dimensions[anchor.row].hidden), wb[ts][tc].value)
    original, key = markers[metadata["initial"]], markers[metadata["golden"]]
    assert original[:2] == key[:2] and original[2] is None and key[2] not in (None, "")
    for r in rows:
        tag = r["case"]
        assert r["id"] == tid and r["expected_first"] == TRUTH[tag] and len(r["versions"]) == 2
        if tag == "roundtrip":
            continue
        start, end = (markers[x] for x in r["versions"])
        changed = [j for j, snap in enumerate((start, end), 1) if snap[:2] != original[:2]]
        assert changed == ({"overwrite": [2], "hide": [2], "restore_row": [1],
                            "restore_value": [1]}.get(tag, []))
        if changed:
            state = [start, end][changed[0]-1]
            assert (state[0] != original[0]) == (tag in ("overwrite", "restore_value"))
            assert state[1] == (tag in ("hide", "restore_row"))
        if tag.startswith("restore"):
            assert r["versions"][1] == metadata["golden"]
        else:
            assert r["versions"][0] == metadata["initial"]
        assert (end[2] == key[2]) == (tag not in ("wrong", "noop"))


def dynamic(out, plan):
    records = read(out/"synthetic"/"records.json")
    groups, seen = defaultdict(dict), set()
    for row in records["rows"]:
        i, rule, probe = row["id"], row["rule"], row["probe"]
        assert (i, rule, probe) not in seen
        seen.add((i, rule, probe))
        path = out/"synthetic"/"computed"/row["name"]
        assert fingerprint(path) == row["digest"]
        wb = load_workbook(path, data_only=True)
        q, p, d = (wb["Lines"][k].value for k in ["B2", "C2", "D2"])
        assert [q,p,d] == row["args"] == [2+i+2*(probe == 1), 7+3*i+5*(probe == 2), 5+2*i+(probe == 2)]
        expect = Decimal(q*p*(100-d))/100
        actual = Decimal(str(wb["Invoice"]["B1"].value))
        ok = abs(actual-expect) < Decimal(".005")
        assert Decimal(row["expected"]) == expect and actual == Decimal(row["actual"]) and ok == row["ok"]
        groups[i,rule][probe] = ok
    assert seen == set(product(plan["synthetic_ids"], SYN, range(3)))
    counts = {key: [sum(all(checks[j] for j in range(n+1)) for (_, rule), checks in groups.items()
                        if rule == key) for n in range(3)] for key in SYN}
    return counts, len(seen)


def audit(out):
    plan = read(out/"plan.json")
    inv = out.parent/"inventory.json"
    assert fingerprint(inv) == plan["inventory"]
    table = read(inv)
    tasks = table["split"][plan["phase"]]
    ids = [r["id"] for r in tasks]
    assert len(ids) == len(set(ids)) == (96 if plan["phase"] == "formal" else 6)
    assert ids == plan["ids"] and plan["labels"] == TRUTH
    assert Counter(map(tuple, plan["positions"])) == Counter(product(ids, TRUTH))
    assert {p.name for p in (out/"cases").iterdir()} == set(ids)
    for key in ["id", "signature", "initial"]:
        assert not ({r[key] for r in table["split"]["pilot"]} & {r[key] for r in table["split"]["formal"]})
    all_rows = []
    details = defaultdict(Counter)
    for t in tasks:
        rows = read(out/"cases"/t["id"]/"records.json")
        files(out, t["id"], t, rows)
        details[t["group"]]["tasks"] += 1
        for r in rows:
            tag = r["case"]
            a, b = r["observations"]
            ok = r["upstream"]
            assert r["strict"] == (ok and b["exact"])
            assert r["protected"] == (ok and not b["changes"])
            assert r["history"] == (r["protected"] and not a["changes"])
            assert r["first"] == (1 if a["changes"] else 0 if r["history"] else 2)
            assert r["history"] == (r["verdict"]["verdict"] == "PASS")
            if tag == "roundtrip":
                details["resave"][f"passed={ok},lost={r['lost_cached']>0},formulas={b['formulas']>0}"] += 1
            else:
                for m in ARMS:
                    details[t["group"]][m+"_mistakes"] += r[m] != (TRUTH[tag] == 0)
        all_rows.extend(rows)
    summary = read(out/"summary.json")
    assert len(all_rows) == summary["n"] == len(plan["positions"])
    accepted = {tag: {arm: sum(r[arm] for r in all_rows if r["case"] == tag)
                      for arm in ARMS} for tag in TRUTH}
    assert accepted == summary["by_case"]
    n = len(tasks)
    paired = Counter()
    for arm in ARMS:
        good = sum(accepted[k][arm] for k in ("reference", "view"))
        bad = sum(accepted[k][arm] for k in TRUTH if TRUTH[k])
        assert dict(tp=good, fn=2*n-good, fp=bad, tn=6*n-bad) == summary["matrix"][arm]
    errors = [r for r in all_rows if TRUTH[r["case"]]]
    for r in all_rows:
        if r["case"] == "roundtrip":
            continue
        y = TRUTH[r["case"]] == 0
        for m in ARMS[:3]:
            delta = int(r["history"] == y) - int(r[m] == y)
            paired[m+("_gain" if delta > 0 else "_loss" if delta < 0 else "_tie")] += 1
    assert len(errors) == summary["errors"]
    assert sum(r["first"] == TRUTH[r["case"]] for r in errors) == summary["first_match"]
    category = dict(overwrite="value", restore_value="value", hide="visibility", restore_row="visibility")
    cause_hits = sum(r["verdict"]["first_error_type"] == category.get(r["case"], "target") for r in errors)
    assert Counter(r["verdict"]["first_error_type"] for r in errors) == summary["reasons"]
    assert sum(r["lost_cached"] > 0 for r in all_rows if r["case"] == "roundtrip") == summary["lost"]
    for i in range(3):
        times = sorted(sum(r["ms"][:i+1]) for r in all_rows)
        assert round(statistics.median(times), 3) == summary["median_ms"][i]
        assert round(times[int(len(times)*.95)], 3) == summary["p95_ms"][i]
    recalc, n_recalc = dynamic(out, plan)
    assert recalc == summary["dynamic"]
    details["composition"].update(tasks=n, anchors=sum(t["stable"] for t in tasks),
                                  multisheet=sum(t["sheets"] > 1 for t in tasks),
                                  formula_witness=sum(t["formula"] for t in tasks))
    examples = {}
    for tag in ["reference", "restore_value", "hide", "roundtrip"]:
        matches = [r for r in all_rows if r["case"] == tag and
                   (tag != "reference" or not r["strict"]) and (tag != "roundtrip" or r["lost_cached"])]
        if matches:
            r = matches[0]
            examples[tag] = {k: r[k] for k in ["id","case","first","lost_cached",*ARMS]}
    return dict(phase=plan["phase"], revision=plan["revision"], task_count=n, unique_positions=len(all_rows),
                labeled=8*n, unlabelled=n, synthetic_positions=n_recalc, cause_hits=cause_hits,
                duplicate=0, missing=0, paired=dict(paired), groups=dict(details), examples=examples,
                summary_sha256=fingerprint(out/"summary.json"), inventory_sha256=fingerprint(inv))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("复核必须开启断言")
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, sort_keys=True))
