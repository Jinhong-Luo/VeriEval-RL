"""只认冻结数据和上游脚本。先做可执行性盘点，再按文件划分。"""
from __future__ import annotations

import hashlib
import os
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import openpyxl
from openpyxl.utils import range_boundaries, get_column_letter

DATA_SHA = "10ef893dd29cb13ab97143ea787e68cdc9574a13873ab9a54e50b31dc03fc949"
EVAL_SHA = "4ae77cee8df01d1f34684fceab972810d696886533d33be2e89373de6b4d3de3"
ROOT = "spreadsheetbench_verified_400/"
SEED = os.getenv("OFFICE_EVAL_SEED", "spreadsheet-eval-v1")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def archive(path):
    if sha(path.read_bytes()) != DATA_SHA:
        raise ValueError("数据包校验失败")
    with tarfile.open(path) as tar:
        content = {m.name.removeprefix(ROOT): tar.extractfile(m).read()
                   for m in tar if m.isfile() and m.name.startswith(ROOT)}
    rows = json.loads(content["dataset.json"])
    if len(rows) != 400 or len({str(r["id"]) for r in rows}) != 400:
        raise ValueError("清单数或唯一题号数有误")
    pairs = {}
    for row in rows:
        tid = str(row["id"])
        prefix = "spreadsheet/" + tid + "/"
        def read(suffix, other):
            key = prefix + f"1_{tid}_{suffix}.xlsx"
            return content.get(key, content.get(prefix + other + ".xlsx", b""))
        pairs[tid] = (read("init", "initial"), read("golden", "golden"))
    return rows, pairs


def book(data, cached=False):
    return openpyxl.load_workbook(io.BytesIO(data), data_only=cached, keep_links=False)


def bounds(address, sheets):
    """上游单区域语法。排除会改变上游解析方式的歧义写法。"""
    if address != address.strip() or "," in address or address.count("!") > 1:
        raise ValueError("address")
    name, sep, area = address.rpartition("!")
    sheet = name.strip("'") if sep else sheets[0]
    if sheet not in sheets or not re.fullmatch(r"[A-Z]{1,3}[1-9]\d*(?::[A-Z]{1,3}[1-9]\d*)?", area):
        raise ValueError("address")
    c, r, c2, r2 = range_boundaries(area)
    if c > c2 or r > r2 or c2 > 16384 or r2 > 1048576 or (c2-c+1)*(r2-r+1) > 2000:
        raise ValueError("bounds")
    return {(sheet, f"{get_column_letter(x)}{y}") for x in range(c, c2+1) for y in range(r, r2+1)}


def facts(wb, targets):
    """比较有内容的区外格。保留数值类型、公式文本及行可见性，不比较 XML 序列化。"""
    result = {}
    for ws in wb:
        for cell in ws._cells.values():  # 只遍历实际存在的格子，避开整列样式造成的巨大空区
            key = ws.title, cell.coordinate
            if key in targets or cell.value is None:
                continue
            value = cell.value
            if cell.data_type == "f" and not isinstance(value, str):
                value = tuple(sorted(vars(value).items()))
            dim = ws.row_dimensions.get(cell.row)
            result[key] = cell.data_type, value, bool(dim and dim.hidden)
    return result


def stable(source, golden):
    return {k: v for k, v in source.items() if golden.get(k) == v}


def inspect_pair(pair, address):
    initial, golden = pair
    a, g = book(initial), book(golden)
    if a.sheetnames != g.sheetnames:
        return "sheet_layout"
    try:
        targets = bounds(address, g.sheetnames)
    except ValueError as exc:
        return str(exc)
    if not targets:
        return "no_targets"
    cg = book(golden, cached=True)
    blank = [(s, c) for s, c in sorted(targets)
             if a[s][c].value is None and cg[s][c].value not in (None, "")
             and cg[s][c].data_type != "e" and g[s][c].coordinate == c]
    if not blank:
        return "no_blank_to_cached"
    src, ref = facts(a, targets), facts(g, targets)
    shared = stable(src, ref)
    eligible = [k for k, v in sorted(shared.items())
                if v[0] in {"s", "n", "b"} and not v[2] and v[1] not in (None, "")]
    if not eligible:
        return "no_anchor"
    k = min(eligible, key=lambda x: sha((SEED + repr(x)).encode()))
    return dict(target=blank[0], anchor=k, cells=len(targets), stable=len(shared),
                n_source=len(src), sheets=len(a.sheetnames), formula=g[blank[0][0]][blank[0][1]].data_type == "f",
                group="one" if len(targets) == 1 else "many",
                signature=sha(repr(sorted(src.items())).encode()))


def inventory(path):
    rows, pairs = archive(path)
    entries, seen = [], set()
    for row in rows:
        tid = str(row["id"])
        pair = pairs[tid]
        entry = dict(id=tid, initial=sha(pair[0]), golden=sha(pair[1]), address=row["answer_position"])
        if row["instruction_type"] != "Cell-Level Manipulation":
            info = "sheet_level"
        elif not all(pair):
            info = "filename_conflict"
        elif row.get("exclude"):
            info = "upstream_exclude"
        else:
            try:
                info = inspect_pair(pair, entry["address"])
            except Exception as exc:
                info = "read_error_" + type(exc).__name__
        if isinstance(info, dict):
            entry.update(info)
            tags = {entry["initial"], entry["signature"]}
            status = "duplicate_source" if tags & seen else "eligible"
            seen.update(tags)
        else:
            status = info
        entry.update(status=status)
        entries.append(entry)
    return entries


def split(entries):
    """按目标规模分层，固定哈希顺序。一个原文件的所有变体不得跨批次。"""
    parts = {"pilot": [], "formal": [], "reserve": []}
    for group, n in (("one", 16), ("many", 80)):
        pool = [x for x in entries if x["status"] == "eligible" and x["group"] == group]
        pool.sort(key=lambda row: sha((SEED + ":" + row["id"]).encode()))
        parts["pilot"].extend(pool[:3])
        parts["formal"].extend(pool[3:3+n])
        parts["reserve"].extend(pool[3+n:])
    return parts


if __name__ == "__main__":
    import sys
    items = inventory(Path(sys.argv[1]))
    batches = split(items)
    dump(Path(sys.argv[2]), dict(data=DATA_SHA, entries=items, split=batches))
    print(Counter(i["status"] for i in items))
    for name, rows in batches.items():
        print(name, len(rows), Counter((i["group"], i["formula"]) for i in rows))
    print("pilot", [i["id"] for i in batches["pilot"]])
