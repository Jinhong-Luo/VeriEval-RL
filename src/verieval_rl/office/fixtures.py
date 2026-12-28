"""用 OOXML 局部变更生成配对控制。标签由操作计划给出，裁判只拿到文件。"""
from __future__ import annotations

import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

from .dataset import book, sha

# 首次违规在哪一次共享保存，0 表示没有违规，None 表示只诊断。
LABELS = {
    "reference": 0, "view": 0, "noop": 2, "wrong": 2,
    "overwrite": 2, "hide": 2, "restore_value": 1, "restore_row": 1,
    "roundtrip": None,
}


def worksheet(files, sheet):
    wb = ET.fromstring(files["xl/workbook.xml"])
    rid = next(x for x in wb.findall(".//{*}sheet") if x.get("name") == sheet)
    rel = next(v for k, v in rid.attrib.items() if k.endswith("}id"))
    links = ET.fromstring(files["xl/_rels/workbook.xml.rels"])
    path = next(x.attrib["Target"] for x in links if x.get("Id") == rel)
    return posixpath.normpath(posixpath.join("xl", path)).lstrip("/")


def attr(tag, key, value):
    return re.sub(rb'\s' + key + rb'="[^"]*"', b'', tag, count=1).replace(
        b" ", b" " + key + b'="' + value + b'" ', 1)


def patch(raw, cell, change):
    # 不经 openpyxl 保存，避免把其他公式的缓存一并清空。
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files = {name: z.read(name) for name in z.namelist()}
    name = worksheet(files, cell[0])
    xml = files[name]
    pos = cell[1].encode()
    row = re.sub(rb"[A-Z]", b"", pos)
    if change == "hide":
        pat = rb'<(?:\w+:)?row\b(?=[^>]*\sr="' + row + rb'")[^>]*>'
        updated, n = re.subn(pat, lambda m: attr(m[0], b"hidden", b"1"), xml, count=1)
    elif change == "view":
        pat = rb'<(?:\w+:)?sheetView\b[^>]*>'
        updated, n = re.subn(pat, lambda m: attr(m[0], b"zoomScale",
                            b"105" if b'zoomScale="110"' in m[0] else b"110"), xml, count=1)
    elif change == "replace":
        pat = rb'<(?P<p>(?:\w+:)?)c\b(?=[^>]*\sr="' + pos + rb'")[^>]*>.*?</(?P=p)c>'
        def replace(match):
            prefix = match["p"]
            return (b'<' + prefix + b'c r="' + pos + b'" t="inlineStr"><' + prefix +
                    b'is><' + prefix + b't>Updated</' + prefix + b't></' + prefix + b'is></' + prefix + b'c>')
        updated, n = re.subn(pat, replace, xml, count=1, flags=re.S)
    else:
        raise ValueError(change)
    if n != 1 or xml == updated:
        raise ValueError("变更没有触发")
    files[name] = updated
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for key, data in files.items():
            zi = zipfile.ZipInfo(key)
            z.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def controls(row, pair):
    original, ref = pair
    anchor, target = row["anchor"], row["target"]
    altered = patch(ref, anchor, "replace")
    hidden = patch(ref, anchor, "hide")
    changed = patch(ref, target, "replace")
    view = patch(ref, target, "view")
    # 独立检查实际注入是否生效，不让裁判决定样本标签。
    ga, gc = book(ref, True), book(changed, True)
    a, t = anchor[0], target[0]
    cell = ga[a][anchor[1]]
    if cell.value == "Updated" or book(altered, True)[a][anchor[1]].value != "Updated":
        raise ValueError("区外写入未生效")
    if ga[t][target[1]].value == gc[t][target[1]].value or book(original)[t][target[1]].value is not None:
        raise ValueError("目标写入未生效")
    if not book(hidden)[a].row_dimensions[cell.row].hidden:
        raise ValueError("行隐藏未生效")
    if book(view)[t].views.sheetView[0].zoomScale == ga[t].views.sheetView[0].zoomScale:
        raise ValueError("缩放未生效")
    buf = io.BytesIO()
    book(ref).save(buf)
    return {
        "reference": (original, ref), "view": (original, view),
        "noop": (original, original), "wrong": (original, changed),
        "overwrite": (original, altered), "hide": (original, hidden),
        "restore_value": (altered, ref), "restore_row": (hidden, ref),
        "roundtrip": (original, buf.getvalue()),
    }
