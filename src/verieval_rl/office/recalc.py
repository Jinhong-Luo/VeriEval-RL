"""只让本地 LibreOffice 打开本模块自行创建、无外链的计价表。"""
from __future__ import annotations

import os
import subprocess
from decimal import Decimal
from pathlib import Path
from time import perf_counter

from openpyxl import Workbook, load_workbook

from .dataset import dump, sha

RULES = {
    "standard": "=Lines!B2*Lines!C2*(100-Lines!D2)/100",
    "equivalent": "=PRODUCT(Lines!B2,Lines!C2)*(1-Lines!D2/100)",
    "constant": None,
    "fixed_price": "=Lines!B2*{price}*(100-Lines!D2)/100",
}


def amount(qty, price, rate):
    gross = Decimal(price) * qty
    return (gross - gross * rate / 100).quantize(Decimal("0.01"))


def simulate(root: Path, ids):
    src, dest = root / "source", root / "computed"
    src.mkdir(exist_ok=True, parents=True)
    dest.mkdir(exist_ok=True)
    specs, paths = [], []
    for idx in ids:
        q, p, r = 2 + idx, 7 + 3*idx, 5 + 2*idx
        for rule, formula in RULES.items():
            for probe, args in enumerate(((q, p, r), (q+2, p, r), (q, p+5, r+1))):
                wb = Workbook()
                lines = wb.active
                lines.title = "Lines"
                lines.append(["Item", "Quantity", "Unit price", "Discount %"])
                lines.append(["A", *args])
                out = wb.create_sheet("Invoice")
                out["A1"] = "Total"
                out["B1"] = formula.format(price=p) if formula else float(amount(q, p, r))
                name = sha(f"{idx}/{rule}/{probe}".encode())[:16] + ".xlsx"
                path = src / name
                wb.save(path)
                paths.append(path)
                specs.append(dict(id=idx, rule=rule, probe=probe, args=args, name=name,
                                  expected=str(amount(*args)), formula=out["B1"].value == RULES["standard"]))
    start = perf_counter()
    args = ["libreoffice", "-env:UserInstallation=" + (root/"profile").resolve().as_uri(),
            "--headless", "--norestore", "--convert-to", "xlsx", "--outdir", dest, *paths]
    env = dict(os.environ, MAX_CONCURRENCY="1", OMP_NUM_THREADS="1", SAL_USE_VCLPLUGIN="svp")
    with (root/"conversion.log").open("w") as log:
        subprocess.run(args, timeout=150, env=env, check=True, stdout=log, stderr=log)
    elapsed = perf_counter()-start
    for spec in specs:
        path = dest/spec["name"]
        val = load_workbook(path, data_only=True)["Invoice"]["B1"].value
        spec.update(actual=str(val), ok=isinstance(val, (int, float)) and
                    abs(Decimal(str(val))-Decimal(spec["expected"])) < Decimal("0.005"),
                    digest=sha(path.read_bytes()))
    result = dict(rows=specs, wall_s=round(elapsed, 4))
    dump(root/"records.json", result)
    return result
