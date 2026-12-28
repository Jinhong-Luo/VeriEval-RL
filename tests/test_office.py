"""不用下载数据即可验证表格控制和判分。远程有固定上游脚本时再验原生行为。"""
import io
import os
from pathlib import Path

import openpyxl
import pytest

from verieval_rl.office.dataset import bounds, split
from verieval_rl.office.fixtures import LABELS, controls
from verieval_rl.office.judge import Judge, upstream
from verieval_rl.office.recalc import amount


def sample(v=None, aux=False):
    wb = openpyxl.Workbook()
    wb.active.title = "My Data"
    wb.active["A1"] = 8
    wb.active["B2"] = v
    wb.create_sheet("old")["B5"] = "=1+1"
    if aux:
        wb.active["D8"] = "helper"
    stream = io.BytesIO()
    wb.save(stream)
    return stream.getvalue()


def compare(key, pred, *_):
    return openpyxl.load_workbook(key).active["B2"].value == openpyxl.load_workbook(pred).active["B2"].value, ""


def check_cases(tmp_path, baseline):
    initial, gold = sample(), sample(16)
    a, b = tmp_path/"a.xlsx", tmp_path/"b.xlsx"
    a.write_bytes(initial)
    b.write_bytes(gold)
    judge = Judge(a, b, "'My Data'!B2", baseline)
    row = {"target": ("My Data", "B2"), "anchor": ("My Data", "A1")}
    results = {}
    for case, pair in controls(row, (initial, gold)).items():
        stage, final = tmp_path/"s.xlsx", tmp_path/"f.xlsx"
        stage.write_bytes(pair[0])
        final.write_bytes(pair[1])
        results[case] = judge.score([stage, final])
        if LABELS[case] is not None:
            assert results[case]["first"] == LABELS[case]
    assert results["overwrite"]["upstream"] and not results["overwrite"]["protected"]
    assert results["hide"]["verdict"]["first_error_type"] == "visibility"
    assert results["restore_value"]["protected"] and not results["restore_value"]["history"]
    assert results["restore_row"]["first"] == 1
    assert results["view"]["history"]
    assert not results["noop"]["upstream"]
    assert not results["wrong"]["history"]


def test_labeled_cases(tmp_path):
    check_cases(tmp_path, compare)


@pytest.mark.skipif(not os.environ.get("VE_SHEET_EVAL"), reason="需固定版本的上游脚本")
def test_upstream_false_pass(tmp_path):
    check_cases(tmp_path, upstream(Path(os.environ["VE_SHEET_EVAL"])))


def test_helper_does_not_erase_source(tmp_path):
    a, b = tmp_path/"a.xlsx", tmp_path/"b.xlsx"
    a.write_bytes(sample())
    b.write_bytes(sample(16, True))
    result = Judge(a, b, "B2", compare).score([a, b])
    assert result["history"] and not result["strict"]


@pytest.mark.parametrize("address", ["A0", "B4:A1", "A:A", "A1,B5", "A1:XFD100", "Bad!A3", " A1"])
def test_reject_unknown_ranges(address):
    with pytest.raises(ValueError):
        bounds(address, ["My Data"])


def test_single_region():
    assert len(bounds("'My Data'!AA1:AB3", ["My Data"])) == 6


def test_split_fixed_and_separate():
    rows = [dict(id=str(i), status="eligible", group="one") for i in range(25)]
    assert split(rows) == split(rows[::-1])
    assert len({r["id"] for v in split(rows).values() for r in v}) == 25


def test_decimal_oracle():
    assert str(amount(4, 27, 15)) == "91.80"


def test_dependency_pin(tmp_path):
    f = tmp_path/"fake.py"
    f.write_text("raise RuntimeError", encoding="utf8")
    with pytest.raises(ValueError):
        upstream(f)
