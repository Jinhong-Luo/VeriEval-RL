"""发布材料必须支持无模型回放、统计复算与指纹验收。"""
import copy
from pathlib import Path
import sys
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from p1_results import read, summarize, outcomes
from p1_portable import verify
from p1_plot import plot
from p1_validate import public_check


def test_offline_tradeoff():
    raw = read(ROOT/"reports/p1_frozen.json")
    t = raw["total"]["long"]
    assert t["graph"]["episodes"] == 1440
    assert t["restore"]["success_prefix_positive"] == t["asym"]["success_prefix_positive"]
    assert t["asym"]["success_prefix_positive"] > t["graph"]["success_prefix_positive"]
    assert t["graph"]["failure_prefix_negative"] < t["asym"]["failure_prefix_negative"]
    assert t["asym"]["failure_prefix_negative"] < t["grpo"]["failure_prefix_negative"]
    assert t["restore"]["waste_positive"] > t["asym"]["waste_positive"] > t["graph"]["waste_positive"]
    assert sum(v["grpo"]["steps"] for v in raw["source"].values()) == 26553


def test_paired_replay():
    d = ROOT/"reports"
    verify(d)
    public_check(d/"p1_cells.json")
    raw = read(d/"p1_cells.json")
    expected = read(d/"p1_summary.json")
    assert summarize(raw) == expected
    svg = plot(read(d/"p1_frozen.json"),expected)
    ElementTree.fromstring(svg)
    assert svg == (d/"p1_effects.svg").read_text(encoding="utf8")
    bad = copy.deepcopy(raw)
    cells = bad["cells"]["3101"]["ordinary_asym"]
    bits = cells["success_bits"]
    cells["success_bits"] = str(1-int(bits[0]))+bits[1:]
    with pytest.raises(ValueError):
        outcomes(bad, "blind")
