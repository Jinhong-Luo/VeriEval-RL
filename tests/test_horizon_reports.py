"""提交前校验脱敏报告的跨文件分母、校验和、表格和图表。"""

import importlib
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("label", ["sop_horizon", "sop_warm"])
def test_rebuild_horizon_reports(label, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    tabulate = importlib.import_module("tabulate_horizon")
    plot = importlib.import_module("plot_horizon")
    report = ROOT / "reports" / f"{label}.json"
    data = json.loads(report.read_bytes())
    generated = tabulate.build(report)
    assert generated == report.with_suffix(".md").read_text(encoding="utf-8")
    plot.draw(data, tmp_path / "out.svg")
    svg = (tmp_path / "out.svg").read_text(encoding="utf-8")
    assert svg == report.with_suffix(".svg").read_text(encoding="utf-8")
    ElementTree.fromstring(svg)
    for arm, item in data["arms"].items():
        for split in ("dev", "test"):
            v = item[split]
            assert sum(sum(row) for row in v["by_task"].values()) == v["passed"]
            assert sum(t["n"] for t in v["by_tier"].values()) == v["n"] == 120
        if arm != "sft":
            train = item["training"]
            assert train["sampled"] == 5*144
            assert train["steps"] == sum(b["steps"] for b in item["curve"])
            assert train["signal"] == sum(b["signal"] for b in item["curve"])
            assert all(s["initial"] == data["arms"]["sft"]["seeds"][k]["adapter"]
                       for k, s in item["seeds"].items())


def test_same_supervision_entities_and_independent_menu_order(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    train = importlib.import_module("train_horizon_warm")
    base = {c.id: c for c in train.cases("sft")}
    epochs = list(train.demonstrations())
    assert len(epochs) == 8 and epochs == list(train.demonstrations())
    for batch in epochs:
        assert {c.id for c in batch} == set(base)
        for c in batch:
            assert sorted(c.permutation) == list(range(4))
            assert train.replace(c, permutation=base[c.id].permutation) == base[c.id]
    assert len({c.permutation for b in epochs for c in b}) > len({c.permutation for c in base.values()})
