"""对外发布的计数、配对方向和逐题安全不变量。"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from p0_summary import describe, effect


def test_paired_effect():
    diff = np.zeros((5, 4), int)
    diff[:, 2] = 1
    strata = ["short", "short", "long", "long"]
    e = effect(diff, strata)
    assert e["pp"] == 25 and e["seed_net"] == [1] * 5
    assert e["improved"] == 5 and e["regressed"] == 0
    assert e["ci95"] == [0, 50]
    with pytest.raises(ValueError):
        effect(diff, strata[1:])


def test_published():
    folder = ROOT/"reports"
    raw = (folder/"p0_cells.json").read_bytes().replace(b"\r\n", b"\n")
    cells = json.loads(raw)
    expected = json.loads((folder/"p0_summary.json").read_bytes())
    assert expected == dict(sha256=hashlib.sha256(raw).hexdigest(), **describe(cells))
    evidence = json.loads((folder/"p0_audit.json").read_bytes())
    assert evidence["first_error"] == cells["counterexamples"]
    assert sorted(evidence["first_error"].values()) == [5, 5, 5]
    assert evidence["guarded"] == evidence["gold_pass"] == 15
    assert evidence["commits"] == 0
    assert evidence["guard_on"] == dict(changed=0, commits=0, rejected=5)
    assert evidence["guard_off"] == dict(changed=5, commits=5, rejected=5)
    assert evidence["read_only"] == dict(cases=3, naive_empty_pass=3, strict_empty_pass=0,
                                         strict_with_reads_pass=3)
    curves = json.loads((folder/"p0_learning.json").read_bytes())
    assert set(curves) == set("ABCD") | {"T"+a for a in "ABCD"}
    for arm, runs in curves.items():
        assert set(runs) == set(cells["runs"])
        for seed, batches in runs.items():
            detail = cells["runs"][seed][arm]
            assert len(batches) == 8
            assert sum(b["eligible"]+b["excluded"] for b in batches) == detail["sampled"]
            assert sum(b["excluded"] for b in batches) == detail["excluded"]
            assert 2*sum(b["negative"]+b["positive"] > 0 for b in batches) == detail["updates"]
            for k, changed in detail["changed"].items():
                assert sum(b["rescored_changes"][k] for b in batches) == changed
    cells["runs"]["3101"]["C"]["first"] = ""
    with pytest.raises(ValueError):
        describe(cells)
