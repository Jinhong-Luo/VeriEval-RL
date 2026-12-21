"""从公开汇总复算固定实验，防止文件缺失或混入旧分母。"""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from audit_recovery import audit
    from plot_recovery import draw
    from recovery_training import draw as draw_training
    from recovery_transitions import compare
    from summarize_horizon import read


def test_public_recovery_reports(tmp_path):
    reports = ROOT / "reports"
    audit(reports)
    outcomes = compare(*(read(reports / f"recovery_{g}_diagnosis.json") for g in ("clean", "repair")))
    expected = read(reports / "recovery_transitions.json")
    for arm, row in outcomes["arms"].items():
        target = expected["arms"][arm]
        assert row["clean_to_repair"] == target["clean_to_repair"]
        assert row["wrong_write"] == target["wrong_write"]
        for group in ("clean", "repair"):
            errors = read(reports / f"recovery_{group}.json")["arms"][arm]["test"]["by_tier"]["long"]["errors"]
            assert sum(row["wrong_write"][group].values()) == errors.get("wrong_write", 0)
            for code, metrics in row["repair_minus_clean"].items():
                assert metrics[group] == (40-sum(errors.values()) if code == "pass" else errors.get(code, 0))
        for code, metrics in row["repair_minus_clean"].items():
            ref = target["repair_minus_clean"][code]
            np.testing.assert_allclose([metrics["delta"], *metrics["ci95"]], [ref["delta"], *ref["ci95"]],
                                       atol=1e-10, rtol=0)
    for plot, output, inputs in ((draw, "recovery", ("paired", "forced")),
                                 (draw_training, "recovery_training", ("clean", "repair"))):
        name = output + ".svg"
        plot(*(read(reports / f"recovery_{k}.json") for k in inputs), tmp_path / name)
        assert (tmp_path / name).read_text(encoding="utf-8") == (reports / name).read_text(encoding="utf-8")
