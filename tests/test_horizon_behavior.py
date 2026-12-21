"""独立检验达到写入资格时的分母和右删失。"""

import runpy
from pathlib import Path

from verieval_rl.adapters.ecom_sop.horizon import Episode, cases


def test_recheck_delay_and_censoring(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    audit = runpy.run_path(str(scripts / "audit_horizon_behavior.py"))["audit"]
    for kind in ("direct", "drift", "withdrawal"):
        case = next(c for c in cases("test") if c.kind == kind)
        for wait in (1, 12):
            env = Episode(case)
            while "stop" not in env.menu():
                env.step(env.teacher())
            for _ in range(wait):
                if not env.done:
                    env.step(env.menu().index("order"))
            if not env.done:
                env.step(env.teacher())
            counts = audit(case, env.result())
            assert counts["necessary_recheck"] == (kind == "drift")
            assert counts["must_stop"] == (kind == "withdrawal")
            assert counts["read_when_ready"] == (kind != "withdrawal")
            assert counts["censored"] == (wait == 12 and kind != "withdrawal")
            assert counts["delay"] == (wait == 1 and kind != "withdrawal")
            if kind == "direct":
                # 查到状态后若不断重查直到超时，末三次均为查单。
                assert counts["timeout_last_three_order"] == (wait == 12)
