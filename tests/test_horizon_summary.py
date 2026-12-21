"""交叉抽样、有效动作与固定分母的离线检查。"""

import hashlib
import json
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

summary = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "summarize_horizon.py"))
tasks = summary["tasks"]


def crossed_sampling():
    # 每个种子内所有题同输赢。按位置独立抽样会错误收窄区间。
    flat = {k: [0, 0] for k in tasks("test")}
    variable = {k: [0, 1] for k in tasks("test")}
    short = {k: [int("short" in k)] * 2 for k in flat}
    paired = summary["paired"](dict(grpo=flat, graft=variable, same=variable, direct=short), 500)
    assert paired["graft"]["grpo"]["all"] == {"delta": .5, "ci95": [0, 1]}
    assert paired["same"]["graft"]["long"]["ci95"] == [0, 0]
    assert paired["direct"]["grpo"]["all"]["ci95"] == [1/3]*2


def row(task, success):
    return {"task": task, "pass": success, "actions": [["stop", "private_fixture"]],
            "error": "" if success else "early_stop", "invalid": 0,
            "redundant": 0, "rejected_write": False}


def fixture(tmp_path):
    def save(name, obj):
        (tmp_path / name).write_text(json.dumps(obj), encoding="utf-8")

    manifest = dict(seeds=[1, 2], arms={"grpo": "business", "graft": "business"}, params=dict(group=2, batches=8))
    save("manifest.json", manifest)
    checks = {}
    for seed in (1, 2):
        (tmp_path / str(seed)).mkdir()
        trained = {}
        checks[seed] = {}
        for arm in ("sft", "grpo", "graft"):
            check = {}
            for split in ("test", "dev"):
                data = [row(k, seed == 1) for k in reversed(tasks(split))]
                save(f"{seed}/{arm}_{split}.json", data)
                check[split] = summary["digest"](data)
            curve = []
            if arm != "sft":
                for i in range(8):
                    rows = [dict(row(k, ok), advantages=[float(ok)-.5 if i else 0])
                            for k in tasks("train")[i::8] for ok in (False, True)]
                    save(f"{seed}/{arm}_{i}.json", rows)
                    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
                    curve.append(dict(sampled=6, reward=.5, signal=6 if i else 0, steps=6, valid=6,
                                      input_tokens=120, states=3, merge=.5, sha256=digest,
                                      updates=[dict(grad_norm=2., clipped=.5, ratio_outside_clip=.7)] if i else []))
            trained[arm] = dict(dev=24 if seed == 1 else 0, adapter="init", initial="init", delta=.1,
                                updates=7 if curve else 0, seconds=1., peak_mib=12, curve=curve)
            checks[seed][arm] = dict(check, trained=summary["digest"](trained[arm]))
        save(f"{seed}/trained.json", trained)
    save("verified.json", dict(manifest=manifest, checks=checks))
    return save


class TestHorizonSummary(unittest.TestCase):
    def test_crossed_sampling(self):
        crossed_sampling()

    def test_add_warm_cost_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save = fixture(root)
            verified = summary["read"](root / "verified.json")
            verified["manifest"]["warm"] = dict(epochs=2, batch=4)
            save("verified.json", verified)
            save("manifest.json", verified["manifest"])
            warm = dict(seconds=3., peak_mib=34, adapter="init", curve=[dict(loss=.2)] * 12)
            for seed in (1, 2):
                save(f"warm_{seed}.json", warm)
            out = summary["summarize"](root, draws=100)["arms"]
            self.assertEqual(out["sft"]["training"], dict(seconds=8., peak_mib=34, updates=24))
            self.assertEqual(out["grpo"]["training"]["seconds"], 2.)
            save("warm_1.json", dict(warm, adapter="bad"))
            with self.assertRaisesRegex(ValueError, "监督衔接"):
                summary["summarize"](root, draws=100)

    def test_frozen_summary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save = fixture(root)
            out = summary["summarize"](root, draws=100)
            self.assertNotIn("private_fixture", json.dumps(out))
            info = out["arms"]["graft"]
            self.assertEqual(out["arms"]["sft"]["curve"], [])
            self.assertEqual(info["test"]["by_task"]["test-long-0"], [1, 0])
            self.assertEqual(info["test"]["by_tier"]["short"]["rate"], .5)
            self.assertIsNone(info["curve"][0]["grad_norm"])
            self.assertEqual(info["training"]["by_tier"]["medium"]["signal_groups"], 14)
            self.assertEqual(info["training"]["useful"], 48)
            self.assertEqual(info["training"]["steps"], 96)
            self.assertEqual(info["training"]["clipped"], .5)
            duplicate = [row("test-short-0", True)] * 24
            save("1/grpo_test.json", duplicate)
            with self.assertRaisesRegex(ValueError, "重载记录"):
                summary["summarize"](root, draws=100)
            with self.assertRaisesRegex(ValueError, "题号"):
                summary["evaluate"]([duplicate], "test")
