"""检查差值方向、分母与 SVG 几何位置。只在内存中生成受控样例。"""

import runpy
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    plot = runpy.run_path(str(SCRIPTS / "plot_recovery.py"))
    training = runpy.run_path(str(SCRIPTS / "recovery_training.py"))


def sample():
    seeds = list(range(3101, 3106))
    paired = dict(seeds=seeds, bootstrap=dict(draws=5000), between=dict(repair_minus_clean={}))
    forced = dict(seeds=seeds, bootstrap=dict(draws=5000), tasks=8, positions=80, arms={})
    for arm in plot["ARMS"]:
        measure = dict(tasks=8, cells=40, left_passed=12, right_passed=8, delta=.1, ci95=[-.05, .25])
        paired["between"]["repair_minus_clean"][arm] = {"long": measure}
        counts = dict(clean=dict(injected=dict(n=200, next_progress=80, passed=50)),
                      repair=dict(injected=dict(n=200, next_progress=60, passed=50)))
        contrast = dict(next_progress=dict(delta=-.1, ci95=[-.25, -.01]), passed=dict(delta=0, ci95=[0, 0]))
        forced["arms"][arm] = dict(all=dict(counts=counts, paired=dict(repair_minus_clean_injected=contrast)))
    return paired, forced


def render(*args):
    with patch.object(Path, "write_text") as save:
        plot["draw"](*args, "sample.svg")
        return save.call_args.args[0]


class RecoveryChartTest(unittest.TestCase):
    def test_training_counts(self):
        stats = dict(sampled=720, steps=3000, signal=2000, signs=dict(positive=1200, negative=800, zero=1000),
                     reward=.3, coverage=2/3, merge=.5, updates=76)
        row = dict(curve=[dict(sampled=90, reward=.3)]*8, training=stats)
        data = [dict(seeds=list(range(3101, 3106)), manifest=dict(recovery=g),
                     arms=dict.fromkeys(training["METHODS"], row)) for g in ("clean", "repair")]
        with patch.object(Path, "write_text") as save:
            training["draw"](*data, "sample.svg")
            root = ET.fromstring(save.call_args.args[0])
            self.assertEqual(len(root.findall(".//{*}circle")), 48)
            stats["signal"] -= 1
            with self.assertRaisesRegex(ValueError, "优势分母"):
                training["draw"](*data, "sample.svg")

    def test_three_paired_outcomes_and_shared_axis(self):
        svg = render(*sample())
        self.assertEqual(svg, render(*sample()))
        root = ET.fromstring(svg)
        dots = [float(el.attrib["cx"]) for el in root.findall(".//{*}circle")]
        self.assertEqual(len(dots), 12)
        self.assertEqual(len(root.findall(".//{*}path")), 12)
        self.assertGreater(dots[0], dots[8])
        self.assertGreater(dots[8], dots[4])
        self.assertAlmostEqual(dots[0]+dots[4], 2*dots[8])
        for label in ("8/40", "12/40", "80/200", "60/200", "50/200", "+10.0", "−10.0",
                      "[−5.0, +25.0]", "[0.0, 0.0]", "5,000 draws", "95%"):
            self.assertIn(label, svg)

    def test_mismatched_inputs_do_not_render(self):
        for name, change in (
            ("种子", lambda f: f.update(seeds=[1, 2, 3, 4, 5])),
            ("分母", lambda f: f["arms"]["grpo"]["all"]["counts"]["clean"]["injected"].update(n=199)),
            ("差值", lambda f: f["arms"]["sft"]["all"]["counts"]["repair"]["injected"].update(passed=51)),
            ("区间", lambda f: f["arms"]["adaptive"]["all"]["paired"]["repair_minus_clean_injected"]
             ["next_progress"].update(ci95=[.3, -.1])),
        ):
            with self.subTest(name=name):
                paired, forced = sample()
                change(forced)
                with self.assertRaisesRegex(ValueError, name):
                    render(paired, forced)
