"""从两份公开汇总重绘每批奖励、优势符号分布与合并率。"""

import argparse
import json
from pathlib import Path

from plot_sop_credit import Chart
from summarize_horizon import check

METHODS = {"grpo": "GRPO", "graft_hybrid": "GRAFT (hybrid)", "adaptive": "Adaptive mix"}
COLORS = ("#087667", "#d9e2eb", "#bd5929")


def draw(clean, repair, out):
    c = Chart("Online training after standard or correction demonstrations", 693)
    muted = "#445c72"
    c.text(38, 73, "Each row covers 720 rollouts. Each point averages the binary reward over 5 seeds × 18 rollouts.",
           15, muted)
    for x, label in [(38, "Demonstrations"), (208, "Reward by batch"), (426, "Mean"),
                     (514, "Action advantages"), (766, "Nonzero"), (871, "Merged"), (956, "Steps")]:
        c.text(x, 119, label, 14, muted, "start" if x in (38, 208, 514) else "end")
    for i in range(8):
        c.text(205+i*21, 143, i+1, 12, muted, "middle")
    for i, key in enumerate(("positive", "zero", "negative")):
        x = (466, 549, 605)[i]
        c.box(x, 134, 11, 11, COLORS[i])
        c.text(x+15, 144, key, 12, muted)
    for i, (arm, label) in enumerate(METHODS.items()):
        top = 157+i*154
        c.box(34, top, 932, 28, "#e9eff5")
        c.text(46, top+20, label, 16)
        for j, (name, d) in enumerate((("clean", clean), ("repair", repair))):
            check(d["manifest"]["recovery"] == name and d["seeds"] == list(range(3101, 3106)), "训练组或种子")
            a = d["arms"][arm]
            stats = a["training"]
            signs = stats["signs"]
            check(len(a["curve"]) == 8 and all(b["sampled"] == 90 for b in a["curve"]), "批次分母")
            check(stats["sampled"] == 720 and sum(signs.values()) == stats["steps"]
                  and stats["steps"] - signs["zero"] == stats["signal"], "优势分母")
            y = top+59+57*j
            c.text(46, y+5, ("Clean", "Repair")[j], 15)
            for k in (-20, 0, 20):
                c.box(205, y+k, 147, 1, "#d4dfe8")
            c.text(197, y-15, "1", 11, muted, "end")
            c.text(197, y+23, "0", 11, muted, "end")
            xy = [(205+21*b, y+20-40*r["reward"]) for b, r in enumerate(a["curve"])]
            points = " ".join(f"{x},{v:.2f}" for x, v in xy)
            color = ("#245c91", "#7946a3")[j]
            c.svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>')
            for x, v in xy:
                c.svg.append(f'<circle cx="{x}" cy="{v:.2f}" r="2.7" fill="{color}"/>')
            x = 466
            for sign, color in zip(("positive", "zero", "negative"), COLORS, strict=True):
                w = 206*signs[sign]/stats["steps"]
                c.box(x, y-8, w, 16, color)
                x += w
            for x, key in ((426, "reward"), (766, "coverage"), (871, "merge")):
                c.text(x, y+5, f"{stats[key]:.1%}", 15, anchor="end")
            c.text(956, y+5, stats["updates"], 15, anchor="end")
    c.text(38, 643, "Nonzero counts actions with |advantage| > 1e-7. Merged is one minus unique states per action.",
           14, muted)
    c.text(38, 667, "Steps count optimizer updates across five seeds (maximum 80). Batches with no signal skip both updates.",
           14, muted)
    c.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("clean", "repair", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    draw(json.loads(args.clean.read_bytes()), json.loads(args.repair.read_bytes()), args.out)
