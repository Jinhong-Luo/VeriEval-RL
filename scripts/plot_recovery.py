"""从公开配对统计绘制长链自然执行、强制失误后推进与终态通过的区间图。"""

import argparse
import json
from math import ceil, isclose, isfinite
from pathlib import Path

from plot_sop_credit import Chart

ARMS = {"sft": "SFT", "grpo": "GRPO", "graft_hybrid": "GRAFT (hybrid)", "adaptive": "Adaptive mix"}
PANELS = (
    ("natural", "Task completed without intervention", "#155c9b"),
    ("next_progress", "Next action advanced the task after one forced error", "#007362"),
    ("passed", "Task completed after one forced error", "#73489c"),
)


def check(ok, reason):
    if not ok:
        raise ValueError("纠错图核验失败 " + reason)


def extract(paired, forced):
    """注错使用五处分叉等权的 all 组，单独取 injected，不混入无干预分叉。"""
    seeds = paired["seeds"]
    check(len(set(seeds)) == len(seeds) == 5 and sorted(seeds) == sorted(forced["seeds"]), "种子")
    check(forced["tasks"] == 8 and forced["positions"] == 80, "长链题目与分叉")
    check(paired["bootstrap"]["draws"] == forced["bootstrap"]["draws"] == 5000, "重采样轮数")
    natural = paired["between"]["repair_minus_clean"]
    check(set(natural) == set(forced["arms"]) == set(ARMS), "算法组")
    rows = {}
    for arm in ARMS:
        base = natural[arm]["long"]
        check(base["tasks"] == 8 and base["cells"] == 40, "自然执行分母")
        probes = forced["arms"][arm]["all"]
        repair, clean = [probes["counts"][g]["injected"] for g in ("repair", "clean")]
        check(repair["n"] == clean["n"] == 200, "强制失误分母")
        for metric, _, _ in PANELS:
            if metric == "natural":
                pair = base
                left, right, n = base["left_passed"], base["right_passed"], base["cells"]
            else:
                pair = probes["paired"]["repair_minus_clean_injected"][metric]
                left, right, n = repair[metric], clean[metric], repair["n"]
            check(all(type(v) is int and 0 <= v <= n for v in (left, right)), "分子")
            delta = (left-right)/n
            check(isclose(delta, pair["delta"], abs_tol=1e-10), "配对差值与分子不一致")
            lo, hi = pair["ci95"]
            check(isfinite(lo) and isfinite(hi) and -1.00000001 <= lo <= hi <= 1.00000001, "置信区间")
            rows[metric, arm] = (right, left, n, 100*delta, 100*lo, 100*hi)
    return rows


def signed(value):
    return "0.0" if abs(value) < .05 else f"{value:+.1f}".replace("-", "−")


def draw(paired, forced, out):
    rows = extract(paired, forced)
    # 三张区间图共用对称坐标，包含全部区间端点，零差竖线位置固定。
    peak = max(abs(v) for row in rows.values() for v in row[3:])
    bound = max(10, 10*ceil((peak-1e-8)/10))

    def x(value):
        return round(523 + 170*value/bound, 2)

    c = Chart("Recovery from tool errors in long-horizon tasks", 803)
    muted, grid = "#465e73", "#d8e1e9"
    c.svg.insert(1, '<title>Recovery demonstrations versus standard demonstrations</title>')
    c.text(38, 72, "Repair minus clean, in percentage points (pp). Positive values favor training with correction examples.",
           16, muted)
    c.text(38, 106, "Policy", 14, muted)
    c.text(207, 106, "Clean", 14, muted, "middle")
    c.text(290, 106, "Repair", 14, muted, "middle")
    c.text(788, 106, "Δ (pp)", 14, muted, "end")
    c.text(890, 106, "95% interval (pp)", 14, muted, "middle")
    for k in range(-2, 3):
        tick = k * bound // 2
        c.text(x(tick), 106, signed(tick).split(".")[0], 14, muted, "middle")

    for section, (metric, title, color) in enumerate(PANELS):
        top = 122 + section*185
        c.box(34, top, 932, 33, "#eaf0f5")
        c.box(34, top, 4, 33, color)
        c.text(47, top+22, title, 16, color)
        label = "8 tasks × 5 seeds" if metric == "natural" else "8 tasks × 5 seeds × 5 error positions"
        c.text(953, top+22, label, 14, muted, "end")
        for k in range(-2, 3):
            c.box(x(k*bound/2)-.5, top+37, 1, 132, grid if k else "#657d92")
        for i, (arm, name) in enumerate(ARMS.items()):
            clean, repair, n, delta, lo, hi = rows[metric, arm]
            y = top + 53 + i*34
            c.text(38, y+5, name, 15)
            c.text(207, y+5, f"{clean}/{n}", 15, anchor="middle")
            c.text(290, y+5, f"{repair}/{n}", 15, anchor="middle")
            c.text(788, y+5, signed(delta), 16, color, "end")
            c.text(890, y+5, f"[{signed(lo)}, {signed(hi)}]", 15, anchor="middle")
            c.svg.append(f'<g stroke="{color}" aria-label="{metric} {arm}">'
                         f'<path d="M{x(lo)} {y}H{x(hi)} M{x(lo)} {y-5}v10 M{x(hi)} {y-5}v10" '
                         'stroke-width="2.5" fill="none"/>'
                         f'<circle cx="{x(delta)}" cy="{y}" r="5.5" fill="{color}" stroke="white" stroke-width="1.5"/>'
                         '</g>')

    c.box(36, 687, 928, 1, grid)
    c.text(38, 714, "Dots show paired differences. Lines show 95% bootstrap intervals from 5,000 draws of tasks and seeds.",
           14, muted)
    c.text(38, 738, "Both groups see feedback after a repeated or invalid action. Clean uses standard demonstrations only.",
           14, muted)
    c.text(38, 762, "Forced errors cover three repeated checks, one premature authorization and one repeated proposal per order.",
           14, muted)
    c.text(38, 785, "The five positions stay together when resampling. Counts refer to evaluations of the same eight synthetic orders.",
           14, muted)
    c.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for opt in ("paired", "forced", "out"):
        parser.add_argument("--"+opt, type=Path, required=True)
    args = parser.parse_args()
    draw(json.loads(args.paired.read_bytes()), json.loads(args.forced.read_bytes()), args.out)
