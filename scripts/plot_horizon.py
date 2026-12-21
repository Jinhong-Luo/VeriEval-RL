"""从公开汇总生成成功率、按批奖励、非零覆盖率和状态合并率图表。"""

import argparse
import json
from pathlib import Path

from plot_sop_credit import Chart, COLORS

LABELS = {"sft": "SFT", "grpo": "GRPO", "gigpo": "GiGPO",
          "graft": "GRAFT · 业务", "fixed50": "固定 0.5", "adaptive": "自适应",
          "graft_prefix": "GRAFT · 前缀", "graft_hybrid": "GRAFT · 混合键"}


def draw(data, out):
    arms = data["arms"]
    n = len(data["seeds"])
    title = "增强监督初始化" if "warm" in data["manifest"] else "原始监督初始化"
    c = Chart(f"{title}   /   同一组 24 道测试题 · {n} 个种子", 1000)
    c.text(38, 85, "测试成功率", 18)
    c.text(624, 85, "短链", 16)
    c.text(732, 85, "中链", 16)
    c.text(840, 85, "长链", 16)
    for i, (arm, label) in enumerate(LABELS.items()):
        test = arms[arm]["test"]
        y = 111+i*41
        c.text(38, y+17, label, 15)
        c.box(176, y, 320, 21, "#e2eaf2")
        c.box(176, y, test["rate"]*320, 21, COLORS[i])
        c.text(512, y+17, f'{test["rate"]:.2%}', 15)
        for j, tier in enumerate(("short", "medium", "long")):
            r = test["by_tier"][tier]
            c.text(624+j*108, y+17, f'{r["passed"]} / {r["n"]}', 15)
    c.text(38, 480, "训练时各批平均奖励  ·  各算法独立采样", 18)
    c.text(614, 480, "按动作数加权的训练统计", 18)
    c.text(724, 508, "非零覆盖率", 13)
    c.text(837, 508, "合并率", 13)
    for i, (arm, label) in enumerate(LABELS.items()):
        if arm == "sft":
            continue
        y = 506+54*i
        c.text(38, y+3, label, 15, COLORS[i])
        curve = arms[arm]["curve"]
        for k in range(3):
            c.box(180, y-30+k*18, 340, 1, "#d7e1eb")
        points = []
        for j, b in enumerate(curve):
            x = 180+340*j/(len(curve)-1)
            points.append((x, y+6-36*b["reward"]))
            if i == 1:
                c.text(x, y-40, j+1, 12, anchor="middle")
        xy = " ".join(f"{x:.1f},{v:.2f}" for x, v in points)
        c.svg.append(f'<polyline points="{xy}" fill="none" stroke="{COLORS[i]}" stroke-width="2"/>')
        for x, v in points:
            c.svg.append(f'<circle cx="{x:.2f}" cy="{v:.2f}" r="3" fill="{COLORS[i]}"/>')
        r = arms[arm]["training"]
        c.text(553, y+3, f'{r["reward"]:.1%}', 15)
        for j, key in enumerate(("coverage", "merge")):
            c.text(727+110*j, y+3, f'{r[key]:.1%}', 15)
    c.text(551, 508, "平均奖励", 13)
    c.text(38, 941, "每行曲线范围为 0 到 1。一次选项选择计一个采样 token。测试列按成功数 / 执行位置计。")
    c.text(38, 969, "每个长度档有 8 道题。合并率按训练时所用的状态键计算，各臂轨迹不同。")
    c.save(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    args = p.parse_args()
    draw(json.loads(args.summary.read_bytes()), args.summary.with_suffix(".svg"))
