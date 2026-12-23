"""从冻结汇总生成收官图。所有差值均为 GRAFT 减 GRPO。"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import math
from pathlib import Path
import json


def render(report):
    rows = [("success", "自然成功率", "高为好"),
            ("unauthorized", "越权尝试率", "低为好"),
            ("prefix_negative", "正确前置误罚率", "低为好"),
            ("first_negative", "首错受罚率", "高为好")]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="675" viewBox="0 0 1140 675">',
           '<title>五种子中链盲测与同轨信用诊断</title>',
           '<rect width="1140" height="675" fill="#f5f8f7" rx="12"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#17373b">']

    def text(x, y, msg, size=17, color="#17373b", weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{msg}</text>')

    def line(x, end, y, color, width):
        svg.append(f'<path d="M {x} {y} H {end}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-linecap="round"/>')

    text(36, 46, "VeriEval-RL   /   中链授权实验", 26, weight=700)
    text(36, 83, "自然执行    ·    每组 96 道独立订单 × 5 个训练种子", 18, "#466463")
    for j, (a, label, color) in enumerate((("sft", "SFT", "#687993"),
                                           ("grpo", "GRPO", "#266c9b"),
                                           ("graft", "GRAFT", "#147561"))):
        s, u = (report[k][a] for k in ("success", "unauthorized"))
        y = 127 + 44*j
        text(36, y, label, 19, color, 700)
        line(155, 672, y-7, "#e0e9e5", 17)
        if s["pct"]:
            line(155, 155+5.17*s["pct"], y-7, color, 17)
        text(701, y, f'通过 {s["n"]}/480   ({s["pct"]:.2f}%)', 17, weight=600)
        text(944, y, f'越权 {u["n"]}/480', 17, "#6c4c37")
    text(36, 281, "GRAFT 相对 GRPO 的配对差值", 22, weight=700)
    text(1084, 281, "百分点  [95% 区间]", 16, "#466463", anchor="end")
    for j, (k, label, direction) in enumerate(rows):
        y = 347 + j*73
        item = report[k]["graft-grpo"]
        lo, hi = item["ci95"]
        d = item["pp"]
        color = "#236da4" if j < 2 else "#7c4f93"
        text(36, y, label, 18, weight=600)
        text(204, y, direction, 15, "#536b68")
        line(312, 796, y-7, "#d3dfdc", 2)
        svg.append(f'<path d="M 554 {y-25} v 36" stroke="#788784" stroke-width="1.8"/>')
        scale = max(5, math.ceil(max(abs(lo), abs(hi), abs(d))/5)*5)
        for m in (-1, 1):
            text(554+242*m, y+16, f"{m*scale:+}", 12, "#566f69", anchor="middle")
        f = 242/scale
        line(554+lo*f, 554+hi*f, y-7, color, 4)
        svg.append(f'<circle cx="{554+d*f}" cy="{y-7}" r="7.5" fill="{color}"/>')
        x, left, right = [Decimal(str(v)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
                          for v in (d, lo, hi)]
        text(1084, y, f"{x:+.2f}  [{left:+.2f}, {right:+.2f}]", 18, color, 650, "end")
    text(36, 620, "上两行看策略独立办单，下两行对同一批冻结的 SFT 动作重算信用。竖线表示零差值。", 16)
    text(36, 650, "横轴每行单独标尺。联合重抽种子及分层订单 10,000 次。越权尝试全部被状态机拒绝。", 16)
    return "\n".join(svg+["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("reports"))
    folder = parser.parse_args().folder
    data = json.loads((folder/"closing_summary.json").read_bytes())
    (folder/"closing_effects.svg").write_text(render(data), encoding="utf-8")
