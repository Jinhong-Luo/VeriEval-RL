"""只依赖 Python 标准库，重建冻结分析图。"""

import json
from html import escape
from pathlib import Path
from statistics import fmean

COLORS = ["#1468b5", "#008671", "#aa5324", "#8e55aa", "#c54464", "#3e5367", "#909431", "#6889a1"]


class Chart:
    def __init__(self, title, height):
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" '
                    'font-family="Arial, Microsoft YaHei, sans-serif" fill="#162d45">',
                    '<rect width="100%" height="100%" fill="#fafbfc"/>']
        self.text(38, 42, title, 24)

    def text(self, x, y, s, size=14, color="#162d45", anchor="start"):
        self.svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                        f'text-anchor="{anchor}">{escape(str(s))}</text>')

    def box(self, x, y, w, h, color):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def series(self, x, y, points, color, line=True):
        xy = [(x+360*a, y-160*b) for a, b in points]
        if line:
            pairs = " ".join(f"{a:.2f},{b:.2f}" for a, b in xy)
            self.svg.append(f'<polyline points="{pairs}" fill="none" stroke="{color}" stroke-width="2"/>')
        for a, b in xy:
            self.svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3.2" fill="{color}" opacity=".78"/>')

    def axes(self, x, y, title, ticks):
        self.text(x, y-190, title, 17)
        for i in range(5):
            self.text(x-9, y-40*i+5, f"{25*i}%", 12, anchor="end")
            self.box(x, y-40*i, 360, 1, "#d7e1eb")
        for f, s in ticks:
            self.text(x+360*f, y+20, s, 12, anchor="middle")

    def save(self, path):
        Path(path).write_text("\n".join([*self.svg, "</svg>", ""]), encoding="utf-8")


def draw(data):
    c = Chart("三轮合成订单   /   2,304 条冻结轨迹 · 5,795 个动作", 690)
    c.text(38, 73, "采样来源", 14)
    for i, label in enumerate(("GRPO", "GRAFT")):
        c.box(125+100*i, 61, 12, 12, COLORS[i])
        c.text(144+100*i, 73, label)
    c.axes(85, 315, "每批成功率  ·  三种子均值", [(i/11, i+1) for i in range(12)])
    c.axes(580, 315, "横轴为合并率，纵轴为 GRAFT 非零覆盖率", [(i/4, f"{75+i*5}%") for i in range(5)])
    for i, arm in enumerate(("grpo", "graft")):
        part = [b for b in data["batches"] if b["source"] == arm]
        c.series(85, 315, [(j/11, fmean(b["reward"] for b in part if b["batch"] == j+1))
                            for j in range(12)], COLORS[i])
        c.series(580, 315, [((b["merge"]-.75)/.2, b["signal"]["graft"]["active"]/b["steps"])
                             for b in part], COLORS[i], False)
    c.text(38, 400, "相同轨迹上的优势分布", 18)
    c.text(563, 400, "成功轨迹上正确前置步获正优势", 18)
    colors = ["#008671", "#d4dfe9", "#bc532d"]
    for j, label in enumerate(("正", "零", "负")):
        c.box(267+56*j, 388, 12, 12, colors[j])
        c.text(284+56*j, 400, label)
    for i, mode in enumerate(("grpo", "gigpo", "graft")):
        row = data["summary"]["all"][mode]
        y = 438+62*i
        x = 116
        c.text(38, y+21, mode.upper())
        for j, key in enumerate(("positive", "zero_rate", "negative")):
            v = row["all"][key]
            c.box(x, y, v*350, 32, colors[j])
            c.text(x+175*v, y+21, f"{v:.1%}", 13, "#162d45" if j == 1 else "white", "middle")
            x += 350*v
        v = row["success_prefix"]["positive"]
        c.text(563, y+21, mode.upper())
        c.box(636, y, 268, 32, "#e7edf4")
        c.box(636, y, 268*v, 32, "#008671")
        c.text(915, y+21, f"{v:.1%}")
    c.text(38, 643, "每点代表一批 32 条轨迹。合并率 = 1 − 状态数 / 动作数。右下分母为 1,534 步。", 15)
    c.save("reports/sop_credit.svg")


if __name__ == "__main__":
    draw(json.loads(Path("reports/sop_credit.json").read_bytes()))
