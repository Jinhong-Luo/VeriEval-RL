"""从公开配对表绘制通过率差及经验区间。"""
from pathlib import Path
import json
import math


def draw(summary):
    names = [
        ("random-fixed", "随机菜单 − 固定菜单"),
        ("prove-ordinary", "PROVE − 普通示范"),
        ("B-A", "加入审计　B − A"),
        ("C-B", "违规负分　C − B"),
        ("D-C", "冲突隔离　D − C"),
    ]
    pairs = summary["paired"]
    values = [pairs[k]["pass"] for k, _ in names]
    lower = min(-5, math.floor(min(v["ci95"][0] for v in values)/5)*5)
    upper = max(5, math.ceil(max(v["ci95"][1] for v in values)/5)*5)

    def x(n):
        return round(275 + (n-lower)*450/(upper-lower), 2)

    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="438" viewBox="0 0 1040 438">',
               '<title>五项主比较，盲测通过率差及配对区间</title>',
               '<rect width="1040" height="438" rx="16" fill="#f7fafc"/>',
               '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#183149">',
               '<text x="34" y="44" font-size="25" font-weight="bold">盲测通过率差 · 五项主比较</text>',
               '<text x="34" y="76" font-size="16">单位为百分点　｜　点为配对差值，横线为 95% 区间　｜　右侧表示前者更高</text>']
    step = 5*math.ceil((upper-lower)/40)
    for tick in range(math.ceil(lower/step)*step, upper+1, step):
        color = "#365475" if tick == 0 else "#d4e0e8"
        content.append(f'<path d="M{x(tick)} 105v248" stroke="{color}" stroke-width="1.4"/>')
        content.append(f'<text x="{x(tick)}" y="377" text-anchor="middle" font-size="14">{tick}</text>')
    for i, ((key, label), v) in enumerate(zip(names, values, strict=True)):
        lo, hi = v["ci95"]
        d, y = v["pp"], 126+i*51
        color = "#087a6c" if lo > 0 else ("#ae4233" if hi < 0 else "#50698b")
        content += [f'<text x="34" y="{y+6}" font-size="18">{label}</text>',
                    f'<path d="M{x(lo)} {y}H{x(hi)}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>',
                    f'<circle cx="{x(d)}" cy="{y}" r="7" fill="{color}" stroke="white" stroke-width="1.4"/>',
                    f'<text x="760" y="{y+6}" fill="{color}" font-size="17">{d:+.2f}　[{lo:.2f}, {hi:.2f}]</text>']
    content.append('<text x="34" y="414" font-size="15">每组 120 题 × 5 种子 · 分层配对重采样 5,000 次 · 奖励实验采用主温度 1.2</text></g></svg>')
    return "\n".join(content)+"\n"


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1]/"reports"
    data = json.loads((folder/"p0_summary.json").read_bytes())
    (folder/"p0_effects.svg").write_text(draw(data), encoding="utf8")
