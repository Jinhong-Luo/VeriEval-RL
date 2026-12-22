"""从脱敏复算结果生成信用机制图和主比较图。"""
import argparse
import json
import math
from pathlib import Path


def plot(frozen, summary):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="800" viewBox="0 0 1100 800">',
           '<title>冻结长链的训练信号与新长链的通过率差</title>',
           '<rect width="1100" height="800" fill="#f5f8fa" rx="12"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#183347">']
    def text(x,y,t,size=17,color="#183347",weight=400,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{t}</text>')
    def bar(x,y,width,height,color):
        out.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="2" fill="{color}"/>')
    text(36,46,"冻结长链 · 哪些动作获得了学习信号",25,weight=700)
    text(36,81,"同一批 1,440 条长链轨迹，改变信用估计器。下表只反映直接优势信号。",16)
    rows = {"grpo":"GRPO","graph":"GRAFT 混合键","restore":"仅恢复正信号","asym":"完整非对称"}
    cols = [("success_prefix","positive","成功前置获正信号 ↑"),
            ("failure_prefix","negative","失败前置受罚 ↓"),("first_error","negative","首错受罚 ↑")]
    for j, (base, sign, label) in enumerate(cols):
        x = 240+j*278
        text(x,123,label,17,weight=600)
        for i, (m,name) in enumerate(rows.items()):
            y = 164+i*46
            if j==0:
                text(36,y,name,18)
            rec = frozen["total"]["long"][m]
            frac = rec[base+"_"+sign]/rec[base]
            bar(x,y-15,155,15,"#dee6ed")
            bar(x,y-15,round(155*frac,1),15,"#bf642e" if j==1 else "#137b73")
            text(x+167,y,f"{100*frac:.1f}%")
        text(x,344,f'分母 {rec[base]:,} 个动作',15,"#4c6273")
    bar(36,374,1028,1,"#bfced8")
    text(36,418,"独立盲测 · 自然整单通过率差",25,weight=700)
    text(36,450,"单位为百分点。前四项对两个监督组等权平均，最后一项在继续 RL 前比较。",16)
    heading = [("asym-grpo","非对称 − GRPO"),("asym-graph","非对称 − 原 GRAFT"),
               ("restore-graph","恢复正信号 − 原 GRAFT"),("asym-restore","非对称 − 仅恢复正信号"),
               ("prove-ordinary@sft","PROVE − 普通示范")]
    vals = [summary["paired"][k]["success"] for k,_ in heading]
    bound = max(2,2*math.ceil(max(abs(a) for v in vals for a in v["ci95"])/2))
    def xval(v):
        return round(533+211*v/bound,2)
    for t in (-bound, -bound/2, 0, bound/2, bound):
        bar(xval(t),476,1.5,218,"#2d445e" if t==0 else "#c6d2da")
        text(xval(t),718,f"{t:g}",15,anchor="middle")
    for i,((key,name),v) in enumerate(zip(heading, vals, strict=True)):
        y = 498+i*44
        lo,hi = v["ci95"]
        color = "#18756c" if lo>0 else ("#b35030" if hi<0 else "#476583")
        text(36,y+5,name,17)
        bar(xval(lo),y-2,round(xval(hi)-xval(lo),2),4,color)
        out.append(f'<circle cx="{xval(v["pp"])}" cy="{y}" r="7" fill="{color}" stroke="white"/>')
        text(788,y+5,f'{v["pp"]:+.2f}　[{lo:.2f}, {hi:.2f}]',18,color)
    text(36,764,"每组 96 道新订单 × 5 种子。点为配对差值，线为 95% 区间。99% 区间及问法敏感性见配对表。",16)
    out.append("</g></svg>")
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=Path(__file__).resolve().parents[1]/"reports")
    root = p.parse_args().folder
    frozen, summary = (json.loads((root/f"p1_{k}.json").read_bytes()) for k in ("frozen","summary"))
    (root/"p1_effects.svg").write_text(plot(frozen,summary),encoding="utf8")
