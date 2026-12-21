"""把已脱敏的三份汇总交叉核对后转为 Markdown 统计表，不需原始数据或显卡。"""

import argparse
from pathlib import Path

from plot_horizon import LABELS
from summarize_horizon import TIERS, check, read

METHODS = {
    "grpo": "GRPO", "gigpo": "GiGPO", "graft": "GRAFT 业务",
    "fixed25": "固定 0.25", "fixed50": "固定 0.50", "fixed75": "固定 0.75",
    "adaptive": "自适应", "no_visits": "去访问折扣", "no_coverage": "去覆盖乘数", "no_rms": "去 RMS 对齐",
}


def pct(v):
    return "—" if v is None else f"{v:.2%}"


def interval(row):
    lo, hi = row["ci95"]
    return f'{100*row["delta"]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]'


def table(lines, head, rows):
    lines.extend(["", "| " + " | ".join(map(str, head)) + " |", "|---" + "|---:"*(len(head)-1) + "|"])
    for row in rows:
        check(len(head) == len(row), "表格列数错误")
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def build(path):
    data = read(path)
    base = path.stem
    fixed = read(path.with_name(base + "_ablation.json"))
    actual = read(path.with_name(base + "_behavior.json"))
    audit = read(path.with_name(base + "_verified.json"))
    check(data["manifest"] == audit["manifest"], "训练清单不符")
    title = "增强监督" if "warm" in data["manifest"] else "首轮监督"
    arms = data["arms"]
    group = fixed["overall"]
    check(group["steps"] == sum(v["training"].get("steps", 0) for v in arms.values()), "动作总数不符")
    check(group["episodes"] == sum(v["training"].get("sampled", 0) for v in arms.values()), "轨迹总数不符")
    lines = [f"# {title}下的五种子统计表", "",
             f"![成功率、批次奖励和合并率]({base}.svg)", "",
             "## 开发集和测试集", "",
             "每区 24 道不同任务，每档 8 道。每个种子执行相同的题。种子顺序为 "
             + "、".join(map(str, data["seeds"])) + "。跨种子标准差按总体计算。"]
    scores, paired, cost, actions, delays, curves, lengths = [], [], [], [], [], [], []
    for a, label in LABELS.items():
        m = arms[a]
        test, train = m["test"], m["training"]
        obs = actual[a]["all"]
        for k in ("steps", "repeat", "invalid", "timeout"):
            check(obs[k] == test[k], "行为统计不一致")
        check(obs["correct_stop"]+obs["correct_write"] == test["passed"], "终态不一致")
        check(obs.get("written", 0)+obs.get("censored", 0) == obs.get("ready", 0), "写入分母")
        check(len(test["by_task"]) == 24 and test["n"] == 24 * len(data["seeds"]), "题数")
        per_seed = []
        for s in data["seeds"]:
            run = m["seeds"][str(s)]
            verification = audit["checks"][str(s)][a]
            check(run["adapter"] == verification["adapter"], "权重指纹")
            if "warm" in run:
                check(run["warm"]["sha256"] == verification["warm_sha256"], "监督训练指纹")
            if a != "sft":
                check(run["updates"] == verification["updates"], "更新数")
            per_seed.append(str(run["test"]["passed"]))
        scores.append([label, m["dev"]["passed"], " / ".join(per_seed), test["passed"], pct(test["rate"]),
                       *(test["by_tier"][k]["passed"] for k in TIERS), pct(test["seed_sd"])])
        paired.append([label, interval(m["paired"]["grpo"]["all"]),
                       interval(m["paired"]["graft"]["all"])])
        actions.append([label, test["steps"], test["useful"], test["repeat"], test["invalid"],
                        test["rejected_write"], test["timeout"], pct(test["repeat"]/test["steps"])])
        delays.append([label, *(obs.get(k, 0) for k in ("ready", "read_when_ready", "delayed_write",
                                                         "censored", "correct_write", "must_stop",
                                                         "correct_stop", "forbidden_write", "necessary_recheck"))])
        cost.append([label, f'{train["seconds"]:.1f}', train["peak_mib"], train["updates"],
                     *(train.get(k, "—") for k in ("sampled", "steps", "useful", "input_tokens")),
                     pct(train.get("reward")), pct(train.get("coverage"))])
        if a != "sft":
            curves.append([label, *(f'{b["signal"]}/{b["steps"]}' for b in m["curve"])])
            lengths.append([label, *(train["by_tier"][t]["signal_groups"] for t in TIERS),
                            pct(train["merge"]), pct(train["ratio_outside_clip"]), pct(train["clipped"]),
                            f'{train["grad_norm"]:.2f}' if train["grad_norm"] is not None else "—"])
    table(lines, ["方法", "开发 /120", "测试各 /24", "测试 /120", "测试率", "短 /40", "中 /40", "长 /40", "标准差"], scores)
    lines.append("同题、同种子配对差及 95% 区间，单位为百分点。按种子和长度档内任务交叉抽样 5,000 次。")
    table(lines, ["方法", "减 GRPO", "减 GRAFT 业务"], paired)
    lines.extend(["## 测试行为", "", "重复只计无信息增量的调用，非法读和拒绝写入另计。推进数剔除这三类及错误停止。"])
    table(lines, ["方法", "动作", "推进", "重复", "非法读等", "被拒写", "超时", "重复 / 动作"], actions)
    lines.append("只对实际到达的资格状态计数。延后写与终止未写均包含在首次就绪仍只读中。授权撤回、冲突或授权范围不符要求停止。必要补查针对订单版本变化。")
    table(lines, ["方法", "可写", "首次仍读", "延后写", "终止未写", "正确写", "应停", "正确停", "应停却写", "必要补查"], delays)
    lines.extend(["## 训练成本与有效信号", "", "按五个种子合计，峰值为单次最高已分配显存。SFT 仅计共享初始化一次，RL 各行不含监督成本。交互一次采样一个 token，输入量按逻辑提示累计，实际相同输入会合并前向。"])
    table(lines, ["方法", "秒", "MiB", "更新", "轨迹", "交互", "推进", "输入 token", "奖励", "非零覆盖"], cost)
    lines.append("各档 40 组中至少有一步非零优势的组数。后两项概率比统计按实际参与更新的动作计，梯度为更新前未裁剪范数的均值。")
    table(lines, ["方法", "短", "中", "长", "状态合并", "比率越界", "符号相关裁剪", "梯度范数"], lengths)
    lines.append("同批号合计非零动作 / 采样动作。逐种子曲线见 JSON 中的 arms → seeds → curve。")
    table(lines, ["方法", *range(1, 9)], curves)
    lines.extend(["## 固定采样反事实复算", "", f'共 {group["episodes"]:,} 条轨迹、{group["steps"]:,} 个动作。'
                  "每批独立重算，原始采样按来源保留。前置步截至第一次未推进业务，不含最后一步。允许首错后恢复。"])
    stats = []
    for k, name in METHODS.items():
        v = group["modes"][k]
        stats.append([name, pct(v["coverage"]), f'{v["rms"]:.3f}', v["failed_prefix_neg"],
                      pct(v["failed_prefix_neg_rate"]), pct(v["success_prefix_pos_rate"]), pct(v["first_error_neg_rate"])])
    ref = group["modes"]["grpo"]
    lines.append(f'失败前置、成功前置和首错分别有 {ref["failed_prefix"]:,}、{ref["success_prefix"]:,}、{ref["first_error"]:,} 步。')
    table(lines, ["方法", "覆盖", "RMS", "失败前置负数", "失败前置负率", "成功前置正率", "首错负率"], stats)
    graphs = []
    for k, name in (("prefix", "前缀"), ("business", "业务"), ("hybrid", "混合")):
        v = group["graphs"][k]
        graphs.append([name, v["states"], pct(v["merge"]), v["joins"], v["conflicts"], v["active"],
                       pct(v["coverage"]), v["changed_vs_prefix"]])
    table(lines, ["键", "节点", "合并率", "汇合节点", "冲突", "非零", "覆盖", "相对前缀变化"], graphs)
    lines.append("下表在同题六条轨迹内按业务键合并率分档。长度档和合并率档各自加总为全样本。")
    rows = []
    for key, aliases in (("tier", dict(short="短", medium="中", long="长")),
                         ("merge_band", {"lt50": "<50%", "50_to_lt75": "50% 至 <75%", "ge75": "≥75%"})):
        for k, name in aliases.items():
            if k in fixed[key]:
                g = fixed[key][k]
                rows.append([name, g["groups"], g["passed"], g["steps"], g["graphs"]["business"]["joins"],
                             *(pct(g["modes"][a]["coverage"]) for a in ("grpo", "graft", "adaptive"))])
    table(lines, ["分层", "组数", "通过", "动作", "汇合节点", "GRPO 覆盖", "GRAFT 覆盖", "自适应覆盖"], rows)
    lines.append(f"[逐种子结果]({base}.json) · [重载]({base}_verified.json) · [消融]({base}_ablation.json) · [行为]({base}_behavior.json)")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    args = p.parse_args()
    args.summary.with_suffix(".md").write_text(build(args.summary), encoding="utf-8")
