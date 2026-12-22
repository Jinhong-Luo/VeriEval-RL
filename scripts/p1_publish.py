"""私有运行复核与匿名结果导出。每条策略轨迹只保留菜单编号。"""
import argparse
import json
import math
from pathlib import Path

from p1_eval import project
from p1_results import summarize
from p1_train import GROUPS, MODES, SEEDS, check, digest, orders, read
from p1_validate import sha
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode


def audit(root, base):
    folder = root/"eval"
    data = read(folder/"frozen.json")
    check(data["training"] == read(folder/"checked.json") and data["plan"] == read(root/"plan.json"),
          "训练清单")
    anchor = read(Path("reports/recovery_repair_verified.json"))["checks"]
    keys = ["anchor"] + [g+"_"+m for g in GROUPS for m in ("sft",*MODES)]
    for s in SEEDS:
        seed = str(s)
        for key in keys:
            item = read(folder/f"{seed}_{key}.json")
            if key == "anchor":
                file = base/seed/"sft"/"adapter_model.safetensors"
                record = anchor[seed]["sft"]
            else:
                g, mode = key.split("_")
                file = root/seed/g/mode/"adapter_model.safetensors"
                record = data["training"][seed][g][mode]
            check(item["file"] == record["file"] == sha(file), "权重文件")
            check(item["plan"] == digest(data["plan"]) and
                  project(item) == data["cells"][seed][key], "逐条来源")
            check(all(len(r)==4 and abs(sum(math.exp(x) for x in r)-1)<1e-5
                      for r in item["fixed"]), "固定状态概率")
            for split in ("dev","blind"):
                for c,r in zip(orders(split), item[split], strict=True):
                    env = RecoveryEpisode(c)
                    for a,lp in zip(r["choices"],r["logp"],strict=True):
                        check(0<=a<4 and -math.log(4)-1e-5 <= lp <= 0, "动作或概率")
                        env.step(a)
                    check(digest(env.result()) == digest(r["result"]), "自然轨迹回放")
            data["cells"][seed][key]["success_bits"] = "".join(
                str(int(r["result"]["pass"])) for r in item["blind"])
    # 给没有训练环境的读者保留匿名配对索引。
    cases = orders("blind")
    phrases = sorted({c.request for c in cases})
    data["blocks"] = [[c.kind, phrases.index(c.request)] for c in cases]
    return data


def export(root, base, out):
    frozen = audit(root, base)
    summary = summarize(frozen)
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [("cells", frozen), ("summary", summary)]:
        raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",",":"))
        # 仅允许完整的配对比较名使用 @。任意其他字符串里的 @ 仍阻止导出。
        scan = raw
        for mode in ("sft", *MODES):
            for key in ("prove-ordinary", "interaction"):
                scan = scan.replace(json.dumps(key+"@"+mode), '""')
        for token in ("@", "/home/", "email", "user_id", "order_id", "session_id", "api_key",
                      "logp", "instruction", "prompt"):
            check(token not in scan.lower(), "输出包含敏感字段")
        with (out/f"p1_{name}.json").open("x", encoding="utf8") as f:
            f.write(raw.replace('},"', '},\n"')+"\n")
    print("55 份权重文件、6600 次自然执行和 5280 次固定决策核对通过")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    export(a.root, a.base, a.out)
