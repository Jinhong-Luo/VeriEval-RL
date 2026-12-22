"""无需 GPU，逐条重放私人评测记录并对照公开二值数据与权重文件。"""
import argparse
import hashlib
import json
from pathlib import Path

from p0_menu import SEEDS, blind, digest
from p0_summary import AUTH, MENU, require
from p0_train import read
from verieval_rl.adapters.ecom_sop.recovery import RecoveryEpisode


def replay(menu, auth, evaluation, report):
    data = read(report)
    tree = read(auth/"tree.json")
    require(data["auth"]["hashes"] == {k: digest(v) for k, v in tree.items()})
    outcomes = read(evaluation/"p0_cells.json")
    count = 0
    for s in SEEDS:
        seed = str(s)
        for arm in MENU + AUTH:
            high = arm.startswith("T")
            run = data["runs"][seed][arm]
            published = run["cells"]
            if arm in MENU:
                folder = menu/seed/arm
            else:
                folder = auth/("explore" if high else "weights")/seed/arm.removeprefix("T")
                published = [dict(zip(data["auth_columns"], row, strict=True)) for row in published]
            require(hashlib.sha256((folder/"adapter_model.safetensors").read_bytes()).hexdigest() == run["file"])
            raw = read(evaluation/f"{arm}_{s}.json")
            require(published == outcomes["runs"][seed][arm]["cells"])
            if arm in MENU:
                for case, actual, expected in zip(blind(), raw, published, strict=True):
                    env = RecoveryEpisode(case)
                    for tool, reply in actual["actions"]:
                        env.step(env.menu().index(tool))
                        require(env.history[-1][1] == reply)
                    require(json.loads(json.dumps(env.result())) == actual)
                    require(expected == (actual["error"] or "pass"))
            else:
                require(published == raw)
                for case, actual in zip(tree["blind"], raw, strict=True):
                    name = actual["action"]
                    require(name in case["menus"][int(actual["lookup"])])
                    for k, value in case["leaves"][name].items():
                        if k != "scores":
                            require(actual[k] == value)
            count += len(raw)
    require(count == 8400)
    print(f"核对 {count} 条执行结果与 60 份权重文件通过")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("menu", "auth", "evaluation", "report"):
        p.add_argument(name, type=Path)
    replay(**vars(p.parse_args()))
