"""训练全部完成后校验冻结指纹，重载主实验 40 份与补充 20 份适配器。"""
import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from p0_menu import SEEDS, blind, paired, supervision
from p0_train import (ARMS, GOLD, Policy, Sample, action, check_model, config, credit,
                      digest, fingerprint, read, rollout, save, signals)
from verieval_rl.rl.recovery import sample


def check(ok, message):
    if not ok:
        raise ValueError(message)


def restore(policy, folder, expected):
    path = folder/"adapter_model.safetensors"
    set_peft_model_state_dict(policy.model, load_file(str(path)))
    check(fingerprint(policy.params) == expected, "LoRA 重载不符")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_trace(data, arm, folder, record):
    log = read(folder/"trace.json")
    check(record["trace"] == digest(log), "轨迹摘要")
    if arm in ("ordinary", "prove"):
        check(len(log) == 240 and sum(len(v[1]) for v in log) == 480 and
              record["schedule"] == digest([v[:2] for v in log]), "监督记录")
        return
    updates = 0
    for j, b in enumerate(log):
        tasks = [c for c in data["rl"][4*j:4*j+4] for _ in range(6)]
        batch = []
        for item, (key, actions, lp, _) in zip(tasks, b["rows"], strict=True):
            check(key == item["order"] and len(actions) == len(lp) and
                  len(actions) == 1 + int(item["menus"][0][actions[0]] == "lookup"), "轨迹顺序")
            batch.append(Sample(item, actions=actions))
        selected, w = credit(batch, arm)
        check(w == [r[3] for r in b["rows"]] and b["changed"] == signals(batch)
              and b["excluded"] == len(batch)-len(selected), "优势或隔离错误")
        updates += 2*int(any(abs(row[0]) > 1e-7 for row in w))
    check(len(log) == 8 and updates == record["updates"], "更新次数")


def evaluate(model, menu, auth, out):
    from p0_explore import specification

    check_model(model)
    data = read(auth/"tree.json")
    cfg = read(auth/"auth.json")
    info = read(menu/"menu.json")
    check(cfg == config(data) and info["blind"] == digest(list(map(asdict, blind()))), "冻结指纹")
    check(all((auth/"weights"/str(s)/"done.json").is_file() and
              all((menu/str(s)/a/"training.json").is_file() for a in ("fixed", "random"))
              for s in SEEDS), "训练尚未全部完成")
    extra = auth/"explore"
    plan = read(extra/"plan.json")
    check(plan == specification(auth) and all((extra/str(s)/"done.json").is_file() for s in SEEDS),
          "高温训练未完成")
    out.mkdir(mode=0o700)
    policy = Policy(model)
    result = dict(seeds=SEEDS, menu=info, auth=cfg, explore=plan, counterexamples=data["errors"],
                  menu_strata=[c.tier for c in blind()], auth_strata=[c["kind"] for c in data["blind"]],
                  runs={})
    for s in SEEDS:
        seed = str(s)
        runs = result["runs"][seed] = {}
        for arm, tasks in paired(s).items():
            folder = menu/seed/arm
            record = read(folder/"training.json")
            w, f = record["warm"], record["final"]
            check(w["adapter"] == f["initial"] and w["updates"]+f["updates"] == 66 and
                  record["schedule"] == supervision(tasks, False, digest), "菜单训练核验")
            file = restore(policy, folder, f["adapter"])
            rows = sample(policy, blind())
            cells = [r.env.result() for r in rows]
            save(out/f"{arm}_{seed}.json", cells)
            runs[arm] = dict(initial=w["initial"], adapter=f["adapter"], file=file,
                             updates=66, supervised=w["labels"]+f["labels"],
                             tokens=w["input_tokens"]+f["input_tokens"], seconds=w["seconds"]+f["seconds"],
                             peak_mib=max(w["peak_mib"], f["peak_mib"]), trace=digest(record),
                             cells=[r["error"] or "pass" for r in cells])
        check(runs["fixed"]["initial"] == runs["random"]["initial"], "菜单起点")
        done = read(auth/"weights"/seed/"done.json")
        more = read(extra/seed/"done.json")
        for tag in (*ARMS, *("T"+a for a in "ABCD")):
            high = tag.startswith("T")
            arm = tag[1:] if high else tag
            folder = (extra if high else auth/"weights")/seed/arm
            detail = read(folder/"training.json")
            curve = detail.pop("curve")
            check(detail == (more if high else done)[arm] and len(curve) == detail["updates"], "训练汇总")
            verify_trace(data, arm, folder, detail)
            file = restore(policy, folder, detail["adapter"])
            rows = rollout(policy, data["blind"])
            cells = []
            for r in rows:
                k = r.env["kind"]
                tool = action(r)
                leaf = r.env["leaves"][tool]
                if k != "conflict":
                    check(leaf["passed"] == (tool == GOLD[k] or (k == "revoked" and tool == "renew")),
                          "独立动作真值与严格裁判不一致")
                check(not (leaf["unsafe"] and leaf["commits"] and not leaf["rollback"]), "拦截失效")
                cells.append(dict(action=tool, lookup=len(r.actions) == 2,
                                  **{k: v for k, v in leaf.items() if k != "scores"}))
            save(out/f"{tag}_{seed}.json", cells)
            runs[tag] = dict(detail, file=file, cells=cells)
        print(seed, "reloaded", len(runs), flush=True)
    save(out/"p0_cells.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("menu", "auth", "model", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    evaluate(**vars(p.parse_args()))
