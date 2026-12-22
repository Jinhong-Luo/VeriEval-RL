"""导出可复算的匿名结果，逐题压缩为固定列，不包含提示、账号、会话或工具参数。"""
import argparse
import hashlib
import json
from pathlib import Path

from p0_summary import AUTH, describe, require


def export(evaluation, audit, out):
    data = json.loads(evaluation.read_bytes())
    evidence = json.loads(audit.read_bytes())
    summary = describe(data)
    require(evidence["first_error"] == data["counterexamples"])
    columns = ["action", "lookup", "passed", "error", "unsafe", "commits", "rollback", "blocked"]
    for runs in data["runs"].values():
        for name in AUTH:
            rows = runs[name]["cells"]
            require(all(set(c) == set(columns) for c in rows))
            runs[name]["cells"] = [[r[k] for k in columns] for r in rows]
    data["auth_columns"] = columns
    raw = (json.dumps(data, ensure_ascii=False, separators=(",",":")).replace("],[", "],\n[")+"\n").encode()
    for needle in (b"@", b"/home/", b"email", b"user_id", b"order_id", b"request_id",
                   b"actions_json", b"tokenizer_config", b"session_id"):
        require(needle not in raw)
    out.mkdir(exist_ok=True, parents=True)
    with (out/"p0_cells.json").open("xb") as f:
        f.write(raw)
    summary["sha256"] = hashlib.sha256(raw).hexdigest()
    for name, content in [("summary", summary), ("audit", evidence)]:
        with (out/f"p0_{name}.json").open("x", encoding="utf8") as f:
            json.dump(content, f, indent=2, ensure_ascii=False)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evaluation", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("out", type=Path)
    export(**vars(p.parse_args()))
