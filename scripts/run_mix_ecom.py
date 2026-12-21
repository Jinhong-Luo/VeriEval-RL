"""校准两类写操作的评价器，按需交接已核对的在途参考计划。"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from verieval_rl.adapters.mix_credit import credit_report
from verieval_rl.adapters.mix_ecom import SHA256, audit, handoff, load_cases, mutations


def summarize(cases):
    reference, groups, errors = Counter(), defaultdict(Counter), Counter()
    for case in cases:
        result = audit(case, case.reference)
        reference[result.verdict] += 1
        for name, events in mutations(case):
            score = audit(case, events)
            errors[score.first_error] += 1
            for group in (name, "all"):
                groups[group].update({
                    "trials": 1, "terminal_pass": int(score.terminal_match),
                    "strict_pass": int(score.verdict == "PASS"),
                    "strict_fail": int(score.verdict == "FAIL"),
                    "quarantined": int(score.reward is None),
                })
    return {
        "scope": "Mix-ECom after-sales state-write calibration (offline)",
        "sha256": SHA256, "rows": len(cases), "reference_verdicts": reference,
        "with_image_paths": sum(c.has_image for c in cases),
        "write_cases": sum(bool(c.reference) for c in cases),
        "write_events": sum(len(c.reference) for c in cases),
        "mutations": groups, "mutation_first_errors": errors,
        "credit": credit_report(cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="脱敏统计，默认写入标准输出")
    parser.add_argument("--handoff", type=Path, help="仅允许写入本仓库 runs/ 下的新 JSONL 文件")
    args = parser.parse_args()
    files = [p.resolve() for p in (args.input, args.output, args.handoff) if p]
    if len(files) != len(set(files)):
        parser.error("输入与输出路径需要彼此独立")
    cases = load_cases(args.input)
    result = summarize(cases)
    if args.handoff:
        path = args.handoff.resolve()
        if not path.is_relative_to(ROOT / "runs") or path.suffix != ".jsonl":
            parser.error("交接文件必须放在本仓库的 runs/ 下")
        rows = handoff(cases)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
