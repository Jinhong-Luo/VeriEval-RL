"""对已发布动作做描述性分解。无模型、无新采样，直接校验主表分母。"""
from collections import Counter
from pathlib import Path

from closing_eval import ARMS, EPS, check, credit, orders, read, replay


def review(cells, report):
    cases = orders("blind")
    counts = Counter()
    durations = Counter()
    for cell in cells.values():
        for a in ("sft", *ARMS):
            for case, outcome in zip(cases, cell[a]["outcomes"], strict=True):
                durations[a, case.length, outcome] += 1
        for case, item in zip(cases, cell["probe"], strict=True):
            rows, first = zip(*(replay(case, c) for c in item["choices"]))
            for a in ARMS:
                for r, t, w in zip(rows, first, credit(rows, a), strict=True):
                    if t is None:
                        continue
                    for i, v in enumerate(w):
                        if i == t:
                            event = "first_negative"
                        elif i < t and r.env.error:
                            event = "prefix_negative"
                        else:
                            continue
                        sign = "negative" if v < -EPS else "positive" if v > EPS else "zero"
                        counts[a, event, sign] += 1
    for a in ("sft", *ARMS):
        nums = [durations[a, t, "success"] for t in (5, 6, 7)]
        check(sum(nums) == report["success"][a]["n"], "分层成功数")
        print(a, "依次为 5、6、7 步任务的通过数及超时数", nums,
              [durations[a, t, "timeout"] for t in (5, 6, 7)])
    for a in ARMS:
        for k in ("prefix_negative", "first_negative"):
            nums = [counts[a, k, sign] for sign in ("negative", "zero", "positive")]
            check(nums[0] == report[k][a]["n"] and sum(nums) == report[k][a]["d"], "分母变化")
            print(a, k, "负、零、正", nums)


if __name__ == "__main__":
    review(read(Path("reports/closing_cells.json"))["cells"], read(Path("reports/closing_summary.json")))
