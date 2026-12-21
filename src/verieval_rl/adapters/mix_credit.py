"""用同一组分叉轨迹检查整条奖励是否误罚了共同的查询步骤。"""

from collections import defaultdict
from dataclasses import replace
from statistics import mean

from verieval_rl.adapters.mix_ecom import Case, audit
from verieval_rl.rl.graft import RetailStateKey, StepTransition, Trajectory, compute_advantages


def branches(case: Case) -> list[Trajectory]:
    """在途取消的三条校准路径。第一次错误即结束，仅最后一步给奖励。"""
    intercept, cancel = case.reference
    read = RetailStateKey(case.task_id, 0, "unread", (), "3")
    ready = RetailStateKey(case.task_id, 0, "in_transit", ("read",), "2")
    held = RetailStateKey(case.task_id, 1, "intercepted", ("read", "intercept"), "1")
    batch = []
    for name, events in (
        ("valid", (intercept, cancel)),
        ("too_early", (cancel,)),
        ("wrong_order", (intercept, replace(cancel, entity="other:" + cancel.entity))),
    ):
        reward = audit(case, events).reward
        if reward is None:
            raise ValueError("冲突题不可参与分叉分析")
        steps = [StepTransition(0, read, "待查询", "read", 0.0, ready)]
        if len(events) == 2:
            steps.append(StepTransition(1, ready, "在途", "intercept", 0.0, held))
        steps.append(StepTransition(len(steps), held if len(events) == 2 else ready,
                                    "已拦截" if len(events) == 2 else "在途",
                                    "cancel_other" if name == "wrong_order" else "cancel", reward, None))
        batch.append(Trajectory(f"{case.task_id}:{name}", case.task_id, steps, reward))
    return batch


def credit_report(cases: list[Case]) -> dict:
    batch = [t for c in cases if c.kind == "A_10" and c.reference
             and audit(c, c.reference).verdict == "PASS" for t in branches(c)]
    results = {}
    for label, mode, lam in (("grpo", "grpo", 0.0), ("graft_td", "graft", 0.0),
                             ("graft_gae", "graft", 0.95)):
        estimate = compute_advantages(batch, mode=mode, gamma=1.0, lam=lam)
        cells = defaultdict(list)
        for t, values in zip(batch, estimate["step_advantages"], strict=True):
            if t.outcome_reward < 0:
                cells["shared_read"].append(values[0])
                cells["bad_write"].append(values[-1])
                if len(values) == 3:
                    cells["valid_intercept_on_wrong_order"].append(values[1])
        results[label] = {
            group: {"steps": len(vals), "negative": sum(v < -1e-6 for v in vals),
                    "mean_advantage": round(mean(vals), 6)}
            for group, vals in cells.items()
        }
    return {
        "synthetic": True, "groups": len({t.task_id for t in batch}),
        "trajectories": len(batch), "negative_trajectories": sum(t.outcome_reward < 0 for t in batch),
        "gamma": 1, "gae_lambda": 0.95, "by_method": results,
    }
