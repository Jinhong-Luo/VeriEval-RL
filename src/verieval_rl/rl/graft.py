"""GRAFT trajectory-graph step-level credit assignment (arXiv:2609.28963) + GRPO / GiGPO switch.

Unified interface compares:
  - mode="grpo" : whole-trajectory outcome advantage (group mean/std normalized).
  - mode="gigpo": macro episode advantage + micro anchor-state group advantage (modeled after verl-agent core_gigpo.py).
  - mode="graft": trajectory graph Bellman value iteration + Graph GAE residuals.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Callable, Literal

import numpy as np
import torch


@dataclass(frozen=True)
class RetailStateKey:
    """Structured hashable state key resistant to surface-text false merges."""

    task_id: str
    order_version: int
    auth_state: str
    executed_actions: tuple[str, ...]
    remaining_steps_bucket: str

    def as_tuple(self) -> tuple[str, int, str, tuple[str, ...], str]:
        return (
            self.task_id,
            self.order_version,
            self.auth_state,
            self.executed_actions,
            self.remaining_steps_bucket,
        )


def make_naive_text_key_fn(threshold: float = 0.85) -> Callable[[StepTransition], str]:
    """Deliberately naive surface-text clustering mimicking difflib.SequenceMatcher (core_gigpo.py:L72).

    Used ONLY to verify our anti-false-merge counterexample test!
    """
    clusters: list[str] = []

    def key_fn(step: StepTransition) -> str:
        text = step.obs_text.strip()
        for idx, rep in enumerate(clusters):
            if SequenceMatcher(None, rep, text).ratio() >= threshold:
                return f"text_cluster_{idx}"
        clusters.append(text)
        return f"text_cluster_{len(clusters) - 1}"

    return key_fn


@dataclass
class StepTransition:
    step_idx: int
    state_key: RetailStateKey
    obs_text: str
    action: str
    step_reward: float
    next_state_key: RetailStateKey | None  # None indicates terminal transition
    oracle_good: bool | None = None


@dataclass
class Trajectory:
    traj_id: str
    task_id: str
    steps: list[StepTransition]
    outcome_reward: float


class TrajectoryGraph:
    """Directed empirical transition graph grafted from a batch of rollout trajectories."""

    def __init__(self) -> None:
        self.edges: dict[Any, list[tuple[float, Any | None]]] = defaultdict(list)
        self.visit_counts: dict[Any, int] = defaultdict(int)
        self.node_step_refs: dict[Any, list[tuple[int, int]]] = defaultdict(list)
        self.nodes: set[Any] = set()

    def build(
        self,
        trajectories: list[Trajectory],
        key_fn: Callable[[StepTransition], Any] | None = None,
    ) -> list[list[Any]]:
        """Populate graph nodes/edges and return per-trajectory list of resolved node keys."""
        if key_fn is None:
            def key_fn(st: StepTransition) -> Any:
                return st.state_key.as_tuple()

        resolved_keys: list[list[Any]] = []
        # Pre-resolve keys per step so terminal/next keys share the same cluster function when naive
        next_key_lookup: dict[tuple[int, int], Any | None] = {}
        for ti, traj in enumerate(trajectories):
            t_keys: list[Any] = []
            for si, step in enumerate(traj.steps):
                k = key_fn(step)
                t_keys.append(k)
                self.nodes.add(k)
                self.visit_counts[k] += 1
                self.node_step_refs[k].append((ti, si))
            resolved_keys.append(t_keys)
            for si, step in enumerate(traj.steps):
                if step.next_state_key is None or si == len(traj.steps) - 1:
                    next_key_lookup[(ti, si)] = None
                else:
                    next_key_lookup[(ti, si)] = t_keys[si + 1]
            # Also register terminal placeholder only via None next node
            for si, step in enumerate(traj.steps):
                u = t_keys[si]
                v = next_key_lookup[(ti, si)]
                if v is not None:
                    self.edges[u].append((float(step.step_reward), v))
                else:
                    self.edges[u].append((float(step.step_reward), None))
        return resolved_keys

    def stats(self) -> dict[str, Any]:
        num_nodes = len(self.nodes)
        num_edges = sum(len(v) for v in self.edges.values())
        merged = sum(1 for c in self.visit_counts.values() if c >= 2)
        total_visits = sum(self.visit_counts.values())
        shared_visits = sum(c for c in self.visit_counts.values() if c >= 2)
        return {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "num_merged_nodes": merged,
            "total_step_visits": total_visits,
            "merge_rate": round(merged / num_nodes, 4) if num_nodes else 0.0,
            "shared_visit_rate": round(shared_visits / total_visits, 4) if total_visits else 0.0,
        }

    def bellman_value_iteration(
        self,
        gamma: float = 0.99,
        tol: float = 1e-6,
        max_iters: int = 200,
    ) -> tuple[dict[Any, float], int]:
        """Solve empirical Bellman expectation V(u) = mean_{(u, r, v)} [r + gamma * V(v)]."""
        V: dict[Any, float] = {n: 0.0 for n in self.nodes}
        iters = 0
        for it in range(1, max_iters + 1):
            iters = it
            max_diff = 0.0
            new_V: dict[Any, float] = {}
            for u in self.nodes:
                trans = self.edges.get(u)
                if not trans:
                    new_V[u] = 0.0
                    continue
                total = 0.0
                for r, v in trans:
                    v_next = 0.0 if v is None else V.get(v, 0.0)
                    total += r + gamma * v_next
                val = total / len(trans)
                new_V[u] = val
                max_diff = max(max_diff, abs(val - V[u]))
            V = new_V
            if max_diff < tol:
                break
        return V, iters


def _group_normalize(values: list[float], eps: float = 1e-6) -> list[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    if std < eps:
        return [0.0 for _ in values]
    return [float((x - mean) / (std + eps)) for x in arr]


def compute_advantages(
    trajectories: list[Trajectory],
    mode: Literal["grpo", "gigpo", "graft"] = "graft",
    gamma: float = 0.99,
    lam: float = 0.95,
    normalize: bool = True,
    key_mode: Literal["structured", "naive_text"] = "structured",
    similarity_thresh: float = 0.85,
    gigpo_step_w: float = 1.0,
) -> dict[str, Any]:
    """Compute step-level advantages under `grpo`, `gigpo`, or `graft` on the exact same trajectories."""
    if not trajectories:
        return {"mode": mode, "step_advantages": [], "graph_stats": {}, "bellman_iters": 0}

    key_fn = None if key_mode == "structured" else make_naive_text_key_fn(threshold=similarity_thresh)
    graph = TrajectoryGraph()
    resolved_keys = graph.build(trajectories, key_fn=key_fn)
    g_stats = graph.stats()

    # Group trajectories by task_id for fair outcome normalization
    task_groups: dict[str, list[int]] = defaultdict(list)
    for ti, traj in enumerate(trajectories):
        task_groups[traj.task_id].append(ti)

    if mode == "grpo":
        traj_adv = [0.0] * len(trajectories)
        for tid, idxs in task_groups.items():
            rewards = [trajectories[i].outcome_reward for i in idxs]
            normed = _group_normalize(rewards) if normalize else rewards
            for i, a in zip(idxs, normed):
                traj_adv[i] = a
        step_advs = [[traj_adv[ti] for _ in traj.steps] for ti, traj in enumerate(trajectories)]
        return {
            "mode": "grpo",
            "key_mode": key_mode,
            "step_advantages": step_advs,
            "graph_stats": g_stats,
            "bellman_iters": 0,
            "node_values": {},
        }

    if mode == "gigpo":
        # Macro episode-level advantage (per task_id) + micro anchor-state group advantage
        traj_adv = [0.0] * len(trajectories)
        for tid, idxs in task_groups.items():
            rewards = [trajectories[i].outcome_reward for i in idxs]
            normed = _group_normalize(rewards)
            for i, a in zip(idxs, normed):
                traj_adv[i] = a

        # Compute discounted return-to-go per step (mirrors core_gigpo.py:episode_norm_reward/step_norm_reward)
        step_returns: list[list[float]] = []
        anchor_buckets: dict[Any, list[tuple[int, int, float]]] = defaultdict(list)
        for ti, traj in enumerate(trajectories):
            rets = [0.0] * len(traj.steps)
            run = 0.0
            for si in reversed(range(len(traj.steps))):
                run = traj.steps[si].step_reward + gamma * run
                rets[si] = run
            step_returns.append(rets)
            for si, r in enumerate(rets):
                anchor_buckets[resolved_keys[ti][si]].append((ti, si, r))

        micro_advs = [[0.0 for _ in traj.steps] for traj in trajectories]
        for k, members in anchor_buckets.items():
            if len(members) < 2:
                continue
            vals = [m[2] for m in members]
            mean = float(np.mean(vals))
            for ti, si, v in members:
                micro_advs[ti][si] = v - mean

        step_advs = [
            [traj_adv[ti] + gigpo_step_w * micro_advs[ti][si] for si in range(len(traj.steps))]
            for ti, traj in enumerate(trajectories)
        ]
        return {
            "mode": "gigpo",
            "key_mode": key_mode,
            "step_advantages": step_advs,
            "graph_stats": g_stats,
            "bellman_iters": 0,
            "node_values": {},
        }

    if mode == "graft":
        V, iters = graph.bellman_value_iteration(gamma=gamma)
        raw_advs: list[list[float]] = []
        flat: list[float] = []
        for ti, traj in enumerate(trajectories):
            T = len(traj.steps)
            deltas = [0.0] * T
            for si, step in enumerate(traj.steps):
                u = resolved_keys[ti][si]
                v_next = 0.0 if (si == T - 1 or step.next_state_key is None) else V[resolved_keys[ti][si + 1]]
                deltas[si] = step.step_reward + gamma * v_next - V[u]
            gae = [0.0] * T
            acc = 0.0
            for si in reversed(range(T)):
                acc = deltas[si] + gamma * lam * acc
                gae[si] = acc
            raw_advs.append(gae)
            flat.extend(gae)

        if normalize and flat:
            arr = np.asarray(flat, dtype=np.float64)
            std = float(arr.std())
            mean = float(arr.mean())
            if std > 1e-6:
                step_advs = [[float((a - mean) / (std + 1e-6)) for a in row] for row in raw_advs]
            else:
                step_advs = [[0.0 for _ in row] for row in raw_advs]
        else:
            step_advs = raw_advs

        return {
            "mode": "graft",
            "key_mode": key_mode,
            "step_advantages": step_advs,
            "graph_stats": g_stats,
            "bellman_iters": iters,
            "node_values": {str(k): round(float(v), 5) for k, v in V.items()},
        }

    raise ValueError(f"Unknown advantage mode: {mode}")


def broadcast_step_advantages_to_tokens(
    step_advantages: list[list[float]],
    step_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Broadcast per-step scalar advantages strictly onto matching `response_mask == 1` token spans."""
    bs, rlen = response_mask.shape
    out = torch.zeros((bs, rlen), dtype=torch.float32, device=response_mask.device)
    for i in range(bs):
        for step_idx, adv in enumerate(step_advantages[i]):
            span = (step_ids[i] == step_idx) & (response_mask[i] > 0)
            out[i, span] = float(adv)
    # Hard safety invariant: observation & padding tokens ALWAYS receive 0.0
    out = out * (response_mask > 0).float()
    return out
