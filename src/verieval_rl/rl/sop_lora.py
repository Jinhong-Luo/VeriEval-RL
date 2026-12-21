"""按轮与模拟工具交互，只对策略实际采样的 A/B/C/D 计算损失。"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from statistics import fmean

import torch

from verieval_rl.adapters.ecom_sop.rollouts import LETTERS, TOOLS, Episode
from verieval_rl.rl.sop_objectives import advantages, policy_loss


def metrics(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair"]].append(row["pass"])
    return {
        "episodes": len(rows),
        "passed": sum(r["pass"] for r in rows),
        "paired_passes": sum(all(results) for results in pairs.values()),
        "pairs": len(pairs),
        "rejected_writes": sum(bool(r["rejected_write"]) for r in rows),
        "errors": dict(Counter(r["error"] for r in rows if not r["pass"])),
    }


def fingerprint(params):
    h = hashlib.sha256()
    for name, p in sorted(params.items()):
        h.update(name.encode())
        h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def delta(params, start):
    return sum((p.detach().float() - start[k]).square().sum().item()
               for k, p in params.items()) ** 0.5


class Policy:
    def __init__(self, path):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        single = [self.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
        if any(len(s) != 1 for s in single) or len(set(s[0] for s in single)) != len(LETTERS):
            raise ValueError("候选动作必须都是不同的单 token")
        self.tokens = [s[0] for s in single]
        base = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
            attn_implementation="sdpa", use_kernels=False,
        ).to("cuda")
        config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
                            bias="none", target_modules=["q_proj", "v_proj"])
        # 关闭 dropout 与推理缓存。eval() 不影响梯度回传。
        self.model = get_peft_model(base, config).eval()
        self.params = {k: p for k, p in self.model.named_parameters() if p.requires_grad}
        if not self.params or not all("lora_" in k for k in self.params):
            raise ValueError("训练范围超出 LoRA 参数")

    def encode(self, prompt):
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def scores(self, examples, temperature):
        size = max(map(len, examples))
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([[pad] * (size - len(e)) + e for e in examples], device="cuda")
        mask = torch.tensor([[0] * (size - len(e)) + [1] * len(e) for e in examples], device="cuda")
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        output = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                            use_cache=False, logits_to_keep=1)
        return (output.logits[:, -1, self.tokens].float() / temperature).log_softmax(-1)

    @torch.no_grad()
    def collect(self, cases, temperature=1.0, *, generator=None, teacher=False):
        episodes = [Episode(c) for c in cases]
        for turn in range(3):
            active = [e for e in episodes if not e.done]
            if not active:
                break
            for ep in active:
                ep.inputs.append(self.encode(ep.prompt()))
            if teacher:
                for ep in active:
                    action = TOOLS[turn] if turn < 2 else ep.case.spec.user_goal
                    ep.step(ep.case.menu.index(action))
                continue
            probs = torch.cat([self.scores([e.inputs[-1] for e in active[i:i+24]], temperature)
                               for i in range(0, len(active), 24)]).cpu()
            if generator is None:
                chosen = probs.argmax(-1)
            else:
                chosen = torch.multinomial(probs.exp(), 1, generator=generator).squeeze(1)
            for i, ep in enumerate(active):
                action = chosen[i].item()
                ep.old_logp.append(probs[i, action].item())
                ep.step(action)
        return episodes

    def update(self, batch, optimizer, temperature=1.0, *, weights=None):
        """微批次按轨迹数加权，等价于全组一次优化。"""
        optimizer.zero_grad(set_to_none=True)
        total, clipped, actions = 0.0, 0, 0
        for i in range(0, len(batch), 4):
            part = batch[i:i+4]
            lengths = [len(e.actions) for e in part]
            scores = self.scores([x for e in part for x in e.inputs], temperature)
            indices = torch.tensor([a for e in part for a in e.actions], device=scores.device)
            now = scores.gather(1, indices[:, None]).squeeze(1)
            actions += len(indices)
            if weights is None:
                # 监督演示均为三轮。
                loss = -now.mean()
            else:
                def padded(rows):
                    return torch.nn.utils.rnn.pad_sequence(list(rows), batch_first=True)

                current = padded(now.split(lengths))
                mask = padded(torch.ones_like(v) for v in now.split(lengths))
                previous = padded(now.new_tensor(e.old_logp) for e in part)
                adv = padded(now.new_tensor(w) for w in weights[i:i+len(part)])
                loss = policy_loss(current, previous, adv, mask)
                clipped += int((((current - previous).detach().exp() - 1).abs() > 0.2).sum())
            scaled = loss * (len(part) / len(batch))
            scaled.backward()
            total += scaled.detach().item()
        norm = torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return {"loss": total, "grad_norm": norm.item(), "ratio_outside_clip": clipped / actions}


def train_batch(policy, group, mode, rng, optimizer, temperature):
    batch = policy.collect(group, temperature, generator=rng)
    results = [e.result() for e in batch]
    # 所有失败同分，避免模型通过拖到超时获得比违规更高的回报。
    rewards = [float(r["pass"]) for r in results]
    ids = [r["task"] for r in results]
    keys = [e.keys for e in batch]
    weights = advantages(mode, keys, rewards, ids)
    groups = defaultdict(set)
    for task, r in zip(ids, rewards, strict=True):
        groups[task].add(r)
    signal = sum(abs(v) > 1e-7 for row in weights for v in row)
    stats = {"sampled": len(group), "actions": sum(map(len, keys)), "reward": fmean(rewards),
             "rejected_writes": sum(bool(r["rejected_write"]) for r in results),
             "mixed_groups": sum(len(v) > 1 for v in groups.values()), "signal_steps": signal,
             "updates": []}
    # 无组内信号时也跳过 Adam 动量更新。
    if signal:
        for _ in range(2):
            stats["updates"].append(policy.update(batch, optimizer, temperature, weights=weights))
    for row, ep, w in zip(results, batch, weights, strict=True):
        row.update(logp=ep.old_logp, advantages=w)
    return stats, results
