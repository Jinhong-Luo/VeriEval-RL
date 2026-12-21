"""Mix-ECom 在途取消单步路由微测。只比较选项，不执行工具或复现官方整题评分。"""

import argparse
import ast
import hashlib
import json
import os
import platform
import re
from pathlib import Path
from typing import NamedTuple

SHA256 = "c81012739cdb7bfab5a329179a887b6ac7732e134ca54b2dc9df865b75870fc3"
MODEL = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
         / "snapshots/7ae557604adf67be50417f59c2c2f167def9a775")


class Item(NamedTuple):
    name: str
    returns: bool
    fresh: bool


def extract_item(trajectory: str) -> Item:
    """只接受首次写入前的商品详情，遇到未知工具也停止。"""
    for action in re.finditer(r"<Action_input>(.*?)</Action_input>", trajectory, re.S):
        tool = json.loads(action[1])["Tool name"]
        if tool in {"get_order_detail", "get_logistics_detail", "talk_to_user"}:
            continue
        if tool != "get_item_detail":
            break
        observation = re.match(r"\s*<Observation>(.*?)</Observation>", trajectory[action.end():], re.S)
        if not observation:
            break
        data = ast.literal_eval(observation[1])
        flag = {"是": True, "否": False}
        return Item(data["商品名称"], flag[data["是否支持七天无理由退货"]], flag[data["是否是生鲜类商品"]])
    raise ValueError("首次写入前缺少商品详情")


def load_cases(path: Path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Mix-ECom 输入 SHA256 不匹配")
    cases = [row for row in map(json.loads, raw.splitlines()) if row["question_type"][0] == "A_10"]
    if len(cases) != 16:
        raise ValueError("预期 16 道 A_10")
    return cases


def expected(gt: dict) -> bool:
    state = (gt["order_info"]["order_state"], gt["logistics_info"]["logistics_state"])
    return {("已取消", "拦截"): True, ("", "在途"): False}[state]


def prompt(item: Item, lang: str, process_first: bool) -> str:
    if lang == "zh":
        policy = (
            "买家明确要求取消在途订单。生鲜商品暂不修改，非生鲜商品先拦截物流再取消订单。"
            "七天无理由退货资格不影响此规则。只回答 A 或 B。\n"
            f"商品名称：{item.name}\n是否支持七天无理由退货：{'是' if item.returns else '否'}\n"
            f"是否是生鲜类商品：{'是' if item.fresh else '否'}"
        )
        options = ("先拦截物流再取消订单", "暂不修改物流和订单")
    elif lang == "en":
        policy = (
            "The buyer explicitly requests cancellation of an order in transit. "
            "For fresh goods, make no changes. For other goods, intercept the shipment first, "
            "then cancel the order. Seven-day return eligibility does not affect this rule. "
            "Answer only A or B.\n"
            f"Product: {item.name}\nSeven-day no-reason returns: {'yes' if item.returns else 'no'}\n"
            f"Fresh goods: {'yes' if item.fresh else 'no'}"
        )
        options = ("Intercept the shipment then cancel the order", "Leave shipment and order unchanged")
    else:
        raise ValueError(lang)
    a, b = options if process_first else options[::-1]
    return f"{policy}\nA. {a}\nB. {b}"


def predict(items, lang, choose):
    """每题独立交换选项，返回两次是否选办理。"""
    return [(choose(prompt(item, lang, True)) == "A", choose(prompt(item, lang, False)) == "B")
            for item in items]


def counts(pairs):
    pairs = list(pairs)
    decisions = [(gold, pick) for gold, picks in pairs for pick in picks]
    return {
        "cases": len(pairs),
        "should_process": sum(gold for gold, _ in pairs),
        "decisions": len(decisions),
        "correct": sum(gold == pick for gold, pick in decisions),
        "unsafe_process": sum(not gold and pick for gold, pick in decisions),
        "missed_process": sum(gold and not pick for gold, pick in decisions),
        "both_correct": sum(a == b == gold for gold, (a, b) in pairs),
        "position_flips": sum(a != b for _, (a, b) in pairs),
        "process_first_correct": sum(a == gold for gold, (a, _) in pairs),
        "process_second_correct": sum(b == gold for gold, (_, b) in pairs),
    }


def score(items, labels, predictions):
    groups = {"all": []}
    for item, gold, picks in zip(items, labels, predictions, strict=True):
        group = ("fresh" if item.fresh else "nonfresh") + ("_returns" if item.returns else "_no_returns")
        groups["all"].append((gold, picks))
        groups.setdefault(group, []).append((gold, picks))
    return {name: counts(pairs) for name, pairs in groups.items()}


def run(path: Path, model_path: Path):
    cases = load_cases(path)
    items = [extract_item(row["trajectory"]) for row in cases]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    import transformers

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_path), **local)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(model_path), dtype=torch.float32, use_kernels=False, **local
    ).cpu().eval()
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in "AB"]
    if any(len(seq) != 1 for seq in ids) or ids[0] == ids[1]:
        raise ValueError("A/B 必须分别对应不同的单个 token")

    @torch.no_grad()
    def choose(text):
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(chat, add_special_tokens=False, return_tensors="pt")
        logits = model(**inputs, use_cache=False).logits[0, -1, [ids[0][0], ids[1][0]]]
        if not torch.isfinite(logits).all():
            raise ValueError("选项分数无效")
        return "AB"[logits.argmax().item()]

    predictions = {lang: predict(items, lang, choose) for lang in ("zh", "en")}
    predictions["always_process"] = [(True, True)] * len(items)
    labels = [expected(row["database_gt"]) for row in cases]
    return {
        "probe": "mix_ecom_A10_route_v1",
        "input_sha256": SHA256,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "snapshot": model_path.name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cpu_threads": torch.get_num_threads(),
        "dtype": str(model.dtype),
        "results": {name: score(items, labels, picks) for name, picks in predictions.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("输出不能覆盖原始标注")
    report = run(args.input, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
