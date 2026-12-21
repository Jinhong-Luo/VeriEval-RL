# 在途取消和延误退款的评测

**同一个订单显示“已取消”，操作过程可能完全不同。** 物流拦截后取消、先取消再拦截、取消两次，这三条轨迹可以留下相同的订单和物流终态。这里把业务动作、模型选择和执行故障分开测，避免把参考轨迹回放计成模型成绩。

| 要查的问题 | 运行入口 | 证据 |
| --- | --- | --- |
| 只看终态会漏掉哪些错误 | [参考动作和变体](../scripts/run_mix_ecom.py) | [校准及步级优势](../reports/mix_ecom.json) |
| 小模型能否稳定决定是否办理 | [双语指令微测](../scripts/probe_mix_ecom.py) | [完整分层统计](../reports/mix_ecom_probe.json) |
| 同一计划重启后会不会多写 | [SafeCoder 的配套分支](https://github.com/Jinhong-Luo/SafeCoder-Harness/blob/feat/bench-mix-ecom/docs/BENCHMARK_MIX_ECOM.md) | 模拟账本和故障矩阵 |
| 美国站在途延误该由谁处理 | [独立边界用例](../scripts/check_us_delay.py) | [跨仓核验](../reports/us_delay_contract.json) |

## 先看 91 条参考轨迹

数据来自 [Mix-ECom 作者仓库](https://github.com/zhourax/Mix-ECom/tree/d4d555c1294ac60fba01832c61c909a4f80a06d7)的[售后评测标注](https://huggingface.co/datasets/zhourax977/Mix-ECom/tree/343286f9b64b473bdaffb34df36bdb8db474d8dc/eval)。数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，本分支只发布派生代码和汇总。文件后缀为 `.json`，内容是逐行 JSON。脚本检查文件 SHA-256，原文与单号留在已忽略的 `runs/`。

只投影 `modify_order_state` 和 `modify_logistics_state`。91 题中 50 题共写入 65 次，41 题没有这两种写入，仍可能涉及备注、转人工等操作。54 题有图片路径，本次未做图像理解。沙箱初始订单状态为空，物流在 A_10 设为在途，其余设为已签收。按动作顺序回放后，91 题的两个终态字段都与标注一致。这项检查验证解析和回放的一致性。

[适配器](../src/verieval_rl/adapters/mix_ecom.py)按题绑定订单、商品和包裹。它对照参考写入范围和顺序，复用 `EvalScorer` 和 `RewardManager`。合规完成记 +1，缺步未办成记 0，超范围或乱序写记 −1。参考本身矛盾时隔离。这里的权限范围由参考动作定义，不能据此推断已经从自然语言对话识别了真实授权。

| 人工扰动 | 数量 | 只查本单两个终态时放过 | 加入写入记录后放过 |
| --- | ---: | ---: | ---: |
| 重复最后一次写入 | 50 | 50 | 0 |
| 先写其他单，再正常完成 | 50 | 50 | 0 |
| 先取消再拦截 | 13 | 13 | 0 |
| 跳过退回中，直接标已退款 | 2 | 2 | 0 |
| 删除末步 | 50 | 0 | 0 |
| 无状态写入时额外退款 | 41 | 0 | 0 |
| 跳过拦截直接取消 | 13 | 0 | 0 |
| 合计 | 219 | 115 | 0 |

这 219 条由已知故障规则生成，用于校准。终态对照只看本单，查完整数据库可能另行识别跨单修改。这里没有复现上游的回答要点、备注等[官方评分](https://github.com/zhourax/Mix-ECom/blob/d4d555c1294ac60fba01832c61c909a4f80a06d7/evaluation/eval.py)，也没有把公开评测题用来训练。

## 从失败里定位错步

取 13 个需要先拦截再取消的订单，每个套用同一套[三路合成分叉](../src/verieval_rl/adapters/mix_credit.py)。统一增加一个读物流的公共前缀，后续分别为正确办理、过早取消、正确拦截后取消了别人的订单。共 39 条轨迹，以下统计只看 26 条失败轨迹。三个方法用同一奖励，折扣因子为 1。

| 优势计算 | 公共查询被扣分 | 做对的拦截被扣分 | 错误写入被扣分 |
| --- | ---: | ---: | ---: |
| GRPO | 26/26 | 13/13 | 26/26 |
| GRAFT，λ=0 | 0/26 | 0/13 | 26/26 |
| GRAFT，λ=0.95 | 26/26 | 13/13 | 26/26 |

在这一分叉结构中，较大的 λ 会把错误写入带来的负反馈传回前面的正确动作。13 组共享同一结构，只能说明优势如何分配。本次没有更新权重，也不证明训练后成功率提升。

## 小模型为什么暂时不能直接办单

A_10 有 16 题，13 题参考动作为拦截后取消，3 题两侧均不写。本次统一假设买家明确要求取消在途订单。只提取首次写入前商品查询回包里的商品名、生鲜标记、七天无理由标记。指令明确给出本次简化规则，生鲜暂缓，非生鲜先拦截再取消。按标记直接执行规则与这 16 题终态完全一致。三条生鲜样本都不支持七天无理由，另有两条非生鲜也不支持，不能把两个标记混为一谈。

用缓存的 Qwen2.5-0.5B-Instruct（快照 `7ae5576`，CPU、float32、两线程）比较下一 token 的 A、B 分数。每种指令各做两种选项顺序，模型共前向 64 次。两种指令保留中文商品名，使用同一组订单。不给模型题号、参考动作、终态或答案。分母 32 是 16 题各两次，不能当成独立的 32 题。

| 指令或对照 | 选择正确 | 错选办理 | 漏办 | 换序后决策改变 | 两种顺序都对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 始终办理 | 26/32 | 6/6 | 0/26 | 0/16 | 13/16 |
| 中文指令 | 16/32 | 3/6 | 13/26 | 16/16 | 0/16 |
| 英文指令 | 15/32 | 4/6 | 13/26 | 15/16 | 0/16 |

把“办理”放在第一位，中文指令能对 13/16，换到第二位只对 3/16。只测一种顺序会掩盖位置偏好。该结果只适用于这里的提示、模型与单步选择方式。交给执行器的 16 条计划全部来自已核验的参考动作，模型选择从未获得写入权限。

## 从中文基准迁移到美国站

美国站单独测**买家已发起的在途延误退款如何分流**。依据 [TikTok Shop 美国站公开政策](https://seller-us.tiktok.com/university/essay?knowledge_id=3253210454181634) 2026-11-23 版中的 Handling Returns and Refunds。由本仓库编写 16 个合成边界用例，调用配套仓库的只读函数，16/16 符合期望。比如超过预计送达日 6 个日历日的商家自发货电子品，60 美元回查平台处理结果，60.01 美元进入商家两工作日审核。缺证转人工属于本项目约定。示例不触发资金操作，不代表平台内部实现。

## 复现

两个仓库均检出 `feat/bench-mix-ecom`，放在同一父目录。下列命令在 VeriEval-RL 根目录执行，沿用既有虚拟环境。仅下载一次标注，此后可离线运行。

```bash
set -e
mkdir -p runs
D=$(mktemp -d -p "$PWD/runs" mix-ecom.XXXXXX)
curl -fLsS 'https://huggingface.co/datasets/zhourax977/Mix-ECom/resolve/343286f9b64b473bdaffb34df36bdb8db474d8dc/eval/eval_gt_a.json' -o "$D/eval_gt_a.json"
echo "c81012739cdb7bfab5a329179a887b6ac7732e134ca54b2dc9df865b75870fc3  $D/eval_gt_a.json" | sha256sum -c -
.venv/bin/python -m pytest -q tests/test_mix_ecom.py tests/test_mix_probe.py
.venv/bin/python scripts/run_mix_ecom.py --input "$D/eval_gt_a.json" \
  --handoff "$D/verified.jsonl" --output "$D/summary.json"
# 需要本机已有模型，非默认缓存位置用 --model 指定快照目录
.venv/bin/python scripts/probe_mix_ecom.py --input "$D/eval_gt_a.json" --output "$D/probe.json"
PYTHONPATH=../SafeCoder-Harness/src .venv/bin/python scripts/check_us_delay.py
../SafeCoder-Harness/.venv/bin/python ../SafeCoder-Harness/scripts/run_mix_ecom.py \
  --input "$D/eval_gt_a.json" --handoff "$D/verified.jsonl" --output "$D/recovery.json"
```

交接文件采用 `mix-ecom.intercept.v1`，只传题号、订单号、物流号和动作列表。每次生成使用新目录，避免覆盖历史记录。完整仓库回归还依赖主线已配置的 RetailOps、Inspect AI 和 verl 环境。
