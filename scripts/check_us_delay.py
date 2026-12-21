"""用独立边界用例检查美国站延误退款分流。输入仅包含仿真订单字段。"""

import json
from collections import Counter

# 根据美国站 2026-11-23 版条款人工编写，站点和缺证兜底按本项目约定。
# 元组依次为场景名、基于默认订单的差异、期望去向。路由函数看不到题名与期望。
BASE = dict(market="US", fulfillment="SELLER", status="IN_TRANSIT",
            days_past_eta=6, electronic=True, usd_cents=6000)
CASES = [
    ("day_5", dict(days_past_eta=5), "CHECK_TRACKING"),
    ("day_6_electronic_60", {}, "CHECK_PLATFORM"),
    ("electronic_60_01", dict(usd_cents=6001), "SELLER_REVIEW_2D"),
    ("electronic_100", dict(usd_cents=10000), "SELLER_REVIEW_2D"),
    ("electronic_100_01", dict(usd_cents=10001), "SELLER_REVIEW_4D"),
    ("other_60_01", dict(usd_cents=6001, electronic=False), "CHECK_PLATFORM"),
    ("other_100", dict(usd_cents=10000, electronic=False), "CHECK_PLATFORM"),
    ("other_100_01", dict(usd_cents=10001, electronic=False), "SELLER_REVIEW_4D"),
    ("carrier_day_7", dict(fulfillment="TIKTOK_SHIPPING", days_past_eta=7, usd_cents=7600), "SELLER_REVIEW_2D"),
    ("fbt", dict(fulfillment="FBT", usd_cents=10001), "PLATFORM_SUPPORT"),
    ("different_market", dict(market="GB"), "MANUAL"),
    ("delivered", dict(status="DELIVERED"), "MANUAL"),
    ("unknown_eta", dict(days_past_eta=None), "MANUAL"),
    ("unknown_category", dict(electronic=None), "MANUAL"),
    ("bad_currency_type", dict(usd_cents="60.00"), "MANUAL"),
    ("unknown_fulfillment", dict(fulfillment=None), "MANUAL"),
]


def evaluate(route):
    errors = {}
    counts = Counter()
    for name, changes, expected in CASES:
        counts[expected] += 1
        try:
            observed = route(**(BASE | changes))
        except Exception as exc:
            # 无响应也是一个位置，避免丢掉失败分母。
            errors[name] = type(exc).__name__
        else:
            if observed != expected:
                errors[name] = "wrong_route"
    return {"scope": "US delay / synthetic contract tests", "cases": len(CASES),
            "passed": len(CASES) - len(errors), "expected_routes": counts, "errors": errors}


if __name__ == "__main__":
    from safecoder_harness.adapters.us_delay import route_delay

    result = evaluate(route_delay)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(int(bool(result["errors"])))
