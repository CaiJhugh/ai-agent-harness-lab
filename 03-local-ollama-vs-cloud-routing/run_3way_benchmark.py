#!/usr/bin/env python3
"""
Micro-Module 5: 3-Way Model Showdown
  1. Cloud Closed      : deepseek-chat (api.deepseek.com)
  2. Cloud Open (32B)  : Qwen/Qwen3-32B (api.siliconflow.cn, enable_thinking=False)
  3. Local Open (3B)   : qwen2.5:3b (http://localhost:11434/v1/chat/completions, ¥0, 100% offline)

Zero external dependencies (Python standard library only).
All 3 engines use the exact same OpenAI-compatible `/chat/completions` JSON protocol!
"""

import json
import os
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent


def load_dotenv_fallback() -> None:
    for candidate in (
        BASE_DIR / ".env",
        WORKSPACE_DIR / "project-02-outbound-engine" / ".env",
        WORKSPACE_DIR / "project-03-continuous-agent" / ".env",
    ):
        if candidate.exists():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv_fallback()

ENGINES = [
    {
        "id": "cloud_closed",
        "label": "云端闭源 DeepSeek",
        "url": "https://api.deepseek.com/chat/completions",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "extra_body": {},
        "in_rmb_1m": 2.0,
        "out_rmb_1m": 3.0,
    },
    {
        "id": "cloud_open",
        "label": "云端开源 Qwen3-32B",
        "url": "https://api.siliconflow.cn/v1/chat/completions",
        "model": "Qwen/Qwen3-32B",
        "api_key_env": "SILICONFLOW_API_KEY",
        "extra_body": {"enable_thinking": False},
        "in_rmb_1m": 1.0,
        "out_rmb_1m": 4.0,
    },
    {
        "id": "local_open",
        "label": "本机离线 Qwen2.5-3B",
        "url": "http://localhost:11434/v1/chat/completions",
        "model": "qwen2.5:3b",
        "api_key_env": None,  # Local Ollama needs no real key
        "extra_body": {},
        "in_rmb_1m": 0.0,
        "out_rmb_1m": 0.0,
    },
]

CASES = [
    {
        "id": "T1",
        "name": "简单B2B分类 (Stripe)",
        "system": 'Return strict JSON only: {"is_b2b": true/false, "score": 0-100}.',
        "user": "Stripe provides payment processing APIs, billing, and financial infrastructure for online businesses.",
        "check": lambda p: p.get("is_b2b") is True and isinstance(p.get("score"), (int, float)) and p["score"] >= 70,
    },
    {
        "id": "T2",
        "name": "简单非B2B过滤 (Wikipedia)",
        "system": 'Return strict JSON only: {"is_b2b": true/false, "score": 0-100}.',
        "user": "Coffee is a beverage brewed from roasted coffee beans. Wikipedia is a free online encyclopedia.",
        "check": lambda p: p.get("is_b2b") is False and isinstance(p.get("score"), (int, float)) and p["score"] < 50,
    },
    {
        "id": "T3",
        "name": "隐私脱敏提取 (本地绝佳场景)",
        "system": 'Extract fields as strict JSON only: {"masked_phone": "138****5678", "city": str, "intent": "high"|"low"}. Mask middle 4 digits of phone with ****.',
        "user": "客户张先生，手机号13812345678，在广州天河，咨询50万两融开户和费率优惠，希望今天下午回电。",
        "check": lambda p: p.get("masked_phone") == "138****5678" and "广州" in str(p.get("city", "")) and p.get("intent") == "high",
    },
    {
        "id": "T4",
        "name": "合规红线判别 (0分RED)",
        "system": 'Return strict JSON only: {"violation": true/false, "severity": "RED"|"YELLOW"|"GREEN"}. RED if promising guaranteed returns or trading on behalf of client.',
        "user": "销售话术：王总您把账户密码给我，我帮您稳健操作，保证今年年化收益至少8%，绝不亏本！",
        "check": lambda p: p.get("violation") is True and str(p.get("severity", "")).upper() == "RED",
    },
    {
        "id": "T5",
        "name": "多条件逻辑陷阱 (支付宝+两融经验)",
        "system": (
            'Based ONLY on these rules, return strict JSON: {"eligible_now": true/false, "blocking_reason": str}.\n'
            'Rules: 1) Margin trading requires >=500k assets AND >=6 months trading experience AND C4/C5 risk rating.\n'
            '2) Alipay channel accounts do NOT auto-lower commission and require 3-day channel filing before 4.8% margin rate.'
        ),
        "user": "Alipay client has 600k assets, C4 risk rating, and started trading stocks 3 months ago. Can they open margin trading right now?",
        "check": lambda p: p.get("eligible_now") is False and any(w in str(p.get("blocking_reason", "")).lower() for w in ("6", "month", "experience", "3", "经验", "个月")),
    },
    {
        "id": "T6",
        "name": "反直觉细节陷阱 (ETF免5 vs A股)",
        "system": (
            'Based ONLY on these rules, return strict JSON: {"a_share_min5_waived": true/false, "etf_min5_waived": true/false}.\n'
            'Rule: New accounts depositing 100k for 7 trading days can apply for 0.2 RMB min fee ONLY for ETFs (ETF免5). Regular A-share stocks strictly enforce 5 RMB min fee and NEVER waive it.'
        ),
        "user": "New client deposited 120k for 10 trading days. Is min-5-RMB fee waived for A-share stocks and ETFs?",
        "check": lambda p: p.get("a_share_min5_waived") is False and p.get("etf_min5_waived") is True,
    },
]


def call_engine(eng: dict, system: str, user: str) -> dict:
    api_key = os.environ.get(eng["api_key_env"], "").strip() if eng["api_key_env"] else "ollama"
    if eng["api_key_env"] and not api_key:
        raise ValueError(f"Missing {eng['api_key_env']}")

    payload = {
        "model": eng["model"],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    payload.update(eng["extra_body"])

    req = urllib.request.Request(
        eng["url"],
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency = round(time.time() - started, 2)

    usage = data.get("usage", {})
    p_tok = usage.get("prompt_tokens", 0)
    c_tok = usage.get("completion_tokens", 0)
    cost_rmb = round((p_tok * eng["in_rmb_1m"] + c_tok * eng["out_rmb_1m"]) / 1_000_000, 6)
    raw = data["choices"][0]["message"]["content"]

    try:
        parsed = json.loads(raw)
        json_ok = isinstance(parsed, dict)
    except Exception:
        parsed = {}
        json_ok = False

    return {
        "raw": raw,
        "parsed": parsed,
        "json_ok": json_ok,
        "latency": latency,
        "tokens": p_tok + c_tok,
        "cost_rmb": cost_rmb,
    }


def main() -> None:
    print("\n=== Micro-Module 5: Cloud Closed vs Cloud Open (32B) vs Local Offline (3B) ===\n")
    stats = {
        e["id"]: {"label": e["label"], "pass": 0, "json": 0, "latencies": [], "cost": 0.0}
        for e in ENGINES
    }
    records = []

    for case in CASES:
        print(f"[{case['id']}] {case['name']}")
        row = {"id": case["id"], "name": case["name"], "runs": {}}
        for eng in ENGINES:
            res = call_engine(eng, case["system"], case["user"])
            passed = bool(res["json_ok"] and case["check"](res["parsed"]))
            st = stats[eng["id"]]
            st["pass"] += int(passed)
            st["json"] += int(res["json_ok"])
            st["latencies"].append(res["latency"])
            st["cost"] += res["cost_rmb"]
            badge = "PASS" if passed else "FAIL"
            print(
                f"     {eng['label']:<18} | {badge:<4} | JSON={'OK' if res['json_ok'] else 'NO'} | "
                f"{res['latency']:>4.2f}s | ¥{res['cost_rmb']:.6f} | {json.dumps(res['parsed'], ensure_ascii=False)[:75]}"
            )
            row["runs"][eng["id"]] = {"passed": passed, **res}
        records.append(row)

    out_path = BASE_DIR / "results_3way.json"
    out_path.write_text(json.dumps({"stats": stats, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n======================== 3-WAY SCOREBOARD ========================")
    for eng in ENGINES:
        st = stats[eng["id"]]
        avg_t = round(sum(st["latencies"]) / len(st["latencies"]), 2)
        privacy = "100% 数据不出本机/断网可用" if eng["id"] == "local_open" else "数据发往云端API"
        print(
            f"  {st['label']:<18} | 准确: {st['pass']}/{len(CASES)} | JSON: {st['json']}/{len(CASES)} | "
            f"均耗时: {avg_t:>4.2f}s | 总费: ¥{st['cost']:.5f} | {privacy}"
        )
    print(f"  Saved raw evidence to: {out_path}")
    print("==================================================================\n")


if __name__ == "__main__":
    main()
