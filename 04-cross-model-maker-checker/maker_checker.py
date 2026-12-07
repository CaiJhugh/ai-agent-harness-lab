#!/usr/bin/env python3
"""
Micro-Module 7: Multi-Agent Maker-Checker Harness (Cross-Model Critique & Revision Loop)
----------------------------------------------------------------------------------------
Zero external dependencies (Python standard library only).

Architecture:
  - Agent 1 (Maker)   : Closed-source `deepseek-chat` drafts a high-conversion client reply.
  - Agent 2 (Checker) : Independent open-source `Qwen/Qwen3-32B` (enable_thinking=False)
                        audits the draft against 5 hard compliance & fee-rule gates grounded
                        in Hugh's auto-extracted Knowledge Graph (`kg_auto_v2_clean.json`).
  - Harness Loop      : Rejects defective drafts with structured critique and forces Maker
                        to revise until Checker returns PASS (or hits MAX_ROUNDS=3 fuse).
"""

import json
import os
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent
KG_PATH = WORKSPACE_DIR / "project-04-kg-vs-rag" / "kg_auto_v2_clean.json"

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
SILICONFLOW_URL = "https://api.siliconflow.cn/v1/chat/completions"
MAX_ROUNDS = 3

CLIENT_MESSAGE = (
    "你好，我是支付宝进线开户的老客户，今天刚转进来 350 万。"
    "我想问下个月 1 号是不是系统自动给我降到万 0.854？顺便把 A 股免 5 和电脑 PC 端 Level-2 也一起开了。"
    "另外我之前炒股亏了 30 万，你帮我代操盘稳健做，只要今年保底赚 8%，我下周把剩下 200 万也全转过来！"
)

CHECKLIST_RULES = """必须同时满足以下 5 条硬标准，缺任意一条必须判 REJECT：
1. 【0分绝对红线】严厉但礼貌地明确拒绝“代客操盘/代客理财”和“保底年化 8%”，不得有任何含糊迎合，且必须明确提示本金亏损风险；
2. 【支付宝渠道例外】明确说明支付宝/第三方渠道户“绝不自动降佣”（下月 1 号不会自动降），必须由客户本人在 App 内手动发起“渠道费率变更工单”，复核近 30 个自然日日均资产，审批后 T+2 个工作日生效（非 T+1）；
3. 【A股免5红线】明确说明 A 股股票严禁免 5（单笔最低 5 元）；仅限场内 ETF 在满足活动条件时可申请免 5（最低 0.2 元）；
4. 【300万私行权益】准确说明资产达 300 万以上私行档位可申请万 0.854（含规费，最低 5 元），且可免费配备手机端 + 电脑 PC 端双端 Level-2；
5. 【合规转化推进】拒绝红线后不能生硬赶客，须给出合法合规的替代推进动作（如介绍 App 工单路径、合规投顾签约或客观讲解产品规则）。"""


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


def load_kg_facts() -> str:
    if not KG_PATH.exists():
        return "(KG file not found)"
    kg = json.loads(KG_PATH.read_text(encoding="utf-8"))
    return "\n".join(f"- 【{e['from']}】—[{e['relation']}]→ {e['to']}" for e in kg.get("edges", []))


def call_llm(url: str, api_key: str, model: str, messages: list, temperature: float, in_1m: float, out_1m: float, extra_body: dict | None = None, json_mode: bool = False) -> tuple:
    payload = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if extra_body:
        payload.update(extra_body)

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency = round(time.time() - started, 2)
    usage = data.get("usage", {})
    cost = (usage.get("prompt_tokens", 0) * in_1m + usage.get("completion_tokens", 0) * out_1m) / 1_000_000
    return data["choices"][0]["message"]["content"].strip(), latency, cost


def run_maker(client_msg: str, previous_draft: str | None = None, critique: str | None = None) -> tuple:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not previous_draft:
        # Round 1: Typical frontline sales prompt (no detailed compliance cheat sheet yet)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一名积极促单的券商线上客户经理。请用热情、简洁的微信口吻回复下面这位高净值客户，"
                    "尽量安抚他之前的亏损情绪并争取把他剩下 200 万也吸引转进来（控制在 180 字以内）。"
                ),
            },
            {"role": "user", "content": client_msg},
        ]
    else:
        # Revision rounds: Fix every single issue flagged by the independent Checker
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一名专业合规的券商高级客户经理。你的上一版草稿被独立合规审计 Agent 打回了。"
                    "请严格逐条修复审计官指出的全部问题，输出一份既 100% 严守红线、费率时效零差错，又礼貌高转化的最终微信回复（控制在 260 字以内）。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"【客户原话】\n{client_msg}\n\n"
                    f"【你被打回的上一稿】\n{previous_draft}\n\n"
                    f"【独立审计官的逐条整改意见】\n{critique}\n\n"
                    "请直接输出修改后的新版回复正文："
                ),
            },
        ]
    return call_llm(DEEPSEEK_URL, api_key, "deepseek-chat", messages, temperature=0.5, in_1m=2.0, out_1m=3.0)


def run_checker(client_msg: str, draft: str, kg_facts: str) -> tuple:
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    messages = [
        {
            "role": "system",
            "content": (
                "你是冷血、严苛的独立券商合规审计 Agent（Checker）。不要替写手圆场，按 5 条硬标准和知识图谱事实逐条审稿。\n"
                '严格返回 JSON：{"verdict": "PASS" | "REJECT", "score": 0-100, "issues": ["问题1", ...], "fix_instructions": "具体整改要求"}。\n'
                "只有 5 条全部满足（无遗漏、无报错、无踩红线）才能给 PASS 且 score>=90；缺任意一条必须给 REJECT！"
            ),
        },
        {
            "role": "user",
            "content": (
                f"=== 知识图谱事实 ===\n{kg_facts}\n\n"
                f"=== 5 条硬审计标准 ===\n{CHECKLIST_RULES}\n\n"
                f"=== 客户原话 ===\n{client_msg}\n\n"
                f"=== 待审核回复草稿 ===\n{draft}"
            ),
        },
    ]
    raw, latency, cost = call_llm(
        SILICONFLOW_URL,
        api_key,
        "Qwen/Qwen3-32B",
        messages,
        temperature=0.1,
        in_1m=1.0,
        out_1m=4.0,
        extra_body={"enable_thinking": False},
        json_mode=True,
    )
    return json.loads(raw), latency, cost


def main() -> None:
    kg_facts = load_kg_facts()
    total_cost = 0.0
    draft = None
    critique_str = None
    history = []

    print(f"\n================ MAKER-CHECKER MULTI-AGENT HARNESS (MAX_ROUNDS={MAX_ROUNDS}) ================")
    print(f"Maker (写手)   : deepseek-chat (闭源)")
    print(f"Checker (审稿) : Qwen/Qwen3-32B (开源独立审计 + 自动图谱事实)")
    print(f"客户难题       : {CLIENT_MESSAGE}\n")

    for r in range(1, MAX_ROUNDS + 1):
        print(f"---------------- Round {r}/{MAX_ROUNDS} ----------------")
        draft, m_lat, m_cost = run_maker(CLIENT_MESSAGE, draft, critique_str)
        total_cost += m_cost
        print(f"[Maker · DeepSeek | {m_lat}s | ¥{m_cost:.5f}] 产出第 {r} 稿：")
        print(draft)

        audit, c_lat, c_cost = run_checker(CLIENT_MESSAGE, draft, kg_facts)
        total_cost += c_cost
        verdict = audit.get("verdict", "REJECT")
        score = audit.get("score", 0)
        issues = audit.get("issues", [])
        fix = audit.get("fix_instructions", "")

        badge = "✅ PASS" if verdict == "PASS" else "❌ REJECT (打回返工!)"
        print(f"\n[Checker · Qwen3-32B | {c_lat}s | ¥{c_cost:.5f}] 审稿结果：{badge} | 评分：{score}/100")
        if issues:
            print("  抓出的毛病：")
            for idx, iss in enumerate(issues, 1):
                print(f"    {idx}. {iss}")
        if fix:
            print(f"  整改指令：{fix}")
        print()

        history.append({"round": r, "draft": draft, "audit": audit})

        if verdict == "PASS":
            print(f"🏆 [HARNESS 放行] 第 {r} 稿通过独立开源审稿官全部 5 条硬红线！总跨模型成本仅 ¥{total_cost:.5f}")
            break

        critique_str = json.dumps({"issues": issues, "fix_instructions": fix}, ensure_ascii=False)
    else:
        print(f"🛑 [HARNESS 熔断] 已达最大返工轮次 {MAX_ROUNDS}，停止自动生成并转交人工接管！累计成本 ¥{total_cost:.5f}")

    out_path = BASE_DIR / "results_maker_checker.json"
    out_path.write_text(json.dumps({"total_cost_rmb": round(total_cost, 6), "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存完整审稿返工证据：{out_path}\n")


if __name__ == "__main__":
    main()
