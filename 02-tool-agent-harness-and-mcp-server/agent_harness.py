#!/usr/bin/env python3
"""
Micro-Module 4 (Step 2): Autonomous Tool-Calling Agent with Production Harness
------------------------------------------------------------------------------
Zero external dependencies (Python standard library only).

Unifies Hugh's 3 real systems into 4 callable tools:
  [READ  - Auto]  1. check_cloud_servers  -> Live Tencent Cloud 43.139.10.174 health
  [READ  - Auto]  2. read_agent_memory    -> Project 03 SQLite compacted snapshot & items
  [READ  - Auto]  3. query_finance_kg     -> Project 04 2-hop Knowledge Graph lookup
  [WRITE - Gate]  4. send_wechat_alert    -> PushPlus WeChat push (REQUIRES human [y/N]!)

Production Harness Guardrails:
  - MAX_STEPS = 5          (prevents infinite agent loops)
  - MAX_COST_RMB = 0.05    (hard per-turn budget circuit breaker)
  - Human-in-the-Loop Gate (blocks external write tools until operator types 'y')
"""

import json
import os
import sqlite3
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

MAX_STEPS = 5
MAX_COST_RMB = 0.05
APPROVAL_REQUIRED_TOOLS = {"send_wechat_alert"}


def load_dotenv_fallback() -> None:
    for candidate in (
        BASE_DIR / ".env",
        WORKSPACE_DIR / "project-03-continuous-agent" / ".env",
        WORKSPACE_DIR / "project-02-outbound-engine" / ".env",
    ):
        if candidate.exists():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv_fallback()


# ================= 4 把真实业务工具 =================

def tool_check_cloud_servers() -> dict:
    targets = {
        "project_01_rag": "http://43.139.10.174/",
        "project_02_outbound": "http://43.139.10.174/outbound/api/health",
    }
    report = {}
    for name, url in targets.items():
        started = time.time()
        try:
            with urllib.request.urlopen(url, timeout=8) as resp:
                report[name] = {
                    "url": url,
                    "status": resp.status,
                    "ok": 200 <= resp.status < 300,
                    "latency_sec": round(time.time() - started, 2),
                }
        except Exception as exc:
            report[name] = {"url": url, "status": 0, "ok": False, "error": str(exc)[:100]}
    return report


def tool_read_agent_memory(limit: int = 5) -> dict:
    db_path = WORKSPACE_DIR / "project-03-continuous-agent" / "data" / "memory.db"
    if not db_path.exists():
        return {"error": f"SQLite DB not found at {db_path}"}
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        snap = conn.execute(
            "SELECT id, created_at, savings_pct, snapshot_text FROM memory_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        rows = conn.execute(
            "SELECT item_id, score, title, summary FROM seen_items ORDER BY created_at DESC LIMIT ?",
            (max(1, min(int(limit), 10)),),
        ).fetchall()
        return {
            "latest_snapshot": dict(snap) if snap else None,
            "recent_items": [dict(r) for r in rows],
        }
    finally:
        conn.close()


def tool_query_finance_kg(question: str) -> dict:
    kg_path = WORKSPACE_DIR / "project-04-kg-vs-rag" / "knowledge_graph.json"
    if not kg_path.exists():
        return {"error": f"Knowledge graph not found at {kg_path}"}
    kg = json.loads(kg_path.read_text(encoding="utf-8"))
    matched = {
        node
        for node, aliases in kg["node_aliases"].items()
        if any(a.lower() in question.lower() for a in aliases)
    }
    frontier = set(matched)
    facts = []
    seen = set()
    for _ in range(2):
        next_f = set()
        for e in kg["edges"]:
            key = (e["from"], e["relation"], e["to"])
            if e["from"] in frontier and key not in seen:
                seen.add(key)
                facts.append(f"【{e['from']}】—[{e['relation']}]→ {e['to']}")
                if e["to"] in kg["node_aliases"]:
                    next_f.add(e["to"])
        frontier = next_f
        if not frontier:
            break
    return {"matched_entities": sorted(matched), "facts": facts}


def tool_send_wechat_alert(title: str, content: str) -> dict:
    token = os.environ.get("PUSHPLUS_TOKEN", "").strip()
    if not token:
        return {"sent": False, "error": "Missing PUSHPLUS_TOKEN in .env"}
    payload = {"token": token, "title": title, "content": content, "template": "markdown"}
    req = urllib.request.Request(
        "https://www.pushplus.plus/send",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        return {"sent": body.get("code") == 200, "msg": body.get("msg", "")}
    except Exception as exc:
        return {"sent": False, "error": str(exc)[:120]}


TOOL_DISPATCH = {
    "check_cloud_servers": lambda args: tool_check_cloud_servers(),
    "read_agent_memory": lambda args: tool_read_agent_memory(args.get("limit", 5)),
    "query_finance_kg": lambda args: tool_query_finance_kg(args.get("question", "")),
    "send_wechat_alert": lambda args: tool_send_wechat_alert(args.get("title", "Agent提醒"), args.get("content", "")),
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "check_cloud_servers",
            "description": "实时检查腾讯云 43.139.10.174 上 1 号合规 RAG 和 2 号 B2B 出海引擎的健康状态与响应延迟。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_agent_memory",
            "description": "读取 3 号常驻 Agent 的 SQLite 长期记忆快照和最近记录过的 AI 情报条目。",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "返回最近多少条明细，默认 5"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_finance_kg",
            "description": "查询 4 号券商金融合规与费率知识图谱（支持支付宝渠道例外、两融门槛、休眠户、300万私行与0分红线等跨条款关系）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "要查询的金融业务或合规问题"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_wechat_alert",
            "description": "【高危外部写动作】通过 PushPlus 给老板手机微信推送一条提醒消息。仅在用户明确要求发微信或发现服务宕机时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "微信消息标题"},
                    "content": {"type": "string", "description": "Markdown 格式正文内容"},
                },
                "required": ["title", "content"],
            },
        },
    },
]


# ================= Harness 核心循环 =================

def call_deepseek(messages: list) -> tuple:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY")
    payload = {
        "model": "deepseek-chat",
        "temperature": 0.1,
        "messages": messages,
        "tools": TOOLS_SCHEMA,
    }
    req = urllib.request.Request(
        DEEPSEEK_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    usage = data.get("usage", {})
    cost_rmb = (usage.get("prompt_tokens", 0) * 2.0 + usage.get("completion_tokens", 0) * 3.0) / 1_000_000
    return data["choices"][0], cost_rmb


def run_agent_turn(user_prompt: str) -> None:
    messages = [
        {
            "role": "system",
            "content": (
                "你是蔡佳洪的私人 AI 运维与业务总控 Agent。你可以自主选择并连续调用提供的工具，"
                "严谨基于工具返回事实作答；如果高危写工具被人类审批拒绝，请礼貌确认不再执行。"
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    total_cost = 0.0
    print(f"\n================ AGENT HARNESS START (MAX_STEPS={MAX_STEPS}, BUDGET=¥{MAX_COST_RMB}) ================")

    for step in range(1, MAX_STEPS + 1):
        choice, step_cost = call_deepseek(messages)
        total_cost += step_cost
        finish_reason = choice["finish_reason"]
        msg = choice["message"]
        messages.append(msg)

        print(f"\n[Step {step}/{MAX_STEPS}] finish_reason = {finish_reason} | 累计成本 = ¥{total_cost:.5f}")

        if finish_reason == "stop":
            print("\n✅ 最终回复：")
            print(msg.get("content", ""))
            print(f"================ AGENT DONE ({step} steps, ¥{total_cost:.5f}) ================\n")
            return

        if finish_reason == "tool_calls":
            for tc in msg.get("tool_calls", []):
                fname = tc["function"]["name"]
                fargs = json.loads(tc["function"].get("arguments") or "{}")
                print(f"  🔧 Agent 申请调用工具: {fname}({json.dumps(fargs, ensure_ascii=False)})")

                if fname in APPROVAL_REQUIRED_TOOLS:
                    print("  ⚠️  [HARNESS 安全拦截] 检测到外部写动作，已暂停等待老板人工审批！")
                    ans = input("  👉 允许放行执行吗？输入 y 放行，其他键拒绝 [y/N]: ").strip().lower()
                    if ans != "y":
                        tool_result = {"approved": False, "status": "BLOCKED_BY_HUMAN_APPROVAL_GATE"}
                        print("  🛑 [HARNESS] 已拦截！向大模型返回 BLOCKED_BY_HUMAN_APPROVAL_GATE")
                    else:
                        print("  ✅ [HARNESS] 老板已批准，放行执行...")
                        tool_result = TOOL_DISPATCH[fname](fargs)
                else:
                    print("  🟢 [HARNESS] 只读工具，自动放行执行...")
                    tool_result = TOOL_DISPATCH[fname](fargs)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

        if total_cost >= MAX_COST_RMB:
            print(f"\n🛑 [HARNESS 预算熔断] 累计成本 ¥{total_cost:.5f} 已达上限，强制终止防烧钱！")
            return

    print(f"\n🛑 [HARNESS 步数熔断] 已达最大步数 {MAX_STEPS}，强制停止防死循环！")


if __name__ == "__main__":
    print("🤖 蔡佳洪 4 工具总控 Agent 已就绪（输入 quit 退出）")
    print("💡 推荐先试这句多工具指令：帮我查一下腾讯云两个网站活没活着，再查知识图谱里支付宝350万户能不能自动降佣，最后把结论发微信给我")
    while True:
        try:
            q = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("quit", "exit", "q"):
            break
        run_agent_turn(q)
