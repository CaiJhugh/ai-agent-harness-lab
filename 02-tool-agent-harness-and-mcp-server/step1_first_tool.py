#!/usr/bin/env python3
"""
Micro-Module 4 (Step 1): Demystifying LLM Tool Calling with 1 Real Tool
-----------------------------------------------------------------------
Zero external dependencies (Python standard library only).
Shows the exact 2-round handshake between `deepseek-chat` and Python:
  Round 1: LLM outputs a JSON "work order" (`tool_calls`) — it NEVER runs code itself!
  Local:   Python executes `check_cloud_servers()` against Hugh's live Tencent Cloud.
  Round 2: Python hands the tool output back (`role: "tool"`) -> LLM writes final answer.
"""

import json
import os
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"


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


# 1. 真正干活的本地 Python 函数（工具本体）
def check_cloud_servers() -> dict:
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


# 2. 递给大模型看的“工具菜单”（告诉它有哪些按钮可以按）
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "check_cloud_servers",
            "description": "实时检查腾讯云 43.139.10.174 上 1 号合规 RAG 和 2 号 B2B 出海引擎的在线健康状态与延迟。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
]


def call_deepseek(messages: list) -> dict:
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
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    messages = [
        {"role": "system", "content": "你是蔡佳洪的云端运维助理，需要查实时状态时请调用提供的工具，不要瞎猜。"},
        {"role": "user", "content": "帮我检查一下我腾讯云上 1 号和 2 号网站现在活没活着？"},
    ]

    print("\n================ 第 1 轮：把问题 + 工具菜单发给 DeepSeek ================")
    resp1 = call_deepseek(messages)
    choice1 = resp1["choices"][0]
    msg1 = choice1["message"]
    print("finish_reason :", choice1["finish_reason"])
    print("大模型吐出的原始 tool_calls 工单：")
    print(json.dumps(msg1.get("tool_calls", []), ensure_ascii=False, indent=2))

    # 把大模型这一轮的“要调工具”消息记进对话历史
    messages.append(msg1)

    if msg1.get("tool_calls"):
        tc = msg1["tool_calls"][0]
        func_name = tc["function"]["name"]
        print(f"\n================ 本地执行：Python 替大模型按下 [{func_name}] 按钮 ================")
        tool_output = check_cloud_servers()
        print(json.dumps(tool_output, ensure_ascii=False, indent=2))

        # 把工具跑出来的真结果贴上 tool_call_id，递回给大模型
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(tool_output, ensure_ascii=False),
            }
        )

        print("\n================ 第 2 轮：把工具真结果交回 DeepSeek 汇总回答 ================")
        resp2 = call_deepseek(messages)
        choice2 = resp2["choices"][0]
        print("finish_reason :", choice2["finish_reason"])
        print("最终回复：\n" + choice2["message"]["content"])
