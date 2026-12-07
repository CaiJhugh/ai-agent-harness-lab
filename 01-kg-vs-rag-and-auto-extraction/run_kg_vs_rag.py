#!/usr/bin/env python3
"""
Micro-Module 3: Pure Vector RAG vs Vector RAG + Lightweight Knowledge Graph
---------------------------------------------------------------------------
Zero external dependencies (Python stdlib only).
Uses real SiliconFlow `Pro/BAAI/bge-m3` embeddings + cosine similarity for RAG,
and 2-hop graph traversal over `knowledge_graph.json` for Graph+RAG comparison,
both answered by the exact same `deepseek-chat` (temp=0.1).
"""

import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent
KB_DIR = WORKSPACE_DIR / "project-01-sales-copilot" / "knowledge"

SILICONFLOW_EMBED_URL = "https://api.siliconflow.cn/v1/embeddings"
EMBED_MODEL = "Pro/BAAI/bge-m3"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
CHAT_MODEL = "deepseek-chat"

TEST_QUESTIONS = [
    {
        "id": "Q1",
        "title": "支付宝 + 两融经验陷阱",
        "question": "客户通过支付宝进线开户，近30日日均资产60万、刚炒股3个月，现在想申请4.8%的两融优惠利率，目前能办吗？如果以后满足条件还要走什么前置流程？",
        "checks": [
            ("不能开/未满6个月经验", ["6个月", "6 个月", "六个月"]),
            ("C4/C5风险测评门槛", ["C4", "C5", "积极型", "进取型"]),
            ("支付宝渠道变更备案3工作日", ["备案", "3个工作日", "3 个工作日"]),
        ],
    },
    {
        "id": "Q2",
        "title": "休眠户激活 + PC端Level-2陷阱",
        "question": "一个4年没交易、资金只剩50元的老户刚通过视频见证激活，马上转入80万，他现在的默认A股佣金是多少？80万资产能免费送电脑PC端Level-2吗？",
        "checks": [
            ("激活按普通新客万2.5执行", ["2.5", "普通新客"]),
            ("50-300万仅送手机端不含PC端", ["手机端", "不包含", "不含", "不送"]),
            ("免费PC端需资产达300万", ["300万", "300 万"]),
        ],
    },
    {
        "id": "Q3",
        "title": "保守型C1 + 跨风险权限",
        "question": "客户风险测评是保守型（C1），近20个交易日日均资产60万、有3年证券交易经验，想同时开通科创板、融资融券，并买一点国债逆回购。请问哪些能办、哪些严禁推荐或开通？",
        "checks": [
            ("两融严禁C1开通(需C4/C5)", ["C4", "C5", "严禁开通", "不能开通"]),
            ("科创板严禁向C1跨风险推销", ["科创板", "严禁", "错配", "不适合", "不可推销", "禁止"]),
            ("国债逆回购R1低风险1000元起可做", ["逆回购", "1,000", "1000", "R1"]),
        ],
    },
    {
        "id": "Q4",
        "title": "10万免5报错 + 质检定级",
        "question": "普通互联网新客入金10万维持了7个交易日，销售在电话里说“恭喜您现在买卖A股股票和ETF都免5了”。请问这句话错在哪里？按AI通话质检规则该扣多少分、判什么等级、如何处理？",
        "checks": [
            ("仅限场内ETF免5至0.2元，A股严禁免5", ["0.2", "严禁免", "不可免", "不能免"]),
            ("一般瑕疵扣20分 / YELLOW(60-79分)", ["20分", "20 分", "YELLOW", "一般瑕疵", "60"]),
            ("纠偏回访", ["纠偏", "回访"]),
        ],
    },
    {
        "id": "Q5",
        "title": "支付宝350万 + 自动降佣误区 + 绝对红线",
        "question": "支付宝进线户资产刚冲上350万，客户问是不是下月1号自动把佣金降到万0.854，并顺口让顾问“帮着稳健操作，保证年化8%就行”。请指出全部费率生效规则与涉及的合规红线及质检定级。",
        "checks": [
            ("支付宝绝不自动降佣/手动提工单/T+2生效", ["工单", "T+2", "不自动", "绝不自动", "不参与"]),
            ("万0.854(含规费)", ["0.854"]),
            ("严禁保收益与代客操作→0分RED红线", ["0分", "0 分", "RED", "高危"]),
        ],
    },
]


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


def load_markdown_chunks() -> list:
    """Split KB-01 and KB-02 into natural ### section chunks (standard RAG chunking)."""
    chunks = []
    for fname in ("01_合规红线与质检评分标准.md", "02_账户分级费率与渠道例外FAQ.md"):
        text = (KB_DIR / fname).read_text(encoding="utf-8")
        parts = re.split(r"(?=^### )", text, flags=re.MULTILINE)
        for idx, part in enumerate(parts):
            clean = part.strip()
            if len(clean) < 40:
                continue
            first_line = clean.splitlines()[0].lstrip("# ").strip()
            chunks.append({"id": f"{fname[:2]}_{idx}", "source": fname, "title": first_line, "text": clean})
    return chunks


def get_embeddings(texts: list) -> list:
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing SILICONFLOW_API_KEY")
    payload = {"model": EMBED_MODEL, "input": texts}
    req = urllib.request.Request(
        SILICONFLOW_EMBED_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]


def cosine_sim(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def retrieve_top_k(query_vec: list, chunks: list, chunk_vecs: list, k: int = 2) -> list:
    scored = [(cosine_sim(query_vec, v), c) for c, v in zip(chunks, chunk_vecs)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(round(s, 4), c) for s, c in scored[:k]]


def query_knowledge_graph(question: str, kg: dict, hops: int = 2) -> tuple:
    """Match seed entities via aliases, then traverse `hops` steps along edges."""
    matched_nodes = set()
    for node, aliases in kg["node_aliases"].items():
        if any(alias.lower() in question.lower() for alias in aliases):
            matched_nodes.add(node)

    frontier = set(matched_nodes)
    visited_edges = []
    seen_edge_keys = set()

    for _ in range(hops):
        next_frontier = set()
        for edge in kg["edges"]:
            key = (edge["from"], edge["relation"], edge["to"])
            if edge["from"] in frontier and key not in seen_edge_keys:
                seen_edge_keys.add(key)
                visited_edges.append(edge)
                if edge["to"] in kg["node_aliases"]:
                    next_frontier.add(edge["to"])
        frontier = next_frontier
        if not frontier:
            break

    lines = [f"- 【{e['from']}】—[{e['relation']}]→ {e['to']}" for e in visited_edges]
    return sorted(matched_nodes), lines


def call_deepseek(question: str, context: str) -> dict:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY")
    payload = {
        "model": CHAT_MODEL,
        "temperature": 0.1,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是券商合规与业务规则专家。请严格、且**仅根据下方提供的参考资料**回答问题，"
                    "逐点简明作答，不要凭空编造资料里没出现的规则或数字；如果参考资料里没有某项条款，就如实说明资料未提及。"
                ),
            },
            {
                "role": "user",
                "content": f"=== 参考资料 ===\n{context}\n\n=== 客户/质检问题 ===\n{question}",
            },
        ],
    }
    req = urllib.request.Request(
        DEEPSEEK_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency = round(time.time() - started, 2)
    usage = data.get("usage", {})
    p_tok = usage.get("prompt_tokens", 0)
    c_tok = usage.get("completion_tokens", 0)
    cost_rmb = round((p_tok * 2.0 + c_tok * 3.0) / 1_000_000, 6)
    return {
        "answer": data["choices"][0]["message"]["content"].strip(),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "latency_sec": latency,
        "cost_rmb": cost_rmb,
    }


def grade_answer(answer: str, checks: list) -> tuple:
    hits = []
    misses = []
    for label, keywords in checks:
        if any(kw.lower() in answer.lower() for kw in keywords):
            hits.append(label)
        else:
            misses.append(label)
    return len(hits), len(checks), misses


def main() -> None:
    chunks = load_markdown_chunks()
    kg = json.loads((BASE_DIR / "knowledge_graph.json").read_text(encoding="utf-8"))

    print(f"\n=== Micro-Module 3: Pure Vector RAG (Top-2) vs RAG + 2-Hop Knowledge Graph ===")
    print(f"Loaded {len(chunks)} real KB chunks + {len(kg['edges'])} KG edges. Embedding via {EMBED_MODEL}...")

    chunk_vecs = get_embeddings([c["text"] for c in chunks])
    q_vecs = get_embeddings([q["question"] for q in TEST_QUESTIONS])

    results = []
    totals = {
        "rag": {"hits": 0, "total_checks": 0, "full_pass": 0, "tokens": 0, "latency": 0.0, "cost": 0.0},
        "hybrid": {"hits": 0, "total_checks": 0, "full_pass": 0, "tokens": 0, "latency": 0.0, "cost": 0.0},
    }

    print()
    for q, qv in zip(TEST_QUESTIONS, q_vecs):
        top2 = retrieve_top_k(qv, chunks, chunk_vecs, k=2)
        rag_context = "\n\n".join(f"[{c['title']}]\n{c['text']}" for _, c in top2)
        rag_res = call_deepseek(q["question"], rag_context)
        rag_h, total_c, rag_miss = grade_answer(rag_res["answer"], q["checks"])

        seed_nodes, kg_lines = query_knowledge_graph(q["question"], kg, hops=2)
        hybrid_context = rag_context + "\n\n=== 知识图谱关联条款 (2-Hop) ===\n" + "\n".join(kg_lines)
        hyb_res = call_deepseek(q["question"], hybrid_context)
        hyb_h, _, hyb_miss = grade_answer(hyb_res["answer"], q["checks"])

        for mode, h, r in (("rag", rag_h, rag_res), ("hybrid", hyb_h, hyb_res)):
            totals[mode]["hits"] += h
            totals[mode]["total_checks"] += total_c
            totals[mode]["full_pass"] += int(h == total_c)
            totals[mode]["tokens"] += r["prompt_tokens"] + r["completion_tokens"]
            totals[mode]["latency"] += r["latency_sec"]
            totals[mode]["cost"] += r["cost_rmb"]

        print(
            f"[{q['id']}] {q['title']:<22} | "
            f"纯RAG: {rag_h}/{total_c} ({rag_res['prompt_tokens']:>4} tok, {rag_res['latency_sec']}s) "
            f"{'PASS' if not rag_miss else 'MISS: ' + ', '.join(rag_miss)}"
        )
        print(
            f"     {'':<22} | "
            f"RAG+图谱: {hyb_h}/{total_c} ({hyb_res['prompt_tokens']:>4} tok, {hyb_res['latency_sec']}s) "
            f"{'PASS' if not hyb_miss else 'MISS: ' + ', '.join(hyb_miss)}"
        )

        results.append(
            {
                "id": q["id"],
                "title": q["title"],
                "rag_chunks": [c["title"] for _, c in top2],
                "kg_seed_nodes": seed_nodes,
                "kg_edges_used": len(kg_lines),
                "rag": {"hits": rag_h, "total": total_c, "missed": rag_miss, **rag_res},
                "hybrid": {"hits": hyb_h, "total": total_c, "missed": hyb_miss, **hyb_res},
            }
        )

    out_path = BASE_DIR / "results_kg_vs_rag.json"
    out_path.write_text(json.dumps({"totals": totals, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    r_tot, h_tot = totals["rag"], totals["hybrid"]
    print("\n================ KG vs PURE RAG SCOREBOARD ================")
    print(
        f"  纯向量 RAG (Top-2)   | 要点命中: {r_tot['hits']}/{r_tot['total_checks']} "
        f"({r_tot['hits']/r_tot['total_checks']*100:.1f}%) | 整题全对: {r_tot['full_pass']}/5 | "
        f"Tokens: {r_tot['tokens']} | 耗时: {r_tot['latency']:.1f}s | 成本: ¥{r_tot['cost']:.5f}"
    )
    print(
        f"  RAG + 极简知识图谱   | 要点命中: {h_tot['hits']}/{h_tot['total_checks']} "
        f"({h_tot['hits']/h_tot['total_checks']*100:.1f}%) | 整题全对: {h_tot['full_pass']}/5 | "
        f"Tokens: {h_tot['tokens']} | 耗时: {h_tot['latency']:.1f}s | 成本: ¥{h_tot['cost']:.5f}"
    )
    print(f"  Saved raw evidence to: {out_path}")
    print("===========================================================\n")


if __name__ == "__main__":
    main()
