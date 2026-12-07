#!/usr/bin/env python3
"""
Micro-Module 6 (Step 1): Naive Automated KG Extraction (No Ontology / No Normalization)
---------------------------------------------------------------------------------------
Feeds 5 real sections of Hugh's broker manuals (`KB-01` & `KB-02`) directly to `deepseek-chat`
and asks it to freely extract `(head, relation, tail)` triples — deliberately WITHOUT
an entity whitelist or normalization guardrail — so we can observe the #1 real production bug
of automated Knowledge Graphs: **Entity Alias Fragmentation & Uncontrolled Relation Explosion**.
"""

import json
import os
import re
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent
KB_DIR = WORKSPACE_DIR / "project-01-sales-copilot" / "knowledge"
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


def load_target_sections() -> list:
    """Pick 5 cross-related real sections from KB-01 and KB-02."""
    wanted_prefixes = (
        "1.2 进阶活跃户",
        "1.3 私行",
        "2.1 支付宝",
        "3.1 融资融券",
        "1.1 严禁承诺保本",
    )
    sections = []
    for fname in ("02_账户分级费率与渠道例外FAQ.md", "01_合规红线与质检评分标准.md"):
        text = (KB_DIR / fname).read_text(encoding="utf-8")
        for part in re.split(r"(?=^### )", text, flags=re.MULTILINE):
            clean = part.strip()
            first = clean.splitlines()[0].lstrip("# ").strip() if clean else ""
            if any(first.startswith(p) for p in wanted_prefixes):
                sections.append({"source": fname, "title": first, "text": clean})
    return sections


def extract_naive_triples(section: dict) -> list:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY")

    payload = {
        "model": "deepseek-chat",
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是知识图谱抽取器。请从下面这段金融文档中抽取 4–6 条核心事实三元组，"
                    '严格返回 JSON：{"triples": [{"head": "起点实体", "relation": "关系", "tail": "终点实体或规则"}]}。'
                ),
            },
            {"role": "user", "content": section["text"]},
        ],
    }
    req = urllib.request.Request(
        DEEPSEEK_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    parsed = json.loads(data["choices"][0]["message"]["content"])
    return parsed.get("triples", [])


def main() -> None:
    sections = load_target_sections()
    all_triples = []
    unique_heads = []
    unique_relations = set()

    print(f"\n=== Micro-Module 6 (Step 1): 裸抽版自动建图（无 Schema 约束，{len(sections)} 段真实手册）===\n")
    started = time.time()
    for idx, sec in enumerate(sections, start=1):
        triples = extract_naive_triples(sec)
        print(f"[{idx}/{len(sections)}] {sec['title']} -> 抽出 {len(triples)} 条边:")
        for t in triples:
            h, r, tail = t.get("head", ""), t.get("relation", ""), t.get("tail", "")
            print(f"    ({h}) —[{r}]→ ({tail})")
            all_triples.append({"source": sec["title"], "head": h, "relation": r, "tail": tail})
            if h and h not in unique_heads:
                unique_heads.append(h)
            if r:
                unique_relations.add(r)

    out_path = BASE_DIR / "kg_auto_v1_naive.json"
    out_path.write_text(json.dumps(all_triples, ensure_ascii=False, indent=2), encoding="utf-8")

    # Detect fragmented names for same real-world concepts
    alipay_names = [n for n in unique_heads if any(k in n for k in ("支付宝", "第三方", "渠道"))]
    margin_names = [n for n in unique_heads if any(k in n for k in ("两融", "融资融券"))]
    vip_names = [n for n in unique_heads if any(k in n for k in ("300", "私行", "高净值"))]

    print("\n================ 裸抽版体检（亲眼看自动建图的真坑） ================")
    print(f"总抽出三元组 : {len(all_triples)} 条（耗时 {round(time.time() - started, 1)}s）")
    print(f"独立起点实体 : {len(unique_heads)} 个 -> {unique_heads}")
    print(f"独立关系名   : {len(unique_relations)} 种（关系名乱飞，无法统一查询！）")
    print(f"  ↳ 关于「支付宝/渠道」竟分裂出 {len(alipay_names)} 个名字: {alipay_names}")
    print(f"  ↳ 关于「两融」的起点实体: {margin_names}")
    print(f"  ↳ 关于「300万私行」的起点实体: {vip_names}")
    print(f"已保存原始图谱: {out_path}")
    print("===================================================================\n")


if __name__ == "__main__":
    main()
