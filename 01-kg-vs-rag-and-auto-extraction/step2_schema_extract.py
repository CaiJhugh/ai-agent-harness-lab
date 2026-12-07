#!/usr/bin/env python3
"""
Micro-Module 6 (Step 2): Production Schema-Constrained KG Extraction + Entity Normalization
-------------------------------------------------------------------------------------------
Fixes all 3 real bugs caught in Step 1 (`step1_naive_extract.py`):
  1. Entity Fragmentation -> Enforces a 6-entity canonical whitelist + alias normalization map.
  2. Relation Explosion   -> Locks relations to a strict 7-type ontology whitelist.
  3. Junk / Unlinked Nodes -> Harness drops invalid heads/relations, deduplicates edges,
                              and verifies multi-fact connectivity on the auto-built graph.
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

# 1. 严格本体白名单（Ontology Schema）
CANONICAL_ENTITIES = [
    "进阶活跃户(50-300万)",
    "私行高净值户(>=300万)",
    "支付宝/第三方渠道户",
    "融资融券(两融)",
    "保守型/稳健型客户(C1/C2)",
    "绝对合规红线(0分RED)",
]

ALLOWED_RELATIONS = [
    "准入门槛",
    "费率规则",
    "例外流程",
    "配套权益",
    "合规禁止",
    "话术要求",
    "关联实体",
]

# 2. 实体别名归一化兜底表（就算 LLM 偶尔手滑写偏，Harness 也强行合并归位）
ALIAS_TO_CANONICAL = {
    "进阶活跃户": "进阶活跃户(50-300万)",
    "私行/高净值专享户": "私行高净值户(>=300万)",
    "300万以上私行客户": "私行高净值户(>=300万)",
    "第三方渠道户": "支付宝/第三方渠道户",
    "支付宝/第三方合作平台进线户": "支付宝/第三方渠道户",
    "融资融券开通": "融资融券(两融)",
    "两融": "融资融券(两融)",
    "保守型(C1)/稳健型(C2)": "保守型/稳健型客户(C1/C2)",
}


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


def extract_schema_triples(section: dict) -> list:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY")

    schema_prompt = (
        "你是生产级金融知识图谱抽取器。请从文档中抽取 3–6 条核心规则三元组。\n"
        "【硬性约束 — 违反即作废】：\n"
        f"1. `head` 必须且只能从以下标准实体列表中原字照抄选择：{json.dumps(CANONICAL_ENTITIES, ensure_ascii=False)}\n"
        f"2. `relation` 必须且只能从以下标准关系列表中原字照抄选择：{json.dumps(ALLOWED_RELATIONS, ensure_ascii=False)}\n"
        "3. 严禁自造类似“金融文档”“违规表现”“第三方渠道户调佣申请”等临时实体名。\n"
        "4. 如果一段条款明确涉及另一个标准实体（例如私行户同样受限于绝对合规红线、支付宝户申请两融关联融资融券），请额外抽一条 `relation: 关联实体` 指向那个标准实体！\n"
        '严格返回 JSON：{"triples": [{"head": "...", "relation": "...", "tail": "..."}]}。'
    )

    payload = {
        "model": "deepseek-chat",
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": schema_prompt},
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


def normalize_and_validate(raw_triples: list) -> tuple:
    clean_edges = []
    seen = set()
    dropped = []

    for t in raw_triples:
        head = str(t.get("head", "")).strip()
        rel = str(t.get("relation", "")).strip()
        tail = str(t.get("tail", "")).strip()

        head = ALIAS_TO_CANONICAL.get(head, head)
        tail = ALIAS_TO_CANONICAL.get(tail, tail)

        if head not in CANONICAL_ENTITIES:
            dropped.append(f"非法实体 head={head}")
            continue
        if rel not in ALLOWED_RELATIONS:
            dropped.append(f"非法关系 rel={rel}")
            continue
        if not tail or head == tail:
            dropped.append(f"空终点或自环 {head}->{tail}")
            continue

        key = (head, rel, tail)
        if key in seen:
            continue
        seen.add(key)
        clean_edges.append({"from": head, "relation": rel, "to": tail})

    return clean_edges, dropped


def main() -> None:
    sections = load_target_sections()
    raw_all = []

    print(f"\n=== Micro-Module 6 (Step 2): Schema 护栏 + 实体归一化自动建图（{len(sections)} 段真实手册）===\n")
    started = time.time()
    for idx, sec in enumerate(sections, start=1):
        triples = extract_schema_triples(sec)
        print(f"[{idx}/{len(sections)}] {sec['title']} -> LLM 产出 {len(triples)} 条候选边")
        raw_all.extend(triples)

    clean_edges, dropped = normalize_and_validate(raw_all)
    out_path = BASE_DIR / "kg_auto_v2_clean.json"
    out_path.write_text(
        json.dumps(
            {
                "canonical_entities": CANONICAL_ENTITIES,
                "allowed_relations": ALLOWED_RELATIONS,
                "edges": clean_edges,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    unique_heads = sorted({e["from"] for e in clean_edges})
    unique_rels = sorted({e["relation"] for e in clean_edges})

    # Load v1 naive stats for side-by-side comparison if available
    v1_path = BASE_DIR / "kg_auto_v1_naive.json"
    v1_heads = v1_rels = v1_cnt = "?"
    if v1_path.exists():
        v1 = json.loads(v1_path.read_text(encoding="utf-8"))
        v1_cnt = len(v1)
        v1_heads = len({x["head"] for x in v1 if x.get("head")})
        v1_rels = len({x["relation"] for x in v1 if x.get("relation")})

    print("\n--- 自动建好的干净图谱（部分核心实体连通验真：私行高净值户(>=300万)）---")
    vip = "私行高净值户(>=300万)"
    for e in clean_edges:
        if e["from"] == vip:
            print(f"  【{e['from']}】—[{e['relation']}]→ {e['to']}")
            if e["to"] in CANONICAL_ENTITIES:
                for e2 in clean_edges:
                    if e2["from"] == e["to"]:
                        print(f"      ↳ (2-Hop) 【{e2['from']}】—[{e2['relation']}]→ {e2['to']}")

    print("\n================ v1 裸抽版 vs v2 Schema 护栏版 前后对比 ================")
    print(f"  总边数         : v1 = {v1_cnt} 条   ->   v2 = {len(clean_edges)} 条（护栏拦截非法/垃圾边 {len(dropped)} 条）")
    print(f"  独立起点实体数 : v1 = {v1_heads} 个（分裂成散沙） ->   v2 = {len(unique_heads)} 个（100% 归一对齐！）")
    print(f"  独立关系名种数 : v1 = {v1_rels} 种（乱飞失控）   ->   v2 = {len(unique_rels)} 种 -> {unique_rels}")
    print(f"  全程耗时       : {round(time.time() - started, 1)}s | 已保存: {out_path}")
    print("========================================================================\n")


if __name__ == "__main__":
    main()
