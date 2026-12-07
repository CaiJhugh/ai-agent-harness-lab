# Production AI Agent Harness Lab

Zero-dependency Python implementations and real benchmark evidence covering four production AI engineering pillars: **Knowledge Graphs & Schema-Constrained Extraction**, **Autonomous Tool-Calling Guardrails & Standard MCP Server**, **3-Way Local Ollama vs. Cloud Model Routing**, and **Cross-Model Maker-Checker Multi-Agent Governance**.

> **Design Philosophy:** Models are engines; **Harnesses** (guardrails, approval gates, budget circuit breakers, schema constraints, evals, and fallback routing) determine whether an AI system survives production. Every benchmark below includes raw JSON run evidence in this repository.

---

## Lab Overview & Verified Benchmark Results

| # | Module | Problem Solved | Verified Benchmark / Production Evidence |
| :-: | :--- | :--- | :--- |
| **01** | [`01-kg-vs-rag-and-auto-extraction/`](./01-kg-vs-rag-and-auto-extraction) | Multi-hop compliance clauses dropped by pure vector RAG Top-2; naive LLM extraction fracturing entities | **KG vs. Pure RAG (`bge-m3`, 5 multi-hop compliance traps):** Manual accuracy lifted **`1/5 → 5/5 (100%)`** with a 21-edge JSON Knowledge Graph (`+¥0.0058` total).<br>**Schema Auto-KG:** Ontology whitelist + normalization collapsed fractured extraction from **`15 → 6` entities** and **`21 → 7` relations** in `9.6s` with zero junk edges. |
| **02** | [`02-tool-agent-harness-and-mcp-server/`](./02-tool-agent-harness-and-mcp-server) | Runaway tool loops, unapproved external side effects, and non-portable custom tool wrappers | **4-Tool Autonomous Harness:** Enforces `MAX_STEPS=5`, hard `¥0.05` per-turn budget breaker, and mandatory human `[y/N]` approval gate before external write actions (`BLOCKED_BY_HUMAN_APPROVAL_GATE` verified).<br>**Standard MCP Server (`mcp_server.py`):** Zero-dependency **JSON-RPC 2.0 over stdio** (`initialize` / `tools/list` / `tools/call`) exposing 3 live read-only ops tools, verified live inside IDE MCP client. |
| **03** | [`03-local-ollama-vs-cloud-routing/`](./03-local-ollama-vs-cloud-routing) | Deciding when sensitive/rule-based tasks should run 100% locally offline vs. cloud open/closed LLMs | **6-Task 3-Way Head-to-Head (`results_3way.json`):**<br>• Cloud Closed (`deepseek-chat`): **`6/6`**, `1.22s` avg, `¥0.00161`<br>• Cloud Open (`Qwen3-32B`): **`5/6`**, `1.87s` avg, `¥0.00100`<br>• Local Offline (`Ollama qwen2.5:3b`, `2.1GB` GPU): **`5/6`**, `1.26s` avg, **`¥0` (`$0`, 100% local privacy)** — **`4/4 PASS`** on PII redaction & explicit compliance rules. |
| **04** | [`04-cross-model-maker-checker/`](./04-cross-model-maker-checker) | Single-agent self-review blind spots on regulated client outreach | **Cross-Model Adversarial Governance (`results_maker_checker.json`):** Closed `deepseek-chat` (Maker) audited by independent open-source `Qwen3-32B` armed with `kg_auto_v2_clean.json` (Checker), capped at `MAX_ROUNDS=3`:<br>**Round 1 `REJECT (50/100)` → Round 2 `REJECT (70/100)` → Round 3 `PASS (95/100)`** at total 3-round cost **`¥0.01309`** (`<$0.002`). |

---

## Companion Production Repositories

- **B2B Outbound Enrichment, Multi-Model Routing (`v4.0`) & Audit Harness:** [CaiJhugh/ai-b2b-outbound-crm-engine](https://github.com/CaiJhugh/ai-b2b-outbound-crm-engine) — Live Demo: `http://43.139.10.174/outbound/` (Passcode: `hugh2026`)
- **Bilingual Sales Call Compliance QA & RAG Copilot:** [CaiJhugh/ai-sales-qa-copilot](https://github.com/CaiJhugh/ai-sales-qa-copilot) — Live Demo: `http://43.139.10.174/` (Passcode: `hugh2026`)
- **24/7 Stateful Continuous Memory Agent (SQLite + Context Compaction):** [CaiJhugh/ai-continuous-memory-agent](https://github.com/CaiJhugh/ai-continuous-memory-agent)

---

## Quick Start

All scripts use **Python 3 standard library only** (`urllib`, `json`, `sqlite3`, `sys`) with zero pip dependencies required.

```bash
cp .env.example .env
# Export required keys (never commit .env)
export DEEPSEEK_API_KEY="..."
export SILICONFLOW_API_KEY="..."

# Run 3-way Local Ollama vs Cloud benchmark
python3 03-local-ollama-vs-cloud-routing/run_3way_benchmark.py

# Run Cross-Model Maker-Checker compliance loop
python3 04-cross-model-maker-checker/maker_checker.py

# Start Zero-Dependency Standard MCP Server (stdio JSON-RPC 2.0)
python3 02-tool-agent-harness-and-mcp-server/mcp_server.py
```

---

## Key Engineering Takeaways (Production Decision Rules)

1. **Three-Tier Model Architecture:** Run **Local Small Open Models (`Ollama`)** for `$0` offline PII redaction and deterministic rule filtering; route input-heavy batch workloads to **Cloud Open Models (`Qwen3-32B`)** to save ~38%; keep **Cloud Closed Models (`DeepSeek` / Frontier)** for open-ended reasoning and real-time latency.
2. **RAG vs. Lightweight Knowledge Graph:** Pure `Hybrid RAG + Rerank` handles ~90% of general Q&A. Add a **schema-constrained lightweight JSON Knowledge Graph** only when zero-tolerance compliance or 2–3 hop cross-clause rules must never be dropped by Top-K slot competition.
3. **Never Trust Single-Agent Self-Review on Regulated Copy:** Separating **Maker** and **Checker** across independent model families + explicit KG rules with a hard `MAX_ROUNDS` breaker catches subtle compliance violations cheaply (`<$0.002/run`).
4. **Hard Harnesses Over Prompt Wishes:** Enforce `MAX_STEPS`, hard budget caps, human `[y/N]` write gates, and clean stdio separation (never print debug logs to `stdout` in an MCP server) in code—not just in system prompts.
