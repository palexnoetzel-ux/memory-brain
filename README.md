# memory-brain

**Inform your agents in milliseconds. Continue where you stopped.**

---

Your LLM session dies. Context gone. You start over, re-explain everything, burn thousands of tokens getting back to where you were.

memory-brain fixes that.

It searches your agent's working memory — not documents, not PDFs — the actual files your agents write as they work. Sub-second. Zero tokens burned. Finds by meaning, not just words.

One search. Your agent is back.

---

## How it works

Two layers working together:

**Layer 1 — Structured filter**
Filter by tag, project, status, date. Fast. Exact. Zero cost.

```bash
memory-brain filter --project jarvis --tags rust,memory
```

**Layer 2 — Semantic search**
Finds files by meaning — even if they never used your exact words. Powered by Ollama embeddings and cosine similarity.

```bash
memory-brain search --workspace --top 5 "stack config"
```

Results in milliseconds. Across hundreds of files. Without touching your LLM.

---

## Real example

145 cached embeddings. Search for "stack config":

| # | File | Score |
|---|------|-------|
| 1 | `channel-config-working-slack.md` | 0.559 |
| 2 | `dream-consolidation-sweep.md` | 0.543 |
| 3 | `memory-logseq-setup.md` | 0.543 |

Zero tokens. Zero API calls. Zero cost. Found by meaning.

---

## The use case

Your agent builds memory as it works.  
Session dies — happens to everyone.  
Run one search — you reconnect instantly.  
Paste the result — agent continues from exactly where it stopped.

No token burn. No re-explaining. No starting over.

Not session recovery. **Continuity.**

---

## Usage

```bash
# Structured filter
memory-brain filter --project jarvis --tags rust,memory --date-after 2026-05-20

# Semantic search
memory-brain search --workspace --top 5 "Ollama GPU configuration"

# Build LLM-ready prompt from results
memory-brain prompt --project jarvis --search "embeddings" "How do I query memory?"
```

---

## Requirements

- [Ollama](https://ollama.ai) running locally
- `nomic-embed-text` pulled:

```bash
ollama pull nomic-embed-text
```

- Memory files written with YAML frontmatter:

```yaml
---
project: jarvis
tags: rust, memory, config
status: completed
date: 2026-05-25
---
Your content here.
```

---

## Install

Download the binary for your platform from [Releases](../../releases).

No installation. No setup. Just run it.

Windows, Linux, Mac — all built automatically via GitHub Actions.

---

## Performance

- Sub-second search across 300+ files
- Embedding cache — unchanged files are never re-embedded
- Rayon parallelism — directory scanning runs across all CPU cores
- Index cache — keyed by path and modification time

---

## Built with

Rust · Rayon · nomic-embed-text · cosine similarity · YAML frontmatter

---

## Built by

A hairdresser in Berlin. No degree. No budget. Just a problem that needed solving.

Started building AI agent stacks in April 2026. memory-brain is what happens when your agents keep forgetting and you get tired of it.

---

*Free. Local. No API calls. No subscriptions. Your memory stays on your machine.*
