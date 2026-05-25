---
name: memory-brain
description: Hybrid memory query — structured local filter + LLM-ready prompt generation. Scans all memory files by frontmatter tags, projects, dates, aliases, and body text.
version: 1.0.0
author: Alex
tags: [memory, search, query, structured, hybrid, prompt, local, rust]
---

triggers:

* search memory
* look in memory
* find in memory
* check memory
* what do we know about
* search Jarvis
* memory brain
* query memory
* scan memory
* full memory search
* structured memory search
* memory overview
* list memory tags
* memory tags
* memory projects

---

# Memory Brain

Hybrid memory query tool — structured local filter plus LLM-ready prompt generation.
Scans all Markdown files with YAML frontmatter in `memory/` (or entire workspace with `--workspace`).

## Why memory-brain over memory_search

- **Structured filtering**: AND logic on tags, project, status, date range, aliases
- **Body text search**: finds matches inside file content, not just frontmatter
- **Full context**: returns complete file contents, not truncated snippets
- **LLM-ready prompts**: `prompt` subcommand builds a ready-to-paste context block
- **Landscape view**: `tags` and `projects` subcommands show the full memory map
- **Zero cost**: local Rust binary, no API tokens, no network

## Execution

```bash
# Filter with structured AND logic
skills\memory-brain\target\release\memory-brain.exe filter --project jarvis --search "gpu" --header

# Build LLM-ready prompt from matching files
skills\memory-brain\target\release\memory-brain.exe prompt --project jarvis --search "ollama" "What Ollama models are configured?"

# List all unique tags with frequency
skills\memory-brain\target\release\memory-brain.exe tags

# List all projects with entry counts
skills\memory-brain\target\release\memory-brain.exe projects

# Raw JSON output for piping
skills\memory-brain\target\release\memory-brain.exe raw --project jarvis --status open

# List all scanned files with sizes
skills\memory-brain\target\release\memory-brain.exe files
```

## Subcommands

### `filter` — Structured AND-filter over frontmatter (fast, local)

Filters are AND-combined: all conditions must match.

| Flag | Description |
|------|-------------|
| `--tags <TAGS>` | Comma-separated tags, ALL must match |
| `--project <PROJECT>` | Filter by project name |
| `--status <STATUS>` | Filter by status (done, open, todo, etc.) |
| `--date-after <DATE>` | Entries on or after date (YYYY-MM-DD) |
| `--date-before <DATE>` | Entries on or before date (YYYY-MM-DD) |
| `--alias <ALIAS>` | Alias substring match |
| `--search <SEARCH>` | Search body text (substring match) |
| `--json` | Output as JSON |
| `--header` | Show table header (default: true) |
| `--limit <N>` | Limit results |

### `prompt` — Build LLM-ready context from matching files

Wraps matching file contents in a "You are Jarvis memory assistant..." template.

| Flag | Description |
|------|-------------|
| `--tags <TAGS>` | Pre-filter by tags |
| `--project <PROJECT>` | Pre-filter by project |
| `--status <STATUS>` | Pre-filter by status |
| `--search <SEARCH>` | Search body text |
| `--max-files <N>` | Max files to include (default: 15) |
| `--workspace` | Scan entire workspace |
| `--raw` | Output prompt only (no extra framing) |

The last argument(s) are the natural language question.

Example:
```bash
memory-brain prompt --project jarvis --search "gpu" "What was the GPU issue with Ollama?"
```

### `tags` — List all unique tags with frequency

Shows a frequency histogram of all tags across scanned entries.

### `projects` — List all projects with entry counts

### `raw` — JSON output of filtered frontmatter (for piping)

### `files` — List all scanned files with sizes and dates

## Scope

| Mode | Path | Command |
|------|------|---------|
| Memory only | `memory/` | Default (no flags) |
| Full workspace | all configured dirs | Add `--workspace` flag |

## Input Format

Files must have YAML frontmatter between `---` delimiters:

```yaml
---
date: 2026-05-25
tags: [memory, config, ollama]
status: done
project: jarvis
aliases: [gpu fix, ollama GPU]
---
```

## Output Formats

- **Table** (default for `filter`) — colored, aligned columns
- **JSON** (`--json` flag) — machine-parseable
- **Prompt** (`prompt` subcommand) — LLM-ready context block

---

## Status

✔ Production-ready
✔ Zero API cost
✔ Rust binary (compiled, fast)
✔ No network required