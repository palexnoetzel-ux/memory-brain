// ── Types ────────────────────────────────────────────────────────────────────

use anyhow::{bail, Context, Result};
use chrono::NaiveDate;
use clap::Parser;
use colored::Colorize;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

// ── Frontmatter / Entry ─────────────────────────────────────────────────────

#[derive(Debug, Deserialize, Serialize, Default, Clone)]
struct Frontmatter {
    #[serde(default)]
    date: Option<String>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    aliases: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Entry {
    path: String,
    date: Option<String>,
    tags: Vec<String>,
    status: Option<String>,
    project: Option<String>,
    aliases: Vec<String>,
    body: Option<String>,
}

impl From<Frontmatter> for Entry {
    fn from(fm: Frontmatter) -> Self {
        Entry {
            path: String::new(),
            date: fm.date,
            tags: fm.tags.unwrap_or_default(),
            status: fm.status,
            project: fm.project,
            aliases: fm.aliases.unwrap_or_default(),
            body: None,
        }
    }
}

// ── Embedding cache types ───────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EmbeddingEntry {
    path: String,
    embedding: Vec<f32>,
    mtime: u64,
    tags: Vec<String>,
    project: Option<String>,
    body_hash: u64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct EmbeddingCache {
    version: u8,
    model: String,
    dimensions: usize,
    entries: HashMap<String, EmbeddingEntry>,
}

// ── Scan index types ────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct IndexEntry {
    mtime: u64,
    frontmatter: Frontmatter,
    body_hash: u64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ScanIndex {
    version: u8,
    generated_at: u64,
    entries: HashMap<String, IndexEntry>,
}

// ── CLI ──────────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(
    name = "memory-brain",
    about = "Hybrid memory query — structured filter + semantic search + LLM prompt",
    long_about = "Query memory files by frontmatter tags, projects, dates, or semantic similarity.\nAlso scans entire workspace with --workspace flag.\n\nSUBCOMMANDS:\n  filter    — structured AND-filter over frontmatter (fast, local)\n  prompt    — filter then build LLM-ready context (paste to any LLM)\n  search    — semantic similarity search using Ollama embeddings\n  embed     — build or rebuild the embedding cache\n  index     — build or refresh the scan index\n  tags      — list all unique tags with frequency\n  projects  — list all projects with entry counts\n  raw       — JSON output for piping\n  files     — list all files that would be scanned"
)]
struct Cli {
    /// Single path to scan (default: memory/)
    #[arg(short, long, default_value = "memory")]
    path: String,

    /// Scan entire workspace (all configured directories)
    #[arg(long)]
    workspace: bool,

    /// Workspace root (default: current directory)
    #[arg(long, default_value = ".")]
    workspace_root: String,

    /// Ollama base URL (default: http://localhost:11434)
    #[arg(long, default_value = "http://localhost:11434")]
    ollama_url: String,

    /// Embedding model name
    #[arg(long, default_value = "nomic-embed-text:latest")]
    embed_model: String,

    /// Rebuild index before running command
    #[arg(long)]
    rebuild_index: bool,

    #[command(subcommand)]
    command: BrainCmd,
}

#[derive(Parser, Debug)]
enum BrainCmd {
    /// Structured filter — fast, free, local (no LLM, no network)
    Filter(FilterArgs),
    /// Build a prompt with file context for pasting into any LLM
    Prompt(PromptArgs),
    /// Semantic similarity search using embeddings
    Search(SearchArgs),
    /// Build or rebuild the embedding cache
    Embed(EmbedArgs),
    /// Build or refresh the scan index
    Index(IndexArgs),
    /// List all unique tags across scanned files
    Tags,
    /// List all projects with entry counts
    Projects,
    /// Show raw frontmatter of matching files (for piping)
    Raw(RawArgs),
    /// List all files that would be scanned (no filtering)
    Files,
}

#[derive(Parser, Debug)]
struct FilterArgs {
    /// Tags (comma-separated, ALL must match)
    #[arg(long, value_delimiter = ',')]
    tags: Vec<String>,

    /// Filter by project name
    #[arg(long)]
    project: Option<String>,

    /// Filter by status
    #[arg(long)]
    status: Option<String>,

    /// Entries on or after date (YYYY-MM-DD)
    #[arg(long)]
    date_after: Option<String>,

    /// Entries on or before date (YYYY-MM-DD)
    #[arg(long)]
    date_before: Option<String>,

    /// Alias substring match
    #[arg(long)]
    alias: Option<String>,

    /// Search body text (substring match)
    #[arg(long)]
    search: Option<String>,

    /// Output as JSON
    #[arg(short, long)]
    json: bool,

    /// Show header in table
    #[arg(long, default_value_t = true)]
    header: bool,

    /// Limit results
    #[arg(short, long)]
    limit: Option<usize>,

    /// Use workspace scan instead of single path
    #[arg(long)]
    workspace: bool,

    /// Rebuild index before running
    #[arg(long)]
    rebuild_index: bool,

    /// Do not use index cache
    #[arg(long)]
    no_index: bool,
}

#[derive(Parser, Debug)]
struct PromptArgs {
    /// Natural language question
    #[arg(required = true, num_args = 1..)]
    question: Vec<String>,

    /// Tags to pre-filter (comma-separated)
    #[arg(long, value_delimiter = ',')]
    tags: Vec<String>,

    /// Pre-filter by project
    #[arg(long)]
    project: Option<String>,

    /// Pre-filter by status
    #[arg(long)]
    status: Option<String>,

    /// Search body for substring
    #[arg(long)]
    search: Option<String>,

    /// Max files to include (default: 15)
    #[arg(long, default_value_t = 15)]
    max_files: usize,

    /// Max characters per file in prompt (default: 1500)
    #[arg(long, default_value_t = 1500)]
    max_chars: usize,

    /// Use workspace scan instead of single path
    #[arg(long)]
    workspace: bool,

    /// Rebuild index before running
    #[arg(long)]
    rebuild_index: bool,
}

#[derive(Parser, Debug)]
struct SearchArgs {
    /// Query text to find semantically similar entries
    #[arg(required = true, num_args = 1..)]
    query: Vec<String>,

    /// Tags to pre-filter (comma-separated)
    #[arg(long, value_delimiter = ',')]
    tags: Vec<String>,

    /// Pre-filter by project
    #[arg(long)]
    project: Option<String>,

    /// Pre-filter by status
    #[arg(long)]
    status: Option<String>,

    /// Number of results to return (default: 5)
    #[arg(short, long, default_value_t = 5)]
    top: usize,

    /// Score threshold (0.0–1.0, default: 0.15)
    #[arg(long, default_value_t = 0.15)]
    threshold: f32,

    /// Output as JSON
    #[arg(short, long)]
    json: bool,

    /// Use workspace scan instead of single path
    #[arg(long)]
    workspace: bool,
}

#[derive(Parser, Debug)]
struct EmbedArgs {
    /// Force rebuild even if cache exists
    #[arg(short, long)]
    force: bool,

    /// Use workspace scan instead of single path
    #[arg(long)]
    workspace: bool,
}

#[derive(Parser, Debug)]
struct IndexArgs {
    /// Force rebuild even if index exists
    #[arg(short, long)]
    force: bool,

    /// Use workspace scan instead of single path
    #[arg(long)]
    workspace: bool,
}

#[derive(Parser, Debug)]
struct RawArgs {
    #[arg(long, value_delimiter = ',')]
    tags: Vec<String>,
    #[arg(long)]
    project: Option<String>,
    #[arg(long)]
    status: Option<String>,

    /// Use workspace scan instead of single path
    #[arg(long)]
    workspace: bool,

    /// Rebuild index before running
    #[arg(long)]
    rebuild_index: bool,
}

// ── Known workspace directories and root files ──────────────────────────────

fn workspace_dirs(root: &str) -> Vec<String> {
    vec![
        "memory", "renders", "scripts", "skills", ".obsidian", ".openclaw",
        "CASCADE", "communication", "context", "dashboard_gen", "home",
        "models", "OpenClaw Knowledge Base", "PROJECTS",
    ]
    .iter()
    .map(|d| format!("{}/{}", root, d))
    .collect()
}

fn workspace_files(root: &str) -> Vec<String> {
    vec![
        ".gitignore", "AGENTS.md", "HEARTBEAT.md", "IDENTITY.md",
        "MEMORY.md", "SOUL.md", "TOOLS.md", "USER.md", "WORKSPACE.md",
    ]
    .iter()
    .map(|f| format!("{}/{}", root, f))
    .collect()
}

// ── File utilities ──────────────────────────────────────────────────────────

fn file_mtime(path: &Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
}

fn hash_body(body: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in body.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ── Scanning & Parsing ──────────────────────────────────────────────────────

fn scan_directory(root: &str, pattern: &str) -> Result<(Vec<Entry>, usize)> {
    let root_path = Path::new(root);
    if !root_path.is_dir() {
        return Ok((Vec::new(), 0));
    }

    let pattern_path = root_path.join(pattern);
    let pattern_str = pattern_path.to_str().context("Invalid glob pattern")?;
    let root_str = root.to_string();

    let skipped = std::sync::atomic::AtomicUsize::new(0);
    let entries: Vec<Entry> = glob::glob(pattern_str)
        .context("Failed to read glob pattern")?
        .par_bridge()
        .filter_map(|entry| {
            let path = match entry {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[memory-brain] warning: glob error: {}", e);
                    skipped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return None;
                }
            };
            let rel = match path.strip_prefix(&root_str) {
                Ok(r) => r.to_path_buf(),
                Err(_) => {
                    skipped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return None;
                }
            };
            match parse_file(&path) {
                Ok((fm, body)) => {
                    let mut entry: Entry = fm.into();
                    entry.path = rel.to_string_lossy().into_owned();
                    entry.body = Some(body);
                    Some(entry)
                }
                Err(e) => {
                    eprintln!("[memory-brain] warning: failed to parse {}: {}", path.display(), e);
                    skipped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    None
                }
            }
        })
        .collect();

    let skips = skipped.load(std::sync::atomic::Ordering::Relaxed);
    if skips > 0 {
        eprintln!("[memory-brain] warning: skipped {} entries during scan", skips);
    }

    let mut entries = entries;
    entries.sort_by(|a, b| b.date.cmp(&a.date));
    Ok((entries, skips))
}

fn scan_workspace(root: &str) -> Result<(Vec<Entry>, usize)> {
    let root = root.trim_end_matches('/').trim_end_matches('\\');
    let root_str = root.to_string();

    // Scan directories in parallel
    let dir_results: Vec<(Vec<Entry>, usize)> = workspace_dirs(root)
        .into_par_iter()
        .filter(|dir| Path::new(dir).is_dir())
        .map(|dir| {
            let pattern = format!("{}/**/*.md", dir);
            scan_directory(&root_str, &pattern).unwrap_or_default()
        })
        .collect();

    let mut dir_entries = Vec::new();
    let mut dir_skips = 0usize;
    for (entries, skips) in dir_results {
        dir_entries.extend(entries);
        dir_skips += skips;
    }

    // Scan root files in parallel
    let file_results: Vec<(Entry, bool)> = workspace_files(root)
        .into_par_iter()
        .filter_map(|fpath| {
            let path = Path::new(&fpath);
            if !path.is_file() {
                return None;
            }
            match parse_file(path) {
                Ok((fm, body)) => {
                    let mut entry: Entry = fm.into();
                    entry.path = path
                        .strip_prefix(&root_str)
                        .unwrap_or(path)
                        .to_string_lossy()
                        .into_owned();
                    entry.body = Some(body);
                    Some((entry, false))
                }
                Err(e) => {
                    eprintln!("[memory-brain] warning: failed to parse {}: {}", path.display(), e);
                    let Ok(content) = std::fs::read_to_string(path) else { return None };
                    let mut entry: Entry = Frontmatter::default().into();
                    entry.path = path
                        .strip_prefix(&root_str)
                        .unwrap_or(path)
                        .to_string_lossy()
                        .into_owned();
                    entry.body = Some(content);
                    Some((entry, true))
                }
            }
        })
        .collect();

    let file_entries: Vec<Entry> = file_results.iter().map(|(e, _)| e.clone()).collect();
    let file_skips = file_results.iter().filter(|(_, skipped)| *skipped).count();

    let mut all_entries = dir_entries;
    all_entries.extend(file_entries);
    all_entries.sort_by(|a, b| b.date.cmp(&a.date));

    let total_skips = dir_skips + file_skips;
    if total_skips > 0 {
        eprintln!("[memory-brain] workspace scan: {} entries skipped", total_skips);
    }

    Ok((all_entries, total_skips))
}/// Read file once, parse frontmatter, return (Frontmatter, body_string).
fn parse_file(path: &Path) -> Result<(Frontmatter, String)> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read: {}", path.display()))?;
    let fm_str = extract_frontmatter(&content)?;
    let fm: Frontmatter = serde_yaml::from_str(&fm_str)
        .with_context(|| format!("Failed to parse YAML in: {}", path.display()))?;
    let body_start = content.lines()
        .enumerate()
        .skip(1)
        .find(|(_, line)| line.trim_start().starts_with("---"))
        .map(|(i, _)| i + 1)
        .unwrap_or_else(|| content.lines().count());
    let body: String = content.lines().skip(body_start).collect::<Vec<_>>().join("\n");
    Ok((fm, body))
}

fn extract_frontmatter(text: &str) -> Result<String> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() || !lines[0].trim_start().starts_with("---") {
        bail!("No frontmatter found");
    }
    for (i, line) in lines.iter().enumerate().skip(1) {
        if line.trim_start().starts_with("---") {
            return Ok(lines[1..i].join("\n"));
        }
    }
    bail!("Unclosed frontmatter");
}

// ── Filtering ───────────────────────────────────────────────────────────────

fn filter_entries(entries: Vec<Entry>, args: &FilterArgs) -> Vec<Entry> {
    let limit = args.limit.unwrap_or(usize::MAX);
    let mut filtered: Vec<Entry> = entries
        .into_par_iter()
        .filter(|e| filter_tags(e, &args.tags))
        .filter(|e| filter_project(e, &args.project))
        .filter(|e| filter_status(e, &args.status))
        .filter(|e| filter_date_after(e, &args.date_after))
        .filter(|e| filter_date_before(e, &args.date_before))
        .filter(|e| filter_alias(e, &args.alias))
        .filter(|e| filter_search(e, &args.search))
        .collect();
    if filtered.len() > limit {
        filtered.truncate(limit);
    }
    filtered
}

fn filter_tags(e: &Entry, tags: &[String]) -> bool {
    if tags.is_empty() {
        return true;
    }
    tags.iter().all(|t| e.tags.iter().any(|et| et.eq_ignore_ascii_case(t)))
}

fn filter_project(e: &Entry, project: &Option<String>) -> bool {
    project
        .as_ref()
        .map(|p| e.project.as_deref() == Some(p.as_str()))
        .unwrap_or(true)
}

fn filter_status(e: &Entry, status: &Option<String>) -> bool {
    status
        .as_ref()
        .map(|s| e.status.as_deref() == Some(s.as_str()))
        .unwrap_or(true)
}

fn filter_date_after(e: &Entry, date_after: &Option<String>) -> bool {
    date_after
        .as_ref()
        .map_or(true, |d| compare_date(&e.date, d, |a, b| a >= b))
}

fn filter_date_before(e: &Entry, date_before: &Option<String>) -> bool {
    date_before
        .as_ref()
        .map_or(true, |d| compare_date(&e.date, d, |a, b| a <= b))
}

fn compare_date(entry_date: &Option<String>, filter: &str, op: impl Fn(NaiveDate, NaiveDate) -> bool) -> bool {
    let formats = ["%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y", "%Y-%m-%dT%H:%M"];
    let ed = entry_date.as_ref().and_then(|s| {
        formats.iter().find_map(|fmt| NaiveDate::parse_from_str(s, fmt).ok())
    });
    let fd = formats.iter().find_map(|fmt| NaiveDate::parse_from_str(filter, fmt).ok());
    match (ed, fd) {
        (Some(e), Some(f)) => op(e, f),
        _ => false,
    }
}

fn filter_alias(e: &Entry, alias: &Option<String>) -> bool {
    alias.as_ref().map_or(true, |needle| {
        e.aliases.iter().any(|a| a.to_lowercase().contains(&needle.to_lowercase()))
    })
}

fn filter_search(e: &Entry, search: &Option<String>) -> bool {
    search.as_ref().map_or(true, |needle| {
        let needle_lower = needle.to_lowercase();
        let words: Vec<&str> = needle_lower.split_whitespace().collect();
        if words.is_empty() {
            return true;
        }
        let tags_lower: String = e.tags.join(" ").to_lowercase();
        let body_lower = e.body.as_ref().map(|b| b.to_lowercase()).unwrap_or_default();
        let combined = format!("{} {}", tags_lower, body_lower);
        words.iter().all(|w| combined.contains(w))
    })
}

// ── Embedding API ───────────────────────────────────────────────────────────

fn call_ollama_embed(ollama_url: &str, model: &str, text: &str) -> Result<Vec<f32>> {
    let url = format!("{}/api/embed", ollama_url.trim_end_matches('/'));
    let body = serde_json::json!({
        "model": model,
        "input": text
    });

    let response = ureq::post(&url)
        .set("Content-Type", "application/json")
        .send_json(body)?;

    let json: serde_json::Value = response.into_json()?;
    let embeddings = json.get("embeddings")
        .or_else(|| json.get("embedding"))
        .and_then(|v| v.as_array())
        .context("No embedding/embeddings array in response")?;
    let embedding = embeddings.first()
        .and_then(|v| v.as_array())
        .context("No first embedding vector in response")?;

    let vec: Result<Vec<f32>, _> = embedding
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|f| f as f32)
                .context("Non-float value in embedding")
        })
        .collect();

    vec.context("Failed to parse embedding values")
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let mag_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mag_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if mag_a == 0.0 || mag_b == 0.0 {
        return 0.0;
    }
    dot / (mag_a * mag_b)
}

// ── Scan index management ───────────────────────────────────────────────────

fn index_path(root: &str) -> String {
    format!("{}/.memory-brain-index.json", root)
}

fn load_index(path: &str) -> Result<ScanIndex> {
    let p = Path::new(path);
    if !p.exists() {
        return Ok(ScanIndex::default());
    }
    let content = std::fs::read_to_string(p)
        .with_context(|| format!("Failed to read index: {}", path))?;
    serde_json::from_str(&content)
        .with_context(|| format!("Failed to parse index JSON: {}", path))
}

fn save_index(path: &str, index: &ScanIndex) -> Result<()> {
    let content = serde_json::to_string_pretty(index)?;
    std::fs::write(path, content)
        .with_context(|| format!("Failed to write index: {}", path))
}

fn build_index(root: &str, use_workspace: bool) -> Result<ScanIndex> {
    let (entries, _skips) = if use_workspace {
        scan_workspace(root)?
    } else {
        scan_directory(root, "*.md")?
    };

    Ok(build_index_from_entries(&entries, root))
}

fn build_index_from_entries(entries: &[Entry], root: &str) -> ScanIndex {
    let mut index = ScanIndex {
        version: 1,
        generated_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        entries: HashMap::new(),
    };

    for entry in entries {
        let full_path = format!("{}/{}", root, entry.path);
        let mtime = file_mtime(Path::new(&full_path)).unwrap_or(0);
        let body_hash = entry.body.as_ref().map(|b| hash_body(b)).unwrap_or(0);
        index.entries.insert(
            entry.path.clone(),
            IndexEntry {
                mtime,
                frontmatter: Frontmatter {
                    date: entry.date.clone(),
                    tags: Some(entry.tags.clone()),
                    status: entry.status.clone(),
                    project: entry.project.clone(),
                    aliases: Some(entry.aliases.clone()),
                },
                body_hash,
            },
        );
    }

    eprintln!("[memory-brain] index built: {} entries", index.entries.len());
    index
}

/// Resolve entries using index if available and fresh, otherwise full scan.
/// Resolve entries using index if available and fresh, otherwise full scan.
/// Returns (entries, total_skips).
fn resolve_entries(root: &str, use_workspace: bool, rebuild: bool) -> Result<(Vec<Entry>, usize)> {
    if rebuild {
        eprintln!("[memory-brain] rebuilding index...");
        let (entries, skips) = if use_workspace {
            scan_workspace(root)?
        } else {
            scan_directory(root, "*.md")?
        };
        let index = build_index_from_entries(&entries, root);
        let idx_file = index_path(root);
        save_index(&idx_file, &index)?;
        eprintln!("[memory-brain] index saved -> {}", idx_file);
        return Ok((entries, skips));
    }

    let idx_file = index_path(root);
    let index = load_index(&idx_file)?;

    if index.version != 1 || index.entries.is_empty() {
        eprintln!("[memory-brain] index missing or stale, rebuilding...");
        let (entries, skips) = if use_workspace {
            scan_workspace(root)?
        } else {
            scan_directory(root, "*.md")?
        };
        let new_index = build_index_from_entries(&entries, root);
        save_index(&idx_file, &new_index)?;
        eprintln!("[memory-brain] index saved -> {}", idx_file);
        return Ok((entries, skips));
    }

    // Check mtimes for staleness
    let mut fresh_entries = Vec::new();
    let mut stale_count = 0;
    for (path, idx_entry) in &index.entries {
        let full_path = format!("{}/{}", root, path);
        let current_mtime = file_mtime(Path::new(&full_path)).unwrap_or(0);
        if current_mtime != idx_entry.mtime {
            stale_count += 1;
            continue;
        }
        let mut entry: Entry = idx_entry.frontmatter.clone().into();
        entry.path = path.clone();
        entry.body = None;
        fresh_entries.push(entry);
    }

    if stale_count > 0 {
        eprintln!(
            "[memory-brain] {} stale entries in index, doing full re-scan",
            stale_count
        );
        let (full_entries, skips) = if use_workspace {
            scan_workspace(root)?
        } else {
            scan_directory(root, "*.md")?
        };
        let new_index = build_index_from_entries(&full_entries, root);
        save_index(&idx_file, &new_index)?;
        return Ok((full_entries, skips));
    }

    eprintln!("[memory-brain] using cached index ({} entries)", fresh_entries.len());
    let mut sorted = fresh_entries;
    sorted.sort_by(|a, b| b.date.cmp(&a.date));
    Ok((sorted, 0))
}

// ── Cache management ────────────────────────────────────────────────────────

fn cache_path(root: &str) -> String {
    format!("{}/.memory-brain-embeddings.json", root)
}

fn load_cache(path: &str) -> Result<EmbeddingCache> {
    let p = Path::new(path);
    if !p.exists() {
        return Ok(EmbeddingCache::default());
    }
    let content = std::fs::read_to_string(p)
        .with_context(|| format!("Failed to read cache: {}", path))?;
    serde_json::from_str(&content)
        .with_context(|| format!("Failed to parse cache JSON: {}", path))
}

fn save_cache(path: &str, cache: &EmbeddingCache) -> Result<()> {
    let content = serde_json::to_string_pretty(cache)?;
    std::fs::write(path, content)
        .with_context(|| format!("Failed to write cache: {}", path))
}

// ── Subcommand: embed --------------------------------------------------------

fn cmd_embed(
    root: &str,
    embed_args: &EmbedArgs,
    ollama_url: &str,
    embed_model: &str,
) -> Result<()> {
    let cache_file = cache_path(root);
    let mut cache = if embed_args.force {
        eprintln!("[memory-brain] Force-rebuilding embedding cache...");
        EmbeddingCache {
            version: 1,
            model: embed_model.to_string(),
            dimensions: 768,
            entries: HashMap::new(),
        }
    } else {
        load_cache(&cache_file).unwrap_or_else(|_| {
            eprintln!("[memory-brain] No existing cache found, building fresh...");
            EmbeddingCache {
                version: 1,
                model: embed_model.to_string(),
                dimensions: 768,
                entries: HashMap::new(),
            }
        })
    };

    let (entries, _skips) = if embed_args.workspace {
        scan_workspace(root)?
    } else {
        scan_directory(root, "*.md")?
    };

    let mut built = 0;
    let mut skipped = 0;
    let mut errors = 0;

    for entry in &entries {
        let full_path = format!("{}/{}", root, entry.path);
        let mtime = file_mtime(Path::new(&full_path)).unwrap_or(0);
        let body_hash = entry.body.as_ref().map(|b| hash_body(b)).unwrap_or(0);

        if let Some(cached) = cache.entries.get(&entry.path) {
            if cached.mtime == mtime && cached.body_hash == body_hash {
                skipped += 1;
                continue;
            }
        }

        let body = match &entry.body {
            Some(b) if !b.trim().is_empty() => b.trim(),
            _ => {
                skipped += 1;
                continue;
            }
        };

        let embed_text = if body.len() > 2000 { &body[..2000] } else { body };

        match call_ollama_embed(ollama_url, embed_model, embed_text) {
            Ok(embedding) => {
                cache.entries.insert(
                    entry.path.clone(),
                    EmbeddingEntry {
                        path: entry.path.clone(),
                        embedding,
                        mtime,
                        tags: entry.tags.clone(),
                        project: entry.project.clone(),
                        body_hash,
                    },
                );
                built += 1;
                eprint!("\r[memory-brain] embedded {}/{} ({} errors)", built + skipped + errors, entries.len(), errors);
            }
            Err(e) => {
                eprintln!("\n[memory-brain] ERROR embedding {}: {}", entry.path, e);
                errors += 1;
            }
        }
    }

    eprintln!("\n[memory-brain] embed complete: {} built, {} skipped, {} errors", built, skipped, errors);

    if built > 0 || cache.entries.is_empty() {
        save_cache(&cache_file, &cache)?;
        eprintln!("[memory-brain] cache saved → {}", cache_file);
    }

    eprintln!(
        "[memory-brain] memory-brain index: {} files, {} in cache",
        entries.len(),
        cache.entries.len()
    );

    Ok(())
}

// ── Subcommand: search (semantic) -------------------------------------------

#[derive(Debug, Serialize, Deserialize)]
struct SemanticResult {
    path: String,
    score: f32,
    tags: Vec<String>,
    project: Option<String>,
    snippet: String,
}

fn cmd_search(
    root: &str,
    search_args: &SearchArgs,
    ollama_url: &str,
    embed_model: &str,
) -> Result<()> {
    let cache_file = cache_path(root);
    let cache = load_cache(&cache_file)?;

    if cache.entries.is_empty() {
        eprintln!("[memory-brain] No embeddings in cache. Run `memory-brain embed` first.");
        bail!("Empty embedding cache");
    }

    let query_text = search_args.query.join(" ");
    eprintln!("[memory-brain] embedding query: \"{}\"", query_text);
    let query_embedding = call_ollama_embed(ollama_url, embed_model, &query_text)
        .context("Failed to embed query. Is Ollama running?")?;
    eprintln!("[memory-brain] query vector: {} dimensions", query_embedding.len());

    let mut results: Vec<SemanticResult> = Vec::new();

    for (path, entry) in &cache.entries {
        if let Some(ref proj) = search_args.project {
            if entry.project.as_deref() != Some(proj.as_str()) {
                continue;
            }
        }
        if !search_args.tags.is_empty() {
            let tag_set: std::collections::HashSet<_> = entry.tags.iter().map(|t| t.to_lowercase()).collect();
            if !search_args.tags.iter().all(|t| tag_set.contains(&t.to_lowercase())) {
                continue;
            }
        }

        let score = cosine_similarity(&query_embedding, &entry.embedding);
        if score >= search_args.threshold {
            let snippet = format!("{} ({})", path, entry.tags.join(", "));
            results.push(SemanticResult {
                path: path.clone(),
                score,
                tags: entry.tags.clone(),
                project: entry.project.clone(),
                snippet,
            });
        }
    }

    results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    results.truncate(search_args.top);

    if search_args.json {
        let json = serde_json::to_string_pretty(&results).unwrap_or_default();
        println!("{}", json);
    } else {
        if results.is_empty() {
            println!("{}", "No matching entries found.".dimmed());
        } else {
            println!("\n{}", "═══ SEMANTIC SEARCH RESULTS ═══".bold().cyan());
            println!("Query: \"{}\"", query_text);
            println!("Model: {}", embed_model);
            println!("{}", "─".repeat(60));

            for (i, r) in results.iter().enumerate() {
                let score_bar = "█".repeat((r.score * 20.0) as usize);
                println!("\n{}. {} [{:.3}]", i + 1, r.path.bold(), r.score);
                println!("   Score: {} {}", score_bar, r.score);
                println!("   Tags: {} | Project: {}", r.tags.join(", "), r.project.as_deref().unwrap_or("-"));
            }
            println!("\n{}", "═".repeat(60));
            eprintln!("\n[memory-brain] {} results from {} cached entries", results.len(), cache.entries.len());
        }
    }

    Ok(())
}

// ── Prompt Generation (local only — no network) ────────────────────────────

fn build_prompt(files: &[Entry], question: &str, max_chars: usize) -> String {
    let context: String = files
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let body = e.body.as_deref().unwrap_or("");
            let truncated = if body.len() > max_chars {
                let mut t = body.chars().take(max_chars).collect::<String>();
                if let Some(pos) = t.rfind(". ") {
                    t.truncate(pos + 1);
                }
                t.push_str("\n\n[--- truncated ---]");
                t
            } else {
                body.to_string()
            };
            format!(
                "### File {} ({}):\nTags: {:?}\nStatus: {}\nProject: {}\n\n{}\n",
                i + 1,
                e.path,
                e.tags,
                e.status.as_deref().unwrap_or(""),
                e.project.as_deref().unwrap_or(""),
                truncated
            )
        })
        .collect();

    format!(
        "You are Jarvis memory assistant. Answer based ONLY on the files below. \
         Do not hallucinate. If the answer isn't in the files, say so directly.\n\n\
         Context files:\n{context}\n\n---\n\nQuestion: {question}"
    )
}

// ── Output ──────────────────────────────────────────────────────────────────

fn output_json(entries: &[Entry]) {
    let json = serde_json::to_string_pretty(entries).unwrap_or_default();
    println!("{json}");
}

fn output_table(entries: &[Entry], show_header: bool) {
    if entries.is_empty() {
        println!("{}", "No entries matched.".dimmed());
        return;
    }

    let w_date = 12;
    let w_src = entries
        .iter()
        .map(|e| e.path.split('/').next().unwrap_or("").len())
        .max()
        .unwrap_or(4)
        .max(9);
    let w_proj = entries
        .iter()
        .map(|e| e.project.as_deref().unwrap_or("").len())
        .max()
        .unwrap_or(4)
        .max(9);
    let w_stat = entries
        .iter()
        .map(|e| e.status.as_deref().unwrap_or("").len())
        .max()
        .unwrap_or(6)
        .max(6);
    let w_tags = entries
        .iter()
        .map(|e| tags_str(&e.tags).len())
        .max()
        .unwrap_or(4)
        .max(4);

    if show_header {
        let hdr = format!(
            "{:<w_date$}  {:<w_src$}  {:<w_proj$}  {:<w_stat$}  {:<w_tags$}  {}",
            "date", "source", "project", "status", "tags", "file",
            w_date = w_date,
            w_src = w_src,
            w_proj = w_proj,
            w_stat = w_stat,
            w_tags = w_tags
        );
        println!("{}", hdr.bold().underline());
    }

    for e in entries {
        let tags = tags_str(&e.tags);
        let date = e.date.as_deref().unwrap_or("");
        let proj = e.project.as_deref().unwrap_or("");
        let stat = e.status.as_deref().unwrap_or("");
        let source = e.path.split('/').next().unwrap_or("");

        let stat_colored = match stat {
            "done" => stat.green(),
            "open" | "todo" => stat.yellow(),
            "archived" | "cancelled" | "canceled" => stat.dimmed(),
            "closed" => stat.blue(),
            _ => stat.white(),
        };

        println!(
            "{:<w_date$}  {:<w_src$}  {:<w_proj$}  {}  {:<w_tags$}  {}",
            date, source, proj, stat_colored, tags, e.path.dimmed(),
            w_date = w_date,
            w_src = w_src,
            w_proj = w_proj,
            w_tags = w_tags
        );
    }

    eprintln!("\n{} entries found", entries.len());
}

fn tags_str(tags: &[String]) -> String {
    if tags.is_empty() {
        return String::new();
    }
    tags.join(", ")
}

// ── Tag/Project listing ─────────────────────────────────────────────────────

fn list_all_tags(entries: &[Entry]) -> Result<()> {
    let all_tags: std::collections::BTreeMap<String, usize> = entries
        .par_iter()
        .flat_map_iter(|e| e.tags.clone().into_iter())
        .fold(
            || std::collections::BTreeMap::new(),
            |mut acc, t| {
                *acc.entry(t.to_lowercase()).or_insert(0) += 1;
                acc
            },
        )
        .reduce(
            || std::collections::BTreeMap::new(),
            |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            },
        );

    let mut tags: Vec<_> = all_tags.iter().collect();
    tags.sort_by(|a, b| b.1.cmp(a.1));
    println!(
        "{} unique tags across {} entries:\n",
        tags.len(),
        entries.len()
    );
    for (tag, count) in &tags {
        println!("  {:20} {}", tag, "█".repeat((**count as f32 / 2.0).ceil() as usize));
    }
    Ok(())
}

fn list_projects(entries: &[Entry]) -> Result<()> {
    let mut projects = std::collections::BTreeMap::<String, usize>::new();
    for e in entries {
        if let Some(ref p) = e.project {
            *projects.entry(p.clone()).or_insert(0) += 1;
        }
    }
    println!("{} projects:\n", projects.len());
    for (proj, count) in &projects {
        if proj.is_empty() {
            continue;
        }
        println!("  {:25} {} entries", proj, count);
    }
    Ok(())
}

fn list_files(entries: &[Entry]) {
    if entries.is_empty() {
        println!("No files found.");
        return;
    }
    for e in entries {
        let size = e.body.as_ref().map(|b| b.len()).unwrap_or(0);
        let date = e.date.as_deref().unwrap_or("no date");
        let tags = tags_str(&e.tags);
        println!(
            "  {:<40} {:>6}B  {}  [{}]",
            e.path, size, date, tags
        );
    }
    eprintln!("\n{} files total", entries.len());
}

// ── Main ────────────────────────────────────────────────────────────────────

fn main() -> Result<()> {
    let args = Cli::parse();
    let root = if args.workspace_root == "." {
        std::env::current_dir()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    } else {
        args.workspace_root.clone()
    };

    let scan_label = if args.workspace { "workspace" } else { &args.path };

    match args.command {
        // ── Index ──────────────────────────────────────────────────────
        BrainCmd::Index(idx) => {
            let use_workspace = idx.workspace || args.workspace;
            let idx_file = index_path(&root);

            if !idx.force && Path::new(&idx_file).exists() {
                let existing = load_index(&idx_file)?;
                if existing.version == 1 && !existing.entries.is_empty() {
                    eprintln!(
                        "[memory-brain] index already exists with {} entries",
                        existing.entries.len()
                    );
                    eprintln!("Use --force to rebuild.");
                    return Ok(());
                }
            }

            let index = build_index(&root, use_workspace)?;
            save_index(&idx_file, &index)?;
            eprintln!("[memory-brain] index saved → {}", idx_file);
            eprintln!("[memory-brain] {} entries indexed", index.entries.len());
        }

        // ── Filter ────────────────────────────────────────────────────
        BrainCmd::Filter(f) => {
            let use_workspace = f.workspace || args.workspace;
            let (entries, _skips) = resolve_entries(&root, use_workspace, f.rebuild_index)?;
            eprintln!("[memory-brain] scanned {} → {} entries", scan_label, entries.len());

            let filtered = filter_entries(entries, &f);
            if filtered.is_empty() {
                eprintln!("{}", "No entries matched.".dimmed());
            }
            if f.json {
                output_json(&filtered);
            } else {
                output_table(&filtered, f.header);
            }
        }

        // ── Prompt ────────────────────────────────────────────────────
        BrainCmd::Prompt(p) => {
            let use_workspace = p.workspace || args.workspace;
            let (entries, _skips) = resolve_entries(&root, use_workspace, p.rebuild_index)?;
            eprintln!("[memory-brain] scanned {} → {} entries", scan_label, entries.len());

            let filter_args = FilterArgs {
                tags: p.tags.clone(),
                project: p.project.clone(),
                status: p.status.clone(),
                date_after: None,
                date_before: None,
                alias: None,
                search: p.search.clone(),
                json: false,
                header: false,
                limit: Some(p.max_files),
                workspace: false,
                rebuild_index: false,
                no_index: false,
            };
            let filtered = filter_entries(entries.clone(), &filter_args);

            if filtered.is_empty() {
                eprintln!("{}", "No matching files found. Nothing to build prompt from.".dimmed());
                return Ok(());
            }

            // For prompt, we need the actual body content — re-scan files that were loaded from index (body = None)
            let mut enriched = Vec::new();
            for entry in &filtered {
                if entry.body.is_some() {
                    enriched.push(entry.clone());
                } else {
                    let full_path = format!("{}/{}", root, entry.path);
                    if let Ok((_fm, body)) = parse_file(Path::new(&full_path)) {
                        let mut e = entry.clone();
                        e.body = Some(body);
                        enriched.push(e);
                    }
                }
            }

            let question = p.question.join(" ");
            let prompt = build_prompt(&enriched, &question, p.max_chars);

            {
                println!("\n{}", "═══ MEMORY PROMPT ═══".bold().cyan());
                println!("Source files: {}", enriched.len());
                println!("{}", "─".repeat(60));
                println!("{prompt}");
                println!("{}", "═".repeat(60));
                eprintln!("\nCopy above prompt into your LLM of choice.");
            }
        }

        // ── Search (semantic via Ollama embeddings) ────────────────────
        BrainCmd::Search(s) => {
            cmd_search(&root, &s, &args.ollama_url, &args.embed_model)?;
        }

        // ── Embed (build/rebuild embedding cache) ──────────────────────
        BrainCmd::Embed(e) => {
            let use_workspace = e.workspace || args.workspace;
            cmd_embed(&root, &e, &args.ollama_url, &args.embed_model)?;

            let (entries, _skips) = resolve_entries(&root, use_workspace, false)?;
            let cache = load_cache(&cache_path(&root))?;
            eprintln!("[memory-brain] {} files indexed, {} embeddings cached", entries.len(), cache.entries.len());
        }

        // ── Tags ───────────────────────────────────────────────────────
        BrainCmd::Tags => {
            let (entries, _skips) = resolve_entries(&root, args.workspace, false)?;
            eprintln!("[memory-brain] scanned {} → {} entries", scan_label, entries.len());
            list_all_tags(&entries)?;
        }

        // ── Projects ───────────────────────────────────────────────────
        BrainCmd::Projects => {
            let (entries, _skips) = resolve_entries(&root, args.workspace, false)?;
            eprintln!("[memory-brain] scanned {} → {} entries", scan_label, entries.len());
            list_projects(&entries)?;
        }

        // ── Raw JSON ───────────────────────────────────────────────────
        BrainCmd::Raw(r) => {
            let use_workspace = r.workspace || args.workspace;
            let (entries, _skips) = resolve_entries(&root, use_workspace, r.rebuild_index)?;
            eprintln!("[memory-brain] scanned {} → {} entries", scan_label, entries.len());

            let filter_args = FilterArgs {
                tags: r.tags,
                project: r.project,
                status: r.status,
                date_after: None,
                date_before: None,
                alias: None,
                search: None,
                json: false,
                header: false,
                limit: None,
                workspace: false,
                rebuild_index: false,
                no_index: false,
            };
            let filtered = filter_entries(entries, &filter_args);
            let json = serde_json::to_string_pretty(&filtered).unwrap_or_default();
            println!("{json}");
        }

        // ── Files ──────────────────────────────────────────────────────
        BrainCmd::Files => {
            let (entries, _skips) = resolve_entries(&root, args.workspace, false)?;
            eprintln!("[memory-brain] scanned {} → {} entries", scan_label, entries.len());
            list_files(&entries);
        }
    }

    Ok(())
}