//! InklingEngine training: `inkling train MODEL --data X` loads a dataset (a Hugging Face id or local files),
//! recognizes its format, renders it with the model's chat template, previews what training will see (`--dry-run`
//! stops there) and trains a LoRA adapter on the GPU (run.rs, inkling_engine::train).

pub mod adapter;
pub mod detect;
pub mod examples;
pub mod hf;
pub mod rows;
pub mod run;

use anyhow::{Context, Result, bail};
use detect::{Format, Item};
use examples::{Example, Options};
use serde_json::Value;
use std::io::IsTerminal;
use std::path::Path;

pub const USAGE: &str = "usage: inkling train MODEL.gguf --data DATA [--out ADAPTER.gguf] [options]
  DATA: a Hugging Face dataset id (owner/name) or a local .json/.jsonl/.parquet/.txt file or folder
  --out FILE        the adapter to write (default: DATASET-lora.gguf); use it with --lora FILE
  --dry-run         check and preview the data only
 data:
  --config NAME     subset of a Hugging Face dataset (default: `default`, else the first)
  --split NAME      split (default: train)
  --max-len N       longest example in tokens (default 2048); longer conversations end at the last answer that fits
  --effort E        reasoning effort written into the prompts (default: the model's default, 0.9)
  --limit N         read at most N rows
  --show N          rendered examples to show (default 2)
 training:
  --epochs N        passes over the data (default 1; fractions allowed)
  --steps N         stop after N optimizer steps instead
  --batch N         examples per optimizer step (default 8)
  --lr X            peak learning rate (default 2e-4), warmup then cosine decay to a tenth
  --rank N          LoRA rank (default 16), on attention q, k, v and output of every layer
  --alpha X         LoRA alpha (default 2 x rank)
  --save-every N    also save the adapter every N steps (default 100)
  --seed N          shuffling and initialization (default 0)";

/// Everything the preview reports.
pub struct Loaded {
    pub source: String,
    pub fetched: Option<hf::Fetched>,
    pub format: Format,
    pub rows: usize,
    pub examples: Vec<Example>,
    pub skipped: Vec<(usize, String)>,
    pub duplicates: usize,
    pub effort_note: String,
    /// files with other columns that were left out: (file name, format)
    pub other_files: Vec<(String, String)>,
}

pub struct Args {
    pub model: String,
    pub data: String,
    pub config: Option<String>,
    pub split: Option<String>,
    pub max_len: usize,
    pub effort: Option<Value>,
    pub limit: usize,
    pub show: usize,
    pub dry_run: bool,
    pub out: Option<String>,
    pub epochs: f32,
    pub steps: Option<usize>,
    pub batch: usize,
    pub lr: f32,
    pub rank: usize,
    pub alpha: Option<f32>,
    pub save_every: usize,
    pub seed: u64,
}

pub fn parse_args(args: &[String]) -> Result<Args> {
    let mut a = Args { model: String::new(), data: String::new(), config: None, split: None, max_len: 2048, effort: None, limit: usize::MAX, show: 2, dry_run: false,
        out: None, epochs: 1.0, steps: None, batch: 8, lr: 2e-4, rank: 16, alpha: None, save_every: 100, seed: 0,
    };
    let mut it = args.iter();
    while let Some(f) = it.next() {
        let (name, inline) = match f.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n.to_owned(), Some(v.to_owned())),
            _ => (f.clone(), None),
        };
        let mut val = || inline.clone().or_else(|| it.next().cloned()).with_context(|| format!("{name} needs a value\n{USAGE}"));
        match name.as_str() {
            "--data" => a.data = val()?,
            "--config" | "--subset" => a.config = Some(val()?),
            "--split" => a.split = Some(val()?),
            "--max-len" => a.max_len = val()?.parse().context("--max-len: expected a number of tokens")?,
            "--effort" => {
                let v = val()?;
                a.effort = Some(v.parse::<f64>().map(Value::from).unwrap_or(Value::from(v)));
            }
            "--limit" => a.limit = val()?.parse().context("--limit: expected a number of rows")?,
            "--show" => a.show = val()?.parse().context("--show: expected a number")?,
            "--dry-run" => a.dry_run = true,
            "--out" | "-o" => a.out = Some(val()?),
            "--epochs" => a.epochs = val()?.parse().context("--epochs: expected a number")?,
            "--steps" => a.steps = Some(val()?.parse().context("--steps: expected a number")?),
            "--batch" => a.batch = val()?.parse().context("--batch: expected a number")?,
            "--lr" => a.lr = val()?.parse().context("--lr: expected a number")?,
            "--rank" => a.rank = val()?.parse().context("--rank: expected a number")?,
            "--alpha" => a.alpha = Some(val()?.parse().context("--alpha: expected a number")?),
            "--save-every" => a.save_every = val()?.parse().context("--save-every: expected a number")?,
            "--seed" => a.seed = val()?.parse().context("--seed: expected a number")?,
            "-h" | "--help" => bail!("{USAGE}"),
            s if s.starts_with("--") => bail!("train: unknown option `{s}`\n{USAGE}"),
            s if a.model.is_empty() => a.model = s.to_owned(),
            s => bail!("train: unexpected argument `{s}`\n{USAGE}"),
        }
    }
    if a.model.is_empty() || a.data.is_empty() {
        bail!("{USAGE}");
    }
    if a.max_len < 64 {
        bail!("--max-len: at least 64 tokens");
    }
    if a.batch == 0 || a.rank == 0 || a.rank > 256 || !(a.epochs > 0.0) || !(a.lr > 0.0) {
        bail!("train: --batch and --rank (at most 256) must be positive, and so must --epochs and --lr");
    }
    Ok(a)
}

/// Load, detect, convert, render and tokenize.
pub fn load(tok: &inkling_core::Tokenizer, a: &Args) -> Result<Loaded> {
    let local = Path::new(&a.data);
    let (files, fetched, source) = if local.exists() {
        (rows::files(local)?, None, local.display().to_string())
    } else if let Some(id) = hf::parse_id(&a.data) {
        eprintln!("fetching {id} from Hugging Face ...");
        let f = hf::fetch(&id, a.config.as_deref(), a.split.as_deref())?;
        (f.files.clone(), Some(f), id)
    } else {
        bail!("--data {}: no such file or folder, and not a Hugging Face dataset id (owner/name)", a.data);
    };
    let t0 = std::time::Instant::now();
    let (rows, format, other_files) = read_group(&files, a.limit).map_err(|e| anyhow::anyhow!("{source}: {e}"))?;
    let t_read = t0.elapsed().as_secs_f64();
    let mut items = Vec::new();
    let mut skipped = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        match detect::convert(&format, r) {
            Ok(it) => items.push((i, it)),
            Err(why) => skipped.push((i, why)),
        }
    }
    let with_reasoning = items.iter().filter(|(_, it)| matches!(it, Item::Chat { messages, .. } if messages.iter().any(|m| m.get("reasoning_content").is_some()))).count();
    let opt = Options { max_len: a.max_len, effort: a.effort.clone() };
    let t1 = std::time::Instant::now();
    let (mut examples, more) = examples::build_all(tok, &items, &opt);
    eprintln!("(read {t_read:.1} s, converted {:.1} s, tokenized {:.1} s)", (t1 - t0).as_secs_f64() - t_read, t1.elapsed().as_secs_f64());
    skipped.extend(more);
    skipped.sort_by_key(|s| s.0);
    // exact duplicates teach the same thing twice
    let mut seen = std::collections::HashSet::new();
    let before = examples.len();
    examples.retain(|e| {
        use std::hash::{Hash, Hasher};
        // 64-bit SipHash of the tokens: a false match is vanishingly unlikely
        let mut h = std::hash::DefaultHasher::new();
        e.tokens.hash(&mut h);
        seen.insert(h.finish())
    });
    let duplicates = before - examples.len();
    let effort_note = match (&a.effort, matches!(format, Format::Text { .. })) {
        (_, true) => "plain text: no chat template".to_owned(),
        (Some(e), _) => format!("reasoning effort {e} in every prompt (--effort)"),
        (None, _) if with_reasoning == 0 => "default reasoning effort (0.9); the answers have no reasoning".to_owned(),
        (None, _) if with_reasoning == items.len() => "default reasoning effort (0.9); the answers include reasoning".to_owned(),
        (None, _) => format!("default reasoning effort (0.9); {with_reasoning} of {} conversations include reasoning", items.len()),
    };
    Ok(Loaded { source, fetched, format, rows: rows.len(), examples, skipped, duplicates, effort_note, other_files })
}

/// Read the files. Files whose columns differ hold different data (a repo with a classifier set next to a writer set,
/// say): they are grouped by their columns, and the group with conversations or request / answer pairs is used
/// (plain text only when there is nothing else; the most rows on a tie). Returns the rows, their format and the files
/// left out.
fn read_group(files: &[std::path::PathBuf], limit: usize) -> Result<(Vec<Value>, Format, Vec<(String, String)>)> {
    let name = |f: &std::path::PathBuf| f.file_name().map(|n| n.to_string_lossy().rsplit("__").next().unwrap_or_default().to_owned()).unwrap_or_default();
    let mut groups: Vec<(Vec<String>, Vec<std::path::PathBuf>, Vec<Value>)> = Vec::new();
    if files.len() == 1 {
        groups.push((vec![], files.to_vec(), rows::read(files, limit)?));
    } else {
        for f in files {
            let rows = rows::read(std::slice::from_ref(f), limit)?;
            let mut cols: Vec<String> = rows.iter().take(50).filter_map(Value::as_object).flat_map(|m| m.keys().cloned()).collect();
            cols.sort();
            cols.dedup();
            match groups.iter_mut().find(|g| g.0 == cols) {
                Some(g) => {
                    g.1.push(f.clone());
                    g.2.extend(rows);
                }
                None => groups.push((cols, vec![f.clone()], rows)),
            }
        }
    }
    let mut scored = Vec::new();
    for (_, fs, rows) in groups {
        if rows.is_empty() {
            continue;
        }
        let fmt = detect::detect(&rows);
        let score = match &fmt {
            Ok(Format::Text { .. }) => 1,
            Ok(_) => 2,
            Err(_) => 0,
        };
        scored.push((score, rows.len(), fs, rows, fmt));
    }
    if scored.is_empty() {
        bail!("no rows");
    }
    scored.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
    let mut it = scored.into_iter();
    let (_, _, _, mut rows, fmt) = it.next().unwrap();
    let others = it.flat_map(|(_, _, fs, _, f)| {
        let d = f.map(|f| f.describe().split(" (").next().unwrap_or_default().to_owned()).unwrap_or_else(|e| e);
        fs.iter().map(|x| (name(x), d.clone())).collect::<Vec<_>>()
    });
    let others: Vec<(String, String)> = others.collect();
    rows.truncate(limit);
    Ok((rows, fmt.map_err(|e| anyhow::anyhow!(e))?, others))
}

pub(crate) fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn tokens_h(n: usize) -> String {
    match n {
        0..10_000 => thousands(n),
        10_000..10_000_000 => format!("{:.0}k", n as f64 / 1e3),
        _ => format!("{:.1}M", n as f64 / 1e6),
    }
}

/// Shorten long pieces of a rendered example for display.
fn shorten(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_owned();
    }
    let head: String = s.chars().take(max * 2 / 3).collect();
    let tail_n = max / 4;
    let total = s.chars().count();
    let tail: String = s.chars().skip(total - tail_n).collect();
    format!("{head} [... {} characters ...] {tail}", thousands(total - head.chars().count() - tail_n))
}

/// The rendered example with the trained parts highlighted (green on a terminal, else between ⟦ ⟧).
fn show_example(e: &Example, color: bool) -> String {
    let mut out = String::new();
    let mut at = 0;
    let mut pieces: Vec<(bool, &str)> = Vec::new();
    for r in &e.text_train {
        if r.start > at {
            pieces.push((false, &e.text[at..r.start]));
        }
        pieces.push((true, &e.text[r.clone()]));
        at = r.end;
    }
    if at < e.text.len() {
        pieces.push((false, &e.text[at..]));
    }
    for (train, p) in pieces {
        // each message shortened on its own, with a line break after it (for reading only)
        let mut shown = String::new();
        for msg in p.split_inclusive("<|end_message|>") {
            let (body, end) = match msg.strip_suffix("<|end_message|>") {
                Some(b) => (b, "<|end_message|>\n"),
                None => (msg, ""),
            };
            shown += &shorten(body, if train { 700 } else { 400 });
            shown += end;
        }
        let shown = shown.replace("<|content_model_end_sampling|>", "<|content_model_end_sampling|>\n");
        let (body, nl) = match shown.strip_suffix('\n') {
            Some(b) => (b, "\n"),
            None => (shown.as_str(), ""),
        };
        match (train, color) {
            (true, true) => out += &format!("\x1b[32m{body}\x1b[0m{nl}"),
            (false, true) => out += &format!("\x1b[90m{body}\x1b[0m{nl}"),
            (true, false) => out += &format!("⟦{body}⟧{nl}"),
            (false, false) => out += &shown,
        }
    }
    out
}

pub fn preview(l: &Loaded, show: usize, max_len: usize) {
    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let label = |s: &str| if color { format!("\x1b[1m{s:<10}\x1b[0m") } else { format!("{s:<10}") };
    println!();
    match &l.fetched {
        Some(f) => {
            println!("{}{} (subset {}, split {}){}", label("Dataset"), f.id, f.config, f.split, if f.offline { ", offline: cached copy" } else { "" });
            if f.configs.len() > 1 {
                println!("{}{} (choose with --config)", label("Subsets"), f.configs.join(", "));
            }
            if f.splits.len() > 1 {
                println!("{}{} (choose with --split)", label("Splits"), f.splits.join(", "));
            }
            let lic = match &f.license {
                Some(l) => l.clone(),
                None if f.offline => "unknown (offline)".into(),
                None => "not stated on the dataset card: check it before you share an adapter trained on it".into(),
            };
            println!("{}{lic}", label("License"));
            if let Some(g) = &f.gated {
                println!("{}gated ({g}): its terms apply to what you train", label(""));
            }
            if f.partial {
                println!("{}very large dataset: Hugging Face converted only its first part, which is used", label(""));
            }
        }
        None => println!("{}{}", label("Data"), l.source),
    }
    println!("{}{}", label("Format"), l.format.describe());
    if !l.other_files.is_empty() {
        let list: Vec<String> = l.other_files.iter().map(|(f, d)| format!("{f} ({d})")).collect();
        println!("{}left out, different columns: {}; --config NAME picks files by name", label(""), list.join(", "));
    }
    let kept = l.examples.iter().map(|e| e.row).collect::<std::collections::HashSet<_>>().len();
    let mut rows_line = format!("{} read, {} kept", thousands(l.rows), thousands(kept));
    if !l.skipped.is_empty() {
        rows_line += &format!(", {} skipped", thousands(l.skipped.len()));
    }
    if l.duplicates > 0 {
        rows_line += &format!(", {} duplicates removed", thousands(l.duplicates));
    }
    if l.examples.len() != kept {
        rows_line += &format!(" ({} examples)", thousands(l.examples.len()));
    }
    println!("{}{rows_line}", label("Rows"));
    if !l.skipped.is_empty() {
        let mut why: Vec<(&str, usize, usize)> = Vec::new();
        for (row, w) in &l.skipped {
            match why.iter_mut().find(|x| x.0 == w) {
                Some(x) => x.1 += 1,
                None => why.push((w, 1, *row)),
            }
        }
        why.sort_by(|a, b| b.1.cmp(&a.1));
        for (i, (w, n, row)) in why.iter().take(8).enumerate() {
            println!("{}{:>6}  {w} (e.g. row {row})", label(if i == 0 { "Skipped" } else { "" }), thousands(*n));
        }
    }
    if l.examples.is_empty() {
        println!("\nNothing to train on.");
        return;
    }
    let total: usize = l.examples.iter().map(|e| e.tokens.len()).sum();
    let trained: usize = l.examples.iter().map(Example::n_train).sum();
    let mut lens: Vec<usize> = l.examples.iter().map(|e| e.tokens.len()).collect();
    lens.sort();
    let pct = |p: f64| lens[((lens.len() - 1) as f64 * p).round() as usize];
    println!(
        "{}{} in all, {} trained ({:.0}%); per example: median {}, 95% under {}, longest {}",
        label("Tokens"),
        tokens_h(total),
        tokens_h(trained),
        100.0 * trained as f64 / total as f64,
        thousands(pct(0.5)),
        thousands(pct(0.95)),
        thousands(*lens.last().unwrap())
    );
    if matches!(l.format, Format::Text { .. }) {
        let split: std::collections::HashSet<usize> = l.examples.iter().filter(|e| e.truncated).map(|e| e.row).collect();
        if !split.is_empty() {
            println!("{}{} documents split into pieces of --max-len {} tokens", label(""), thousands(split.len()), thousands(max_len));
        }
    } else {
        let truncated = l.examples.iter().filter(|e| e.truncated).count();
        if truncated > 0 {
            println!("{}{} conversations cut to --max-len {} at the end of an answer", label(""), thousands(truncated), thousands(max_len));
        }
    }
    println!("{}{}", label("Prompts"), l.effort_note);
    // warnings
    let mut warn = Vec::new();
    if l.examples.len() < 100 {
        warn.push(format!("only {} examples: an adapter needs a few hundred to learn a style reliably", l.examples.len()));
    }
    if l.skipped.len() * 5 > l.rows {
        warn.push(format!("{:.0}% of the rows were skipped: check the reasons above", 100.0 * l.skipped.len() as f64 / l.rows as f64));
    }
    for w in &warn {
        println!("{}{w}", label("Warning"));
    }
    // examples, spread over the dataset
    let n = show.min(l.examples.len());
    for k in 0..n {
        let i = if n == 1 { 0 } else { k * (l.examples.len() - 1) / (n - 1) };
        let e = &l.examples[i];
        let head = format!("example {} (row {}, {} tokens, {} trained)", k + 1, e.row, thousands(e.tokens.len()), thousands(e.n_train()));
        println!("\n{}", if color { format!("\x1b[1m── {head} ──\x1b[0m") } else { format!("── {head} ──") });
        println!("{}", show_example(e, color).trim_end());
    }
    if n > 0 {
        println!("\n{}", if color { "The model learns to write the green parts." } else { "The model learns to write the parts between ⟦ ⟧." });
    }
}

/// `inkling train ...`
pub fn cli(args: &[String]) -> Result<()> {
    let a = parse_args(args)?;
    let g = inkling_core::Gguf::open(&a.model)?;
    let tok = inkling_core::Tokenizer::from_gguf(&g)?;
    let t0 = std::time::Instant::now();
    let l = load(&tok, &a)?;
    preview(&l, a.show, a.max_len);
    eprintln!("\n(loaded and tokenized in {:.1} s)", t0.elapsed().as_secs_f64());
    if a.dry_run {
        return Ok(());
    }
    let out = match &a.out {
        Some(o) => std::path::PathBuf::from(o),
        None => {
            let base = l.source.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next().unwrap_or("data");
            let base = base.split('.').next().unwrap_or(base);
            let clean: String = base.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
            std::path::PathBuf::from(format!("{}-lora.gguf", if clean.is_empty() { "adapter".into() } else { clean }))
        }
    };
    println!();
    let h = run::Hyper {
        rank: a.rank,
        alpha: a.alpha.unwrap_or(2.0 * a.rank as f32),
        lr: a.lr,
        epochs: a.epochs,
        batch: a.batch,
        steps: a.steps,
        save_every: a.save_every,
        seed: a.seed,
        out,
    };
    drop(g);
    run::train(&a.model, l.examples, &l.source, &h)
}
