//! Read dataset rows (JSON objects) from local files: JSON (an array, or an object holding one), JSONL, parquet, and
//! plain text (.txt/.md: one row per file, `{"text": ...}`). A folder reads every such file in it, sorted by name.

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

const EXTS: [&str; 6] = ["json", "jsonl", "ndjson", "parquet", "txt", "md"];

fn ext(p: &Path) -> String {
    p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// The data files of a path: the file itself, or the supported files under a folder (recursively).
pub fn files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_owned()]);
    }
    let mut out = Vec::new();
    let mut stack = vec![path.to_owned()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).with_context(|| format!("reading folder {}", d.display()))? {
            let p = e?.path();
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            if name.starts_with('.') || name.eq_ignore_ascii_case("README.md") {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
            } else if EXTS.contains(&ext(&p).as_str()) {
                out.push(p);
            }
        }
    }
    out.sort();
    if out.is_empty() {
        bail!("{}: no data files (.json, .jsonl, .parquet, .txt, .md)", path.display());
    }
    Ok(out)
}

/// Read every row of the files, at most `limit` in total.
pub fn read(files: &[PathBuf], limit: usize) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for f in files {
        if rows.len() >= limit {
            break;
        }
        let before = rows.len();
        match ext(f).as_str() {
            "parquet" => read_parquet(f, &mut rows, limit)?,
            "txt" | "md" => {
                let text = std::fs::read_to_string(f).with_context(|| format!("{}: not UTF-8 text", f.display()))?;
                let mut m = Map::new();
                m.insert("text".into(), Value::String(text));
                rows.push(Value::Object(m));
            }
            _ => read_json(f, &mut rows, limit)?,
        }
        if rows.len() == before {
            eprintln!("note: {} has no rows", f.display());
        }
    }
    rows.truncate(limit);
    Ok(rows)
}

fn read_json(f: &Path, rows: &mut Vec<Value>, limit: usize) -> Result<()> {
    let text = std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?;
    let t = text.trim_start_matches('\u{feff}').trim_start();
    let is_lines = matches!(ext(f).as_str(), "jsonl" | "ndjson");
    if !is_lines && (t.starts_with('[') || t.starts_with('{')) {
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            match v {
                Value::Array(a) => {
                    rows.extend(a.into_iter().take(limit.saturating_sub(rows.len())));
                    return Ok(());
                }
                Value::Object(m) => {
                    // {"data": [...]} / {"train": [...]}: the largest array of objects inside
                    let inner = m.iter().filter_map(|(k, v)| v.as_array().filter(|a| a.first().is_some_and(Value::is_object)).map(|a| (k.clone(), a.len()))).max_by_key(|(_, n)| *n);
                    if let Some((k, _)) = inner {
                        let Some(Value::Array(a)) = m.into_iter().find(|(kk, _)| *kk == k).map(|(_, v)| v) else { unreachable!() };
                        rows.extend(a.into_iter().take(limit.saturating_sub(rows.len())));
                    } else {
                        rows.push(Value::Object(m));
                    }
                    return Ok(());
                }
                _ => bail!("{}: expected JSON objects", f.display()),
            }
        }
    }
    // JSON lines
    for (i, line) in t.lines().enumerate() {
        if rows.len() >= limit {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).with_context(|| format!("{} line {}: not valid JSON", f.display(), i + 1))?;
        rows.push(v);
    }
    Ok(())
}

fn read_parquet(f: &Path, rows: &mut Vec<Value>, limit: usize) -> Result<()> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let file = std::fs::File::open(f).with_context(|| format!("opening {}", f.display()))?;
    let reader = SerializedFileReader::new(file).with_context(|| format!("{}: not a parquet file", f.display()))?;
    for row in reader.get_row_iter(None)? {
        if rows.len() >= limit {
            break;
        }
        rows.push(row.with_context(|| format!("reading {}", f.display()))?.to_json_value());
    }
    Ok(())
}
