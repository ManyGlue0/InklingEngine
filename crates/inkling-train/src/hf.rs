//! Hugging Face datasets: resolve a repo id to data files and download them to a local cache.
//!
//! The datasets server converts every public dataset to parquet (`refs/convert/parquet`), one set of files per
//! subset ("config") and split, so one reader covers JSON, CSV and script datasets alike. When it has no conversion
//! the repo's own JSON/JSONL/parquet files are used. Gated and private datasets need `HF_TOKEN` (or the token file
//! `huggingface-cli login` writes).

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// A downloaded dataset split.
#[derive(Debug, Clone)]
pub struct Fetched {
    pub id: String,
    pub config: String,
    pub split: String,
    pub files: Vec<PathBuf>,
    /// from the dataset card
    pub license: Option<String>,
    /// "auto" or "manual" when the dataset is gated
    pub gated: Option<String>,
    /// every subset and split the dataset has (to tell the user what else there is)
    pub configs: Vec<String>,
    pub splits: Vec<String>,
    /// the datasets server converted only the first part of a very large dataset
    pub partial: bool,
    /// the network failed and the cached copy was used
    pub offline: bool,
}

/// Is `s` a Hugging Face dataset id (`owner/name`, or a huggingface.co/datasets URL)? Returns the id.
pub fn parse_id(s: &str) -> Option<String> {
    let s = s.trim().trim_end_matches('/');
    let s = s
        .strip_prefix("https://huggingface.co/datasets/")
        .or_else(|| s.strip_prefix("http://huggingface.co/datasets/"))
        .or_else(|| s.strip_prefix("huggingface.co/datasets/"))
        .or_else(|| s.strip_prefix("hf://datasets/"))
        .unwrap_or(s);
    let mut parts = s.split('/');
    let (owner, name) = (parts.next()?, parts.next()?);
    let ok = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) && !p.starts_with('.');
    // a URL may continue with /tree/main/... or /viewer/...: keep only owner/name
    (ok(owner) && ok(name)).then(|| format!("{owner}/{name}"))
}

pub fn cache_root() -> PathBuf {
    if let Some(p) = std::env::var_os("INKLING_CACHE") {
        return PathBuf::from(p);
    }
    #[cfg(windows)]
    if let Some(p) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(p).join("inkling");
    }
    if let Some(p) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(p).join("inkling");
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_default();
    PathBuf::from(home).join(".cache").join("inkling")
}

fn token() -> Option<String> {
    for v in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(t) = std::env::var(v) {
            if !t.trim().is_empty() {
                return Some(t.trim().to_owned());
            }
        }
    }
    let file = match std::env::var_os("HF_TOKEN_PATH") {
        Some(p) => PathBuf::from(p),
        None => {
            let hf_home = std::env::var_os("HF_HOME").map(PathBuf::from).unwrap_or_else(|| {
                let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_default();
                PathBuf::from(home).join(".cache").join("huggingface")
            });
            hf_home.join("token")
        }
    };
    std::fs::read_to_string(file).ok().map(|t| t.trim().to_owned()).filter(|t| !t.is_empty())
}

struct Client {
    agent: ureq::Agent,
    token: Option<String>,
}

impl Client {
    fn new() -> Self {
        // the process-wide TLS provider (ureq has no built-in one with these features); an error means one is set.
        // ring is deprecated only for lacking post-quantum key exchange, which dataset downloads do not need
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .user_agent(concat!("inkling/", env!("CARGO_PKG_VERSION")))
            .timeout_connect(Some(std::time::Duration::from_secs(20)))
            .http_status_as_error(false)
            .build()
            .into();
        Client { agent, token: token() }
    }

    fn get(&self, url: &str) -> Result<ureq::http::Response<ureq::Body>> {
        let mut req = self.agent.get(url);
        if let Some(t) = &self.token {
            req = req.header("Authorization", format!("Bearer {t}"));
        }
        req.call().map_err(|e| anyhow!("{url}: {e}"))
    }

    fn json(&self, url: &str) -> Result<(u16, Value)> {
        let mut resp = self.get(url)?;
        let status = resp.status().as_u16();
        let text = resp.body_mut().with_config().limit(256 << 20).read_to_string().with_context(|| format!("reading {url}"))?;
        let v = serde_json::from_str(&text).unwrap_or(Value::Null);
        Ok((status, v))
    }
}

fn status_error(id: &str, status: u16, has_token: bool) -> anyhow::Error {
    match status {
        401 | 403 if has_token => anyhow!(
            "{id}: access denied. If the dataset is gated, open https://huggingface.co/datasets/{id} and accept its terms with the account of your HF_TOKEN"
        ),
        401 | 403 | 404 if !has_token => anyhow!(
            "{id}: not found. Check the name; a private or gated dataset needs a token: set HF_TOKEN (from https://huggingface.co/settings/tokens) and accept the terms on the dataset page"
        ),
        404 => anyhow!("{id}: dataset not found (check the name)"),
        s => anyhow!("{id}: Hugging Face answered HTTP {s}"),
    }
}

fn license_of(info: &Value) -> Option<String> {
    let card = info.get("cardData")?;
    match card.get("license")? {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => Some(a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")).filter(|s| !s.is_empty()),
        _ => None,
    }
}

fn pick<'a>(names: &'a [String], wanted: Option<&str>, prefer: &[&str], what: &str) -> Result<&'a str> {
    if let Some(w) = wanted {
        return names.iter().find(|n| *n == w).map(String::as_str).ok_or_else(|| anyhow!("no {what} `{w}` (available: {})", names.join(", ")));
    }
    for p in prefer {
        if let Some(n) = names.iter().find(|n| n == p) {
            return Ok(n);
        }
    }
    if what == "split" {
        // fine-tuning data first (ultrachat has train_sft and train_gen)
        let train = |n: &&String| n.contains("train");
        if let Some(n) = names.iter().filter(train).find(|n| n.contains("sft")).or_else(|| names.iter().find(train)) {
            return Ok(n);
        }
    }
    names.first().map(String::as_str).ok_or_else(|| anyhow!("the dataset has no {what}"))
}

fn uniq(v: impl Iterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in v {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

fn safe(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect()
}

/// Download `url` to `dest` (through a `.part` file), printing progress. Skips files already complete.
fn download(client: &Client, url: &str, dest: &Path, size: Option<u64>) -> Result<()> {
    if let (Ok(m), Some(s)) = (std::fs::metadata(dest), size) {
        if m.len() == s {
            return Ok(());
        }
    } else if size.is_none() && dest.exists() {
        return Ok(());
    }
    std::fs::create_dir_all(dest.parent().unwrap())?;
    let mut resp = client.get(url)?;
    let status = resp.status().as_u16();
    if status != 200 {
        bail!("{url}: HTTP {status}");
    }
    let total = size.or_else(|| resp.body().content_length());
    let part = dest.with_extension("part");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&part).with_context(|| format!("creating {}", part.display()))?);
    let mut reader = resp.body_mut().with_config().limit(u64::MAX).reader();
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut shown) = (0u64, 0u64);
    let name = dest.file_name().unwrap().to_string_lossy().into_owned();
    loop {
        let n = reader.read(&mut buf).with_context(|| format!("downloading {url}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        if done - shown >= 8 << 20 {
            shown = done;
            match total {
                Some(t) => eprint!("\r  downloading {name}: {:.0} / {:.0} MB   ", done as f64 / 1e6, t as f64 / 1e6),
                None => eprint!("\r  downloading {name}: {:.0} MB   ", done as f64 / 1e6),
            }
        }
    }
    out.flush()?;
    drop(out);
    if shown > 0 {
        eprintln!("\r  downloading {name}: {:.0} MB, done          ", done as f64 / 1e6);
    }
    // the size the datasets server lists (Content-Length may be the compressed size)
    if let Some(t) = size {
        ensure_len(&part, t)?;
    }
    std::fs::rename(&part, dest)?;
    Ok(())
}

fn ensure_len(p: &Path, want: u64) -> Result<()> {
    let got = std::fs::metadata(p)?.len();
    if got != want {
        bail!("download of {} stopped at {got} of {want} bytes; run again to retry", p.display());
    }
    Ok(())
}

/// Resolve and download one split of a Hugging Face dataset.
pub fn fetch(id: &str, config: Option<&str>, split: Option<&str>) -> Result<Fetched> {
    let client = Client::new();
    let dir = cache_root().join("datasets").join(safe(&id.replace('/', "__")));
    let info = match client.json(&format!("https://huggingface.co/api/datasets/{id}")) {
        Ok((200, v)) => v,
        Ok((s, _)) => return Err(status_error(id, s, client.token.is_some())),
        Err(e) => return offline(id, &dir, config, split).ok_or(e),
    };
    let license = license_of(&info);
    let gated = match info.get("gated") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Bool(true)) => Some("yes".into()),
        _ => None,
    };
    // 1. the datasets server's parquet conversion
    let (status, pq) = client.json(&format!("https://datasets-server.huggingface.co/parquet?dataset={id}"))?;
    let files = pq.get("parquet_files").and_then(Value::as_array).filter(|f| !f.is_empty());
    if let (200, Some(files)) = (status, files) {
        let s = |f: &Value, k: &str| f.get(k).and_then(Value::as_str).unwrap_or_default().to_owned();
        let configs = uniq(files.iter().map(|f| s(f, "config")));
        let config = pick(&configs, config, &["default"], "subset (--config)")?.to_owned();
        let splits = uniq(files.iter().filter(|f| s(f, "config") == config).map(|f| s(f, "split")));
        let split = pick(&splits, split, &["train"], "split")?.to_owned();
        let mut paths = Vec::new();
        for f in files.iter().filter(|f| s(f, "config") == config && s(f, "split") == split) {
            let dest = dir.join(safe(&config)).join(safe(&split)).join(safe(&s(f, "filename")));
            download(&client, &s(f, "url"), &dest, f.get("size").and_then(Value::as_u64))?;
            paths.push(dest);
        }
        let partial = pq.get("partial").and_then(Value::as_bool).unwrap_or(false);
        return Ok(Fetched { id: id.into(), config, split, files: paths, license, gated, configs, splits, partial, offline: false });
    }
    // 2. the repo's own data files
    let siblings: Vec<String> = info
        .get("siblings")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|s| s.get("rfilename").and_then(Value::as_str).map(str::to_owned))
        .collect();
    let data: Vec<&String> = siblings
        .iter()
        .filter(|f| {
            let l = f.to_ascii_lowercase();
            let base = l.rsplit('/').next().unwrap_or(&l);
            (l.ends_with(".parquet") || l.ends_with(".jsonl") || l.ends_with(".json"))
                && !["dataset_info.json", "dataset_infos.json", "state.json", "config.json"].contains(&base)
        })
        .collect();
    if data.is_empty() {
        let why = pq.get("error").and_then(Value::as_str).unwrap_or("no parquet conversion");
        bail!("{id}: no JSON, JSONL or parquet data files found and the datasets server has no conversion ({why})");
    }
    let want = split.unwrap_or("train");
    let in_split: Vec<&String> = data.iter().copied().filter(|f| f.to_ascii_lowercase().contains(want)).collect();
    let mut chosen = if in_split.is_empty() { data.clone() } else { in_split };
    // --config picks files by (part of) their name
    if let Some(c) = config {
        let lc = c.to_ascii_lowercase();
        chosen = data.iter().copied().filter(|f| f.to_ascii_lowercase().contains(&lc)).collect();
        if chosen.is_empty() {
            let names: Vec<&str> = data.iter().map(|s| s.as_str()).collect();
            bail!("{id}: no data file matches --config {c} (files: {})", names.join(", "));
        }
    }
    let mut paths = Vec::new();
    for f in chosen {
        let dest = dir.join("files").join(f.split('/').map(safe).collect::<Vec<_>>().join("__"));
        download(&client, &format!("https://huggingface.co/datasets/{id}/resolve/main/{f}"), &dest, None)?;
        paths.push(dest);
    }
    Ok(Fetched {
        id: id.into(),
        config: "files".into(),
        split: want.into(),
        files: paths,
        license,
        gated,
        configs: vec![],
        splits: vec![],
        partial: false,
        offline: false,
    })
}

/// No network: use what an earlier run downloaded.
fn offline(id: &str, dir: &Path, config: Option<&str>, split: Option<&str>) -> Option<Fetched> {
    let config = config.unwrap_or("default");
    let split = split.unwrap_or("train");
    let d = dir.join(safe(config)).join(safe(split));
    let mut files: Vec<PathBuf> = std::fs::read_dir(&d).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "parquet")).collect();
    files.sort();
    (!files.is_empty()).then(|| Fetched {
        id: id.into(),
        config: config.into(),
        split: split.into(),
        files,
        license: None,
        gated: None,
        configs: vec![],
        splits: vec![],
        partial: false,
        offline: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids() {
        assert_eq!(parse_id("hieunguyenminh/roleplay").as_deref(), Some("hieunguyenminh/roleplay"));
        assert_eq!(parse_id("https://huggingface.co/datasets/llamafactory/glaive_toolcall_en/tree/main").as_deref(), Some("llamafactory/glaive_toolcall_en"));
        assert_eq!(parse_id("data.jsonl"), None);
        assert_eq!(parse_id("../x"), None);
        assert_eq!(parse_id("C:\\data\\x.json"), None);
    }
}
