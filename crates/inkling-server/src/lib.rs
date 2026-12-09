//! OpenAI-compatible HTTP server: `/v1/chat/completions` and `/v1/completions` (streaming SSE or not), `/v1/models`,
//! `/health`. Authentication uses a bearer API key unless explicitly disabled; no CORS is enabled.
//!
//! Images (with `--mmproj`) arrive as content parts (`image_url` / `input_image` / `image`) carrying `data:` URLs
//! or bare base64; each becomes `<|content_image|>` + its embedding rows + `<|end_message|>` in the prompt.
//!
//! One GPU worker thread owns the engine and serves requests in arrival order; with parallel streams
//! (`--parallel N`) it decodes up to N requests together, one token each per batched step. Prompts are rendered with the
//! model's chat template (`inkling_core::chat`); generated tokens go through the streaming parser, which splits
//! reasoning (`reasoning_content`), answer text (`content`) and tool calls (`tool_calls`). Consecutive requests that
//! extend the previous conversation reuse its KV / conv state (engine prompt cache).

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use axum::Router;
use axum::body::Body;
use axum::extract::{Json, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::{FutureExt, StreamExt};
use inkling_core::chat::{self, Event};
use inkling_core::{Gguf, Tokenizer};
use inkling_engine::{EMBED_TOKEN_BASE, Engine, Image, ImageEmbed, Sampling, SpecStats};

mod structured;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::UnboundedReceiverStream;

/// Server options.
#[derive(Clone, Debug)]
pub struct Options {
    pub host: String,
    pub port: u16,
    pub n_ctx: usize,
    pub api_key: Option<String>,
    /// serve without an API key on an address other machines can reach (on loopback no key is needed)
    pub insecure_no_auth: bool,
    /// allow cross-origin requests from browser pages (CORS), off by default
    pub cors: bool,
    /// model id reported by /v1/models (default: file name)
    pub model_id: String,
    /// sampling defaults for requests that do not set them
    pub defaults: Defaults,
    /// vision encoder (mmproj GGUF)
    pub mmproj: Option<String>,
    /// maximum reasoning tokens per chat request (None: unlimited)
    pub reasoning_budget: Option<usize>,
    /// close the reasoning when it starts repeating itself word for word (see `LoopGuard`)
    pub loop_guard: bool,
    /// print a line per finished request on the console (speed, cache reuse, speculative acceptance); off with --silent
    pub log: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
}

impl Default for Defaults {
    fn default() -> Self {
        Self { temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1.0, repeat_last_n: 64 }
    }
}

/// Generation request for the GPU worker.
struct Job {
    slot: JobSlot,
    prompt: Vec<u32>,
    max_new: usize,
    reasoning_budget: Option<usize>,
    /// close looping reasoning (server option, and the closing tokens exist)
    loop_guard: bool,
    sampling: Sampling,
    stop: Vec<String>,
    /// raw text completion (no chat parsing)
    raw: bool,
    /// images: (prompt position of the first embedding row, image)
    images: Vec<(usize, Arc<Image>)>,
    /// JSON schema the answer must follow (response_format), or None
    schema: Option<Value>,
    /// the request offers tools: a closed reasoning must leave the model free to call one
    tools: bool,
    tx: mpsc::UnboundedSender<Out>,
}

/// What the worker reports back for one job.
enum Out {
    Started { prompt_tokens: usize, cached: usize },
    Ev(Event),
    Done { finish: &'static str, completion_tokens: usize },
    Error(String),
    /// the request cannot be served as asked (e.g. an unusable JSON schema): 400
    Invalid(String),
}

struct AppState {
    tok: Arc<Tokenizer>,
    jobs: std::sync::mpsc::SyncSender<Job>,
    gpu_thread: std::thread::JoinHandle<()>,
    admission: BodyAdmission,
    builds: Arc<Semaphore>,
    opts: Options,
    n_ctx: usize,
    /// (patch, merge) of the loaded vision encoder
    vision: Option<(usize, usize)>,
    image_pad: u32,
    force_ids: Option<[u32; 3]>,
    /// no API key on a loopback address: serve only requests whose Host header names this machine
    local_only: bool,
}

/// Requests admitted at once, decoding and queued (parallel streams decode up to 8 of them together).
const MAX_PENDING: usize = 16;
/// Smallest request body limit; the limit grows with the context (`body_limit`).
const MAX_BODY_BYTES: usize = 64 << 20;

/// Request body limit: a full context of JSON-escaped text (up to ~16 bytes per token), and never less than
/// MAX_BODY_BYTES, for images.
fn body_limit(n_ctx: usize) -> usize {
    n_ctx.saturating_mul(16).max(MAX_BODY_BYTES)
}

struct BodyLimits {
    max_bytes: usize,
    total: Duration,
    idle: Duration,
    grace: Duration,
    /// Minimum bytes per second; zero disables the rate deadline and uses `total`.
    min_rate: usize,
}

impl Default for BodyLimits {
    fn default() -> Self {
        Self {
            max_bytes: MAX_BODY_BYTES,
            total: Duration::from_secs(15),
            idle: Duration::from_secs(3),
            grace: Duration::from_secs(2),
            min_rate: 64 << 10,
        }
    }
}

struct BodyAdmission {
    readers: Semaphore,
    limits: BodyLimits,
    pending: Arc<AtomicUsize>,
}

const MAX_IMAGE_BYTES: usize = 512 << 20;
static IMAGE_BYTES: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
struct ImageQueueFull;

impl std::fmt::Display for ImageQueueFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("decoded image queue is full")
    }
}

impl std::error::Error for ImageQueueFull {}

#[derive(Debug)]
struct ImageBytes<'a> {
    used: &'a AtomicUsize,
    bytes: usize,
}

/// Atomically adds `n` to `counter` unless the sum would exceed `max`; returns the previous value when it added.
/// (A compare-exchange loop: `fetch_update` is deprecated in newer Rust and `try_update` missing in older.)
fn add_bounded(counter: &AtomicUsize, n: usize, max: usize) -> Option<usize> {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let next = cur.checked_add(n).filter(|&total| total <= max)?;
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(prev) => return Some(prev),
            Err(actual) => cur = actual,
        }
    }
}

impl<'a> ImageBytes<'a> {
    fn reserve(used: &'a AtomicUsize, width: usize, height: usize) -> Result<Self> {
        // Cover the decoded image (up to RGBA8) and its simultaneous RGB8 conversion.
        let bytes = width.checked_mul(height).and_then(|n| n.checked_mul(7)).ok_or(ImageQueueFull)?;
        add_bounded(used, bytes, MAX_IMAGE_BYTES).ok_or(ImageQueueFull)?;
        Ok(Self { used, bytes })
    }
}

impl Drop for ImageBytes<'_> {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

struct JobSlot {
    pending: Arc<AtomicUsize>,
    images: Vec<ImageBytes<'static>>,
}

impl JobSlot {
    fn reserve(pending: &Arc<AtomicUsize>) -> Option<Self> {
        add_bounded(pending, 1, MAX_PENDING).map(|_| Self { pending: pending.clone(), images: Vec::new() })
    }
}

impl Drop for JobSlot {
    fn drop(&mut self) {
        self.pending.fetch_sub(1, Ordering::Relaxed);
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(1);

fn new_id(prefix: &str) -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) as u64;
    let c = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}{:016x}", t ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Run the server until Ctrl-C.
pub fn serve(model: &str, opts: Options) -> Result<()> {
    let has_key = opts.api_key.as_deref().is_some_and(|key| !key.is_empty());
    let loopback = is_loopback_host(&opts.host);
    if !has_key && !loopback && !opts.insecure_no_auth {
        return Err(anyhow!(
            "--host {} accepts connections from other machines: set an API key (--api-key or INKLING_API_KEY), or pass \
             --insecure-no-auth to serve without one",
            opts.host
        ));
    }
    // Without a key on a loopback address, requests are served only when their Host header names this machine: a
    // web page then cannot reach the server through a DNS name that resolves to 127.0.0.1 (DNS rebinding).
    let local_only = !has_key && loopback && !opts.insecure_no_auth;
    let tok = Arc::new(Tokenizer::from_gguf(&Gguf::open(model)?)?);
    let force_ids = tok.token_id("<|end_message|>")
        .zip(tok.token_id("<|message_model|>"))
        .zip(tok.token_id("<|content_text|>"))
        .map(|((end, model), text)| [end, model, text]);
    validate_force_ids(opts.reasoning_budget, force_ids)?;
    let (jobs_tx, jobs_rx) = std::sync::mpsc::sync_channel::<Job>(MAX_PENDING);
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(usize, usize, Option<(usize, usize)>)>>();
    let model_path = model.to_string();
    let wtok = tok.clone();
    let n_ctx_req = opts.n_ctx;
    let mmproj = opts.mmproj.clone();
    let log = opts.log;
    let gpu_thread = std::thread::Builder::new().name("inkling-gpu".into()).spawn(move || {
        let eng = Engine::load(&model_path, n_ctx_req).and_then(|mut e| {
            if let Some(m) = &mmproj {
                e.load_vision(m)?;
            }
            Ok(e)
        });
        match eng {
            Ok(mut eng) => {
                let geom = eng.vision().map(|v| (v.patch, v.merge));
                let _ = ready_tx.send(Ok((eng.n_ctx, eng.n_streams(), geom)));
                if eng.n_streams() > 1 {
                    worker_parallel(&mut eng, &wtok, jobs_rx, force_ids, log);
                } else {
                    worker(&mut eng, &wtok, jobs_rx, force_ids, log);
                }
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
            }
        }
    })?;
    let (n_ctx, n_streams, vision) = ready_rx.recv().context("GPU worker died")??;
    let image_pad = tok.token_id("<|unused_200054|>").context("image placeholder token missing")?;
    let state = Arc::new(AppState {
        tok, jobs: jobs_tx, gpu_thread,
        admission: BodyAdmission { readers: Semaphore::new(2 * MAX_PENDING), limits: BodyLimits { max_bytes: body_limit(n_ctx), ..BodyLimits::default() }, pending: Arc::new(AtomicUsize::new(0)) },
        builds: Arc::new(Semaphore::new(2)),
        opts: opts.clone(), n_ctx, vision, image_pad, force_ids, local_only,
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .layer(middleware::from_fn_with_state(state.clone(), authenticate))
        .with_state(state);
    // outermost, so that preflight requests (which carry no credentials) are answered before authentication
    let app = if opts.cors { app.layer(tower_http::cors::CorsLayer::permissive()) } else { app };
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let addr = format!("{}:{}", opts.host, opts.port);
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("binding {addr}"))?;
        let vis = if vision.is_some() { ", vision on" } else { "" };
        let ctx = if n_streams > 1 { format!("{n_streams} parallel streams of {n_ctx} tokens") } else { format!("context {n_ctx}") };
        println!("InklingEngine serving {} on http://{addr} ({ctx}{vis}) - OpenAI API at /v1", opts.model_id);
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}

/// Recently encoded images (conversations resend them every turn), bounded by total size.
#[derive(Default)]
struct EmbedCache {
    items: Vec<ImageEmbed>,
}

impl EmbedCache {
    const MAX_BYTES: usize = 512 << 20;

    fn get_or_encode(&mut self, eng: &Engine, img: &Image) -> Result<ImageEmbed> {
        let h = img.hash();
        if let Some(i) = self.items.iter().position(|e| e.hash == h) {
            let e = self.items.remove(i);
            self.items.push(e.clone());
            return Ok(e);
        }
        let e = eng.encode_image(img)?;
        self.items.push(e.clone());
        while self.items.iter().map(|e| e.data.len() * 4).sum::<usize>() > Self::MAX_BYTES && self.items.len() > 1 {
            self.items.remove(0);
        }
        Ok(e)
    }
}

/// GPU worker: one job at a time.
fn worker(eng: &mut Engine, tok: &Tokenizer, jobs: std::sync::mpsc::Receiver<Job>, force_ids: Option<[u32; 3]>, log: bool) {
    let mut embeds = EmbedCache::default();
    let mut guidance: Option<Result<structured::Guidance, String>> = None;
    while let Ok(job) = jobs.recv() {
        let tx = job.tx.clone();
        let Some(constraint) = job_constraint(&mut guidance, tok, &job) else { continue };
        if let Err(e) = run_job(eng, tok, &mut embeds, job, force_ids, constraint, log) {
            fail(&tx, &e, log);
        }
    }
}

/// Report a failed request to its client (and on the console unless --silent).
fn fail(tx: &mpsc::UnboundedSender<Out>, e: &anyhow::Error, log: bool) {
    if log {
        println!("[{}] request failed: {e:#}", timestamp());
    }
    let _ = tx.send(Out::Error(format!("{e:#}")));
}

/// Local wall-clock time for the console log, as "2026-11-30 15:42:07".
fn timestamp() -> String {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct WinTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            ms: u16,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLocalTime(t: *mut WinTime);
        }
        let mut t = WinTime::default();
        unsafe { GetLocalTime(&mut t) };
        format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", t.year, t.month, t.day, t.hour, t.minute, t.second)
    }
    #[cfg(not(windows))]
    {
        #[repr(C)]
        struct Tm {
            sec: i32,
            min: i32,
            hour: i32,
            mday: i32,
            mon: i32,
            year: i32,
            wday: i32,
            yday: i32,
            isdst: i32,
            gmtoff: std::ffi::c_long,
            zone: *const std::ffi::c_char,
        }
        unsafe extern "C" {
            fn time(t: *mut i64) -> i64;
            fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
        }
        let now = unsafe { time(std::ptr::null_mut()) };
        let mut tm: Tm = unsafe { std::mem::zeroed() };
        if unsafe { localtime_r(&now, &mut tm) }.is_null() {
            return String::from("????-??-?? ??:??:??");
        }
        format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", tm.year + 1900, tm.mon + 1, tm.mday, tm.hour, tm.min, tm.sec)
    }
}

/// Numbers of one finished request, printed as a line on the server console.
struct RequestLog {
    /// local time the request finished (`timestamp`)
    at: String,
    id: usize,
    stream: Option<usize>,
    prompt: usize,
    cached: usize,
    /// until the first output token: prefill (and image encoding)
    prompt_secs: f64,
    output: usize,
    /// from the first output token to the last
    decode_secs: f64,
    finish: &'static str,
    spec: Option<SpecStats>,
}

impl std::fmt::Display for RequestLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let head = match self.stream {
            Some(s) => format!("[{}] request {} (stream {s}): ", self.at, self.id),
            None => format!("[{}] request {}: ", self.at, self.id),
        };
        let new = self.prompt.saturating_sub(self.cached);
        write!(f, "{head}prompt {} tokens", self.prompt)?;
        if self.cached > 0 {
            write!(f, " ({} cached)", self.cached)?;
        }
        write!(f, ", {new} processed in {:.2} s", self.prompt_secs)?;
        if self.prompt_secs > 0.0 && new > 0 {
            write!(f, " ({:.0} tok/s)", new as f64 / self.prompt_secs)?;
        }
        write!(f, " | output {} tokens in {:.2} s", self.output, self.decode_secs)?;
        // the first token comes with the prompt; the rate counts the ones after it
        if self.decode_secs > 0.0 && self.output > 1 {
            write!(f, " ({:.1} tok/s)", (self.output - 1) as f64 / self.decode_secs)?;
        }
        write!(f, " | {}", self.finish)?;
        if let Some(s) = self.spec.filter(|s| s.drafted > 0) {
            write!(f, "\n{:w$}speculative: {} of {} drafted tokens accepted ({:.1}%), {:.2} tokens per step",
                "", s.accepted, s.drafted, 100.0 * s.accepted as f64 / s.drafted as f64, s.tokens_per_pass(), w = head.len())?;
        }
        Ok(())
    }
}

/// Turns generated tokens into events: the chat parser, or plain text for raw completions.
enum Decoder {
    Chat(chat::Parser),
    Raw { stop: u32, pending: Vec<u8> },
}

impl Decoder {
    fn in_thinking(&self) -> bool {
        matches!(self, Decoder::Chat(p) if p.in_thinking())
    }

    fn new(tok: &Tokenizer, raw: bool) -> Result<Self> {
        Ok(if raw {
            Decoder::Raw { stop: tok.token_id("<|content_model_end_sampling|>").ok_or_else(|| anyhow!("EOS token missing"))?, pending: Vec::new() }
        } else {
            Decoder::Chat(chat::Parser::new(tok)?)
        })
    }

    fn push(&mut self, tok: &Tokenizer, id: u32) -> Vec<Event> {
        match self {
            Decoder::Chat(p) => p.push(tok, id),
            Decoder::Raw { stop, pending } => {
                if id == *stop {
                    return vec![Event::End];
                }
                pending.extend_from_slice(&tok.token_bytes(id, true));
                let valid = match std::str::from_utf8(pending) {
                    Ok(_) => pending.len(),
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    Err(e) => e.valid_up_to() + e.error_len().unwrap(),
                };
                if valid == 0 {
                    return vec![];
                }
                let s = String::from_utf8_lossy(&pending[..valid]).into_owned();
                pending.drain(..valid);
                vec![Event::Content(s)]
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReasoningAction {
    Continue,
    ForceClose,
    Length,
}

fn reasoning_action(in_thinking: bool, count: usize, budget: Option<usize>, forced_once: bool, looped: bool) -> ReasoningAction {
    if !in_thinking {
        ReasoningAction::Continue
    } else if forced_once {
        ReasoningAction::Length
    } else if looped || budget.is_some_and(|limit| count >= limit) {
        ReasoningAction::ForceClose
    } else {
        ReasoningAction::Continue
    }
}

fn forced_token_count(prompt_len: usize, n_ctx: usize, max_new: usize, generated: usize) -> usize {
    3.min(n_ctx.saturating_sub(prompt_len)).min(max_new.saturating_sub(generated))
}

fn validate_force_ids(budget: Option<usize>, force_ids: Option<[u32; 3]>) -> Result<()> {
    if budget.is_some() && force_ids.is_none() {
        return Err(anyhow!("reasoning budget requires <|end_message|>, <|message_model|> and <|content_text|> tokens"));
    }
    Ok(())
}

/// Detects reasoning that repeats itself word for word, the way the model loops at low temperature: the latest
/// `WINDOW_BYTES` of reasoning text (the shortest run of recent tokens that long) seen for the `REPEATS`-th time. The
/// reasoning is then closed like a spent reasoning budget and the model answers. The window is measured in text, not
/// tokens (a short regex quoted three times is dozens of tokens but not a loop), and text the model was given in the
/// prompt does not count (reviewing code, the model quotes the same lines again and again). Only user, system and tool
/// messages count as given: clients that send the reasoning of earlier tool rounds back put the model's own loop in
/// the prompt, and that must not excuse the loop. Calibrated on 140 long generations: it fired on every verbatim loop,
/// about one loop period after it began, and on none of the 125 normal ones.
#[derive(Default)]
struct LoopGuard {
    /// reasoning tokens and their text lengths in bytes
    ids: Vec<u32>,
    len: Vec<u32>,
    seen: std::collections::HashMap<u64, u8>,
    /// the prompt tokens the model was given (see `given_ids`), decoded to text the first time a window repeats
    given: Vec<u32>,
    given_text: Option<String>,
}

/// The prompt tokens the model was given: everything but its own messages (from `<|message_model|>` to the next role
/// token: earlier answers, reasoning and tool calls) and image rows (ids past the vocabulary).
fn given_ids(prompt: &[u32], n_vocab: usize, model: Option<u32>, roles: &[u32]) -> Vec<u32> {
    let mut by_model = false;
    prompt.iter().copied().filter(|&t| {
        if Some(t) == model {
            by_model = true;
        } else if roles.contains(&t) {
            by_model = false;
        }
        !by_model && (t as usize) < n_vocab
    }).collect()
}

impl LoopGuard {
    const WINDOW_BYTES: u32 = 200;
    const REPEATS: u8 = 3;

    fn new(tok: &Tokenizer, prompt: &[u32]) -> Self {
        let roles: Vec<u32> = ["<|message_user|>", "<|message_system|>", "<|message_tool|>"].iter().filter_map(|r| tok.token_id(r)).collect();
        let given = given_ids(prompt, tok.n_vocab(), tok.token_id("<|message_model|>"), &roles);
        Self { given, ..Default::default() }
    }

    /// Add a reasoning token; true once the reasoning loops.
    fn push(&mut self, tok: &Tokenizer, t: u32) -> bool {
        let Some(i) = self.repeat(t, tok.token_bytes(t, false).len()) else { return false };
        let given = &self.given;
        let text = self.given_text.get_or_insert_with(|| tok.decode(given, false));
        !text.contains(&tok.decode(&self.ids[i..], false))
    }

    /// Add a token of `bytes` text bytes; the start of the window when it is now seen for the `REPEATS`-th time.
    fn repeat(&mut self, t: u32, bytes: usize) -> Option<usize> {
        self.ids.push(t);
        self.len.push(bytes as u32);
        let (mut i, mut covered) = (self.ids.len(), 0u32);
        while i > 0 && covered < Self::WINDOW_BYTES {
            i -= 1;
            covered += self.len[i];
        }
        if covered < Self::WINDOW_BYTES {
            return None;
        }
        // FNV-1a over the window's token ids
        let h = self.ids[i..].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
        let c = self.seen.entry(h).or_insert(0);
        *c = c.saturating_add(1);
        (*c >= Self::REPEATS).then_some(i)
    }
}

/// Tokens the engine keeps in flight ahead of the one being read: when a reasoning budget is this close, decode
/// steps without lookahead (see `Run::on_token`).
const LOOKAHEAD: usize = 3;

/// One request being generated: turns its tokens into events (chat parser, stop strings, structured output) and
/// tracks the reasoning budget. The single-stream worker feeds it from the engine's token callback, the parallel
/// worker after every batched step.
struct Run {
    _slot: JobSlot,
    tx: mpsc::UnboundedSender<Out>,
    parser: Decoder,
    constraint: Option<structured::Constrained>,
    constraint_error: Option<anyhow::Error>,
    reasoning_budget: Option<usize>,
    loop_guard: Option<LoopGuard>,
    /// the reasoning repeats itself (close it)
    looped: bool,
    stop: Vec<String>,
    /// longest stop string: content is held back until it cannot start one
    hold: usize,
    /// content not yet sent (may contain the start of a stop string)
    held: String,
    finish: Option<&'static str>,
    tool_called: bool,
    /// completion tokens so far (sampled and forced)
    n: usize,
    thinking_tokens: usize,
    forced_once: bool,
    /// `<|content_thinking|>`: after a forced close it is never sampled again (the reasoning stays closed)
    think_id: Option<u32>,
    /// the request offers tools: a forced close stops at `<|message_model|>`, so the model can answer or call one
    tools: bool,
    length_limited: bool,
    /// what the last token asked for
    action: ReasoningAction,
    /// decode without lookahead (close to the reasoning budget)
    exact: bool,
    started: bool,
    prompt: Vec<u32>,
    prompt_tokens: usize,
    max_new: usize,
    sampling: Sampling,
    embeds: Vec<(usize, ImageEmbed)>,
    /// console log: request number, parallel stream, timing, cache reuse, speculative counters
    log: bool,
    id: usize,
    stream: Option<usize>,
    t0: Instant,
    t_first: Option<Instant>,
    cached: usize,
    spec: Option<SpecStats>,
}

impl Run {
    fn new(eng: &Engine, tok: &Tokenizer, embed_cache: &mut EmbedCache, job: Job, constraint: Option<structured::Constrained>, log: bool) -> Result<Self> {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
        let t0 = Instant::now();
        let mut embeds = Vec::with_capacity(job.images.len());
        for (pos, img) in &job.images {
            embeds.push((*pos, embed_cache.get_or_encode(eng, img)?));
        }
        let hold = job.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        Ok(Self {
            _slot: job.slot,
            tx: job.tx,
            parser: Decoder::new(tok, job.raw)?,
            constraint,
            constraint_error: None,
            reasoning_budget: if job.raw { None } else { job.reasoning_budget },
            loop_guard: (job.loop_guard && !job.raw).then(|| LoopGuard::new(tok, &job.prompt)),
            looped: false,
            stop: job.stop,
            hold,
            held: String::new(),
            finish: None,
            tool_called: false,
            n: 0,
            thinking_tokens: 0,
            forced_once: false,
            think_id: tok.token_id("<|content_thinking|>"),
            tools: job.tools && !job.raw,
            length_limited: false,
            action: ReasoningAction::Continue,
            exact: false,
            started: false,
            prompt_tokens: job.prompt.len(),
            prompt: job.prompt,
            max_new: job.max_new,
            sampling: job.sampling,
            embeds,
            log,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            stream: None,
            t0,
            t_first: None,
            cached: 0,
            spec: None,
        })
    }

    /// Send events to the client; false once the request is finished (end, stop string) or the client went away.
    fn on_events(&mut self, events: Vec<Event>) -> bool {
        for ev in events {
            match ev {
                Event::End => {
                    self.finish = Some(if self.tool_called { "tool_calls" } else { "stop" });
                }
                Event::Content(s) if self.hold > 0 => {
                    self.held.push_str(&s);
                    if let Some(pos) = self.stop.iter().filter_map(|st| self.held.find(st.as_str())).min() {
                        let before = self.held[..pos].to_string();
                        if !before.is_empty() && self.tx.send(Out::Ev(Event::Content(before))).is_err() {
                            return false;
                        }
                        self.held.clear();
                        self.finish = Some("stop");
                    } else if self.held.len() > self.hold {
                        // keep the last hold - 1 bytes (on a char boundary) in case a stop string starts there
                        let mut cut = self.held.len() - (self.hold - 1);
                        while !self.held.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        let send: String = self.held.drain(..cut).collect();
                        if self.tx.send(Out::Ev(Event::Content(send))).is_err() {
                            return false;
                        }
                    }
                }
                ev => {
                    if matches!(ev, Event::ToolCall { .. }) {
                        self.tool_called = true;
                    }
                    if self.tx.send(Out::Ev(ev)).is_err() {
                        return false; // client went away
                    }
                }
            }
            if self.finish.is_some() {
                return false;
            }
        }
        true
    }

    /// A sampled token; false to stop the current segment (finished, constraint error, or reasoning budget reached).
    fn on_token(&mut self, tok: &Tokenizer, t: u32) -> bool {
        self.t_first.get_or_insert_with(Instant::now);
        let was_thinking = self.parser.in_thinking();
        let events = self.parser.push(tok, t);
        // Count reasoning content, excluding the opening and closing tokens.
        if was_thinking && self.parser.in_thinking() {
            self.thinking_tokens += 1;
            if let Some(g) = &mut self.loop_guard {
                self.looped |= g.push(tok, t);
            }
        }
        if let Some(c) = &mut self.constraint {
            if let Err(e) = c.push(t) {
                self.constraint_error = Some(e);
                return false;
            }
        }
        if !self.on_events(events) {
            return false;
        }
        self.action = reasoning_action(self.parser.in_thinking(), self.thinking_tokens, self.reasoning_budget, self.forced_once, self.looped);
        // Close to the budget, decode without lookahead: the stop then leaves the device state exactly after the
        // last token read, so the forced close extends the cached prompt instead of prefilling it again.
        self.exact = !self.forced_once && self.parser.in_thinking() && self.reasoning_budget.is_some_and(|b| self.thinking_tokens + LOOKAHEAD >= b);
        self.action == ReasoningAction::Continue
    }

    /// Allowed tokens for the next step (structured output), or None.
    fn mask(&mut self) -> Option<Vec<u32>> {
        match self.constraint.as_mut().map(|c| c.mask()) {
            Some(Ok(m)) => m,
            Some(Err(e)) => {
                self.constraint_error = Some(e);
                None
            }
            None => None,
        }
    }

    /// Tokens the next segment may generate.
    fn remaining(&self, n_ctx: usize) -> usize {
        self.max_new.saturating_sub(self.n).min(n_ctx.saturating_sub(self.prompt.len()))
    }

    fn report_start(&mut self, cached: usize) {
        if !self.started {
            self.started = true;
            self.cached = cached;
            let _ = self.tx.send(Out::Started { prompt_tokens: self.prompt_tokens, cached });
        }
    }

    /// The segment that just ended generated `out` (of `remaining` allowed). Returns true when the reasoning budget
    /// closed the reasoning: the prompt now ends with the forced header and generation continues from it.
    fn end_segment(&mut self, tok: &Tokenizer, out: Vec<u32>, remaining: usize, n_ctx: usize, force_ids: Option<[u32; 3]>) -> Result<bool> {
        self.n += out.len();
        match self.action {
            ReasoningAction::Continue => {
                self.length_limited = out.len() == remaining;
                return Ok(false);
            }
            ReasoningAction::Length => {
                self.length_limited = true;
                return Ok(false);
            }
            ReasoningAction::ForceClose => self.forced_once = true,
        }
        self.prompt.extend(out);
        // Forced headers consume the same output/context allowance as sampled tokens. With tools the close stops at
        // `<|message_model|>` (a tool call is `<|message_model|>name<|content_invoke_tool_json|>...`), else it also
        // opens the text answer. The model would reopen the reasoning right away, so from here on it may not.
        let force_ids = force_ids.context("reasoning budget closure tokens missing")?;
        let n_force = if self.tools { 2 } else { 3 };
        if let Some(id) = self.think_id {
            self.sampling.ban = id as i32;
        }
        let count = forced_token_count(self.prompt.len(), n_ctx, self.max_new, self.n).min(n_force);
        for id in force_ids.into_iter().take(count) {
            self.prompt.push(id);
            self.n += 1;
            if let Some(c) = &mut self.constraint {
                c.push(id)?;
            }
            let events = self.parser.push(tok, id);
            if !self.on_events(events) {
                return Ok(false);
            }
        }
        if count < n_force {
            self.length_limited = true;
            return Ok(false);
        }
        Ok(self.n < self.max_new)
    }

    /// Flush held content and report the finish reason.
    fn done(mut self) {
        if self.finish.is_none() && !self.held.is_empty() {
            let _ = self.tx.send(Out::Ev(Event::Content(std::mem::take(&mut self.held))));
        }
        let finish = self.finish.unwrap_or(if self.length_limited || self.n >= self.max_new { "length" } else { "stop" });
        if self.log {
            let end = Instant::now();
            let first = self.t_first.unwrap_or(end);
            let line = RequestLog {
                at: timestamp(), id: self.id, stream: self.stream, prompt: self.prompt_tokens, cached: self.cached,
                prompt_secs: (first - self.t0).as_secs_f64(), output: self.n, decode_secs: (end - first).as_secs_f64(),
                finish: if self.tx.is_closed() { "client went away" } else { finish }, spec: self.spec,
            };
            println!("{line}");
        }
        let _ = self.tx.send(Out::Done { finish, completion_tokens: self.n });
    }
}

fn run_job(eng: &mut Engine, tok: &Tokenizer, embed_cache: &mut EmbedCache, job: Job, force_ids: Option<[u32; 3]>,
           constraint: Option<structured::Constrained>, log: bool) -> Result<()> {
    let mut run = Run::new(eng, tok, embed_cache, job, constraint, log)?;
    let before = eng.spec_stats;
    while run.n < run.max_new {
        let remaining = run.remaining(eng.n_ctx);
        if remaining == 0 {
            run.length_limited = true;
            break;
        }
        run.action = ReasoningAction::Continue;
        run.exact = false;
        let prompt = run.prompt.clone();
        let embeds = std::mem::take(&mut run.embeds);
        let sampling = run.sampling;
        let constrained = run.constraint.is_some();
        let r = {
            // the engine calls these one at a time, never nested
            let cell = std::cell::RefCell::new(&mut run);
            let mut cb = |t: u32| cell.borrow_mut().on_token(tok, t);
            let mut mask = || cell.borrow_mut().mask();
            let exact_now = || cell.borrow().exact;
            let steer = inkling_engine::Steer { mask: if constrained { Some(&mut mask) } else { None }, exact: Some(&exact_now) };
            eng.generate_mm_steered(&prompt, &embeds, remaining, &sampling, &mut cb, steer)
        };
        run.embeds = embeds;
        let (out, cached) = r?;
        if let Some(e) = run.constraint_error.take() {
            return Err(e);
        }
        run.report_start(cached);
        if !run.end_segment(tok, out, remaining, eng.n_ctx, force_ids)? {
            break;
        }
    }
    let after = eng.spec_stats;
    run.spec = Some(SpecStats { passes: after.passes - before.passes, drafted: after.drafted - before.drafted, accepted: after.accepted - before.accepted });
    run.done();
    Ok(())
}

/// A request decoding on one of the parallel streams.
struct ParRun {
    stream: usize,
    run: Run,
    /// tokens the current segment may still generate, and what it generated so far
    remaining: usize,
    out: Vec<u32>,
}

impl ParRun {
    /// Start a segment: prefill the prompt on the stream (reusing its cache). False when no room is left.
    fn begin(&mut self, eng: &mut Engine) -> Result<bool> {
        self.remaining = self.run.remaining(eng.n_ctx);
        if self.remaining == 0 {
            self.run.length_limited = true;
            return Ok(false);
        }
        self.run.action = ReasoningAction::Continue;
        self.out.clear();
        let cached = eng.par_begin(self.stream, &self.run.prompt, &self.run.embeds, &self.run.sampling)?;
        self.run.report_start(cached);
        Ok(true)
    }

    /// Handle a sampled token; false when the request is finished.
    fn advance(&mut self, eng: &mut Engine, tok: &Tokenizer, t: u32, force_ids: Option<[u32; 3]>) -> Result<bool> {
        self.out.push(t);
        let more = self.run.on_token(tok, t);
        if let Some(e) = self.run.constraint_error.take() {
            return Err(e);
        }
        if more && self.out.len() < self.remaining {
            return Ok(true);
        }
        let out = std::mem::take(&mut self.out);
        if self.run.end_segment(tok, out, self.remaining, eng.n_ctx, force_ids)? {
            return self.begin(eng);
        }
        Ok(false)
    }
}

/// The structured-output constraint of a job. None when the job failed (the error was sent).
fn job_constraint(guidance: &mut Option<Result<structured::Guidance, String>>, tok: &Tokenizer, job: &Job) -> Option<Option<structured::Constrained>> {
    let Some(schema) = &job.schema else { return Some(None) };
    // built once, lazily (the first request with response_format pays for it)
    match guidance.get_or_insert_with(|| structured::Guidance::new(tok).map_err(|e| format!("{e:#}"))) {
        Err(e) => {
            let _ = job.tx.send(Out::Error(format!("structured output unavailable: {e}")));
            None
        }
        Ok(g) => match g.start(schema.clone()) {
            Ok(c) => Some(Some(c)),
            Err(e) => {
                let _ = job.tx.send(Out::Invalid(format!("{e:#}")));
                None
            }
        },
    }
}

/// GPU worker with parallel streams: up to n_streams requests decode together, one token each per batched step.
/// A new request goes to the free stream whose prompt cache it extends (else the least recently used one) and is
/// prefilled there before the next step.
fn worker_parallel(eng: &mut Engine, tok: &Tokenizer, jobs: std::sync::mpsc::Receiver<Job>, force_ids: Option<[u32; 3]>, log: bool) {
    let n = eng.n_streams();
    let mut embeds = EmbedCache::default();
    let mut guidance: Option<Result<structured::Guidance, String>> = None;
    let mut active: Vec<ParRun> = Vec::with_capacity(n);
    let mut last_used = vec![0u64; n];
    let mut clock = 0u64;
    loop {
        while active.len() < n {
            let job = if active.is_empty() {
                match jobs.recv() {
                    Ok(j) => j,
                    Err(_) => return,
                }
            } else {
                match jobs.try_recv() {
                    Ok(j) => j,
                    Err(_) => break,
                }
            };
            let tx = job.tx.clone();
            let Some(constraint) = job_constraint(&mut guidance, tok, &job) else { continue };
            let free = (0..n).filter(|s| !active.iter().any(|a| a.stream == *s));
            let stream = free.max_by_key(|&s| (eng.par_reusable(s, &job.prompt), std::cmp::Reverse(last_used[s]))).expect("a free stream");
            clock += 1;
            last_used[stream] = clock;
            let started = Run::new(eng, tok, &mut embeds, job, constraint, log).and_then(|mut run| {
                run.stream = Some(stream);
                let mut p = ParRun { stream, run, remaining: 0, out: Vec::new() };
                Ok(if p.begin(eng)? { Some(p) } else { p.run.done(); None })
            });
            match started {
                Ok(Some(p)) => active.push(p),
                Ok(None) => {}
                Err(e) => fail(&tx, &e, log),
            }
        }
        if active.is_empty() {
            continue;
        }
        // structured output: each constrained stream's mask for this step
        let mut failed = Vec::new();
        for (i, p) in active.iter_mut().enumerate() {
            if p.run.constraint.is_some() {
                let m = p.run.mask();
                if p.run.constraint_error.is_some() {
                    failed.push(i);
                } else if let Err(e) = eng.par_mask(p.stream, m) {
                    p.run.constraint_error = Some(e);
                    failed.push(i);
                }
            }
        }
        for i in failed.into_iter().rev() {
            let mut p = active.remove(i);
            let e = p.run.constraint_error.take().expect("constraint error");
            fail(&p.run.tx, &e, log);
        }
        if active.is_empty() {
            continue;
        }
        let rows: Vec<usize> = active.iter().map(|p| p.stream).collect();
        let toks = match eng.par_step(&rows) {
            Ok(t) => t,
            Err(e) => {
                for p in active.drain(..) {
                    fail(&p.run.tx, &e, log);
                }
                continue;
            }
        };
        let mut keep = Vec::with_capacity(n);
        for (mut p, t) in active.drain(..).zip(toks) {
            match p.advance(eng, tok, t, force_ids) {
                Ok(true) => keep.push(p),
                Ok(false) => p.run.done(),
                Err(e) => fail(&p.run.tx, &e, log),
            }
        }
        active = keep;
    }
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

fn keys_equal(expected: &[u8], supplied: &[u8]) -> bool {
    let mut diff = usize::from(expected.len() != supplied.len());
    for (i, &a) in expected.iter().enumerate() {
        diff |= usize::from(a ^ supplied.get(i).copied().unwrap_or(0));
    }
    std::hint::black_box(diff) == 0
}

fn authorized(api_key: Option<&str>, insecure_no_auth: bool, headers: &HeaderMap) -> bool {
    let Some(key) = api_key.filter(|key| !key.is_empty()) else { return insecure_no_auth };
    let authorization = headers.get_all("authorization");
    let mut values = authorization.iter();
    let Some(value) = values.next().and_then(|v| v.to_str().ok()) else { return false };
    if values.next().is_some() {
        return false;
    }
    value.trim().strip_prefix("Bearer ").is_some_and(|supplied| keys_equal(key.as_bytes(), supplied.as_bytes()))
}

/// Whether `host` (a --host value or a Host header's name) is this machine: localhost, 127.0.0.0/8 or ::1.
fn is_loopback_host(host: &str) -> bool {
    let h = host.trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Whether a request's Host header names this machine (with or without a port).
fn host_header_is_local(headers: &HeaderMap) -> bool {
    let Some(h) = headers.get(axum::http::header::HOST).and_then(|v| v.to_str().ok()) else { return false };
    let name = match h.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => h.rsplit_once(':').map_or(h, |(name, _)| name),
    };
    is_loopback_host(name)
}

async fn authenticate(State(state): State<Arc<AppState>>, request: Request, next: Next) -> Response {
    if request.uri().path() != "/health" {
        if state.local_only {
            if !host_header_is_local(request.headers()) {
                return err(StatusCode::FORBIDDEN, "without an API key, the server only answers requests addressed to localhost, 127.0.0.1 or [::1]");
            }
        } else if !authorized(state.opts.api_key.as_deref(), state.opts.insecure_no_auth, request.headers()) {
            return err(StatusCode::UNAUTHORIZED, "invalid API key");
        }
    }
    next.run(request).await
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    if state.gpu_thread.is_finished() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "GPU worker is not running");
    }
    Json(json!({"status": "ok"})).into_response()
}

async fn models(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({"object": "list", "data": [{"id": state.opts.model_id, "object": "model", "created": now(), "owned_by": "inklingengine",
        "context_length": state.n_ctx}]}))
    .into_response()
}

/// Parsed request pieces.
struct Req {
    prompt: Vec<u32>,
    images: Vec<(usize, Arc<Image>)>,
    max_new: usize,
    reasoning_budget: Option<usize>,
    sampling: Sampling,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
    schema: Option<Value>,
    tools: bool,
}

/// Bytes of an image reference: a `data:` URL or bare base64.
fn image_bytes(s: &str) -> Result<Vec<u8>> {
    use base64::Engine as _;
    let s = s.trim();
    let b64 = if let Some(rest) = s.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or_else(|| anyhow!("malformed data: URL"))?;
        if !meta.ends_with(";base64") {
            return Err(anyhow!("data: URLs must be base64-encoded"));
        }
        data
    } else if s.starts_with("http://") || s.starts_with("https://") || s.starts_with("file:") {
        return Err(anyhow!("image URLs are not fetched; send the image inline as a data: URL (base64)"));
    } else {
        s
    };
    let clean: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    base64::engine::general_purpose::STANDARD.decode(clean.trim_end_matches('=')).or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(clean.trim_end_matches('='))).map_err(|e| anyhow!("invalid base64 image: {e}"))
}

/// The image reference of a content part, in the shapes clients send.
fn part_image(part: &Value) -> Option<&str> {
    fn s(v: Option<&Value>) -> Option<&str> {
        v.and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
    }
    s(part.get("image_url"))
        .or_else(|| s(part.get("image")))
        .or_else(|| part.get("source").filter(|src| src.get("type").and_then(Value::as_str) == Some("base64")).and_then(|src| src.get("data")).and_then(Value::as_str))
}

/// Images of a chat request in prompt order (the order the chat template renders their placeholders).
fn request_image_parts(messages: &[Value], has_vision: bool) -> Result<Vec<&Value>> {
    let parts: Vec<_> = messages.iter()
        .flat_map(|m| m.get("content").and_then(Value::as_array).into_iter().flatten())
        .filter(|part| matches!(part.get("type").and_then(Value::as_str), Some("image" | "input_image" | "image_url")))
        .collect();
    if parts.len() > 8 {
        return Err(anyhow!("at most 8 images are allowed per request"));
    }
    if !parts.is_empty() && !has_vision {
        return Err(anyhow!("this server has no vision encoder (start it with --mmproj)"));
    }
    Ok(parts)
}

fn request_images(parts: &[&Value], slot: &mut JobSlot) -> Result<Vec<Image>> {
    let mut out = Vec::new();
    for part in parts {
        let r = part_image(part).ok_or_else(|| anyhow!("image part without image data"))?;
        let bytes = image_bytes(r)?;
        let (width, height) = Image::dimensions(&bytes)?;
        slot.images.push(ImageBytes::reserve(&IMAGE_BYTES, width, height)?);
        let image = Image::decode(&bytes)?;
        out.push(image);
    }
    Ok(out)
}

/// Prompt tokens of a request: the rendered chat (`raw` false) or a completion prompt (string or token ids).
fn request_prompt(state: &AppState, body: &Value, raw: bool, slot: &mut JobSlot) -> Result<(Vec<u32>, Vec<(usize, Arc<Image>)>)> {
    if raw {
        let p = body.get("prompt").ok_or_else(|| anyhow!("`prompt` is required"))?;
        let p = match p {
            Value::Array(a) if a.len() == 1 && !a[0].is_number() => &a[0],
            p => p,
        };
        let ids = match p {
            Value::String(s) => state.tok.encode(s, true),
            Value::Array(a) => a
                .iter()
                .map(|v| v.as_u64().filter(|&t| (t as usize) < state.tok.n_vocab()).map(|t| t as u32).ok_or_else(|| anyhow!("invalid token id in `prompt`")))
                .collect(),
            _ => Err(anyhow!("`prompt` must be a string or an array of token ids (one prompt per request)")),
        }?;
        if ids.contains(&state.image_pad) {
            return Err(anyhow!("raw completions do not take images"));
        }
        return Ok((ids, vec![]));
    }
    let messages = body.get("messages").and_then(Value::as_array).ok_or_else(|| anyhow!("`messages` must be an array"))?;
    let image_parts = request_image_parts(messages, state.vision.is_some())?;
    let tool_choice_none = body.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools = if tool_choice_none { None } else { body.get("tools").and_then(Value::as_array).map(|v| v.as_slice()) };
    // control-token strings inside message text stay plain text (only the template's own tokens are special)
    let rendered = chat::render_prompt(messages, tools, body.get("reasoning_effort"))?;
    let ids = state.tok.encode_prompt(&rendered.text, &rendered.user)?;
    let images = request_images(&image_parts, slot)?;
    let n_pad = ids.iter().filter(|&&t| t == state.image_pad).count();
    if images.is_empty() && n_pad == 0 {
        return Ok((ids, vec![]));
    }
    let (patch, merge) = state.vision.ok_or_else(|| anyhow!("this server has no vision encoder (start it with --mmproj)"))?;
    if n_pad != images.len() {
        return Err(anyhow!("{} image placeholders for {} images", n_pad, images.len()));
    }
    // each placeholder becomes the image's embedding rows; their ids identify the image for the prompt cache
    let mut out = Vec::with_capacity(ids.len());
    let mut placed = Vec::with_capacity(images.len());
    let mut it = images.into_iter();
    for t in ids {
        if t != state.image_pad {
            out.push(t);
            continue;
        }
        let img = it.next().expect("counted");
        let n = inkling_engine::vision::image_tokens(patch, merge, img.width, img.height);
        let h = img.hash() as u32;
        placed.push((out.len(), Arc::new(img)));
        out.extend((0..n as u32).map(|r| EMBED_TOKEN_BASE | (h.wrapping_add(r) & 0x7fff_ffff)));
    }
    Ok((out, placed))
}

/// `reasoning_effort` "none" (or 0). The template only tells the model "Thinking effort level: 0", and the model
/// still reasons about as much as at "low", so the server also closes its reasoning at once (a budget of 0).
fn effort_is_none(body: &Value) -> bool {
    match body.get("reasoning_effort") {
        Some(Value::String(s)) => s.trim() == "none",
        Some(Value::Number(n)) => n.as_f64() == Some(0.0),
        _ => false,
    }
}

fn request_reasoning_budget(body: &Value, raw: bool, default: Option<usize>) -> Result<Option<usize>> {
    if raw {
        return Ok(None);
    }
    match body.get("thinking_token_budget") {
        None | Some(Value::Null) if effort_is_none(body) => Ok(Some(0)),
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).map(Some)
            .ok_or_else(|| anyhow!("thinking_token_budget must be a non-negative integer")),
    }
}

fn request_stop(body: &Value) -> Result<Vec<String>> {
    let values = match body.get("stop") {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(a)) => {
            if a.len() > 16 {
                return Err(anyhow!("stop accepts at most 16 strings"));
            }
            a.iter().map(|v| v.as_str().ok_or_else(|| anyhow!("stop must contain only strings"))).collect::<Result<Vec<_>>>()?
        }
        _ => return Err(anyhow!("stop must be a string or an array of strings")),
    };
    if values.iter().any(|s| s.len() > 256) {
        return Err(anyhow!("stop strings must be at most 256 bytes"));
    }
    Ok(values.into_iter().filter(|s| !s.is_empty()).map(str::to_owned).collect())
}

fn request_max_tokens(body: &Value) -> Result<Option<usize>> {
    let mut selected = None;
    for key in ["max_completion_tokens", "max_tokens"] {
        let Some(value) = body.get(key).filter(|v| !v.is_null()) else { continue };
        let n = value.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|&n| n > 0)
            .ok_or_else(|| anyhow!("{key} must be a positive integer"))?;
        selected.get_or_insert(n);
    }
    Ok(selected)
}

fn parse_request(state: &AppState, body: &Value, raw: bool, slot: &mut JobSlot) -> Result<Req> {
    if body.get("n").and_then(Value::as_u64).unwrap_or(1) != 1 {
        return Err(anyhow!("only n = 1 is supported"));
    }
    let reasoning_budget = request_reasoning_budget(body, raw, state.opts.reasoning_budget)?;
    validate_force_ids(reasoning_budget, state.force_ids)?;
    let stop = request_stop(body)?;
    let requested_max = request_max_tokens(body)?;
    let (prompt, images) = request_prompt(state, body, raw, slot)?;
    if prompt.is_empty() {
        return Err(anyhow!("empty prompt"));
    }
    if prompt.len() >= state.n_ctx {
        return Err(anyhow!("prompt is {} tokens; the context is {}", prompt.len(), state.n_ctx));
    }
    let room = state.n_ctx - prompt.len();
    let max_new = requested_max.map(|v| v.min(room))
        .unwrap_or(if raw { room.min(16) } else { room });
    let d = state.opts.defaults;
    let f = |k: &str, dv: f32| body.get(k).and_then(Value::as_f64).map(|v| v as f32).unwrap_or(dv);
    // no seed given: the clock plus a request counter (the clock alone repeats for requests that arrive together,
    // e.g. every 100 ns on Windows, and those would then sample identical text)
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or_else(|| {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
        t ^ COUNTER.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    });
    let sampling = Sampling {
        temperature: f("temperature", d.temperature),
        top_p: f("top_p", d.top_p),
        min_p: f("min_p", d.min_p),
        top_k: body.get("top_k").and_then(Value::as_i64).map(|v| v as i32).unwrap_or(d.top_k),
        seed,
        repeat_penalty: body.get("repeat_penalty").or_else(|| body.get("repetition_penalty")).and_then(Value::as_f64).map(|v| v as f32).unwrap_or(d.repeat_penalty),
        presence_penalty: f("presence_penalty", 0.0),
        frequency_penalty: f("frequency_penalty", 0.0),
        last_n: body.get("repeat_last_n").and_then(Value::as_i64).map(|v| v.clamp(0, 1024) as i32).unwrap_or(d.repeat_last_n),
        ban: -1,
    };
    if !(sampling.repeat_penalty > 0.0) {
        return Err(anyhow!("repeat_penalty must be positive"));
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let schema = if raw { None } else { structured::requested_schema(body)? };
    let tools = !raw && body.get("tool_choice").and_then(Value::as_str) != Some("none")
        && body.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty());
    Ok(Req { prompt, images, max_new, reasoning_budget, sampling, stop, stream, include_usage, schema, tools })
}

fn usage(prompt_tokens: usize, cached: usize, completion: usize) -> Value {
    json!({"prompt_tokens": prompt_tokens, "completion_tokens": completion, "total_tokens": prompt_tokens + completion,
        "prompt_tokens_details": {"cached_tokens": cached}})
}

fn json_content_type(headers: &HeaderMap) -> bool {
    let content_type = headers.get_all("content-type");
    let mut values = content_type.iter();
    let Some(value) = values.next().and_then(|v| v.to_str().ok()) else { return false };
    if values.next().is_some() {
        return false;
    }
    let media_type = value.split(';').next().unwrap_or_default().trim();
    let Some((kind, subtype)) = media_type.split_once('/') else { return false };
    if !kind.eq_ignore_ascii_case("application") || subtype.is_empty() || !subtype.bytes().all(|b| {
        b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
    }) {
        return false;
    }
    subtype.eq_ignore_ascii_case("json")
        || subtype.rsplit_once('+').is_some_and(|(name, suffix)| !name.is_empty() && suffix.eq_ignore_ascii_case("json"))
}

async fn chat_completions(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Body) -> Response {
    start(state, headers, body, false).await
}

async fn completions(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Body) -> Response {
    start(state, headers, body, true).await
}

fn request_content_length(headers: &HeaderMap, max_bytes: usize) -> Result<Option<u64>, StatusCode> {
    let content_length = headers.get_all("content-length");
    let mut values = content_length.iter();
    let Some(value) = values.next() else { return Ok(None) };
    if values.next().is_some() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let value = value.to_str().map_err(|_| StatusCode::BAD_REQUEST)?;
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let length = value.parse::<u64>().map_err(|_| StatusCode::PAYLOAD_TOO_LARGE)?;
    if length > max_bytes as u64 {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    Ok(Some(length))
}

#[derive(Debug, PartialEq, Eq)]
enum BodyReadError {
    TooLarge,
    TimedOut,
    Read,
}

impl IntoResponse for BodyReadError {
    fn into_response(self) -> Response {
        match self {
            Self::TooLarge => err(StatusCode::PAYLOAD_TOO_LARGE, "request body exceeds the size limit"),
            Self::TimedOut => err(StatusCode::REQUEST_TIMEOUT, "request body read timed out"),
            Self::Read => err(StatusCode::BAD_REQUEST, "could not read request body"),
        }
    }
}

async fn read_body(body: Body, limits: &BodyLimits) -> Result<Vec<u8>, BodyReadError> {
    let started = tokio::time::Instant::now();
    let mut stream = body.into_data_stream();
    let mut bytes = Vec::new();
    loop {
        let deadline = if limits.min_rate == 0 {
            limits.total
        } else {
            let rate_nanos = (bytes.len() as u128).saturating_mul(1_000_000_000) / limits.min_rate as u128;
            limits.total.min(limits.grace.saturating_add(
                Duration::from_nanos(rate_nanos.min(u64::MAX as u128) as u64),
            ))
        };
        let Some(remaining) = deadline.checked_sub(started.elapsed()).filter(|d| !d.is_zero()) else {
            return match stream.next().now_or_never() {
                Some(None) => Ok(bytes),
                _ => Err(BodyReadError::TimedOut),
            };
        };
        let waiting = tokio::time::Instant::now();
        let chunk = tokio::time::timeout(limits.idle.min(remaining), stream.next()).await
            .map_err(|_| BodyReadError::TimedOut)?;
        let Some(chunk) = chunk else { return Ok(bytes) };
        if started.elapsed() >= deadline || waiting.elapsed() >= limits.idle {
            return Err(BodyReadError::TimedOut);
        }
        let chunk = chunk.map_err(|_| BodyReadError::Read)?;
        if chunk.len() > limits.max_bytes - bytes.len() {
            return Err(BodyReadError::TooLarge);
        }
        bytes.extend_from_slice(&chunk);
    }
}

async fn admit_body(admission: &BodyAdmission, headers: &HeaderMap, body: Body) -> Result<Vec<u8>, Response> {
    if !json_content_type(headers) {
        return Err(err(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json or application/*+json"));
    }
    if let Err(status) = request_content_length(headers, admission.limits.max_bytes) {
        return Err(if status == StatusCode::PAYLOAD_TOO_LARGE {
            BodyReadError::TooLarge.into_response()
        } else {
            err(status, "Content-Length must be a single non-negative integer")
        });
    }
    if admission.pending.load(Ordering::Relaxed) >= MAX_PENDING {
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, "GPU queue is full"));
    }
    let _read_permit = match tokio::time::timeout(Duration::from_millis(250), admission.readers.acquire()).await {
        Ok(Ok(permit)) => permit,
        _ => return Err(err(StatusCode::SERVICE_UNAVAILABLE, "request body readers are busy")),
    };
    read_body(body, &admission.limits).await.map_err(IntoResponse::into_response)
}

async fn start(state: Arc<AppState>, headers: HeaderMap, body: Body, raw: bool) -> Response {
    if state.gpu_thread.is_finished() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "GPU worker is not running");
    }
    let body = match admit_body(&state.admission, &headers, body).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    // Reserve only after reading so slow uploads cannot occupy GPU queue slots; recheck races atomically.
    let Some(mut slot) = JobSlot::reserve(&state.admission.pending) else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "GPU queue is full");
    };
    let permit = match tokio::time::timeout(Duration::from_secs(2), state.builds.clone().acquire_owned()).await {
        Ok(Ok(permit)) => permit,
        _ => return err(StatusCode::SERVICE_UNAVAILABLE, "request preparation is busy"),
    };
    let build_state = state.clone();
    let (req, slot) = match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let body: Value = serde_json::from_slice(&body).context("invalid JSON")?;
        let req = parse_request(&build_state, &body, raw, &mut slot)?;
        Ok::<_, anyhow::Error>((req, slot))
    }).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            let status = if e.chain().any(|c| c.is::<ImageQueueFull>()) { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::BAD_REQUEST };
            return err(status, format!("{e:#}"));
        }
        Err(_) => return err(StatusCode::INTERNAL_SERVER_ERROR, "request preparation failed"),
    };
    let (tx, rx) = mpsc::unbounded_channel();
    let stream = req.stream;
    let include_usage = req.include_usage;
    if let Err(e) = state.jobs.try_send(Job { slot, prompt: req.prompt, images: req.images, max_new: req.max_new, reasoning_budget: req.reasoning_budget, loop_guard: state.opts.loop_guard && state.force_ids.is_some(), schema: req.schema, tools: req.tools, sampling: req.sampling, stop: req.stop, raw, tx }) {
        return match e {
            std::sync::mpsc::TrySendError::Full(_) => err(StatusCode::SERVICE_UNAVAILABLE, "GPU queue is full"),
            std::sync::mpsc::TrySendError::Disconnected(_) => err(StatusCode::SERVICE_UNAVAILABLE, "GPU worker is not running"),
        };
    }
    let id = new_id(if raw { "cmpl-" } else { "chatcmpl-" });
    let model = state.opts.model_id.clone();
    let created = now();
    match (raw, stream) {
        (false, true) => sse_response(rx, id, model, created, include_usage).into_response(),
        (false, false) => collect_response(rx, id, model, created).await,
        (true, true) => sse_text(rx, id, model, created, include_usage).into_response(),
        (true, false) => collect_text(rx, id, model, created).await,
    }
}

async fn collect_text(mut rx: mpsc::UnboundedReceiver<Out>, id: String, model: String, created: u64) -> Response {
    let mut text = String::new();
    let (mut prompt_tokens, mut cached) = (0, 0);
    while let Some(o) = rx.recv().await {
        match o {
            Out::Started { prompt_tokens: p, cached: c } => {
                prompt_tokens = p;
                cached = c;
            }
            Out::Ev(Event::Content(s) | Event::Reasoning(s)) => text.push_str(&s),
            Out::Ev(_) => {}
            Out::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            Out::Invalid(e) => return err(StatusCode::BAD_REQUEST, e),
            Out::Done { finish, completion_tokens } => {
                return Json(json!({"id": id, "object": "text_completion", "created": created, "model": model,
                    "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}],
                    "usage": usage(prompt_tokens, cached, completion_tokens)}))
                .into_response();
            }
        }
    }
    err(StatusCode::INTERNAL_SERVER_ERROR, "generation ended unexpectedly")
}

fn sse_text(rx: mpsc::UnboundedReceiver<Out>, id: String, model: String, created: u64, include_usage: bool) -> Sse<impl futures_util::Stream<Item = Result<SseEvent, Infallible>>> {
    let chunk = move |text: &str, finish: Option<&str>| -> SseEvent {
        SseEvent::default().data(
            json!({"id": id, "object": "text_completion", "created": created, "model": model,
                "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}]})
            .to_string(),
        )
    };
    let (mut prompt_tokens, mut cached) = (0usize, 0usize);
    let events = UnboundedReceiverStream::new(rx).flat_map(move |o| {
        let mut out: Vec<SseEvent> = Vec::new();
        match o {
            Out::Started { prompt_tokens: p, cached: c } => {
                prompt_tokens = p;
                cached = c;
            }
            Out::Ev(Event::Content(s) | Event::Reasoning(s)) => out.push(chunk(&s, None)),
            Out::Ev(_) => {}
            Out::Error(e) | Out::Invalid(e) => out.push(SseEvent::default().data(json!({"error": {"message": e}}).to_string())),
            Out::Done { finish, completion_tokens } => {
                out.push(chunk("", Some(finish)));
                if include_usage {
                    out.push(SseEvent::default().data(json!({"object": "text_completion", "choices": [], "usage": usage(prompt_tokens, cached, completion_tokens)}).to_string()));
                }
                out.push(SseEvent::default().data("[DONE]"));
            }
        }
        futures_util::stream::iter(out.into_iter().map(Ok))
    });
    Sse::new(events).keep_alive(KeepAlive::default())
}

async fn collect_response(mut rx: mpsc::UnboundedReceiver<Out>, id: String, model: String, created: u64) -> Response {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut tool_calls = Vec::new();
    let (mut prompt_tokens, mut cached) = (0, 0);
    while let Some(o) = rx.recv().await {
        match o {
            Out::Started { prompt_tokens: p, cached: c } => {
                prompt_tokens = p;
                cached = c;
            }
            Out::Ev(Event::Content(s)) => content.push_str(&s),
            Out::Ev(Event::Reasoning(s)) => reasoning.push_str(&s),
            Out::Ev(Event::ToolCall { name, arguments }) => {
                tool_calls.push(json!({"id": new_id("call_"), "type": "function", "function": {"name": name, "arguments": arguments}}))
            }
            Out::Ev(Event::End) => {}
            Out::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            Out::Invalid(e) => return err(StatusCode::BAD_REQUEST, e),
            Out::Done { finish, completion_tokens } => {
                let mut msg = json!({"role": "assistant", "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) }});
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = Value::String(reasoning);
                }
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = Value::Array(tool_calls);
                }
                return Json(json!({"id": id, "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage(prompt_tokens, cached, completion_tokens)}))
                .into_response();
            }
        }
    }
    err(StatusCode::INTERNAL_SERVER_ERROR, "generation ended unexpectedly")
}

fn sse_response(rx: mpsc::UnboundedReceiver<Out>, id: String, model: String, created: u64, include_usage: bool) -> Sse<impl futures_util::Stream<Item = Result<SseEvent, Infallible>>> {
    let chunk = move |delta: Value, finish: Option<&str>| -> SseEvent {
        SseEvent::default().data(
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
            .to_string(),
        )
    };
    let first = chunk(json!({"role": "assistant", "content": ""}), None);
    let mut n_tools = 0usize;
    let (mut prompt_tokens, mut cached) = (0usize, 0usize);
    let usage_tail = include_usage;
    let events = UnboundedReceiverStream::new(rx).flat_map(move |o| {
        let mut out: Vec<SseEvent> = Vec::new();
        match o {
            Out::Started { prompt_tokens: p, cached: c } => {
                prompt_tokens = p;
                cached = c;
            }
            Out::Ev(Event::Content(s)) => out.push(chunk(json!({"content": s}), None)),
            Out::Ev(Event::Reasoning(s)) => out.push(chunk(json!({"reasoning_content": s}), None)),
            Out::Ev(Event::ToolCall { name, arguments }) => {
                out.push(chunk(
                    json!({"tool_calls": [{"index": n_tools, "id": new_id("call_"), "type": "function", "function": {"name": name, "arguments": arguments}}]}),
                    None,
                ));
                n_tools += 1;
            }
            Out::Ev(Event::End) => {}
            Out::Error(e) | Out::Invalid(e) => out.push(SseEvent::default().data(json!({"error": {"message": e}}).to_string())),
            Out::Done { finish, completion_tokens } => {
                out.push(chunk(json!({}), Some(finish)));
                if usage_tail {
                    out.push(SseEvent::default().data(
                        json!({"object": "chat.completion.chunk", "choices": [], "usage": usage(prompt_tokens, cached, completion_tokens)}).to_string(),
                    ));
                }
                out.push(SseEvent::default().data("[DONE]"));
            }
        }
        futures_util::stream::iter(out.into_iter().map(Ok))
    });
    let stream = futures_util::stream::once(async move { Ok(first) }).chain(events);
    Sse::new(stream).keep_alive(KeepAlive::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_body_limits() -> BodyLimits {
        BodyLimits {
            max_bytes: 16,
            total: Duration::from_millis(2000),
            idle: Duration::from_millis(1000),
            grace: Duration::from_millis(100),
            min_rate: 1000,
        }
    }

    #[tokio::test]
    async fn body_reader_cuts_off_slow_drips_at_the_rate_deadline() {
        let limits = small_body_limits();
        let stream = futures_util::stream::unfold(0, |n| async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            Some((Ok::<_, std::io::Error>("x"), n + 1))
        });
        let started = tokio::time::Instant::now();
        assert_eq!(read_body(Body::from_stream(stream), &limits).await, Err(BodyReadError::TimedOut));
        assert!(started.elapsed() < limits.idle);
    }

    #[tokio::test]
    async fn body_reader_cuts_off_a_missing_chunk_at_the_idle_deadline() {
        let limits = BodyLimits { idle: Duration::from_millis(40), grace: Duration::from_millis(1000), ..small_body_limits() };
        let stream = futures_util::stream::pending::<Result<&'static str, std::io::Error>>();
        let started = tokio::time::Instant::now();
        assert_eq!(read_body(Body::from_stream(stream), &limits).await, Err(BodyReadError::TimedOut));
        assert!(started.elapsed() < limits.grace);
    }

    #[tokio::test]
    async fn body_reader_caps_the_total_deadline() {
        let limits = BodyLimits { total: Duration::from_millis(40), grace: Duration::from_millis(1000), ..small_body_limits() };
        let stream = futures_util::stream::pending::<Result<&'static str, std::io::Error>>();
        let started = tokio::time::Instant::now();
        assert_eq!(read_body(Body::from_stream(stream), &limits).await, Err(BodyReadError::TimedOut));
        assert!(started.elapsed() < limits.grace);
    }

    #[tokio::test]
    async fn body_reader_rejects_chunked_bodies_above_the_limit() {
        let limits = small_body_limits();
        let chunks = [
            Ok::<_, std::io::Error>(axum::body::Bytes::from(vec![0; limits.max_bytes / 2])),
            Ok(axum::body::Bytes::from(vec![0; limits.max_bytes / 2])),
            Ok(axum::body::Bytes::from_static(b"x")),
        ];
        let body = Body::from_stream(futures_util::stream::iter(chunks));
        assert_eq!(read_body(body, &limits).await, Err(BodyReadError::TooLarge));
    }

    #[tokio::test]
    async fn body_reader_returns_valid_bytes_in_order() {
        let limits = small_body_limits();
        let chunks = [Ok::<_, std::io::Error>("hello "), Ok("world")];
        let body = Body::from_stream(futures_util::stream::iter(chunks));
        assert_eq!(read_body(body, &limits).await.unwrap(), b"hello world");
        assert!(read_body(Body::empty(), &limits).await.unwrap().is_empty());
        assert_eq!(read_body(Body::from(vec![0; limits.max_bytes]), &limits).await.unwrap().len(), limits.max_bytes);
    }

    #[tokio::test]
    async fn body_reader_accepts_an_empty_body_with_a_zero_total_deadline() {
        let limits = BodyLimits { total: Duration::ZERO, ..small_body_limits() };
        assert_eq!(read_body(Body::empty(), &limits).await, Ok(Vec::new()));
    }

    #[tokio::test]
    async fn body_reader_rejects_a_pending_stream_with_a_zero_total_deadline() {
        let limits = BodyLimits { total: Duration::ZERO, ..small_body_limits() };
        let stream = futures_util::stream::pending::<Result<&'static str, std::io::Error>>();
        assert_eq!(read_body(Body::from_stream(stream), &limits).await, Err(BodyReadError::TimedOut));
    }

    #[tokio::test]
    async fn body_reader_rejects_a_ready_chunk_with_a_zero_total_deadline() {
        let limits = BodyLimits { total: Duration::ZERO, ..small_body_limits() };
        assert_eq!(read_body(Body::from("x"), &limits).await, Err(BodyReadError::TimedOut));
    }

    #[tokio::test]
    async fn body_reader_disables_the_rate_deadline_with_a_zero_minimum_rate() {
        let limits = BodyLimits {
            total: Duration::from_secs(60),
            idle: Duration::from_secs(60),
            grace: Duration::ZERO,
            min_rate: 0,
            ..small_body_limits()
        };
        let stream = futures_util::stream::once(async {
            tokio::task::yield_now().await;
            Ok::<_, std::io::Error>("hello world")
        });
        let body = Body::from_stream(stream);
        let read = read_body(body, &limits);
        tokio::pin!(read);
        assert!(read.as_mut().now_or_never().is_none());
        assert_eq!(read.await.unwrap(), b"hello world");
    }

    #[tokio::test]
    async fn body_reader_returns_a_typed_stream_error_without_transport_details() {
        let chunks = [
            Ok(axum::body::Bytes::from_static(b"partial")),
            Err(std::io::Error::other("private transport details")),
        ];
        let body = Body::from_stream(futures_util::stream::iter(chunks));
        let error = read_body(body, &small_body_limits()).await.unwrap_err();
        assert_eq!(error, BodyReadError::Read);
        let response = error.into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["message"], "could not read request body");
        assert!(!String::from_utf8_lossy(&bytes).contains("private transport details"));
    }

    struct AdmissionServer {
        addr: std::net::SocketAddr,
        admission: Arc<BodyAdmission>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for AdmissionServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl AdmissionServer {
        async fn new() -> Self {
            async fn route(State(admission): State<Arc<BodyAdmission>>, headers: HeaderMap, body: Body) -> Response {
                match admit_body(&admission, &headers, body).await {
                    Ok(bytes) => (StatusCode::OK, bytes).into_response(),
                    Err(response) => response,
                }
            }
            let admission = Arc::new(BodyAdmission {
                readers: Semaphore::new(2 * MAX_PENDING),
                limits: small_body_limits(),
                pending: Arc::new(AtomicUsize::new(0)),
            });
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let app = Router::new().route("/", post(route)).with_state(admission.clone());
            let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            Self { addr, admission, task }
        }

        fn request(headers: &str, body: &str) -> Vec<u8> {
            format!("POST / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{headers}\r\n{body}").into_bytes()
        }

        async fn exchange(&self, parts: Vec<(Duration, Vec<u8>)>) -> String {
            let addr = self.addr;
            tokio::task::spawn_blocking(move || {
                use std::io::{Read, Write};
                let mut socket = std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
                socket.set_nodelay(true).unwrap();
                socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                socket.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
                // Read from the start, on its own thread: a server that answers early (408, 413) and closes makes
                // the remaining writes reset the connection, and Windows then discards a reply not yet read.
                let mut reader = socket.try_clone().unwrap();
                let read = std::thread::spawn(move || {
                    let mut response = Vec::new();
                    let r = reader.read_to_end(&mut response);
                    (response, r)
                });
                for (delay, bytes) in parts {
                    std::thread::sleep(delay);
                    if socket.write_all(&bytes).is_err() {
                        break;
                    }
                }
                let (response, r) = read.join().unwrap();
                if let Err(error) = r {
                    // Rejecting an unread body may close the connection with a reset after the response (Windows
                    // reports it as an abort).
                    let closed = matches!(error.kind(), std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted);
                    assert!(closed && !response.is_empty(), "{error}");
                }
                String::from_utf8(response).unwrap()
            }).await.unwrap()
        }
    }

    #[tokio::test]
    async fn admission_over_http_rejects_headers_and_chunked_overflow_and_accepts_valid_bodies() {
        let server = AdmissionServer::new().await;
        for (headers, body, status) in [
            ("Content-Type: text/plain\r\nContent-Length: 2\r\n", "", 415),
            ("Content-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 3\r\n", "", 400),
            ("Content-Type: application/json\r\nContent-Length: 17\r\n", "", 413),
            ("Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n", "8\r\n12345678\r\n9\r\n123456789\r\n0\r\n\r\n", 413),
            ("Content-Type: application/json\r\nContent-Length: 2\r\n", "{}", 200),
        ] {
            let response = server.exchange(vec![(Duration::ZERO, AdmissionServer::request(headers, body))]).await;
            assert!(response.starts_with(&format!("HTTP/1.1 {status} ")), "{response}");
            if status == 200 {
                assert!(response.ends_with("{}"), "{response}");
            }
            assert_eq!(server.admission.readers.available_permits(), 2 * MAX_PENDING);
            assert_eq!(server.admission.pending.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn loopback_hosts_and_host_headers() {
        for h in ["127.0.0.1", "localhost", "LocalHost", "::1", "[::1]", "127.1.2.3"] {
            assert!(is_loopback_host(h), "{h}");
        }
        for h in ["0.0.0.0", "192.168.1.10", "::", "example.com", "localhost.example.com", ""] {
            assert!(!is_loopback_host(h), "{h}");
        }
        let host = |v: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(axum::http::header::HOST, v.parse().unwrap());
            host_header_is_local(&headers)
        };
        for v in ["localhost:8080", "127.0.0.1:8080", "[::1]:8080", "localhost", "127.0.0.1"] {
            assert!(host(v), "{v}");
        }
        for v in ["evil.example:8080", "evil.example", "192.168.1.10:8080", "localhost.evil.example:8080"] {
            assert!(!host(v), "{v}");
        }
        assert!(!host_header_is_local(&HeaderMap::new()));
        assert_eq!(body_limit(4096), MAX_BODY_BYTES);
        assert_eq!(body_limit(1 << 23), 1 << 27);
    }

    #[tokio::test]
    async fn admission_over_http_times_out_slow_drips() {
        let server = AdmissionServer::new().await;
        let mut parts = vec![(Duration::ZERO, AdmissionServer::request("Content-Type: application/json\r\nContent-Length: 16\r\n", "x"))];
        parts.extend((0..8).map(|_| (Duration::from_millis(25), b"x".to_vec())));
        let response = server.exchange(parts).await;
        assert!(response.starts_with("HTTP/1.1 408 "), "{response}");
        assert!(response.contains("request body read timed out"), "{response}");
        assert_eq!(server.admission.readers.available_permits(), 2 * MAX_PENDING);
    }

    #[tokio::test]
    async fn admission_over_http_accepts_a_waiting_request_when_a_reader_is_released() {
        let server = AdmissionServer::new().await;
        let permits = server.admission.readers.acquire_many((2 * MAX_PENDING - 1) as u32).await.unwrap();
        let permit = server.admission.readers.acquire().await.unwrap();
        assert_eq!(server.admission.readers.available_permits(), 0);
        let request = AdmissionServer::request("Content-Type: application/json\r\nContent-Length: 2\r\n", "{}");
        let response = server.exchange(vec![(Duration::ZERO, request)]);
        tokio::pin!(response);
        assert!(tokio::time::timeout(Duration::from_millis(50), &mut response).await.is_err());
        drop(permit);
        let response = response.await;
        assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
        assert!(response.ends_with("{}"), "{response}");
        assert_eq!(server.admission.readers.available_permits(), 1);
        drop(permits);
        assert_eq!(server.admission.readers.available_permits(), 2 * MAX_PENDING);
    }

    #[tokio::test]
    async fn admission_over_http_waits_for_reader_capacity_but_rejects_a_full_queue_before_waiting() {
        let server = AdmissionServer::new().await;
        let permits = server.admission.readers.acquire_many((2 * MAX_PENDING) as u32).await.unwrap();
        let request = AdmissionServer::request("Content-Type: application/json\r\nContent-Length: 2\r\n", "");
        let started = tokio::time::Instant::now();
        let response = server.exchange(vec![(Duration::ZERO, request.clone())]).await;
        assert!(response.starts_with("HTTP/1.1 503 "), "{response}");
        assert!(response.contains("request body readers are busy"), "{response}");
        assert!(started.elapsed() >= Duration::from_millis(250));
        assert_eq!(server.admission.readers.available_permits(), 0);

        server.admission.pending.store(MAX_PENDING, Ordering::Relaxed);
        let response = server.exchange(vec![(Duration::ZERO, request)]).await;
        assert!(response.starts_with("HTTP/1.1 503 "), "{response}");
        assert!(response.contains("GPU queue is full"), "{response}");
        assert_eq!(server.admission.pending.load(Ordering::Relaxed), MAX_PENDING);
        drop(permits);
        assert_eq!(server.admission.readers.available_permits(), 2 * MAX_PENDING);
    }

    #[test]
    fn content_length_requires_a_single_number_within_the_limit() {
        let mut headers = HeaderMap::new();
        assert_eq!(request_content_length(&headers, MAX_BODY_BYTES), Ok(None));
        for length in [0, 10, MAX_BODY_BYTES as u64] {
            headers.insert("content-length", length.to_string().parse().unwrap());
            assert_eq!(request_content_length(&headers, MAX_BODY_BYTES), Ok(Some(length)));
        }
        for value in ["", "abc", "-1", "+1", "1.0", "1, 1", " 1", "1 "] {
            headers.insert("content-length", value.parse().unwrap());
            assert_eq!(request_content_length(&headers, MAX_BODY_BYTES), Err(StatusCode::BAD_REQUEST), "{value}");
        }
        headers.insert("content-length", axum::http::HeaderValue::from_bytes(b"\xff").unwrap());
        assert_eq!(request_content_length(&headers, MAX_BODY_BYTES), Err(StatusCode::BAD_REQUEST));
        for value in [(MAX_BODY_BYTES + 1).to_string(), "18446744073709551616".to_string()] {
            headers.insert("content-length", value.parse().unwrap());
            assert_eq!(request_content_length(&headers, MAX_BODY_BYTES), Err(StatusCode::PAYLOAD_TOO_LARGE));
        }
        headers.insert("content-length", "10".parse().unwrap());
        headers.append("content-length", "10".parse().unwrap());
        assert_eq!(request_content_length(&headers, MAX_BODY_BYTES), Err(StatusCode::BAD_REQUEST));
        headers.insert("content-length", "10".parse().unwrap());
        headers.append("content-length", "20".parse().unwrap());
        assert_eq!(request_content_length(&headers, MAX_BODY_BYTES), Err(StatusCode::BAD_REQUEST));
    }

    #[test]
    fn content_type_requires_json_and_accepts_parameters_and_suffixes() {
        let mut headers = HeaderMap::new();
        assert!(!json_content_type(&headers));
        for value in ["application/json", "application/json; charset=utf-8", "Application/JSON", "application/problem+json", "application/vnd.api+json; charset=utf-8"] {
            headers.insert("content-type", value.parse().unwrap());
            assert!(json_content_type(&headers), "{value}");
        }
        for value in ["text/json", "text/plain", "application/+json", "application/jsonp", "application/json/extra", "application/has space+json", "application/json, application/json", ""] {
            headers.insert("content-type", value.parse().unwrap());
            assert!(!json_content_type(&headers), "{value}");
        }
        headers.insert("content-type", axum::http::HeaderValue::from_bytes(b"application/\xff+json").unwrap());
        assert!(!json_content_type(&headers));
        headers.insert("content-type", "application/json".parse().unwrap());
        headers.append("content-type", "application/json".parse().unwrap());
        assert!(!json_content_type(&headers));
    }

    #[test]
    fn image_budget_reserves_decode_and_rgb_bytes_and_releases_on_failure_and_completion() {
        let used = AtomicUsize::new(0);
        let first = ImageBytes::reserve(&used, 4096, 4096).unwrap();
        assert_eq!(first.bytes, 4096 * 4096 * 7);
        assert_eq!(used.load(Ordering::Relaxed), 4096 * 4096 * 7);
        let remaining = MAX_IMAGE_BYTES - used.load(Ordering::Relaxed);
        let rest = ImageBytes::reserve(&used, remaining / 7, 1).unwrap();
        assert!(ImageBytes::reserve(&used, 1, 1).is_err());
        assert!(ImageBytes::reserve(&used, usize::MAX, 2).is_err());
        drop(rest);
        let failed_build: Result<()> = (|| {
            let _image = ImageBytes::reserve(&used, 10, 20)?;
            Err(anyhow!("invalid request after image decode"))
        })();
        assert!(failed_build.is_err());
        assert_eq!(used.load(Ordering::Relaxed), 4096 * 4096 * 7);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        tx.try_send(first).unwrap();
        drop(rx.recv().unwrap());
        assert_eq!(used.load(Ordering::Relaxed), 0);
        drop(rx);
        assert!(tx.try_send(ImageBytes::reserve(&used, 10, 20).unwrap()).is_err());
        assert_eq!(used.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn request_log_line_reports_speed_cache_and_drafts() {
        let mut l = RequestLog { at: "2026-11-30 15:42:07".into(), id: 3, stream: None, prompt: 1830, cached: 1712, prompt_secs: 0.05, output: 513,
            decode_secs: 4.0, finish: "stop", spec: Some(SpecStats { passes: 0, drafted: 0, accepted: 0 }) };
        assert_eq!(l.to_string(), "[2026-11-30 15:42:07] request 3: prompt 1830 tokens (1712 cached), 118 processed in 0.05 s (2360 tok/s) | output 513 tokens in 4.00 s (128.0 tok/s) | stop");
        l.stream = Some(1);
        l.cached = 0;
        l.spec = Some(SpecStats { passes: 180, drafted: 540, accepted: 333 });
        assert_eq!(l.to_string(), "[2026-11-30 15:42:07] request 3 (stream 1): prompt 1830 tokens, 1830 processed in 0.05 s (36600 tok/s) | output 513 tokens in 4.00 s (128.0 tok/s) | stop\n                                            speculative: 333 of 540 drafted tokens accepted (61.7%), 2.85 tokens per step");
        l.output = 1;
        l.spec = None;
        assert!(l.to_string().ends_with("| output 1 tokens in 4.00 s | stop"));
    }

    #[test]
    fn timestamp_is_local_date_and_time() {
        let t = timestamp();
        assert_eq!(t.len(), 19, "{t}");
        assert!(t.starts_with("20") && &t[4..5] == "-" && &t[10..11] == " " && &t[13..14] == ":", "{t}");
    }

    #[test]
    fn forced_ids_are_required_only_with_a_reasoning_budget() {
        let ids = Some([1, 2, 3]);
        assert!(validate_force_ids(None, None).is_ok());
        assert!(validate_force_ids(None, ids).is_ok());
        assert!(validate_force_ids(Some(0), ids).is_ok());
        assert!(validate_force_ids(Some(10), ids).is_ok());
        assert!(validate_force_ids(Some(0), None).is_err());
        assert!(validate_force_ids(Some(10), None).is_err());
        let raw_budget = request_reasoning_budget(&json!({"thinking_token_budget": 10}), true, Some(10)).unwrap();
        assert!(validate_force_ids(raw_budget, None).is_ok());
    }

    #[test]
    fn key_comparison_checks_all_bytes_and_length() {
        assert!(keys_equal(b"secret", b"secret"));
        assert!(keys_equal(b"", b""));
        for key in [b"Secret".as_slice(), b"secreT", b"secre", b"secret!", b"", b"sec\0et"] {
            assert!(!keys_equal(b"secret", key));
        }
        assert!(!keys_equal(b"", b"\0"));
        assert!(!keys_equal(b"secret\0", b"secret"));
        let mut longer = b"secret".to_vec();
        longer.extend([0; 256]);
        assert!(!keys_equal(b"secret", &longer));
    }

    #[test]
    fn authorization_requires_explicit_access() {
        let mut headers = HeaderMap::new();
        assert!(!authorized(None, false, &headers));
        assert!(!authorized(Some(""), false, &headers));
        assert!(authorized(None, true, &headers));
        assert!(authorized(Some(""), true, &headers));
        assert!(!authorized(Some("secret"), false, &headers));
        assert!(!authorized(Some("secret"), true, &headers));
        for value in ["secret", "Basic secret", "bearer secret", "Bearer secreT", "Bearer secret!", "Bearer "] {
            headers.insert("authorization", value.parse().unwrap());
            assert!(!authorized(Some("secret"), false, &headers));
        }
        headers.insert("authorization", "Bearer secret".parse().unwrap());
        assert!(authorized(Some("secret"), false, &headers));
        headers.insert("authorization", " Bearer secret ".parse().unwrap());
        assert!(authorized(Some("secret"), false, &headers));
        headers.append("authorization", "Bearer secret".parse().unwrap());
        assert!(!authorized(Some("secret"), false, &headers));
        headers.insert("authorization", axum::http::HeaderValue::from_bytes(b"Bearer \xff").unwrap());
        assert!(!authorized(Some("secret"), false, &headers));
    }

    #[test]
    fn stop_validation_bounds_count_and_utf8_bytes() {
        assert!(request_stop(&json!({})).unwrap().is_empty());
        assert!(request_stop(&json!({"stop": null})).unwrap().is_empty());
        assert!(request_stop(&json!({"stop": ""})).unwrap().is_empty());
        assert_eq!(request_stop(&json!({"stop": "end"})).unwrap(), vec!["end"]);
        assert_eq!(request_stop(&json!({"stop": ["a", "", "b"]})).unwrap(), vec!["a", "b"]);
        assert_eq!(request_stop(&json!({"stop": vec!["x".repeat(256); 16]})).unwrap().len(), 16);
        assert!(request_stop(&json!({"stop": vec![""; 17]})).is_err());
        assert!(request_stop(&json!({"stop": "x".repeat(257)})).is_err());
        assert!(request_stop(&json!({"stop": ["x".repeat(257)]})).is_err());
        assert!(request_stop(&json!({"stop": "é".repeat(128)})).is_ok());
        assert!(request_stop(&json!({"stop": "é".repeat(129)})).is_err());
        for value in [json!(1), json!(true), json!({}), json!(["end", 1]), json!([null])] {
            assert!(request_stop(&json!({"stop": value})).is_err());
        }
    }

    #[test]
    fn image_validation_counts_all_messages_before_decoding() {
        let image = json!({"type": "image_url", "image_url": "not base64"});
        assert!(request_image_parts(&[], false).unwrap().is_empty());
        assert!(request_image_parts(&[json!({"content": "plain text"})], false).unwrap().is_empty());
        let messages = [json!({"content": vec![image.clone(); 4]}), json!({"content": vec![image.clone(); 4]})];
        assert_eq!(request_image_parts(&messages, true).unwrap().len(), 8);
        assert!(request_image_parts(&messages, false).is_err());
        let messages = [json!({"content": vec![image.clone(); 9]})];
        assert!(request_image_parts(&messages, true).is_err());
        let messages = [json!({"content": [
            {"type": "image"}, {"type": "input_image"}, {"type": "image_url"}, {"type": "text", "text": "hello"}
        ]})];
        assert_eq!(request_image_parts(&messages, true).unwrap().len(), 3);
        assert!(request_image_parts(&messages, false).is_err());
    }

    #[test]
    fn reasoning_end_only_when_open_and_budget_exhausted() {
        assert_eq!(reasoning_action(true, 0, Some(0), false, false), ReasoningAction::ForceClose);
        assert_eq!(reasoning_action(true, 2, Some(3), false, false), ReasoningAction::Continue);
        assert_eq!(reasoning_action(true, 3, Some(3), false, false), ReasoningAction::ForceClose);
        assert_eq!(reasoning_action(true, 4, Some(3), false, false), ReasoningAction::ForceClose);
        assert_eq!(reasoning_action(true, 100, None, false, false), ReasoningAction::Continue);
        assert_eq!(reasoning_action(false, 0, Some(0), false, false), ReasoningAction::Continue);
        assert_eq!(reasoning_action(false, 3, Some(3), false, false), ReasoningAction::Continue);
        // After the one forced close, text can continue but reopening reasoning ends the request.
        assert_eq!(reasoning_action(false, 3, Some(3), true, false), ReasoningAction::Continue);
        assert_eq!(reasoning_action(true, 3, Some(3), true, false), ReasoningAction::Length);
        assert_eq!(reasoning_action(true, 0, Some(3), true, false), ReasoningAction::Length);
        // a looping reasoning closes like a spent budget, once
        assert_eq!(reasoning_action(true, 10, None, false, true), ReasoningAction::ForceClose);
        assert_eq!(reasoning_action(false, 10, None, false, true), ReasoningAction::Continue);
        assert_eq!(reasoning_action(true, 10, None, true, true), ReasoningAction::Length);
    }

    #[test]
    fn loop_guard_fires_on_the_third_repeat_only() {
        // distinct reasoning never fires
        let mut g = LoopGuard::default();
        assert!(!(0..5000u32).any(|t| g.repeat(t, 4).is_some()));
        // a 100-token passage (4 bytes per token) written out twice (drafted, then final) does not fire; the third
        // time it does, one window (50 tokens = 200 bytes) into the repeat
        let passage: Vec<u32> = (10_000..10_100).collect();
        let mut g = LoopGuard::default();
        assert!(!passage.iter().chain(passage.iter()).any(|&t| g.repeat(t, 4).is_some()));
        let fired = passage.iter().position(|&t| g.repeat(t, 4).is_some());
        assert_eq!(fired, Some(49));
        // a symbol-dense snippet (1 byte per token, 60 tokens) quoted three times is shorter than the window
        let snippet: Vec<u32> = (20_000..20_060).collect();
        let mut g = LoopGuard::default();
        let mut n = 30_000u32;
        let mut fired = false;
        for _ in 0..3 {
            for _ in 0..80 {
                fired |= g.repeat(n, 4).is_some();
                n += 1;
            }
            fired |= snippet.iter().any(|&t| g.repeat(t, 1).is_some());
        }
        assert!(!fired);
    }

    #[test]
    fn loop_guard_counts_only_given_text_as_quotes() {
        // ids: 1 user, 2 system, 3 tool, 4 model, 200 past the vocabulary of 100 (an image row)
        let prompt = [2, 10, 1, 11, 200, 12, 4, 20, 21, 3, 13, 4, 22, 1, 14];
        // the model's own messages (an earlier round's reasoning and calls) and image rows are not given text
        assert_eq!(given_ids(&prompt, 100, Some(4), &[1, 2, 3]), vec![2, 10, 1, 11, 12, 3, 13, 1, 14]);
        // no model role token: everything but image rows
        assert_eq!(given_ids(&[10, 4, 20], 30, None, &[1, 2, 3]), vec![10, 4, 20]);
    }

    #[test]
    fn forced_headers_fit_context_and_output_allowance() {
        assert_eq!(forced_token_count(10, 20, 10, 4), 3);
        assert_eq!(forced_token_count(18, 20, 10, 4), 2);
        assert_eq!(forced_token_count(19, 20, 10, 4), 1);
        assert_eq!(forced_token_count(20, 20, 10, 4), 0);
        assert_eq!(forced_token_count(21, 20, 10, 4), 0);
        assert_eq!(forced_token_count(10, 20, 10, 9), 1);
        assert_eq!(forced_token_count(10, 20, 10, 10), 0);
        assert_eq!(forced_token_count(10, 20, 10, 11), 0);
    }

    #[test]
    fn pending_slots_are_bounded_and_released_on_completion_or_failure() {
        let pending = Arc::new(AtomicUsize::new(0));
        let mut slots: Vec<_> = (0..MAX_PENDING).map(|_| JobSlot::reserve(&pending).unwrap()).collect();
        assert!(JobSlot::reserve(&pending).is_none());
        assert_eq!(pending.load(Ordering::Relaxed), MAX_PENDING);
        drop(slots.pop());
        let slot = JobSlot::reserve(&pending).unwrap();
        drop(slots);
        assert_eq!(pending.load(Ordering::Relaxed), 1);
        let failed_build: Result<()> = (move || {
            let _slot = slot;
            Err(anyhow!("invalid request"))
        })();
        assert!(failed_build.is_err());
        assert_eq!(pending.load(Ordering::Relaxed), 0);

        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        assert!(tx.try_send(JobSlot::reserve(&pending).unwrap()).is_ok());
        assert_eq!(pending.load(Ordering::Relaxed), 1);
        drop(rx.recv().unwrap());
        assert_eq!(pending.load(Ordering::Relaxed), 0);
        drop(rx);
        assert!(tx.try_send(JobSlot::reserve(&pending).unwrap()).is_err());
        assert_eq!(pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn max_tokens_rejects_zero_and_preserves_completion_precedence() {
        assert_eq!(request_max_tokens(&json!({})).unwrap(), None);
        assert_eq!(request_max_tokens(&json!({"max_tokens": null})).unwrap(), None);
        assert_eq!(request_max_tokens(&json!({"max_completion_tokens": null})).unwrap(), None);
        assert_eq!(request_max_tokens(&json!({"max_tokens": 1})).unwrap(), Some(1));
        assert_eq!(request_max_tokens(&json!({"max_tokens": 2, "max_completion_tokens": null})).unwrap(), Some(2));
        assert_eq!(request_max_tokens(&json!({"max_tokens": 2, "max_completion_tokens": 3})).unwrap(), Some(3));
        for body in [json!({"max_tokens": 0}), json!({"max_completion_tokens": 0}),
            json!({"max_tokens": 0, "max_completion_tokens": 3})] {
            assert!(request_max_tokens(&body).is_err());
        }
        for value in [json!(-1), json!(1.5), json!(1.0), json!("3"), json!(true), json!([]), json!({})] {
            for key in ["max_tokens", "max_completion_tokens"] {
                let mut body = json!({"max_tokens": 2, "max_completion_tokens": 3});
                body[key] = value.clone();
                assert!(request_max_tokens(&body).is_err(), "{body}");
            }
        }
    }

    #[test]
    fn request_budget_overrides_default_and_raw_is_unlimited() {
        assert_eq!(request_reasoning_budget(&json!({}), false, None).unwrap(), None);
        assert_eq!(request_reasoning_budget(&json!({}), false, Some(5)).unwrap(), Some(5));
        assert_eq!(request_reasoning_budget(&json!({"thinking_token_budget": null}), false, Some(5)).unwrap(), Some(5));
        assert_eq!(request_reasoning_budget(&json!({"thinking_token_budget": null}), false, None).unwrap(), None);
        assert_eq!(request_reasoning_budget(&json!({"thinking_token_budget": 0}), false, Some(5)).unwrap(), Some(0));
        assert_eq!(request_reasoning_budget(&json!({"thinking_token_budget": 8}), false, Some(5)).unwrap(), Some(8));
        assert_eq!(request_reasoning_budget(&json!({}), true, Some(5)).unwrap(), None);
        // effort "none" (or 0) closes the reasoning at once unless the request sets its own budget
        assert_eq!(request_reasoning_budget(&json!({"reasoning_effort": "none"}), false, None).unwrap(), Some(0));
        assert_eq!(request_reasoning_budget(&json!({"reasoning_effort": 0}), false, Some(5)).unwrap(), Some(0));
        assert_eq!(request_reasoning_budget(&json!({"reasoning_effort": 0.0, "thinking_token_budget": null}), false, None).unwrap(), Some(0));
        assert_eq!(request_reasoning_budget(&json!({"reasoning_effort": "none", "thinking_token_budget": 50}), false, None).unwrap(), Some(50));
        assert_eq!(request_reasoning_budget(&json!({"reasoning_effort": "low"}), false, None).unwrap(), None);
        assert_eq!(request_reasoning_budget(&json!({"reasoning_effort": 0.2}), false, None).unwrap(), None);
        assert_eq!(request_reasoning_budget(&json!({"reasoning_effort": "none"}), true, None).unwrap(), None);
        assert_eq!(request_reasoning_budget(&json!({"thinking_token_budget": 0}), true, Some(5)).unwrap(), None);
    }

    #[test]
    fn request_budget_rejects_non_integers_and_negative_values() {
        for value in [json!(-1), json!(1.5), json!(1.0), json!("3"), json!(true), json!([]), json!({})] {
            let body = json!({"thinking_token_budget": value});
            assert!(request_reasoning_budget(&body, false, Some(5)).is_err());
            assert_eq!(request_reasoning_budget(&body, true, Some(5)).unwrap(), None);
        }
    }
}
