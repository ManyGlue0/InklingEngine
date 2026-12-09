//! Training examples: items rendered with the model's own chat template and tokenized, with the trained tokens
//! marked (what the model generates itself: each assistant turn from its `<|message_model|>` through
//! `<|content_model_end_sampling|>`; every token of a plain text document).

use crate::detect::{Item, Skip};
use anyhow::Result;
use inkling_core::Tokenizer;
use inkling_core::chat::render_prompt;
use serde_json::Value;
use std::ops::Range;

#[derive(Debug, Clone)]
pub struct Example {
    /// row index in the dataset
    pub row: usize,
    pub tokens: Vec<u32>,
    /// token index ranges the loss is computed on (the model learns to produce these tokens)
    pub train: Vec<Range<usize>>,
    /// shortened to `max_len` at the end of an assistant turn (or a text chunk)
    pub truncated: bool,
    /// rendered text (for the preview), with `text_train` the byte ranges of trained text
    pub text: String,
    pub text_train: Vec<Range<usize>>,
}

impl Example {
    pub fn n_train(&self) -> usize {
        self.train.iter().map(|r| r.len()).sum()
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    pub max_len: usize,
    /// reasoning effort written into the prompt; None: the template's default (0.9)
    pub effort: Option<Value>,
}

/// Tokenize `text[range]` with the request ranges clipped to it.
fn encode_part(tok: &Tokenizer, text: &str, range: Range<usize>, user: &[Range<usize>]) -> Result<Vec<u32>> {
    let plain: Vec<Range<usize>> = user
        .iter()
        .filter(|u| u.end > range.start && u.start < range.end)
        .map(|u| u.start.max(range.start) - range.start..u.end.min(range.end) - range.start)
        .collect();
    tok.encode_prompt(&text[range], &plain)
}

/// Render and tokenize one item. Text documents longer than `max_len` become several examples.
pub fn build(tok: &Tokenizer, row: usize, item: &Item, opt: &Options) -> Result<Vec<Example>, Skip> {
    match item {
        Item::Chat { messages, tools } => {
            let r = render_prompt(messages, Some(tools), opt.effort.as_ref()).map_err(|e| format!("cannot be rendered: {e}"))?;
            // the turn boundaries sit on control tokens, which encode alone: tokenizing the pieces separately gives
            // the same tokens as tokenizing the whole text
            let mut tokens = Vec::new();
            let mut train = Vec::new();
            let mut ends = Vec::new(); // token index after each assistant turn
            let mut at = 0;
            for span in &r.model {
                let ctx = encode_part(tok, &r.text, at..span.start, &r.user).map_err(|e| e.to_string())?;
                tokens.extend(ctx);
                let turn = encode_part(tok, &r.text, span.clone(), &r.user).map_err(|e| e.to_string())?;
                let a = tokens.len();
                tokens.extend(turn);
                train.push(a..tokens.len());
                ends.push((tokens.len(), span.end));
                at = span.end;
            }
            // nothing after the last turn (trailing turns were dropped), but keep the text whole
            let tail = encode_part(tok, &r.text, at..r.text.len(), &r.user).map_err(|e| e.to_string())?;
            tokens.extend(tail);
            let mut text_train: Vec<Range<usize>> = r.model.clone();
            let mut text = r.text;
            let mut truncated = false;
            if tokens.len() > opt.max_len {
                let Some(k) = ends.iter().rposition(|(t, _)| *t <= opt.max_len) else {
                    return Err(format!("its first answer ends after --max-len {} tokens", opt.max_len));
                };
                let (tok_end, byte_end) = ends[k];
                tokens.truncate(tok_end);
                train.truncate(k + 1);
                text.truncate(byte_end);
                text_train.truncate(k + 1);
                truncated = true;
            }
            Ok(vec![Example { row, tokens, train, truncated, text, text_train }])
        }
        Item::Text(t) => {
            let mut ids = tok.encode(t, false).map_err(|e| e.to_string())?;
            // the end-of-text token closes the document
            ids.push(tok.eos);
            let n = ids.len();
            let chunks: Vec<&[u32]> = ids.chunks(opt.max_len).collect();
            let mut out = Vec::new();
            for (i, c) in chunks.iter().enumerate() {
                // a short last piece of a long document adds little: fold it away
                if i > 0 && c.len() < 64 {
                    break;
                }
                let text = tok.decode(c, true);
                let len = text.len();
                out.push(Example { row, tokens: c.to_vec(), train: vec![0..c.len()], truncated: n > opt.max_len, text, text_train: vec![0..len] });
            }
            Ok(out)
        }
    }
}

/// Build every example, on all cores. Returns the examples (in row order) and the skipped rows with reasons.
pub fn build_all(tok: &Tokenizer, items: &[(usize, Item)], opt: &Options) -> (Vec<Example>, Vec<(usize, Skip)>) {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let chunk = items.len().div_ceil(threads).max(1);
    let parts: Vec<(Vec<Example>, Vec<(usize, Skip)>)> = std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let (mut ex, mut sk) = (Vec::new(), Vec::new());
                    for (row, item) in part {
                        match build(tok, *row, item, opt) {
                            Ok(e) => ex.extend(e),
                            Err(why) => sk.push((*row, why)),
                        }
                    }
                    (ex, sk)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut ex, mut sk) = (Vec::new(), Vec::new());
    for (e, s) in parts {
        ex.extend(e);
        sk.extend(s);
    }
    (ex, sk)
}
