//! Recognize what a dataset's rows look like and turn each row into a conversation (OpenAI-style messages and
//! tools) or a plain text document.
//!
//! Handled: message lists (OpenAI `role`/`content` with `tool_calls`, ShareGPT `from`/`value` with glaive-style
//! `function_call`/`observation` turns, TRL `prompt`/`completion` lists, preference data's `chosen`), instruction
//! pairs (Alpaca `instruction`/`input`/`output`, `prompt`/`response`, `question`/`answer`, ...), text already
//! formatted for another model (ChatML, Llama 3, Llama 2, Gemma, Zephyr, Alpaca, Human:/Assistant:), and plain text.
//! Inside messages: `<think>` blocks become reasoning, Hermes/Qwen `<tool_call>` JSON becomes real tool calls,
//! `<tools>` in a system prompt becomes tool definitions.

use serde_json::{Map, Value, json};

/// A training item.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Chat { messages: Vec<Value>, tools: Vec<Value> },
    Text(String),
}

/// Why a row was left out (shown grouped in the preview).
pub type Skip = String;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Template {
    ChatMl,
    Llama3,
    Llama2,
    Gemma,
    Zephyr,
    Alpaca,
    HumanAssistant,
}

impl Template {
    fn name(self) -> &'static str {
        match self {
            Template::ChatMl => "ChatML (<|im_start|>)",
            Template::Llama3 => "Llama 3 (<|start_header_id|>)",
            Template::Llama2 => "Llama 2 ([INST])",
            Template::Gemma => "Gemma (<start_of_turn>)",
            Template::Zephyr => "Zephyr (<|user|>, <|assistant|>)",
            Template::Alpaca => "Alpaca (### Instruction / ### Response)",
            Template::HumanAssistant => "Human: / Assistant:",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Format {
    /// a list of turns in `col`, with role and content keys
    Turns { col: String, role: String, content: String, tools: Option<String> },
    /// TRL: `prompt` and `completion` (or `chosen`) are both turn lists
    PromptCompletion { prompt: String, completion: String, role: String, content: String, tools: Option<String> },
    /// one request and one answer per row
    Pair { system: Option<String>, prompt: String, input: Option<String>, response: String },
    /// text formatted with another model's chat template
    Templated { col: String, template: Template },
    /// plain text: trained on every token
    Text { col: String },
}

impl Format {
    pub fn describe(&self) -> String {
        match self {
            Format::Turns { col, role, content, tools } => {
                let style = if role == "from" { "ShareGPT style" } else { "OpenAI style" };
                let t = tools.as_ref().map(|t| format!(", tool definitions in `{t}`")).unwrap_or_default();
                format!("conversations in `{col}` ({role}/{content}, {style}){t}")
            }
            Format::PromptCompletion { prompt, completion, tools, .. } => {
                let t = tools.as_ref().map(|t| format!(", tool definitions in `{t}`")).unwrap_or_default();
                let pref = if completion == "chosen" { " (preference data: trained on the chosen answers)" } else { "" };
                format!("conversations split into `{prompt}` and `{completion}`{pref}{t}")
            }
            Format::Pair { system, prompt, input, response } => {
                let mut s = format!("request/answer pairs: `{prompt}`");
                if let Some(i) = input {
                    s += &format!(" + `{i}`");
                }
                s += &format!(" -> `{response}`");
                if let Some(sy) = system {
                    s += &format!(", system prompt in `{sy}`");
                }
                if response == "chosen" {
                    s += " (preference data: trained on the chosen answers)";
                }
                s
            }
            Format::Templated { col, template } => format!("conversations in `{col}`, written in another model's chat format: {}", template.name()),
            Format::Text { col } => format!("plain text in `{col}` (no conversations: trained on all of the text)"),
        }
    }
}

const TURN_COLS: [&str; 9] = ["messages", "conversations", "conversation", "chat", "dialog", "dialogue", "turns", "chosen", "data"];
const ROLE_KEYS: [&str; 4] = ["role", "from", "speaker", "author"];
const CONTENT_KEYS: [&str; 4] = ["content", "value", "text", "message"];
const TOOL_COLS: [&str; 3] = ["tools", "functions", "tool_definitions"];
const PROMPT_KEYS: [&str; 9] = ["instruction", "prompt", "question", "query", "input", "user", "human", "problem", "request"];
const RESPONSE_KEYS: [&str; 11] = ["output", "response", "completion", "answer", "chosen", "assistant", "gpt", "reply", "target", "solution", "answers"];
const SYSTEM_KEYS: [&str; 3] = ["system", "system_prompt", "system_message"];
const TEXT_KEYS: [&str; 6] = ["text", "content", "document", "body", "raw", "markdown"];

fn nonnull<'a>(row: &'a Value, k: &str) -> Option<&'a Value> {
    row.get(k).filter(|v| !v.is_null())
}

/// The role and content keys of a list of turns, if `v` is one.
fn turn_keys(v: &Value) -> Option<(String, String)> {
    let first = v.as_array()?.iter().find(|t| t.is_object())?;
    let role = ROLE_KEYS.iter().find(|k| first.get(**k).is_some_and(Value::is_string))?;
    let content = CONTENT_KEYS.iter().find(|k| first.get(**k).is_some())?;
    Some((role.to_string(), content.to_string()))
}

/// Detect the format from the first rows.
pub fn detect(rows: &[Value]) -> Result<Format, String> {
    let sample: Vec<&Map<String, Value>> = rows.iter().take(200).filter_map(Value::as_object).collect();
    if sample.is_empty() {
        return Err("the rows are not JSON objects".into());
    }
    // the first non-null value of each column
    let mut cols: Vec<(&str, &Value)> = Vec::new();
    for r in &sample {
        for (k, v) in r.iter() {
            if !v.is_null() && !cols.iter().any(|(c, _)| *c == k) {
                cols.push((k, v));
            }
        }
    }
    let col = |name: &str| cols.iter().find(|(c, _)| c.eq_ignore_ascii_case(name)).map(|(c, v)| (c.to_string(), *v));
    let tools = TOOL_COLS.iter().find_map(|t| col(t)).filter(|(_, v)| v.is_array() || v.is_string()).map(|(c, _)| c);

    // turn lists
    if let Some((p, pv)) = col("prompt") {
        for comp in ["completion", "chosen"] {
            if let (Some((rk, ck)), Some((c, cv))) = (turn_keys(pv), col(comp)) {
                if turn_keys(cv).is_some() {
                    return Ok(Format::PromptCompletion { prompt: p, completion: c, role: rk, content: ck, tools });
                }
            }
        }
    }
    let mut turn_cols: Vec<(String, String, String)> = cols.iter().filter_map(|(c, v)| turn_keys(v).map(|(r, k)| (c.to_string(), r, k))).collect();
    turn_cols.sort_by_key(|(c, _, _)| TURN_COLS.iter().position(|t| c.eq_ignore_ascii_case(t)).unwrap_or(99));
    if let Some((c, role, content)) = turn_cols.into_iter().next() {
        return Ok(Format::Turns { col: c, role, content, tools });
    }

    // request/answer pairs
    let strcol = |k: &str| col(k).filter(|(_, v)| v.is_string()).map(|(c, _)| c);
    // a string column with the key as one word of its name (`target_tweet`, `gold_answer`, `user_prompt`)
    let wordcol = |k: &str| {
        cols.iter()
            .filter(|(c, v)| v.is_string() && c.split(['_', '-', ' ']).any(|w| w.eq_ignore_ascii_case(k)))
            .map(|(c, _)| c.to_string())
            .next()
    };
    let response = RESPONSE_KEYS.iter().find_map(|k| strcol(k)).or_else(|| RESPONSE_KEYS.iter().find_map(|k| wordcol(k)));
    let prompt = PROMPT_KEYS.iter().find_map(|k| strcol(k)).or_else(|| PROMPT_KEYS.iter().find_map(|k| wordcol(k)));
    let prompt = prompt.filter(|p| response.as_ref() != Some(p));
    if let (Some(prompt), Some(response)) = (prompt, response) {
        let input = (prompt.eq_ignore_ascii_case("instruction")).then(|| strcol("input")).flatten();
        let system = SYSTEM_KEYS.iter().find_map(|k| strcol(k));
        return Ok(Format::Pair { system, prompt, input, response });
    }

    // text
    let text_col = TEXT_KEYS.iter().find_map(|k| strcol(k)).or_else(|| {
        // the string column with the longest values
        let strings: Vec<&str> = cols.iter().filter(|(_, v)| v.is_string()).map(|(c, _)| *c).collect();
        strings
            .into_iter()
            .max_by_key(|c| sample.iter().filter_map(|r| r.get(*c).and_then(Value::as_str)).map(str::len).sum::<usize>())
            .map(str::to_owned)
    });
    let Some(text_col) = text_col else {
        let names: Vec<&str> = cols.iter().map(|(c, _)| *c).collect();
        return Err(format!("no conversations, instruction pairs or text found (columns: {})", names.join(", ")));
    };
    let texts: Vec<&str> = sample.iter().filter_map(|r| r.get(&text_col).and_then(Value::as_str)).collect();
    let mut best: Option<(Template, usize)> = None;
    for t in [Template::ChatMl, Template::Llama3, Template::Gemma, Template::Llama2, Template::Zephyr, Template::Alpaca, Template::HumanAssistant] {
        let n = texts.iter().filter(|s| looks_like(t, s)).count();
        if n * 2 > texts.len() && best.is_none_or(|(_, b)| n > b) {
            best = Some((t, n));
        }
    }
    Ok(match best {
        Some((template, _)) => Format::Templated { col: text_col, template },
        None => Format::Text { col: text_col },
    })
}

fn looks_like(t: Template, s: &str) -> bool {
    match t {
        Template::ChatMl => s.contains("<|im_start|>"),
        Template::Llama3 => s.contains("<|start_header_id|>"),
        Template::Gemma => s.contains("<start_of_turn>"),
        Template::Llama2 => s.contains("[INST]") && s.contains("[/INST]"),
        Template::Zephyr => s.contains("<|user|>") && s.contains("<|assistant|>"),
        Template::Alpaca => s.contains("### Instruction:") && s.contains("### Response:"),
        Template::HumanAssistant => {
            (s.contains("Human:") && s.contains("Assistant:")) || (s.contains("USER:") && s.contains("ASSISTANT:"))
        }
    }
}

// ---- turning a row into an item ----

#[derive(Debug, Clone, Copy, PartialEq)]
enum Role {
    System,
    User,
    Assistant,
    ToolCall,
    ToolResult,
}

fn role_of(raw: &str) -> Option<Role> {
    Some(match raw.trim().to_ascii_lowercase().as_str() {
        "system" | "developer" | "sys" => Role::System,
        "user" | "human" | "prompter" | "question" | "customer" | "usr" => Role::User,
        "assistant" | "gpt" | "model" | "bot" | "chatgpt" | "bing" | "bard" | "ai" | "answer" | "character" | "char" | "gpt4" | "claude" => Role::Assistant,
        "function_call" | "tool_call" | "tool_calls" | "function-call" => Role::ToolCall,
        "tool" | "observation" | "function_response" | "function" | "ipython" | "tool_response" | "tool_result" | "function-response" => Role::ToolResult,
        _ => return None,
    })
}

/// Text of a content value: a string, or the text parts of a list (images are not trainable here).
fn content_text(v: Option<&Value>) -> Result<String, Skip> {
    match v {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o) => {
                        let ty = o.get("type").and_then(Value::as_str).unwrap_or("text");
                        if ty.contains("image") || ty.contains("audio") || ty.contains("video") {
                            return Err("has images or audio (training is text only)".into());
                        }
                        if let Some(t) = o.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    _ => {}
                }
            }
            Ok(out)
        }
        Some(v) => Ok(v.to_string()),
    }
}

/// Tool definitions from a column (a JSON array, or a string holding one).
fn parse_tools(v: Option<&Value>) -> Result<Vec<Value>, Skip> {
    let v = match v {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) if s.trim().is_empty() || s.trim() == "[]" => return Ok(vec![]),
        Some(Value::String(s)) => json_values(s).ok_or_else(|| Skip::from("tool definitions are not valid JSON"))?,
        Some(Value::Array(a)) => a.clone(),
        Some(o @ Value::Object(_)) => vec![o.clone()],
        Some(_) => return Err("tool definitions are not valid JSON".into()),
    };
    let mut out = Vec::new();
    for t in v {
        let t = match t {
            // a list of definitions stored as strings
            Value::String(s) => serde_json::from_str(&s).map_err(|_| Skip::from("tool definitions are not valid JSON"))?,
            t => t,
        };
        let f = t.get("function").unwrap_or(&t);
        if !f.get("name").is_some_and(Value::is_string) {
            return Err("a tool definition has no name".into());
        }
        out.push(t);
    }
    Ok(out)
}

/// One JSON value, an array, or several values in a row (one per line, as Hermes writes them).
fn json_values(s: &str) -> Option<Vec<Value>> {
    let s = s.trim();
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return Some(match v {
            Value::Array(a) => a,
            v => vec![v],
        });
    }
    let mut out = Vec::new();
    for v in serde_json::Deserializer::from_str(s).into_iter::<Value>() {
        match v.ok()? {
            Value::Array(a) => out.extend(a),
            v => out.push(v),
        }
    }
    (!out.is_empty()).then_some(out)
}

/// A tool call from glaive/Hermes JSON: {"name": ..., "arguments"|"parameters"|"args": {...} or "{...}"}.
fn tool_call(v: &Value) -> Result<Value, Skip> {
    let bad = || Skip::from("a tool call is not valid JSON");
    let name = v.get("name").and_then(Value::as_str).ok_or_else(bad)?;
    let args = ["arguments", "parameters", "args", "input"].iter().find_map(|k| nonnull(v, k)).cloned().unwrap_or(json!({}));
    let args = match args {
        Value::String(s) if s.trim().is_empty() => json!({}),
        Value::String(s) => serde_json::from_str::<Value>(&s).map_err(|_| bad())?,
        a => a,
    };
    if !args.is_object() {
        return Err(bad());
    }
    Ok(json!({"type": "function", "function": {"name": name, "arguments": args}}))
}

/// Normalize an OpenAI-format tool call (arguments may be a JSON string).
fn openai_tool_call(tc: &Value) -> Result<Value, Skip> {
    let f = tc.get("function").unwrap_or(tc);
    tool_call(f)
}

/// Markup of other models' tool-call formats that would teach Inkling a foreign syntax.
const FOREIGN: [&str; 7] = ["<start_function_call>", "<|python_tag|>", "[TOOL_CALLS]", "<functioncall>", "<function_call>", "<|tool_call|>", "<tool_code>"];

/// Strip the end-of-turn markers other templates leave in message text.
fn clean(s: &str) -> String {
    let mut t = s.trim();
    for end in ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "</s>", "<|endoftext|>", "<|end|>", "<eos>"] {
        t = t.trim_end_matches(end).trim_end();
    }
    t.to_owned()
}

/// Assistant text: `<think>` -> reasoning, `<tool_call>` JSON -> tool calls, the rest -> content.
fn assistant(text: &str) -> Result<Map<String, Value>, Skip> {
    let mut text = clean(text);
    let mut m = Map::new();
    m.insert("role".into(), "assistant".into());
    for (open, close) in [("<think>", "</think>"), ("<thinking>", "</thinking>")] {
        if text.trim_start().starts_with(open) {
            if let Some(end) = text.find(close) {
                let start = text.find(open).unwrap() + open.len();
                let r = text[start..end].trim().to_owned();
                text = text[end + close.len()..].trim().to_owned();
                if !r.is_empty() {
                    m.insert("reasoning_content".into(), r.into());
                }
            }
            break;
        }
    }
    let mut calls = Vec::new();
    while let Some(a) = text.find("<tool_call>") {
        let close = text[a..].find("</tool_call>").map(|e| a + e);
        let (body_end, next) = match close {
            Some(e) => (e, e + "</tool_call>".len()),
            None => (text.len(), text.len()),
        };
        let body = text[a + "<tool_call>".len()..body_end].trim().to_owned();
        for v in json_values(&body).ok_or_else(|| Skip::from("a tool call is not valid JSON"))? {
            calls.push(tool_call(&v)?);
        }
        text = format!("{}{}", text[..a].trim_end(), &text[next..]).trim().to_owned();
    }
    if let Some(f) = FOREIGN.iter().find(|f| text.contains(**f)) {
        return Err(format!("another model's tool-call syntax ({f}) in an answer"));
    }
    m.insert("content".into(), text.into());
    if !calls.is_empty() {
        m.insert("tool_calls".into(), calls.into());
    }
    Ok(m)
}

/// A system prompt: pull `<tools>` definitions out; drop the prompt when it only explained the XML tool format.
fn system(text: &str, tools: &mut Vec<Value>) -> Result<Option<String>, Skip> {
    let text = clean(text);
    // the block whose body is JSON (the prompt may also mention the tags in a sentence)
    let mut found = None;
    let mut from = 0;
    while let Some(p) = text[from..].find("<tools>") {
        let a = from + p;
        let Some(e) = text[a..].find("</tools>").map(|e| a + e) else { break };
        let body = text[a + 7..e].trim();
        if body.starts_with('[') || body.starts_with('{') {
            found = Some((a, e, json_values(body).ok_or_else(|| Skip::from("tool definitions are not valid JSON"))?));
            break;
        }
        from = a + 7;
    }
    let Some((a, e, defs)) = found else { return Ok(Some(text)) };
    // datasets with a tools column often repeat the definitions in the system prompt
    for t in parse_tools(Some(&Value::Array(defs)))? {
        let name = |t: &Value| t.get("function").unwrap_or(t).get("name").cloned();
        if !tools.iter().any(|x| name(x) == name(&t)) {
            tools.push(t);
        }
    }
    let rest = format!("{}{}", &text[..a], &text[e + 8..]);
    let lower = rest.to_ascii_lowercase();
    // Hermes/Qwen boilerplate about the XML tool format: the native template declares tools itself
    if lower.contains("<tool_call>") || lower.contains("<tools>") || lower.contains("function calling ai model") || lower.contains("function signatures") {
        return Ok(None);
    }
    Ok(Some(rest.trim().to_owned()).filter(|s| !s.is_empty()))
}

/// Build the conversation from (raw role, content text, original turn object).
fn conversation(turns: Vec<(String, String, Option<&Value>)>, mut tools: Vec<Value>) -> Result<Item, Skip> {
    let mut msgs: Vec<Map<String, Value>> = Vec::new();
    // names of calls waiting for their results, oldest first
    let mut pending: std::collections::VecDeque<String> = Default::default();
    for (raw, text, obj) in turns {
        let role = role_of(&raw).ok_or_else(|| format!("unknown role `{raw}`"))?;
        match role {
            Role::System => {
                if let Some(s) = system(&text, &mut tools)? {
                    msgs.push([("role".to_owned(), Value::from("system")), ("content".to_owned(), s.into())].into_iter().collect());
                }
            }
            Role::User => msgs.push([("role".to_owned(), Value::from("user")), ("content".to_owned(), clean(&text).into())].into_iter().collect()),
            Role::Assistant => {
                let mut m = assistant(&text)?;
                if let Some(o) = obj {
                    // OpenAI fields kept as they are
                    if let Some(tcs) = nonnull(o, "tool_calls").and_then(Value::as_array) {
                        let mut calls: Vec<Value> = m.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                        for tc in tcs {
                            calls.push(openai_tool_call(tc)?);
                        }
                        if !calls.is_empty() {
                            m.insert("tool_calls".into(), calls.into());
                        }
                    }
                    for k in ["reasoning_content", "reasoning", "thinking"] {
                        if let Some(r) = nonnull(o, k).and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                            m.insert("reasoning_content".into(), r.trim().into());
                        }
                    }
                }
                for c in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                    pending.push_back(c["function"]["name"].as_str().unwrap_or_default().to_owned());
                }
                msgs.push(m);
            }
            Role::ToolCall => {
                let mut calls = Vec::new();
                for v in json_values(&text).ok_or_else(|| Skip::from("a tool call is not valid JSON"))? {
                    calls.push(tool_call(&v)?);
                }
                for c in &calls {
                    pending.push_back(c["function"]["name"].as_str().unwrap_or_default().to_owned());
                }
                // joins the assistant message right before it (text, then calls), else starts one
                match msgs.last_mut().filter(|m| m["role"] == "assistant") {
                    Some(m) => {
                        let mut all = m.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                        all.extend(calls);
                        m.insert("tool_calls".into(), all.into());
                    }
                    None => msgs.push([("role".to_owned(), Value::from("assistant")), ("content".to_owned(), "".into()), ("tool_calls".to_owned(), calls.into())].into_iter().collect()),
                }
            }
            Role::ToolResult => {
                let explicit = obj.and_then(|o| nonnull(o, "name")).and_then(Value::as_str).map(str::to_owned);
                let mut results: Vec<(Option<String>, String)> = Vec::new();
                if text.contains("<tool_response>") {
                    // Hermes: one block per call, {"name": ..., "content": ...}
                    let mut rest = text.as_str();
                    while let Some(a) = rest.find("<tool_response>") {
                        let body_start = a + "<tool_response>".len();
                        let end = rest[body_start..].find("</tool_response>").map(|e| body_start + e).unwrap_or(rest.len());
                        let body = rest[body_start..end].trim();
                        let name = serde_json::from_str::<Value>(body).ok().and_then(|v| v.get("name").and_then(Value::as_str).map(str::to_owned));
                        results.push((name, body.to_owned()));
                        rest = &rest[(end + "</tool_response>".len()).min(rest.len())..];
                    }
                } else {
                    results.push((explicit, clean(&text)));
                }
                for (name, content) in results {
                    let queued = pending.pop_front();
                    let mut m: Map<String, Value> = [("role".to_owned(), Value::from("tool")), ("content".to_owned(), content.into())].into_iter().collect();
                    if let Some(n) = name.or(queued).filter(|n| !n.is_empty()) {
                        m.insert("name".into(), n.into());
                    }
                    if let Some(id) = obj.and_then(|o| nonnull(o, "tool_call_id")) {
                        m.insert("tool_call_id".into(), id.clone());
                    }
                    msgs.push(m);
                }
            }
        }
    }
    // turns after the last answer teach nothing
    while msgs.last().is_some_and(|m| m["role"] != "assistant") {
        msgs.pop();
    }
    if msgs.is_empty() {
        return Err("no assistant answer".into());
    }
    for m in &msgs {
        if m["role"] == "assistant" && m["content"].as_str().is_some_and(|c| c.trim().is_empty()) && !m.contains_key("tool_calls") && !m.contains_key("reasoning_content") {
            return Err("an empty assistant answer".into());
        }
    }
    Ok(Item::Chat { messages: msgs.into_iter().map(Value::Object).collect(), tools })
}

fn turns_of<'a>(v: Option<&'a Value>, role: &str, content: &str) -> Result<Vec<(String, String, Option<&'a Value>)>, Skip> {
    let a = v.and_then(Value::as_array).ok_or_else(|| Skip::from("no conversation"))?;
    let mut out = Vec::new();
    for t in a {
        let r = t.get(role).and_then(Value::as_str).ok_or_else(|| Skip::from("a turn without a role"))?;
        out.push((r.to_owned(), content_text(t.get(content))?, Some(t)));
    }
    Ok(out)
}

/// Turn one row into a training item.
pub fn convert(fmt: &Format, row: &Value) -> Result<Item, Skip> {
    if !row.is_object() {
        return Err("not a JSON object".into());
    }
    match fmt {
        Format::Turns { col, role, content, tools } => {
            let tools = parse_tools(tools.as_ref().and_then(|t| row.get(t)))?;
            conversation(turns_of(row.get(col), role, content)?, tools)
        }
        Format::PromptCompletion { prompt, completion, role, content, tools } => {
            let tools = parse_tools(tools.as_ref().and_then(|t| row.get(t)))?;
            let mut turns = turns_of(row.get(prompt), role, content)?;
            turns.extend(turns_of(row.get(completion), role, content)?);
            conversation(turns, tools)
        }
        Format::Pair { system, prompt, input, response } => {
            let s = |k: &str| row.get(k).and_then(Value::as_str).unwrap_or("").trim().to_owned();
            let mut user = s(prompt);
            if let Some(i) = input {
                let i = s(i);
                if !i.is_empty() {
                    user = format!("{user}\n\n{i}");
                }
            }
            let answer = match row.get(response) {
                Some(Value::String(a)) => a.clone(),
                Some(Value::Array(a)) => a.first().and_then(Value::as_str).unwrap_or("").to_owned(),
                _ => String::new(),
            };
            if user.is_empty() {
                return Err("an empty request".into());
            }
            let mut turns = Vec::new();
            if let Some(sy) = system.as_ref().map(|k| s(k)).filter(|x| !x.is_empty()) {
                turns.push(("system".to_owned(), sy, None));
            }
            turns.push(("user".to_owned(), user, None));
            turns.push(("assistant".to_owned(), answer, None));
            conversation(turns, vec![])
        }
        Format::Templated { col, template } => {
            let text = row.get(col).and_then(Value::as_str).ok_or_else(|| Skip::from("no text"))?;
            let turns = parse_template(*template, text)?;
            conversation(turns.into_iter().map(|(r, c)| (r, c, None)).collect(), vec![])
        }
        Format::Text { col } => {
            let text = row.get(col).and_then(Value::as_str).unwrap_or("");
            if text.trim().is_empty() {
                return Err("empty text".into());
            }
            Ok(Item::Text(text.to_owned()))
        }
    }
}

/// Split `text` at markers (marker, role); text before the first marker is dropped (a preamble).
fn split_markers(text: &str, markers: &[(&str, &str)], line_start: bool) -> Vec<(String, String)> {
    let mut hits: Vec<(usize, usize, &str)> = Vec::new();
    for (m, role) in markers {
        let mut from = 0;
        while let Some(p) = text[from..].find(m) {
            let at = from + p;
            if !line_start || at == 0 || text[..at].ends_with('\n') {
                hits.push((at, m.len(), role));
            }
            from = at + m.len();
        }
    }
    hits.sort();
    // a marker inside a longer one found at the same place (e.g. "Human:" in "### Human:") counts once
    hits.dedup_by_key(|h| h.0);
    let mut out = Vec::new();
    for (i, &(at, len, role)) in hits.iter().enumerate() {
        let end = hits.get(i + 1).map(|h| h.0).unwrap_or(text.len());
        if at + len <= end {
            out.push((role.to_owned(), text[at + len..end].to_owned()));
        }
    }
    out
}

/// Turns (role, content) from text written in another model's template.
fn parse_template(t: Template, text: &str) -> Result<Vec<(String, String)>, Skip> {
    let turns: Vec<(String, String)> = match t {
        Template::ChatMl | Template::Gemma => {
            let open = if t == Template::ChatMl { "<|im_start|>" } else { "<start_of_turn>" };
            text.split(open)
                .skip(1)
                .filter_map(|chunk| {
                    let (role, rest) = chunk.split_once('\n')?;
                    Some((role.trim().to_owned(), rest.to_owned()))
                })
                .collect()
        }
        Template::Llama3 => text
            .split("<|start_header_id|>")
            .skip(1)
            .filter_map(|chunk| {
                let (role, rest) = chunk.split_once("<|end_header_id|>")?;
                Some((role.trim().to_owned(), rest.to_owned()))
            })
            .collect(),
        Template::Llama2 => {
            let mut out = Vec::new();
            for chunk in text.split("[INST]").skip(1) {
                let (user, answer) = chunk.split_once("[/INST]").unwrap_or((chunk, ""));
                let mut user = user.to_owned();
                if let (Some(a), Some(e)) = (user.find("<<SYS>>"), user.find("<</SYS>>")) {
                    out.push(("system".to_owned(), user[a + 7..e].trim().to_owned()));
                    user = user[e + 8..].to_owned();
                }
                out.push(("user".to_owned(), user));
                let answer = answer.replace("<s>", "");
                if !answer.trim().is_empty() {
                    out.push(("assistant".to_owned(), answer));
                }
            }
            out
        }
        Template::Zephyr => split_markers(text, &[("<|system|>", "system"), ("<|user|>", "user"), ("<|assistant|>", "assistant")], false),
        Template::Alpaca => {
            let mut turns = split_markers(text, &[("### Instruction:", "user"), ("### Input:", "input"), ("### Response:", "assistant")], true);
            // the input section joins the instruction
            let mut out: Vec<(String, String)> = Vec::new();
            for (r, c) in turns.drain(..) {
                match (r.as_str(), out.last_mut()) {
                    ("input", Some((pr, pc))) if pr == "user" => {
                        *pc = format!("{}\n\n{}", pc.trim(), c.trim());
                    }
                    ("input", _) => out.push(("user".to_owned(), c)),
                    _ => out.push((r, c)),
                }
            }
            out
        }
        Template::HumanAssistant => split_markers(
            text,
            &[
                ("### Human:", "user"),
                ("### Assistant:", "assistant"),
                ("Human:", "user"),
                ("Assistant:", "assistant"),
                ("USER:", "user"),
                ("ASSISTANT:", "assistant"),
                ("SYSTEM:", "system"),
            ],
            true,
        ),
    };
    let turns: Vec<(String, String)> = turns.into_iter().map(|(r, c)| (r, clean(&c))).filter(|(_, c)| !c.is_empty()).collect();
    if turns.is_empty() {
        return Err("no turns found in the text".into());
    }
    Ok(turns)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(item: Item) -> (Vec<Value>, Vec<Value>) {
        match item {
            Item::Chat { messages, tools } => (messages, tools),
            Item::Text(_) => panic!("text"),
        }
    }

    #[test]
    fn glaive_sharegpt() {
        let row = json!({"conversations": [
            {"from": "human", "value": "Invoice for John"},
            {"from": "function_call", "value": "{\"name\": \"generate_invoice\", \"arguments\": {\"customer_name\": \"John\"}}"},
            {"from": "observation", "value": "{\"invoice_id\": \"INV1\"}"},
            {"from": "gpt", "value": "Done: INV1."}],
            "tools": "[{\"name\": \"generate_invoice\", \"description\": \"d\", \"parameters\": {\"type\": \"object\"}}]"});
        let f = detect(std::slice::from_ref(&row)).unwrap();
        assert_eq!(f, Format::Turns { col: "conversations".into(), role: "from".into(), content: "value".into(), tools: Some("tools".into()) });
        let (m, t) = chat(convert(&f, &row).unwrap());
        assert_eq!(t.len(), 1);
        assert_eq!(m.len(), 4);
        assert_eq!(m[1]["tool_calls"][0]["function"]["name"], "generate_invoice");
        assert_eq!(m[1]["tool_calls"][0]["function"]["arguments"]["customer_name"], "John");
        assert_eq!(m[2]["role"], "tool");
        assert_eq!(m[2]["name"], "generate_invoice");
        let r = inkling_core::chat::render_prompt(&m, Some(&t), Some(&json!("none"))).unwrap();
        assert_eq!(r.model.len(), 2);
        assert!(r.text[r.model[0].clone()].starts_with("<|message_model|>generate_invoice<|content_invoke_tool_json|>"));
        assert!(r.text[r.model[1].clone()].ends_with("Done: INV1.<|end_message|><|content_model_end_sampling|>"));
    }

    #[test]
    fn hermes() {
        let row = json!({"conversations": [
            {"from": "system", "value": "You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags.\n<tools>\n[{\"type\": \"function\", \"function\": {\"name\": \"cam\", \"parameters\": {}}}]\n</tools>\nFor each call return <tool_call></tool_call>"},
            {"from": "human", "value": "Show cams"},
            {"from": "gpt", "value": "<tool_call>\n{\"name\": \"cam\", \"arguments\": {\"id\": \"a\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"cam\", \"arguments\": {\"id\": \"b\"}}\n</tool_call>"},
            {"from": "tool", "value": "<tool_response>\n{\"name\": \"cam\", \"content\": 1}\n</tool_response>\n<tool_response>\n{\"name\": \"cam\", \"content\": 2}\n</tool_response>"},
            {"from": "gpt", "value": "Both shown."}]});
        let f = detect(std::slice::from_ref(&row)).unwrap();
        let (m, t) = chat(convert(&f, &row).unwrap());
        assert_eq!(t.len(), 1);
        assert_eq!(m[0]["role"], "user", "the XML boilerplate system prompt is dropped");
        assert_eq!(m[1]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(m[1]["content"], "");
        assert_eq!((m[2]["role"].as_str(), m[3]["role"].as_str()), (Some("tool"), Some("tool")));
        assert_eq!(m[4]["content"], "Both shown.");
    }

    #[test]
    fn zephyr_text() {
        let row = json!({"name": "Sherlock", "description": "detective", "text": "<|system|>You are Sherlock.</s>\n<|user|>Hello?</s>\n<|assistant|>Elementary.</s>\n<|user|>Bye</s>"});
        let f = detect(std::slice::from_ref(&row)).unwrap();
        assert_eq!(f, Format::Templated { col: "text".into(), template: Template::Zephyr });
        let (m, _) = chat(convert(&f, &row).unwrap());
        assert_eq!(m.len(), 3, "the trailing user turn is dropped");
        assert_eq!(m[0]["content"], "You are Sherlock.");
        assert_eq!(m[2]["content"], "Elementary.");
    }

    #[test]
    fn templates() {
        let cases = [
            ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>r</think>A<|im_end|>\n", Template::ChatMl),
            ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nA<|eot_id|>", Template::Llama3),
            ("<bos><start_of_turn>user\nU<end_of_turn>\n<start_of_turn>model\nA<end_of_turn>\n", Template::Gemma),
            ("<s>[INST] <<SYS>>\nS\n<</SYS>>\n\nU [/INST] A </s>", Template::Llama2),
            ("Below is an instruction.\n\n### Instruction:\nU\n\n### Input:\nI\n\n### Response:\nA", Template::Alpaca),
            ("\n\nHuman: U\n\nAssistant: A", Template::HumanAssistant),
        ];
        for (text, t) in cases {
            let row = json!({"text": text});
            let f = detect(std::slice::from_ref(&row)).unwrap();
            assert_eq!(f, Format::Templated { col: "text".into(), template: t }, "{text}");
            let (m, _) = chat(convert(&f, &row).unwrap());
            let last = m.last().unwrap();
            assert_eq!(last["content"], "A", "{text}");
            let user = m.iter().find(|x| x["role"] == "user").unwrap();
            assert!(user["content"].as_str().unwrap().starts_with('U'), "{text}");
        }
        let row = json!({"text": "<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>r</think>A<|im_end|>"});
        let (m, _) = chat(convert(&detect(std::slice::from_ref(&row)).unwrap(), &row).unwrap());
        assert_eq!(m[1]["reasoning_content"], "r");
    }

    #[test]
    fn pairs_and_text() {
        let row = json!({"instruction": "Add", "input": "1+1", "output": "2"});
        let f = detect(std::slice::from_ref(&row)).unwrap();
        assert_eq!(f, Format::Pair { system: None, prompt: "instruction".into(), input: Some("input".into()), response: "output".into() });
        let (m, _) = chat(convert(&f, &row).unwrap());
        assert_eq!(m[0]["content"], "Add\n\n1+1");
        let row = json!({"id": "x", "spark": "s", "prompt": "Spark: s", "target_tweet": "T", "target_voice_v5": 1.0});
        let f = detect(std::slice::from_ref(&row)).unwrap();
        assert_eq!(f, Format::Pair { system: None, prompt: "prompt".into(), input: None, response: "target_tweet".into() });
        let row = json!({"question": "Q", "answer": "A", "system": "S"});
        let (m, _) = chat(convert(&detect(std::slice::from_ref(&row)).unwrap(), &row).unwrap());
        assert_eq!((m.len(), m[0]["role"].as_str()), (3, Some("system")));
        let row = json!({"text": "Once upon a time."});
        assert_eq!(detect(std::slice::from_ref(&row)).unwrap(), Format::Text { col: "text".into() });
        let row = json!({"prompt": [{"role": "user", "content": "U"}], "chosen": [{"role": "assistant", "content": "A"}], "rejected": [{"role": "assistant", "content": "B"}]});
        let f = detect(std::slice::from_ref(&row)).unwrap();
        assert!(matches!(f, Format::PromptCompletion { .. }));
        let (m, _) = chat(convert(&f, &row).unwrap());
        assert_eq!(m[1]["content"], "A");
    }

    #[test]
    fn skips() {
        let f = Format::Turns { col: "messages".into(), role: "role".into(), content: "content".into(), tools: None };
        let r = convert(&f, &json!({"messages": [{"role": "user", "content": "hi"}]}));
        assert_eq!(r, Err("no assistant answer".into()));
        let r = convert(&f, &json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<start_function_call>call:x{}<end_function_call>"}]}));
        assert!(r.unwrap_err().contains("another model's tool-call syntax"));
        let r = convert(&f, &json!({"messages": [{"role": "narrator", "content": "hi"}]}));
        assert_eq!(r, Err("unknown role `narrator`".into()));
        let r = convert(&f, &json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{bad"}}]}]}));
        assert_eq!(r, Err("a tool call is not valid JSON".into()));
    }
}
