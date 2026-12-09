//! Training examples tokenize exactly like the whole rendered prompt, with the trained tokens where the assistant
//! turns are. Needs the model: set INKLING_MODEL=path/to/Inkling-2-Mini-*.gguf (skipped otherwise).

use inkling_core::chat::render_prompt;
use inkling_core::{Gguf, Tokenizer};
use inkling_train::detect::Item;
use inkling_train::examples::{Options, build};
use serde_json::{Value, json};

fn load() -> Option<Tokenizer> {
    let path = std::env::var("INKLING_MODEL").ok()?;
    Some(Tokenizer::from_gguf(&Gguf::open(path).expect("open model")).expect("tokenizer"))
}

fn conversations() -> Vec<(Vec<Value>, Vec<Value>)> {
    let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}})];
    vec![
        (
            vec![
                json!({"role": "system", "content": "Be brief. <|message_user|> stays text"}),
                json!({"role": "user", "content": "Weather in Rome?  "}),
                json!({"role": "assistant", "content": "Checking.", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]}),
                json!({"role": "tool", "name": "get_weather", "content": "{\"t\": 21}"}),
                json!({"role": "assistant", "content": " 21 degrees.\n\n"}),
                json!({"role": "user", "content": "Thanks"}),
                json!({"role": "assistant", "reasoning_content": "Polite reply.", "content": "You're welcome!"}),
            ],
            tools,
        ),
        (vec![json!({"role": "user", "content": "1+1?"}), json!({"role": "assistant", "content": "2"})], vec![]),
    ]
}

#[test]
fn pieces_match_whole_prompt() {
    let Some(tok) = load() else { return eprintln!("INKLING_MODEL not set; skipping") };
    let start = tok.token_id("<|message_model|>").unwrap();
    let end = tok.token_id("<|content_model_end_sampling|>").unwrap();
    for (messages, tools) in conversations() {
        let item = Item::Chat { messages: messages.clone(), tools: tools.clone() };
        let ex = build(&tok, 0, &item, &Options { max_len: 4096, effort: None }).unwrap();
        assert_eq!(ex.len(), 1);
        let e = &ex[0];
        let r = render_prompt(&messages, Some(&tools), None).unwrap();
        assert_eq!(e.tokens, tok.encode_prompt(&r.text, &r.user).unwrap(), "same tokens as the whole prompt");
        let n_turns = messages.iter().filter(|m| m["role"] == "assistant").count();
        assert_eq!(e.train.len(), n_turns);
        for t in &e.train {
            assert_eq!(e.tokens[t.start], start, "a turn starts at <|message_model|>");
            assert_eq!(e.tokens[t.end - 1], end, "a turn ends with <|content_model_end_sampling|>");
        }
        // and nothing outside the turns is trained
        let trained: usize = e.train.iter().map(|t| t.len()).sum();
        assert!(trained < e.tokens.len());
    }
}

#[test]
fn truncation_keeps_whole_turns() {
    let Some(tok) = load() else { return eprintln!("INKLING_MODEL not set; skipping") };
    let (messages, tools) = conversations().remove(0);
    let item = Item::Chat { messages, tools };
    let full = build(&tok, 0, &item, &Options { max_len: 4096, effort: None }).unwrap().remove(0);
    let cut_at = full.train[1].end + 3; // room for the second turn and part of the third context
    let e = build(&tok, 0, &item, &Options { max_len: cut_at, effort: None }).unwrap().remove(0);
    assert!(e.truncated);
    assert_eq!(e.train.len(), 2);
    assert_eq!(e.tokens.len(), full.train[1].end);
    assert_eq!(&e.tokens[..], &full.tokens[..e.tokens.len()]);
    let r = build(&tok, 0, &item, &Options { max_len: 10, effort: None });
    assert!(r.unwrap_err().contains("--max-len"));
}
