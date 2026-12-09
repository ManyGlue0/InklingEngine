# Server reference

`inkling serve <model.gguf>` starts an OpenAI-compatible server (default `http://127.0.0.1:8080/v1`). Point any
OpenAI client or chat UI at it.

## Flags

| flag | default |
|---|---|
| `--host`, `--port` | `127.0.0.1`, `8080` |
| `--ctx N` | `131072`. Takes `128k` or `1M` too. All on the GPU of a 24 GB card: up to ~262k (~376k with `--kv q4`); beyond that, up to 1M per stream, some experts move to the CPU |
| `--kv q4\|q5\|q6\|q8\|f16`, `--kv-k`, `--kv-v` | `q6` (KV cache type; `K:V` such as `q8:q4` sets keys and values separately; also on `generate` and `bench`) |
| `--offload auto\|off\|all\|N` | `auto` (MoE layers run on the CPU only when VRAM is short) |
| `--mmproj FILE` | none (enables image input) |
| `--draft PATH`, `--draft-n N` | none, `3` (speculative decoding; also on `generate` and `bench`) |
| `--lora FILE` | none (a LoRA adapter GGUF in llama.cpp's format, such as the [pi adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF); decode ~10% slower; also on `generate` and `bench`. [Details](PERFORMANCE.md#lora-adapters)) |
| `--parallel N` | `1` (requests decoded at once, up to 8; each gets `--ctx` / N positions, so `--parallel 4 --ctx 4M` gives four 1M streams) |
| `--api-key KEY` (or `INKLING_API_KEY`) | none on localhost; required when `--host` is reachable from other machines |
| `--insecure-no-auth` | off (serve a reachable `--host` without a key) |
| `--cors` | off (let browser pages on other origins call the API) |
| `--reasoning-budget N` | unlimited (default for `thinking_token_budget`) |
| `--no-loop-guard` | loop guard on (see `thinking_token_budget`) |
| `--model-id NAME` | the file name |
| `--silent` | off (the console shows a line per finished request: local time, prompt and output speed, cached tokens, finish reason, and with `--draft` the drafted tokens accepted) |
| `--temp`, `--top-p`, `--top-k`, `--min-p` | `0.8`, `0.95`, `40`, `0.05` |
| `--repeat-penalty`, `--repeat-last-n` | `1.0`, `64` |

## API

- **`POST /v1/chat/completions`**, streaming (SSE) or not. The model's chat template is rendered natively (identical
  to its Jinja template). The reasoning comes back in `reasoning_content`, the answer in `content`, tool calls in
  `tool_calls` with `finish_reason: "tool_calls"`. Control-token strings typed inside messages stay plain text.
- **Request fields:**
  - `tools`, and `tool_choice: "none"`;
  - `reasoning_effort`: `none`, `low`, `medium`, `high`, `max`, or a number in 0–0.99 (default 0.9). `none` (or 0)
    skips the reasoning: the model answers at once. Without reasoning it calls offered tools much less reliably (it
    tends to describe the call instead), so agents should use `low` or a small `thinking_token_budget`;
  - `thinking_token_budget`: the most reasoning tokens before the server closes the reasoning and the model answers
    or calls an offered tool (default `--reasoning-budget`, unlimited); the reasoning cannot reopen. The loop guard also closes reasoning that starts repeating itself word for word, which
    the model can do at temperatures of 0 to 0.2 on long open-ended tasks. For agent and coding work,
    `reasoning_effort` `medium` or `low` thinks much less than the default;
  - `response_format`: `json_schema` (the answer follows `json_schema.schema`) or `json_object`, enforced by token
    masking with [llguidance](https://github.com/guidance-ai/llguidance). The reasoning stays free; an unusable
    schema is a 400;
  - `max_tokens` / `max_completion_tokens`, `stop`, `seed`, `stream_options.include_usage`;
  - sampling: `temperature`, `top_p`, `top_k`, `min_p`;
  - penalties: `presence_penalty`, `frequency_penalty`, `repeat_penalty` (or `repetition_penalty`), `repeat_last_n`.
- **Images:** content parts of type `image_url`, `input_image` or `image` with a `data:` URL or bare base64 (PNG,
  JPEG, WebP, GIF, BMP). Remote URLs are not fetched. Requires `--mmproj`. At most 8 images per request, each up to
  4096×4096 pixels; an image becomes up to 4,096 tokens (one per 40×40 pixels), larger images are downscaled.
- **`POST /v1/completions`:** raw completion; `prompt` is a string or an array of token ids.
- **`GET /v1/models`**, **`GET /health`**.
- **Prompt caching:** a request that extends the previous conversation reuses its state, images included; the reused
  count is in `usage.prompt_tokens_details.cached_tokens`.
- **Scheduling:** requests run one at a time in arrival order, or up to N at once with `--parallel N`. Up to 16 are
  admitted (decoding and waiting); more get HTTP 503.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "reasoning_effort": "low", "stream": true }'
```

With an API key, add `-H "Authorization: Bearer KEY"`. From a terminal: `python tools/chat.py "Hello!"` (add
`--image photo.jpg` for vision). The bundled scripts send no key, so use them with a local server started without one.

## Security

- **Localhost** (the default `--host 127.0.0.1`) needs no key. Without a key the server only answers requests
  addressed to `localhost`, `127.0.0.1` or `[::1]`, so a web page cannot reach it through DNS rebinding.
- **A reachable address** (`--host 0.0.0.0` or a LAN address) requires `--api-key KEY` (or `INKLING_API_KEY`), or
  an explicit `--insecure-no-auth`.
- **With a key,** every route except `/health` needs `Authorization: Bearer KEY`, compared in constant time.
- **CORS** is off. `--cors` lets browser pages on other origins call the API, which means any page you visit can use
  the server unless it has a key.
- **Limits:** bodies up to 16 bytes per token of `--ctx` (at least 64 MiB; larger is HTTP 413); JSON only (415);
  up to 16 bodies read at once (503 after 250 ms); a body must arrive at 64 KiB/s or faster after a 2-second grace and
  within 15 seconds (408); `stop` takes at most 16 strings of at most 256 bytes.
- **Exposing the server** beyond your machine: put a reverse proxy in front that limits connections per client.

## Environment

| variable | effect |
|---|---|
| `INKLING_KV`, `INKLING_KV_K`, `INKLING_KV_V` | KV cache type, as `--kv` / `--kv-k` / `--kv-v` |
| `INKLING_OFFLOAD` | as `--offload` |
| `INKLING_CPU_THREADS` | CPU expert threads (default: physical cores, at most 16) |
| `INKLING_CPU_PIN=1` | pin CPU expert threads to physical cores (Windows) |
| `INKLING_NO_PIN=1` | keep offloaded experts in ordinary instead of pinned memory |
| `INKLING_VRAM_LIMIT`, `INKLING_RAM_LIMIT` | plan as if only that many GiB were free (simulate a smaller machine) |
| `INKLING_TEMP`, `INKLING_TOP_P`, `INKLING_TOP_K`, `INKLING_MIN_P`, `INKLING_SEED` | sampling for `inkling generate` |
| `INKLING_REPEAT_PENALTY`, `INKLING_PRESENCE_PENALTY`, `INKLING_FREQUENCY_PENALTY`, `INKLING_REPEAT_LAST_N` | penalties for `inkling generate` |
| `INKLING_SKIP_VRAM_CHECK=1` | start even when the free-VRAM check fails (not recommended) |
| `INKLING_CUDA_ARCHS` | build time: target GPU architectures (default `native`) |
