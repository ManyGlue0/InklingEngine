# Contributing to InklingEngine

Thanks for helping! InklingEngine is a single-model engine: every kernel is specialized for Inkling 2 Mini, and
every change is held to one bar: **the output must stay correct against the reference llama.cpp, and anything
that claims to be faster must be measured.** This page explains how to build, how to check your change, and what
a good pull request looks like.

## Reporting a problem

Open an issue with:
- your GPU, driver version and OS (Windows, Linux, or WSL2), and the InklingEngine version (`inkling --version`);
- the exact GGUF file name (for example `Inkling-2-Mini-UD-Q4_K_XL.gguf`) and the full command you ran;
- the complete terminal output, including the startup lines (they show the VRAM plan and any CPU offload);
- for wrong or strange output: the request (prompt, sampling settings, `reasoning_effort`) and what you expected.

Speed reports are most useful as `inkling bench` output, which is comparable across machines.

## Building

You need Rust 1.85+, the CUDA Toolkit 12.x (`nvcc` on PATH or `CUDA_PATH` set) and an NVIDIA GPU with compute
capability 7.5 or newer.

```sh
git clone https://github.com/ManyGlue0/InklingEngine.git
cd InklingEngine
cargo build --release          # kernels for the GPUs in this machine only (fast)
cargo test --release           # unit tests (tokenizer, chat template, server, codecs)
```

`INKLING_CUDA_ARCHS=75,80,86,89,90,100,120` builds the portable binary the releases ship. On Windows, `nvcc` needs
MSVC; the build script finds `cl.exe` on its own.

## Layout

| crate | what lives there |
|---|---|
| `inkling-core` | GGUF reader, model config, tokenizer, chat template renderer and output parser |
| `inkling-cuda` | the CUDA kernels (`kernels/*.cu`, compiled into one fatbin by `build.rs`) and a thin driver wrapper |
| `inkling-engine` | weights and repacking, the decode and prefill passes, KV cache, CPU offload, speculative decoding, parallel streams, vision |
| `inkling-server` | the OpenAI-compatible HTTP server |
| `inkling-cli` | the `inkling` binary: `serve`, `generate`, `bench` and the developer commands below |

[docs/MODEL.md](docs/MODEL.md) specifies the forward pass the kernels implement. Read it before touching a kernel.

## Checking a change

**Every change** must pass `cargo test --release` and leave `inkling generate` producing sensible text.

**Changes to kernels or the forward pass** must also keep the numbers right. The checks, from quickest to most
thorough:

| command | what it checks |
|---|---|
| `inkling chaintest <model>` | a chunk of 1–8 tokens gives the same logits as decoding them one by one |
| `inkling partest <model> --parallel 4` | batched parallel streams give exactly the tokens of each stream alone |
| `inkling spectest <model> <drafter>` | speculative decoding: acceptance and output unchanged |
| `inkling codectest <model> out/` + `python tools/codec_oracle.py <model> out/` | every weight format: CUDA = CPU = gguf-py, bit for bit |
| `inkling validate <model> <dump>` | logits against the reference llama.cpp, token by token (add `--prefill` for the batched path) |
| `inkling kvstudy <model> [tokens]` | KV cache formats against an f16 cache |
| `inkling traintest <model> <dump> [tokens]` | the training forward pass against the reference llama.cpp's logits (KL, top-1) |
| `inkling traintest <model> <dump> 64 out/` + `python tools/train_oracle.py <model> --compare out/` | training: the LoRA gradients of every layer against PyTorch autograd (same adapter, tokens and expert choices) |
| `inkling rendertest tests/data/chat_cases.json` | the chat renderer, compared with `python tools/chat_oracle.py tests/data/chat_template.jinja tests/data/chat_cases.json` |

Rules of thumb:
- **A faster kernel must give the same bits** as the one it replaces, unless you have a reason and show the KL. The
  tuned expert kernels, for example, keep the integer sums, the float tail and the lane order of the generic ones,
  so `validate` prints the same KL with `INKLING_NO_SPLIT=1` (the generic kernels) and without.
- **Compare against the reference, not against yourself.** Mean KL around 0.004–0.01 against llama.cpp is normal
  (it rounds activations differently, and router near-ties flip an expert now and then); what matters is that your
  change does not move it.
- **Small GPUs run different grids.** Run `validate` again with `INKLING_MOE_BLOCKS=96` and `=32`; the results must
  match the default.
- **Check VRAM before running anything.** Another engine instance or a game can hold the memory; on Windows an
  overflow pages into system RAM and stalls the machine. The engine refuses to start when the model does not fit.

### Reference dumps

`validate` compares against logits dumped by the reference llama.cpp (Unsloth's Inkling 2 branch) with
`tools/refdump` (a small llama.cpp program; see the comment at the top of `refdump.cpp`):

```sh
refdump -m Inkling-2-Mini-UD-Q4_K_XL.gguf -o reference/dumps/long_q4kxl -f tests/data/prompt_long.txt
```

The reference needs llama.cpp PR #32704 (per-expert NVFP4 scales in the shared loop passes); without it the looped
passes of the reference are wrong, not ours.

## Measuring speed

- `inkling bench <model> --fill 0,8k,32k` measures prompt and decode speed at several depths; run it twice and
  report the second run, with nothing else on the GPU.
- For a single kernel, profile with Nsight Systems and compare **medians** over many launches: means of short
  kernels swing by ±20%.
- Report the GPU, the OS and the model file with every number. Windows adds overhead to each CUDA graph launch, so
  Linux numbers are higher on the same card.

## Pull requests

- One topic per pull request, with a description of **what** changed and **why**, and the checks you ran with their
  output (KL before/after, `bench` before/after for speed work).
- Keep the style of the surrounding code: comments explain the why, lines up to 120 columns, no new dependencies
  without a good reason.
- Kernel changes: say which GPUs you tested on. If you only have one, say so; others can run the checks above.
- By contributing you agree that your work is released under the [MIT license](LICENSE).
