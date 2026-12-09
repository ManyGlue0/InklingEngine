# InklingEngine

**A fast, from-scratch inference engine for Inkling 2 Mini on NVIDIA GPUs.** A Rust host and hand-written CUDA
kernels, nothing else. It runs the Unsloth and AtomicChat GGUFs directly, serves an OpenAI-compatible API with
reasoning, tool calls and image input, and holds up to 1M tokens of context.

It is built for this one model, and that focus is why it is fast: the looped 48-pass schedule, the depth attention,
the short convolutions and every expert format get their own fused, specialized kernels.

> InklingEngine is an independent project. It is not affiliated with or endorsed by Thinking Machines Lab.

![inkling serve answering a streaming chat request](docs/screenshot.png)

## At a glance

RTX 3090 (24 GB), `Inkling-2-Mini-UD-Q4_K_XL.gguf`, Windows 11:

| | llama.cpp (Unsloth b12588) | **InklingEngine** |
|---|---|---|
| Decode | 47–50 tok/s | **128 tok/s** |
| Prompt processing, 2k / 8k tokens | ~1,350 tok/s (512 tokens) | **4,390 / 4,180 tok/s** |
| Context on one 24 GB card | 32k (~22 GB) | **262k** tokens (default KV), **376k** with `--kv q4`, 1M with CPU offload |
| Decode at 128k / 256k tokens of context | | **96 / 76 tok/s** |
| With the DFlash2 drafter (code) | | **172 tok/s** |
| 4 parallel requests | | **252 tok/s** in total |

On Linux the same card is faster still: the Windows driver adds overhead to every CUDA graph launch. Logits are
checked against the reference llama.cpp for every supported file ([details](docs/PERFORMANCE.md)).

## Quick start

**1. Get `inkling`.** Download the zip for Windows or Linux from the
[latest release](https://github.com/ManyGlue0/InklingEngine/releases/latest) and unzip it. The only prerequisite is
an NVIDIA driver; the zip holds one program with GPU code for every supported generation. (Or
[build it from source](#build-from-source).)

**2. Get a model.** Pick a GGUF for your GPU (more files and measurements in [Choosing a file](#choosing-a-file)):

| your GPU | file | size |
|---|---|---|
| 24 GB | `Inkling-2-Mini-UD-Q4_K_XL.gguf` from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 16.4 GiB |
| 16 GB | `Inkling-2-Mini-UD-Q3_K_XL.gguf` (same repository) | 12.7 GiB |
| 12 GB | `Inkling-2-Mini-UD-IQ2_XXS.gguf` (same repository) | 7.9 GiB |
| 8 GB | any of them: part of the experts run on the CPU automatically | |

For image input, also download `mmproj-F32.gguf` from the same repository.

**3. Run it.** Open a terminal in the unzipped folder (`.\inkling.exe` on Windows, `./inkling` on Linux):

```sh
# OpenAI-compatible server at http://127.0.0.1:8080/v1: point any OpenAI client or chat UI at it
inkling serve Inkling-2-Mini-UD-Q4_K_XL.gguf --mmproj mmproj-F32.gguf

# a one-off generation in the terminal
inkling generate Inkling-2-Mini-UD-Q4_K_XL.gguf "The three largest moons of Jupiter are" 64

# how fast is it on your GPU?
inkling bench Inkling-2-Mini-UD-Q4_K_XL.gguf --fill 0,8k,32k
```

Then try `python tools/chat.py "Hello!"` (bundled in the zip). Running `inkling` with no arguments lists every
command; the server's flags and API are in [docs/SERVER.md](docs/SERVER.md).

## Features

- **OpenAI-compatible server:** `/v1/chat/completions` (streaming or not) and `/v1/completions`, with reasoning
  (`reasoning_content`, `reasoning_effort`, a thinking budget), tool calls, structured output (`json_schema`), image
  input, prompt caching, and API-key protection for non-local addresses. [Reference](docs/SERVER.md).
- **Long context:** only 8 of the 48 passes keep a growing cache, stored at 6 bits by default (13 KiB per token,
  near-lossless). `--kv q4|q5|q6|q8|f16` trades size for precision.
  [KV formats](docs/PERFORMANCE.md#kv-cache).
- **Speculative decoding:** `--draft` with the [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) or
  DSpark drafter makes decoding up to 1.5× faster on code, with the same output distribution.
  [Details](docs/PERFORMANCE.md#speculative-decoding).
- **Parallel requests:** `--parallel N` decodes up to 8 requests in one batched pass; each stream's output is the
  same as alone. `--parallel 4 --ctx 4M` gives four 1M-token streams on a big enough card.
- **LoRA adapters:** `--lora` loads adapters in llama.cpp's GGUF format on top of any model file, such as Hugging
  Face's [pi adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF), trained to make the model a
  more efficient [pi](https://github.com/earendil-works/pi) coding agent. [Details](docs/PERFORMANCE.md#lora-adapters).
- **Fine-tuning:** `inkling train` trains a LoRA adapter on your own GPU (24 GB) from a Hugging Face dataset id or
  local files, in whatever chat format they come in, and writes it for `--lora`. [Guide](docs/TRAINING.md).
- **Smaller GPUs:** when the model does not fit, the experts of some layers stay in system RAM and run on the CPU.
  8 GB of VRAM is the practical minimum. [Offload numbers](docs/PERFORMANCE.md#smaller-gpus-cpu-offload).
- **Every file format, natively:** NVFP4, MXFP4, Q8_0, Q5_0/Q5_1, the K-quants, all IQ formats and Unsloth's Q2_0,
  decoded by the engine's own kernels on the GPU and in the CPU path.

## Choosing a file

Every Unsloth UD file runs except UD-Q8_K_XL (it keeps BF16 experts), and so do the AtomicChat AD files
([AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF)), uncensored builds included
(all tested except AD-Q6_K).
Quality is each publisher's own measurement; the speed is decode on the RTX 3090:

| file | size | quality (KLD) | decode | | file | size | quality (KLD) | decode |
|---|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL | 16.4 GiB | 0.0107 | 128 tok/s | | AD-Q5_K | 17.8 GiB | 0.0052 | 123 tok/s |
| UD-Q4_K_M | 15.5 GiB | 0.0108 | 128 tok/s | | AD-Q4_K | 15.4 GiB | 0.0080 | 132 tok/s |
| UD-IQ4_XS | 14.7 GiB | 0.0109 | 131 tok/s | | AD-IQ4_XS | 14.0 GiB | 0.0101 | 141 tok/s |
| UD-Q3_K_XL | 12.7 GiB | 0.0174 | 139 tok/s | | AD-IQ3_S | 12.4 GiB | 0.0205 | 138 tok/s |
| UD-IQ3_XXS | 10.9 GiB | 0.0269 | 152 tok/s | | AD-IQ3_XXS | 11.7 GiB | 0.0271 | 147 tok/s |
| UD-Q2_K_XL | 8.5 GiB | 0.0595 | 163 tok/s | | AD-IQ2_S | 10.8 GiB | 0.047 | 149 tok/s |
| UD-IQ2_XXS | 7.9 GiB | 0.0726 | 165 tok/s | | AD-IQ2_XXS | 9.7 GiB | 0.084 | 155 tok/s |
| UD-IQ1_M | 7.5 GiB | 0.0867 | 167 tok/s | | AD-IQ2_M | 8.1 GiB | 0.130 | 162 tok/s |
| UD-IQ1_S | 7.2 GiB | 0.0911 | 168 tok/s | | AD-IQ1_M | 6.8 GiB | 0.236 | 164 tok/s |

Unsloth measures quality against their largest file, AtomicChat against BF16, so the two columns are not directly
comparable. UD-Q4_K_XL is the default choice; UD-Q4_K_M and UD-IQ4_XS are as good and a little smaller, UD-Q3_K_XL
suits 16 GB cards, and the 1- and 2-bit files lose noticeably more but fit a 12 GB card entirely. AD-IQ2_XXS-Q2 and
AD-IQ1_S run too. Every file's numbers, including the KL against llama.cpp, are in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Requirements

- **GPU:** NVIDIA, compute capability 7.5 or newer (RTX 20xx through RTX 50xx). With the whole model on the GPU the
  engine uses about 17.4 GiB at an 8k context, 18.8 GiB at 128k and 20.4 GiB at 256k (+0.7 GiB with `--mmproj`).
- **Smaller GPUs:** enough free system RAM for the offloaded experts plus 2 GiB (with UD-Q4_K_XL on an 8 GB card,
  about 15 GB). The engine checks free VRAM and RAM at startup and refuses, with a message, when they do not suffice.
- **Training** (`inkling train`): compute capability 8.0 or newer (RTX 30xx and later) and the whole model in VRAM,
  so a 24 GB card for UD-Q4_K_XL. [Details](docs/TRAINING.md#memory-and-speed).
- **Driver:** a recent NVIDIA driver with CUDA 12.8+ support. Linux needs glibc 2.34+ (Ubuntu 22.04, Debian 12,
  Fedora 35, RHEL 9 or newer); WSL2 works.

Tested on an RTX 3090 under Windows 11 and Ubuntu 24.04 (WSL2). Smaller cards were simulated by capping the 3090's
memory; the sm_75 path was checked by running its PTX on the 3090.

## Build from source

Install an NVIDIA driver, the [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads) and
[Rust](https://rustup.rs) 1.85+, then:

```sh
git clone https://github.com/ManyGlue0/InklingEngine.git
cd InklingEngine
cargo install --locked --path crates/inkling-cli     # puts `inkling` in ~/.cargo/bin
```

This builds the kernels for the GPUs in your machine. For a portable binary, set
`INKLING_CUDA_ARCHS=75,80,86,89,90,100,120` first. [CONTRIBUTING.md](CONTRIBUTING.md) covers development and the
correctness checks.

## Documentation

- [docs/SERVER.md](docs/SERVER.md): server flags, API, security, environment variables.
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md): every file's speed and accuracy, KV formats, speculative decoding,
  parallel requests, CPU offload, `bench`, and how the engine works.
- [docs/TRAINING.md](docs/TRAINING.md): `inkling train`: datasets, options, memory and speed.
- [docs/MODEL.md](docs/MODEL.md): the forward pass the kernels implement.
- [CONTRIBUTING.md](CONTRIBUTING.md): building, checking a change, reporting problems.

## Credits

- **Inkling 2 Mini** by [Thinking Machines Lab](https://thinkingmachines.ai) (Apache-2.0).
- **GGUF conversion and quantization** by [Unsloth](https://unsloth.ai), including the DSpark drafter conversion.
- **AD quantizations** by [AtomicChat](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (Apache-2.0).
- **DFlash2 drafter** by [Inco AI](https://inco.ai/blog/dflash2/) (Apache-2.0).
- **Reference implementation:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), Unsloth's Inkling 2 branch,
  used as the numerical reference and for the model, preprocessing and format semantics. The only material taken
  from it is the IQ codebook tables; its license notice is in [NOTICE](NOTICE).
- **Chat template** (`tests/data/chat_template.jinja`, a test oracle) is the model's own (Apache-2.0).

## License

[MIT](LICENSE). Third-party notices are in [NOTICE](NOTICE).
