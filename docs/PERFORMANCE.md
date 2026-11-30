# Performance and correctness

All numbers: v0.5.x on an RTX 3090 (24 GB), Windows 11, single stream unless stated, default KV cache (`q6`).

## Correctness

Logits are compared against the reference llama.cpp implementation on the same GGUF, for every supported file
(the KL columns below). For UD-Q4_K_XL on an 873-token prompt the median KL divergence is about 3e-5 and top-1
agreement about 99%; the mean KL comes almost entirely from router near-ties that flip one expert choice. In the
smallest files a few tokens tip the other way and dominate the mean.

Every weight format is decoded three ways, by the CUDA kernels, the CPU offload path and gguf-py's reference
dequantizers, with bit-identical results (`inkling codectest` + `tools/codec_oracle.py`). The vision encoder's
projected embeddings match `llama-mtmd-debug` to about ±0.002. The tuned expert kernels repeat the arithmetic of the
generic ones exactly: `validate` gives the same KL with `INKLING_NO_SPLIT=1`.

## Quantizations

Unsloth UD files ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)), both the
current `inkling2_loop` layout and the earlier `inkling2` one. Quality is Unsloth's measurement against their
largest file (the cost of the quant itself); the KL column checks this engine against llama.cpp on the same file.

| file | size | quality (KLD, top-1) | KL vs llama.cpp, decode / prefill | decode | prompt, 8k |
|---|---|---|---|---|---|
| UD-Q4_K_XL | 16.4 GiB | 0.0107, 98.0% | 0.0037 / 0.0037 | 128 tok/s | 4,176 tok/s |
| UD-Q4_K_M | 15.5 GiB | 0.0108, 97.9% | 0.0037 / 0.0037 | 128 tok/s | 4,086 tok/s |
| UD-IQ4_XS | 14.7 GiB | 0.0109, 97.7% | 0.0033 / 0.0036 | 131 tok/s | 4,041 tok/s |
| UD-Q3_K_XL | 12.7 GiB | 0.0174, 96.3% | 0.0041 / 0.0029 | 139 tok/s | 3,855 tok/s |
| UD-IQ3_XXS | 10.9 GiB | 0.0269, 94.7% | 0.0036 / 0.0044 | 152 tok/s | 3,551 tok/s |
| UD-Q2_K_XL | 8.5 GiB | 0.0595, 91.6% | 0.0037 / 0.0047 | 163 tok/s | 3,439 tok/s |
| UD-IQ2_XXS | 7.9 GiB | 0.0726, 90.6% | 0.0055 / 0.0063 | 165 tok/s | 3,422 tok/s |
| UD-IQ1_M | 7.5 GiB | 0.0867, 90.2% | 0.0046 / 0.0053 | 167 tok/s | 3,298 tok/s |
| UD-IQ1_S | 7.2 GiB | 0.0911, 89.4% | 0.0044 / 0.0038 | 168 tok/s | 3,397 tok/s |

AtomicChat AD files ([AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF)) give
each tensor its own type: the experts carry the compression and attention stays Q8_0. Quality is AtomicChat's
measurement against BF16.

| file | size | quality (KLD, top-1) | KL vs llama.cpp, decode / prefill | decode | prompt, 8k |
|---|---|---|---|---|---|
| AD-Q5_K | 17.8 GiB | 0.0052, 97.1% | 0.0039 / 0.0046 | 123 tok/s | 3,462 tok/s |
| AD-Q4_K | 15.4 GiB | 0.0080, 96.3% | 0.0051 / 0.0048 | 132 tok/s | 3,502 tok/s |
| AD-IQ4_XS | 14.0 GiB | 0.0101, 95.8% | 0.0050 / 0.0040 | 141 tok/s | 3,286 tok/s |
| AD-IQ3_S | 12.4 GiB | 0.0205, 94.2% | 0.0060 / 0.0052 | 138 tok/s | 3,296 tok/s |
| AD-IQ3_XXS | 11.7 GiB | 0.0271, 93.3% | 0.0057 / 0.0064 | 147 tok/s | 3,449 tok/s |
| AD-IQ2_S | 10.8 GiB | 0.047, 91.3% | – | 149 tok/s | 3,405 tok/s |
| AD-IQ2_XXS | 9.7 GiB | 0.084, 88.5% | – | 155 tok/s | 3,445 tok/s |
| AD-IQ2_M | 8.1 GiB | 0.130, 85.7% | 0.0061 / 0.0094 | 162 tok/s | 3,553 tok/s |
| AD-IQ2_XXS-Q2 | 7.4 GiB | 0.158, 84.3% | – | 165 tok/s | 3,576 tok/s |
| AD-IQ1_M | 6.8 GiB | 0.236, 81.1% | 0.0107 / 0.0162 | 164 tok/s | 3,402 tok/s |
| AD-IQ1_S | 6.4 GiB | 0.278, 79.5% | – | 165 tok/s | 3,449 tok/s |

The four files marked – have no reference dump yet; they pass `chaintest`, and their tuned kernels give the same
text as the generic ones.

Not supported: UD-Q8_K_XL (four layers keep BF16 experts).

## KV cache

Only the 8 full-attention passes keep a cache that grows with the context; the 40 sliding-window passes keep small
f16 rings. `--kv` picks the format (`--kv-k` / `--kv-v`, or `K:V`, for keys and values separately).

| `--kv` | bytes per token | KL vs f16 cache (8k / 32k tokens) | top-1 (8k) | context on 24 GB, all on GPU |
|---|---|---|---|---|
| `q4` | 9 KiB | 0.0090 / 0.0061 | 96.5% | 376k |
| `q5` | 11 KiB | 0.0060 / 0.0041 | 97.7% | ~305k |
| `q6:q5` | 12 KiB | 0.0052 / 0.0036 | 96.9% | 282k |
| `q6` (default) | 13 KiB | 0.0047 / 0.0034 | 97.4% | 262k |
| `q8` | 17 KiB | 0.0041 / 0.0028 | 97.6% | ~200k |
| `f16` | 32 KiB | 0 | 100% | ~100k |

Measured with `inkling kvstudy` on 2,048 positions of real text; the context column is the largest that fits with
21.3 GiB of free VRAM. Any perturbation of the cache, even rounding the f16 values again, already gives KL ≈
0.003–0.004: the model amplifies tiny differences through its 48 passes. `q8` sits at that floor and `q6`, the default,
just above it. `q6:q5` stores the values at 5 bits and holds 8% more context. Against the f16 cache it scores a little
worse at every depth (0.0036 against q6's 0.0034 at 32k tokens, 0.0040 against 0.0038 at 128k). Against llama.cpp on
the 873-token prompt the metric is too noisy to separate the two file by file: q6 is closer on 10 of 16 files and
about 5% closer on average (UD-Q4_K_XL 0.0037 vs 0.0047, UD-IQ1_S 0.0044 vs 0.0064, but AD-IQ1_M 0.0107 vs 0.0075).
`q6:q5` was the default in v0.5.0; it is opt-in since v0.5.1. Quantized caches are also faster to read at long context: decode attention runs on int8 tensor cores.

Decode at depth, UD-Q4_K_XL (prompt speed is for the segment that ends at that depth):

| depth | prompt | decode |
|---|---|---|
| 32k | 3,724 tok/s | 112 tok/s |
| 128k | 2,265 tok/s | 96 tok/s |
| 256k | 1,299 tok/s | 76 tok/s |
| 368k (`--kv q4`, filled in one go) | 1,426 tok/s | 80 tok/s |

## Speculative decoding

With `--draft`, a drafter guesses a few tokens and the main model checks them all in one batched pass, which costs
less than two decode steps. The output is unchanged at any temperature: every position is sampled by the main model
exactly as a normal step would be, and a guess is kept only if it equals that sample. The batched pass adds up
numbers in a different order than a single step, so where two tokens are almost exactly tied the choice can flip:
even at temperature 0, text with `--draft` can take a different (equally likely) turn than text without it.

| drafter | download | VRAM | `--draft` takes |
|---|---|---|---|
| **DFlash2** (recommended) | [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2): `config.json` + `model.safetensors` (0.99 GB) | ~0.85 GB | the folder |
| DSpark | `dspark-Inkling-2-Mini-Q8_0.gguf` (0.5 GB) from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | ~0.7 GB + 4 KiB per context token | the `.gguf` file |

Decode in tok/s, UD-Q4_K_XL, 3 drafted tokens per step (`--draft-n 3`, the default), greedy:

| | no drafter | DSpark | **DFlash2** |
|---|---|---|---|
| code (a Python function) | 118 | 161 | **172** (3.1 tokens per pass) |
| prose (two explanations) | 124 | 124–127 | **132–135** |

More drafted tokens per step (`--draft-n` up to 7) pay off only on very predictable text such as code. The drafter
applies to text requests; images and structured output decode without it, and it does not combine with CPU offload
or `--parallel` yet.

## Parallel requests

`inkling serve --parallel N` (up to 8) decodes N requests in one batched pass per step: the weights and the chosen
experts are read once for all of them.

| `--parallel` | total decode | per request |
|---|---|---|
| 1 | 128 tok/s | 128 tok/s |
| 2 | 170 tok/s | 85 tok/s |
| 4 | 252 tok/s | 63 tok/s |
| 8 | 314 tok/s | 39 tok/s |

UD-Q4_K_XL, every stream decoding.

Each extra stream needs about 0.4–0.5 GB of VRAM for its sliding-window rings, beyond its share of the context. A
stream's output is the same as it would be alone (bit for bit up to 6 streams; beyond that the projections switch to
the tensor-core GEMM, which rounds differently). `--parallel` needs the whole model on the GPU.

## LoRA adapters

`--lora FILE` loads a LoRA adapter in llama.cpp's GGUF format on top of any supported model file, for example Hugging
Face's [pi adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF)
(`Inkling-2-Mini-pi-adapted-lora-F16.gguf`, 27 MB), trained to make the model a more efficient
[pi](https://github.com/earendil-works/pi) coding agent. Adapters that change the attention projections (q, k, v,
output) are supported, which covers the ones published for Inkling 2 Mini.

The adapter is applied at runtime, as llama.cpp does: each adapted projection adds alpha / r · B (A x) to its output.
Merging it into the weights does not work on quantized files: its changes are about 5% of one Q8_0 rounding step, so
re-quantizing the merged matrix gives back the base weights. The cost, on UD-Q4_K_XL: decode about 10% slower (115
instead of 128 tok/s at short context), prompt processing about 3% slower, and about 36 MB of VRAM.

Against the reference llama.cpp with and without the same adapter (the 873-token prompt, mean KL decode / prefill;
each engine is closest to the other when both run the adapter or both do not):

| | llama.cpp | llama.cpp + pi adapter |
|---|---|---|
| UD-Q4_K_XL | 0.0038 / 0.0037 | 0.0061 / 0.0059 |
| UD-Q4_K_XL + pi adapter | 0.0046 / 0.0053 | **0.0035 / 0.0034** |
| UD-IQ1_S | 0.0044 / 0.0038 | 0.0074 / 0.0074 |
| UD-IQ1_S + pi adapter | 0.0091 / 0.0060 | **0.0058 / 0.0047** |

The pi adapter was trained at reasoning effort `high` (the server's default) and evaluated at temperature 1.0. Point
pi at `inkling serve` with `"api": "openai-completions"` in its `models.json`, as the adapter's card shows.

## Smaller GPUs: CPU offload

When the model and context do not fit in free VRAM, the experts of some MoE layers stay in system RAM and run on
the CPU (AVX2, all cores). Each token reads only 8 of a layer's 128 experts, so an offloaded layer costs one read of
~34 MB (NVFP4) to ~64 MB (Q8) per visit. The prelude and coda layers, which run once per token, move first; the
looped core layers, which run three times, move last. During prompt processing the offloaded experts stream to the
GPU over PCIe, overlapped with compute.

Decode tok/s with the 3090's memory capped by `INKLING_VRAM_LIMIT` (Ryzen 9 5950X, dual-channel DDR4-3200, 4k
context; in brackets, GiB of experts in system RAM). A real smaller card is also a slower GPU, but most of the time
goes to the CPU part.

| file | 24 GB | 16 GB | 12 GB | 10 GB | 8 GB |
|---|---|---|---|---|---|
| UD-Q4_K_XL | 128 | 56 (5.1) | 36 (8.8) | 24 (11.0) | 19 (13.1) |
| UD-Q4_K_M | 128 | 62 (3.6) | 37 (7.9) | 26 (9.5) | 21 (11.6) |
| UD-IQ4_XS | 131 | 45 (2.9) | 33 (6.7) | 24 (8.8) | 19 (10.9) |
| UD-Q3_K_XL | 139 | 86 (1.0) | 33 (5.1) | 24 (7.2) | 20 (8.8) |
| UD-IQ3_XXS | 152 | 127 | 43 (3.2) | 29 (5.1) | 16 (7.2) |
| UD-Q2_K_XL | 163 | 136 | 88 (0.8) | 40 (2.8) | 20 (4.9) |
| UD-IQ2_XXS | 165 | 133 | 135 | 47 (2.2) | 23 (4.4) |
| UD-IQ1_M | 167 | 137 | 139 | 49 (1.7) | 25 (3.7) |
| UD-IQ1_S | 168 | 139 | 142 | 50 (1.6) | 25 (3.6) |

The 24 GB column is v0.5.0; the offload columns were measured with v0.4.x. Offloaded decode is bound by system RAM,
so the faster GPU kernels of v0.5.0 barely move it: UD-Q4_K_XL now gives 57 / 34 / 25 tok/s at 16 / 12 / 10 GB.
Columns where a file fits entirely on the card (no bracket) were measured with v0.4.x and are now faster.
Prompt processing with offload: about 3,000 tok/s on 16 GB and 1,600 tok/s on 8 GB for UD-Q4_K_XL (8k prompt).

Offloaded decode is bound by system RAM bandwidth (~38 GB/s here), so faster RAM or more channels help directly.
The planner checks free VRAM and free system RAM before loading and refuses, with a message, when the offloaded
experts plus 2 GiB do not fit in RAM. `--offload off` disables offloading, `--offload N` forces N layers. Under WSL2,
Linux gets half the PC's RAM by default (raise it with `memory=` in `%USERPROFILE%\.wslconfig`), and each GPU/CPU
handoff costs more than on Windows or native Linux.

## Benchmarking your own GPU

```sh
inkling bench Inkling-2-Mini-UD-Q4_K_XL.gguf                          # decode speed, empty context
inkling bench Inkling-2-Mini-UD-Q4_K_XL.gguf --fill 0,8k,32k --kv q4,q6  # prompt + decode at depth, two KV types
inkling bench Inkling-2-Mini-UD-Q4_K_XL.gguf --ctx 1M --fill 0,128k,512k,1M --kv q4
```

- **`--fill`:** the depths to measure at, filled in one pass: each row shows the prompt speed of the segment that
  ended there and the decode speed at that depth.
- **`--ctx`:** the context to allocate (default: just enough for the deepest fill). It decides how much VRAM the
  cache takes, and so whether experts move to the CPU: pass the same `--ctx` you serve with.
- **`--kv`:** a type, `K:V`, or a comma list (the model is reloaded per entry and a comparison table closes the run).
- **`--gen N`** tokens decoded at each depth (default 128); **`--offload`** as for `serve`.
- Sizes: `k` = 1,024, `M` = 1,048,576 tokens. The filler text is built in, so results compare across machines.

## How it works

- **Decode:** one CUDA graph per token, sampling on the GPU, and about a dozen fused kernels per pass: depth-attention
  mix + norm + int8 quantization, a multi-segment Q8 matvec, split-K flash-decoding on tensor cores (int8 scores
  against the quantized cache, f16 P·V, relative-position bias and attention sink on the fly), and a persistent fused
  MoE kernel. Low-bit expert formats load in a split layout (block scales apart from the quants) for tuned kernels
  that decode with byte permutes.
- **Prefill:** chunks of 2,048 tokens on int8 tensor cores with grouped expert GEMMs and device-side routing; flash
  attention on f16 tensor cores with banded relative bias.
- **Long context:** 4-, 5-, 6- or 8-bit or f16 caches for the full-attention passes (groups of 32 with an f16 scale);
  the token embedding table stays in host memory.
- **CPU offload:** offloaded experts are repacked into pinned RAM; a CUDA host node runs them on a thread pool inside
  the token's graph.
- **Speculative decoding and parallel streams:** batched short-chunk passes whose MoE kernels read the union of the
  chosen experts once; the short convolutions defer their state updates until the accepted length is known.
- **Vision:** a native ViT (23 layers) on f16 tensor cores; the embeddings replace the image placeholder positions.

[MODEL.md](MODEL.md) specifies the forward pass.
