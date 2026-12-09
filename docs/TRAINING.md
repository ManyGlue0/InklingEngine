# Training a LoRA adapter

`inkling train` fine-tunes Inkling 2 Mini on your own GPU and writes a LoRA adapter that `serve`, `generate` and
`bench` load with `--lora`. It trains on the quantized model file you already run, so there is nothing else to
download or convert.

```
inkling train Inkling-2-Mini-UD-Q4_K_XL.gguf --data hieunguyenminh/roleplay --dry-run
inkling train Inkling-2-Mini-UD-Q4_K_XL.gguf --data hieunguyenminh/roleplay --out roleplay.gguf
inkling serve Inkling-2-Mini-UD-Q4_K_XL.gguf --lora roleplay.gguf
```

Start with `--dry-run`. It shows how the data was read and how many rows were kept or skipped, with the reason and an
example row for each skip. It also gives the token counts and renders a few examples exactly as training sees them,
with the trained tokens highlighted.

## Data

`--data` takes a Hugging Face dataset id (`owner/name`, or its URL) or a local file or folder: `.jsonl`, `.json`,
`.parquet`, or `.txt` / `.md` documents.

- **Hugging Face:** the dataset is downloaded once (Hugging Face's parquet conversion, else the repo's own files) and
  cached in `%LOCALAPPDATA%\inkling` (Windows) or `~/.cache/inkling`; `INKLING_CACHE` moves the cache. Gated datasets
  need `HF_TOKEN`. `--config` and `--split` pick a subset and split; the dry run lists the choices. When a repo's
  files have different columns (a classifier set next to a writer set, say), training uses the files with
  conversations or request / answer pairs, the dry run names the files left out, and `--config NAME` picks files by
  name instead.
- **Formats recognized:**
  - message lists (`messages`, `conversations`, ...) in OpenAI or ShareGPT style, with tool calls, tool results and
    `<think>` reasoning;
  - prompt / completion pairs (TRL), and Alpaca-style columns (`instruction`, `input`, `output`) or other
    question / answer pairs, including columns named like `target_tweet` or `gold_answer`;
  - text that was already rendered in another model's chat format: ChatML, Llama 3, Llama 2, Gemma, Zephyr, Alpaca or
    Human / Assistant;
  - plain text, which trains on all of it, cut into `--max-len` pieces.
- **Tools:** tool definitions found in a `tools` column or in a Hermes-style system prompt become the model's tool
  list, and `<tool_call>` JSON becomes real tool calls.
- **Skipped:** rows with images, rows with tool calls in another model's syntax, and rows whose tool calls are not
  valid JSON. Exact duplicates are dropped.

Conversations are rendered with the model's own chat template. Training covers only the assistant turns: the
model's answers, tool calls and reasoning. Conversations longer than `--max-len` end at the last answer that fits.

**Reasoning effort:** the prompts carry the model's default effort (0.9), the level a request without
`reasoning_effort` gets. When the data has no reasoning, the adapter learns to answer directly at that level.
`--effort` sets a different level for every prompt (for example `--effort none`, if the adapter will only be used with
`reasoning_effort: "none"`).

## Options

| option | default | |
|---|---|---|
| `--out FILE` | `DATASET-lora.gguf` | the adapter, also saved every `--save-every` steps |
| `--epochs N` | `1` | passes over the data (fractions allowed); or `--steps N` |
| `--batch N` | `8` | examples per optimizer step; the loss is the mean over their trained tokens |
| `--lr X` | `2e-4` | peak learning rate: warmup over the first 5% of steps, then cosine decay to a tenth |
| `--rank N`, `--alpha X` | `16`, `2 × rank` | LoRA rank and scale, on attention q, k, v and output of every layer |
| `--max-len N` | `2048` | longest example in tokens |
| `--limit N` | all | read at most N rows |
| `--seed N` | `0` | shuffling and initialization |

The optimizer is AdamW (no weight decay) with gradients clipped to norm 1. When there are at least 200 examples, 5%
of them (at most 100) are held out, and the loss on them is printed before and after training.

## Memory and speed

Training needs a GPU with compute capability 8.0 or newer (RTX 30-series and later), with the whole model in VRAM. On a
24 GB card that means a file up to the size of UD-Q4_K_XL, about 3 GiB of memory for `--max-len 2048`, and no
`--offload`. Before it starts, `train` works out how much memory it needs. If that does not fit, it says so and
suggests a `--max-len` that does, rather than letting the driver move buffers to system memory, which would make
training several times slower.

An RTX 3090 trains about 540 tokens per second on conversations of 600 tokens and about 590 on conversations of
1,000 to 2,000, so an epoch over `hieunguyenminh/roleplay` (1,100 conversations, 630k tokens) takes 20 minutes.
Very short examples are slower per token, since each one is a full pass through the model: about 150 tokens per
second for tweets of 90 tokens. The progress line shows the loss, the gradient norm, the speed and the time left.

## How it works

The trainer is the engine's own code (`crates/inkling-engine/src/train.rs`, kernels in `train_gemm.cu` and
`train_ops.cu`). The model's weights stay quantized: each matrix product decodes its weight tiles to bf16 as it loads
them and runs on the tensor cores, and the experts of a layer run in one grouped launch. Activations are f32.

Only the input of each of the 48 layer passes is kept. The backward pass recomputes each pass, with the expert choices
recorded in the forward pass so that near-ties cannot flip, and then runs its backward. Attention is computed one kv
head group at a time.

Two checks keep the trainer honest (see [CONTRIBUTING.md](../CONTRIBUTING.md)):

- the forward pass matches the reference llama.cpp's logits (KL 0.004 at 256 tokens, like the inference path);
- the LoRA gradients of every layer match PyTorch autograd on the same model (`tools/train_oracle.py`, cosine above
  0.999).
