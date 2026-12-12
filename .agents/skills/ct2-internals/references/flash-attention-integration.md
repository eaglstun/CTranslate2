---
topic_id: "v2:BEGG"
topic_path: "ct2-internals/attention-masks"
semantic_id: "ow7D8omHlrKVYsW7kdgiuDuH6Cpj8AAB"
related_ids:
  - "EhvL-omFBso0Iq2x60oyOP-D4jBlEAAB"
  - "MxbG85jkpyIWYwXF8cw83J-Hqj3nwAAF"
---
# Flash Attention 2 integration (WITH_FLASH_ATTN)

CT2-architecture reference: how the vendored Flash Attention 2 CUDA kernels integrate —
a parallel attention _layer_, not a patch to `MultiHeadAttention`. The composed attention
it replaces is `attention-and-kv-cache.md`; this file is the flash-specific delta.

Source: `CMakeLists.txt`, `src/layers/flash_attention.cc`,
`include/ctranslate2/layers/flash_attention.h`, `src/ops/flash_attention*.{cc,cu}`,
`src/models/model.cc`. Line numbers verified 2026-12-11 against 9368204c. Re-grep symbols
before acting.

## Build & gating

- `WITH_FLASH_ATTN` (`CMakeLists.txt:27`, default OFF) defines `CT2_WITH_FLASH_ATTN`
  (`:697`) and compiles the vendored FA2 forward kernels in
  `src/ops/flash-attention/flash_fwd[_split]_hdim{32..256}_{fp16,bf16}_sm80.cu`
  (`:699-765`): head dims 32–256, fp16/bf16 only, sm80 codegen. Incompatible with HIP
  (`:811-812`, FATAL_ERROR).
- Runtime gates in `models::ModelLoader::load` (`supports_flash_attention`, `model.cc:877-892`): requires
  `dprops.major >= 8` (Ampere+) or throws; and `Model::set_compute_type` throws unless
  the effective float dtype is fp16/bf16 (`model.cc:208-209`). The layer ctor adds:
  **self-attention only** (`layers/flash_attention.cc:15`, `ERROR_CHECK`) — cross-attention in
  enc-dec models stays on the composed path.
- User surface: a plain `flash_attention=False` ctor arg on every Python pool
  (`python/cpp/generator.cc:146`, translator/whisper/encoder likewise) →
  `ReplicaPool` config (`replica_pool.h`) → `Model::_use_flash_attention`
  (`model.cc:622`). Not a compute_type — a load flag.

## Where it plugs in

`TransformerEncoderLayer`/`TransformerDecoderLayer` ctors pick the class at construction:
`use_flash_attention ? FlashMultiHeadAttention : MultiHeadAttention`
(`src/layers/transformer.cc:58-70`, decoder `:158-166`). Both derive from `AttentionLayer`
(`attention_layer.h`), so the layer call sites don't change. The Whisper encoder forwards
`model.use_flash_attention()` into its layers too (`src/layers/whisper.cc:20-21`, #2083).

## What the flash layer does differently (`FlashMultiHeadAttention::operator()`, `layers/flash_attention.cc:18-139`)

It keeps the projections (`_linear[0]` fused QKV, `:45`; split `:51-64`) and the output
projection + residual (`:130`), but replaces the whole QK^T → mask → SoftMax → ×V op
sequence with **one fused `ops::FlashAttention` call** (`:115-117`). Structural deltas:

- **Layout**: heads stay last — `[batch, time, num_heads, d_head]` via pure reshape, no
  transpose (`split_heads`, `:141-157`); the KV cache time dim is **1**, not 2 (`:13`).
- **Cache growth**: instead of per-step `Concat` of one row, the cache is extended in
  preallocated chunks of `_offset_free_space = 512` rows (`layers/flash_attention.h:50`,
  `layers/flash_attention.cc:75-84`) and the kernel writes the new K/V in place at `offset` —
  amortizing the concat. Sliding-window trims use the same `Slide` pattern (`:86-93`,
  prefill `:119-127`).
- **RoPE moves into the kernel** for decode steps: at `offset > 0` the layer passes
  `cos/sin` tables + interleave flag (`:102-109`) and FA2 rotates Q/K internally; at
  prefill it pre-applies `_rotary_embeddings->apply` (`:66-69`).
- **Masking**: no `lengths` mask tensor. Causality is the op's `is_causal` ctor flag
  (`ops/flash_attention.h:9`), which the layer now sets to `_is_decoder`
  (`layers/flash_attention.cc:113-115`), so encoder self-attention is bidirectional and only
  decoder self-attention is causal; plus the sliding-window width; padding is
  expected to be removed by the `Padder` upstream.
- The op itself is the standard 4-file pattern: `ops/flash_attention.cc:28-31`
  `DEVICE_DISPATCH`es to `compute<D>`; the CPU specialization **throws**
  (`flash_attention_cpu.cc:21`), and the `.cu` without `CT2_WITH_FLASH_ATTN` throws
  "Flash attention 2 is not supported" (`flash_attention_gpu.cu:364`). GQA/MQA is
  handled natively by the kernel (no `replicate_heads` Tile; head ratios + the
  `seqlenq_ngroups_swapped` decode trick, `flash_attention_gpu.cu:242`); head size is
  padded to a multiple of 8 (`:258`).

## What it does NOT support (from the code guards)

Cross-attention (`layers/flash_attention.cc:15`); CPU and non-CUDA devices; fp32/int8 compute
(fp16/bf16 only); pre-Ampere GPUs; ROCm. **ALiBi is wired but disabled** — the layer
passes `nullptr` for the alibi argument with a literal `/*alibli*/` comment
(`layers/flash_attention.cc:117`). T5-style relative position bias and returning attention
weights for alignment follow the composed path (flash returns no per-head score matrix —
`return_normalized_attention` is accepted but there's no softmax tensor to extract).
Models needing those must load with `flash_attention=false`.

---

### Relevance to the Metal backend

- Flash Attention is **CUDA-only by construction** (sm80 kernel sources, HIP fatal,
  CPU-throws op). Metal attention runs `MultiHeadAttention` (`attention-and-kv-cache.md`)
  with its own fused kernels; there is no flash shim to route.
- The fork's Metal path solved the same problem its own way: a capacity-strided KV cache
  (64 rows, doubling, in-place `metal::kv_cache_append`) read by its fused SDPA, plus the
  `metal::qkv_post` fusion (`attention-and-kv-cache.md`). Flash's 512-row
  `_offset_free_space` chunking is the CUDA analogue. Upstream `Device::MPS` has no flash
  shim either; its fused attention is `ops::FusedAttention` (`fused_attention_mps.mm`).
- A model loaded with `flash_attention=true` on Metal would fail the CUDA-only check at
  load (`model.cc:877-892` leaves `supports_flash_attention=false` off-CUDA) — nothing
  Metal-specific to guard.
