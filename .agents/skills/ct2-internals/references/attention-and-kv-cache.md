---
topic_id: "v2:BMLL"
topic_path: "ct2-internals/decoding-loop"
semantic_id: "gxL2cgiEDyocIwXM0Ow4DP8QoDs3oAAC"
related_ids:
  - "MxbG85jkpyIWYwXF8cw83J-Hqj3nwAAF"
  - "Idvj84jMzyOYIiVcwcR07N_SqjtzwAAH"
---
# Attention & the KV cache in CTranslate2 (RoPE, GQA, per-step cache growth)

CT2-architecture reference: how `MultiHeadAttention` projects, reshapes, rotates, and
**grows the KV cache** step by step. This is the structural side of the decode loop: it
explains _why_ a decode step issues so many tiny ops, which is what the Metal perf story is
about. The generic path is device-agnostic (every op routes to CPU, CUDA, MPS or Metal the
usual way); the device-specific fast paths (fork Metal capacity cache + `qkv_post`, Metal
fused SDPA, MPS `FusedAttention`, CUDA FP32 scores) are called out where they branch off.

Source: `src/layers/attention.cc`, `src/layers/attention_layer.cc`,
`src/layers/attention_utils.h`, `include/ctranslate2/layers/attention.h`. **Line numbers
verified 2026-12-11 against 9368204c. Re-grep the symbol, not the line, before acting:
`attention.cc` is ~1270 lines of reshaping and is the worst offender for drift.**

## The shapes, and the two layouts

A token activation is `[batch, time, depth]` with `depth = num_heads * d_head`. Attention
math needs it split per-head as `[batch, num_heads, time, d_head]`. Two static members of
`MultiHeadAttention` (declared `attention.h:84-93`) do nothing but move between these:

- `split_heads` (`attention.cc:1220`): `[batch, time, depth]` → `[batch, num_heads, time, d_head]`.
  For `time == 1` (a decode step) it's a pure `reshape` (`:1239`); for `time > 1` it
  reshapes then **transposes** (`:1241-1244`). Optionally un-pads and de-interleaves beam.
- `combine_heads` (`:1245`): the inverse, transpose-then-reshape (`:1254-1261`).

`d_head` is `head_dim` if the model gives one, else `d_model / num_heads`
(`attention_layer.cc:126`). Keep this split/combine pair in mind: most of the op count in a
decode step is these reshapes/transposes plus the GQA replication below, not the GEMMs.

## Fused QKV projection → Split

`_linear[0]` projects to a single fused tensor (`attention.cc:636`), then an `ops::Split`
carves out Q, K, V. The split widths encode the head config. This is where GQA shows up:

```cpp
// self-attention, MQA/GQA branch: MultiHeadAttention::operator(), attention.cc:787
const ops::Split split_op(2, {_num_heads * _d_head,        // Q: full heads
                              _num_heads_kv * _d_head,      // K: fewer heads
                              _num_heads_kv * _d_head});    // V: fewer heads
```

When `_num_heads_kv == _num_heads` (vanilla MHA) it's the simpler `:816-817` path:
`split_heads(fused, 3*_num_heads)` then `ops::Split(1)`.

## GQA / MQA — `replicate_heads` (Tile, not a copy-loop)

`_num_heads_kv` (`attention_layer.cc:135`) is the number of K/V heads; `_multi_query`
forces it to 1. In **self-attention** there are two branches (`operator()`):

- **MHA** (`_num_heads_kv == _num_heads`, `attention.cc:815`): nothing to replicate.
- **MQA or GQA** (`_num_heads_kv < _num_heads`, `:783`): one shared branch. With the
  merged layout (`_multi_query`, below) queries stay `[batch, time*heads, d_head]` and K/V
  are **not** replicated; otherwise K/V heads are broadcast to `_num_heads` (`:811-812`).

Cross-attention (`process_cross_attention`, `:525`) has three: MQA `_num_heads_kv == 1`
(`:545`), GQA (`:557`), MHA (`:573`).

The broadcast is `replicate_heads` (`:445`): **`expand_dims` + `ops::Tile` + `reshape`**,
not a hand-rolled copy. qk_norm / v_norm (`apply_qk_norm` / `apply_v_norm`,
`attention.cc:499-523`) are applied **before** replication, while heads are still split,
because gamma is sized `d_head`.

> Note `_merge_time_and_head_dims` / `_cache_time_dim` (ctor, `:463-467`): the multi-query +
> no-relative-bias case keeps time and head dims merged and caches on dim 1 instead of
> dim 2, to avoid extra transposes. The `if (_merge_time_and_head_dims)` branches
> (`:790`, `:824`/`:832`, `:1011`) exist only to thread that layout through RoPE and the cache.

## RoPE — `RotaryEmbeddings::apply`

Applied to Q and K **after** projection/split, **before** the cache write
(`attention.cc:828-835`):

```cpp
_rotary_embeddings->apply(queries_proj, offset);
_rotary_embeddings->apply(keys_proj, offset);
```

`offset` is the current sequence position. That's how a decode step rotates the single new
token to its absolute position without re-rotating the cache. `apply`
(`attention_layer.cc:213`) lazily (re)builds its `_sin`/`_cos` tables when
`offset + max_time` exceeds what's cached **or the device/dtype changed** (`:219-225`),
then takes `[offset, offset+time)` views via `get_sin_cos` (`:251-273`, also used directly
by the fused Metal `qkv_post` path) and calls the `_rotary_op`. Scaling variants (Llama3,
Su/longrope, linear) are set up in `make_rotary_embeddings` (`attention_layer.cc:68`) and
`initialize` (`:275`). Only K and Q are rotated; V never is.

## The KV cache — generic path: grown one step per token (`Concat` on the time dim)

`cached_keys`/`cached_values` are passed in by the decoder and **owned across steps**. On
CPU, CUDA, MPS (and Metal when its fast path is off) each step does
(`attention.cc:946-964`):

```cpp
if (cached_keys != nullptr && !capacity_strided_cache) {
  if (cached_keys->empty()) {               // first step: cache IS the projection
    *cached_keys   = std::move(keys_proj);
    *cached_values = std::move(values_proj);
  } else {                                  // every later step: grow by concatenation
    const ops::Concat concat_op(_cache_time_dim);   // dim 2 (or 1 if merged layout)
    tmp = std::move(*cached_keys);
    concat_op({&tmp, &keys_proj}, *cached_keys);     // [.., T, ..] ++ [.., 1, ..] → [.., T+1, ..]
    concat_op({&tmp, &values_proj}, *cached_values);
  }
}
```

After the write, `keys_proj`/`values_proj` `shallow_copy` the full cache (`:970-973`) and
feed `dot_product_attention` (`:977`). **The implication for perf:** every decode step does
a `Concat` (an O(T) copy) plus the split/replicate/RoPE ops above: many tiny ops, each
paying the per-op floor.

### Fork Metal: capacity-strided cache + fused `qkv_post`

Under `CT2_WITH_METAL`, self-attention on `Device::METAL` replaces that with two layered
fast paths (`MultiHeadAttention::operator()`):

- **Capacity-strided cache** (`:838-944`, guard `can_use_capacity_strided_cache`): the
  cache is physically `[batch, heads, capacity, d_head]` with capacity starting at 64 and
  **doubling**; `metal::kv_cache_append` writes the new rows in place and
  `metal::kv_cache_grow` copies on reallocation. `offset` is the logical length, passed to
  `dot_product_attention` as `logical_key_length`/`kv_stride`, which only the fused Metal
  SDPA accepts (it throws otherwise, `:281-282`). If a later call falls outside the guard
  (e.g. attention weights requested), the cache is compacted back to the contiguous
  contract first (`:882-900`). Disabled by `CT2_NO_METAL_KV_CACHE` (or `CT2_NO_METAL_SDPA`);
  not used with sliding window, merged layout, relative/ALiBi, or q-length > 8.
- **Fused `qkv_post`** (`:666-779`, guard `can_fuse_qkv_post`): for single-token decode
  with RoPE and no q/k/v norms, one `metal::qkv_post` kernel does split + RoPE + GQA +
  capacity-cache write straight from `fused_proj`, skipping the whole Split/split_heads/
  replicate/RoPE block (`if (!fused_qkv_post)`, `:781`). Disabled by
  `CT2_NO_METAL_QKV_FUSION` (and by either switch above).

### Sliding-window attention

If `_sliding_window > 0` (`attention_layer.cc:140`) the cache is bounded. Two `ops::Slide`
trims on the generic path:

- **Generation** (`attention.cc:958-964`): after the concat, if the cache exceeds the
  window, slide off the oldest row (`Slide(2, 1, len-1)`).
- **Prefill** (`:1001-1009`): after attention, keep only the last `sliding_window` tokens.

`prefilling` is `(_sliding_window > 0 && values_lengths)` (`:641`). The Metal fast paths
above are disabled when a sliding window is set. (The Gemma2-on-Metal `<pad>` collapse
once blamed on this path was actually the GELU-tanh kernel overflowing to NaN, fixed by
clamping the tanh argument in `src/metal/kernels/kernels_msl.h`.)

## `dot_product_attention` and where the pieces are configured

- Head counts, `d_head`, `queries_scale`, RoPE, sliding window: `attention_layer.cc:120-140`
  (the `AttentionLayer` ctor; `queries_scale` defaults to `1/sqrt(d_head)` but converters
  can override it, e.g. Gemma 2/3 `query_pre_attn_scalar**-0.5`). Q/K/V norms and
  relative-position bias: `MultiHeadAttention` ctor, `attention.cc:451-489`.
- `dot_product_attention` (`attention.cc:202`; non-static and exported through
  `src/layers/attention_utils.h` for the Drama3 layers) tries, in order:
  1. the fork's **Metal fused SDPA** (`metal::sdpa`, q-length ≤ 8, `:227-279`,
     `CT2_NO_METAL_SDPA`);
  2. **`ops::FusedAttention`** (`:285-299`), a real kernel only on `Device::MPS`
     (`src/ops/fused_attention_mps.mm`; CPU/CUDA/Metal return false). For MPS
     cross-attention the queries may arrive in an interleaved `[batch, beam, heads, d]`
     layout (`use_interleaved_beam_layout`, `:646-661`) with a transpose fallback (`:303-330`);
  3. the composed path: score GEMM, optional relative/ALiBi bias, `SoftMax` (`:418`/`:424`),
     value GEMM (`:430-431`). On CUDA fp16/bf16, when attention weights are returned the
     scores stay **FP32 through softmax**, and the score GEMM always accumulates in FP32
     (`:347-359`). Relative-position attention (T5-style buckets) and ALiBi live here too
     but are orthogonal to the RoPE/GQA decode path.
- Output: `combine_heads`, then the output projection. A post-norm layer without tensor
  parallelism goes through `Dense::forward_with_post_layer_norm` (`:1020-1024`), which is
  a fused bias+residual+LayerNorm kernel only on MPS (see `dense-layer-and-quantized-linear.md`).

---

### Relevance to the Metal backend

- **This file explains the op count that the Metal perf story is about.** A generic decode
  step issues: fused-QKV GEMM, Split, split_heads (reshape), GQA `replicate_heads` (Tile), RoPE,
  the KV-cache **`Concat`**, score GEMM, SoftMax, value GEMM, combine_heads, output GEMM:
  a dozen-plus _tiny_ ops at `m = batch`. That's why Metal decode is API-overhead-bound and
  why the per-op floor dominates. The reasoning is in the **`apple-silicon`** skill,
  `dispatch-overlap-and-perf-model.md`.
- The fork's answer is **fewer, bigger ops**: fused SDPA collapses score GEMM → SoftMax →
  value GEMM into one launch; the capacity-strided cache turns the O(T) `Concat` into an
  append; `qkv_post` folds Split/RoPE/GQA/cache-write into one kernel. Each has an env
  switch (`CT2_NO_METAL_SDPA`, `CT2_NO_METAL_KV_CACHE`, `CT2_NO_METAL_QKV_FUSION`) for A/B
  and parity bisection.
- Upstream's `Device::MPS` takes the opposite design. It is a real `DEVICE_CASE` with its
  own primitives and per-op `*_mps.mm` kernels, and keeps the generic `Concat` cache. Its
  attention win is `ops::FusedAttention` (+ interleaved beam layout), not a cache change.
- RoPE has a Metal kernel with its own parity test (`tests/metal_test.cc`, the rotary
  case); the fp16 numeric tolerance for it is a `math-functions-and-numeric-parity.md`
  concern in the `apple-silicon` skill, not a structural one.
