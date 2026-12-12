---
topic_id: "v2:BEDF"
topic_path: "ct2-internals/attention-masks"
semantic_id: "JBom_h3FqjiZH23H3UgtrL82sp1HQAAG"
related_ids:
  - "ABvHYhhCoiOTO20ntGAN7D4er1n_cAAB"
  - "BhKCyZ-lDGAdE9-vPWAp7bGi5L2DAAAL"
---
# SoftMax & Masking

The SoftMax/LogSoftMax op: last-dim semantics, the optional lengths mask (how padding is
excluded), in-place forms, and where attention folds in the 1/√d scale (spoiler: into the
QK^T MatMul alpha, **not** into SoftMax).

**Sources (read these, all citations below are from real lines):**

- `include/ctranslate2/ops/softmax.h` — interface (also the 4-file-pattern exemplar in
  `dispatch-and-op-implementation.md`; dispatch mechanics are owned there, not re-explained here)
- `src/ops/softmax.cc` — checks + dispatch
- `src/ops/softmax_cpu.cc`, `src/cpu/kernels.cc` — the CPU kernel
- `src/layers/attention.cc`, `src/layers/attention_layer.cc` — the main caller
- `src/decoding.cc`, `src/models/language_model.cc` — LogSoftMax callers

---

## 1. Op semantics

`SoftMax(bool log = false)` (`include/ctranslate2/ops/softmax.h:8-23`); `LogSoftMax` is just `SoftMax(/*log=*/true)`
(`ops/softmax.h:26-29`, `softmax.cc:12-14`).

- **Always over the last dimension.** `depth = x.dim(-1)`; every other dimension is collapsed
  into `batch_size = x.size() / depth` (`softmax.cc:36`, `softmax_cpu.cc:12-13`). There is no
  axis parameter — callers arrange the reduction dim last.
- **Four overloads** (`ops/softmax.h:12-16`): in-place `(StorageView& x)` (calls itself with
  `output = x`, `softmax.cc:20-22`), out-of-place `(x, y)`, and two masked forms taking
  `lengths` by reference or nullable pointer. In-place is the common decoding form
  (`ops::LogSoftMax()(logits)`).
- **dtype**: generic dispatch is `DEVICE_AND_FLOAT_DISPATCH` (`softmax.cc:65`) — float only on
  CPU (`softmax_cpu.cc:29` instantiates just `float`); fp16/bf16 are accepted only for CUDA and
  MPS (`src/dispatch.h:29,34`), or via the Metal targeted route. MPS instantiates
  float/fp16/bf16 with the same lengths contract (`SoftMax::compute<Device::MPS, T>`,
  `src/ops/softmax_mps.cc:60-82`).
- **CUDA kernel row offsets are 64-bit** (#2205): `input/output += static_cast<size_t>(row) *
  classes` (`src/ops/softmax_gpu.cu:207-208`; same fix in `alibi_add_gpu.cu:21-22`), so tensors
  past 2^32 elements no longer wrap. Regression tests `SoftMaxCUDARowOffsetPast32Bits` /
  `AlibiAddCUDARowOffsetPast32Bits` (`tests/ops_test.cc:3804,3823`) skip by default (memory).

## 2. The lengths mask

The mask is **not** an additive -inf matrix. It is an `int32` tensor with **one valid-length
per softmax row**: `lengths->size()` must equal the collapsed `batch_size`
(`softmax.cc:41-48`, throws otherwise). In the CPU kernel (`src/cpu/kernels.cc:403-459`):

- the row's reduction size becomes `size = lengths[i]` (`kernels.cc:418-419`),
- positions `j >= size` are **directly written as 0** in the output (`kernels.cc:421-424`) —
  padding gets exactly zero probability, not exp(-inf),
- a row with `size == 0` is skipped entirely (all zeros, `kernels.cc:426-428`).

Where lengths come from: `AttentionLayer::prepare_length_mask`
(`src/layers/attention_layer.cc:152-174`) expands per-batch sequence lengths to a
`{batch, num_heads, num_queries}` int32 tensor (one entry per attention row;
`mask_future` makes it causal by capping each query's length, and decode adds the step offset —
`src/layers/transformer.cc:718-727`). That tensor is the `values_lengths` handed to
`ops::SoftMax()(scores, values_lengths, attn)` in `dot_product_attention`
(`src/layers/attention.cc:418,424`).

## 3. The numerical pattern (max-subtract)

`kernels.cc:431-456`: compute `x_max = reduce_max(x, size)`, then `exp(x - x_max)`
vectorized. Plain softmax then divides by `exp_sum` (one multiply by `1/exp_sum`,
`kernels.cc:452-456`). The log path never materializes the exponentials: it map-reduces the
exp-sum and writes `y = x - x_max - log(exp_sum)` in one `add` pass (`kernels.cc:441-451`).
Rows are parallelized with `parallel_for` over `batch_size` (`kernels.cc:411`).

## 4. Who calls it, and where the 1/√d scale lives

- **Attention** (`dot_product_attention`, `attention.cc:202-440`): the query scale is folded
  into the **QK^T MatMul as alpha**, not pre-multiplied onto Q and not a SoftMax parameter:
  `const ops::MatMul keys_matmul(false, /*trans_b=*/true, queries_scale)` (`attention.cc:360`;
  same in the merged path at `attention.cc:1202-1203`). `queries_scale` defaults to
  `1/sqrt(d_head)` but is a loadable model attribute `{scope}/queries_scale`
  (`attention_layer.cc:131-133`) — Gemma2/3 converters set it to
  `query_pre_attn_scalar ** -0.5` per layer (#2164). ALiBi biases are added scaled by the same
  factor (`alibi->apply(scores, queries_scale)`, `attention.cc:413-414`). SoftMax itself is
  scale-free.
- **CUDA score precision**: QK^T accumulates in fp32 (`UseTrueFp16GemmInScope(false)`,
  `attention.cc:358`, #2131), and when attention weights are requested on CUDA fp16/bf16 the
  scores stay fp32 through SoftMax and are cast back afterwards (`fp32_scores`,
  `attention.cc:350-353,419-428`, #2143).
- **Decoding**: `ops::LogSoftMax()(logits)` in-place to get log-probs for sampling/scoring
  (`src/decoding.cc:560`, `:894`; beam search per-beam at `:320`). On MPS the beam-search step
  may skip it: `BestSampler::try_beam_search_topk` fuses log-softmax + beam scores + TopK
  (`decoding.cc:536-546`; see `sampling-and-topk.md`).
- **Generator API**: normalized logits for callers (`src/models/language_model.cc:102`).
- `TopPMask` (nucleus sampling) embeds its own softmax-like normalization separately
  (`src/ops/topp_mask.cc`) — not this op.

### Relevance to the Metal backend

- SoftMax is a graduated Metal op: fp32 + fp16 route to `metal::softmax` before generic
  dispatch (`softmax.cc:50-63`), including the lengths mask (passed as the raw `int32*`).
  Kernels: `ct2_softmax_float` / `ct2_softmax_half` (`src/metal/kernels/kernels_msl.h:56,121`).
- The masked-row contract (zeros written for `j >= len`, zero-length rows skipped) must hold
  bit-for-bit on the GPU — parity is checked by `tests/ops_test.cc` parameterized over
  `Device::METAL` plus `tests/metal_test.cc`.
- The fp16 path matters because `DEVICE_AND_FLOAT_DISPATCH` would otherwise _reject_ fp16 on
  a non-CUDA/non-MPS device (`METAL_DEVICE_CASE` binds to CPU) — the targeted route is what makes fp16 softmax legal on Metal.
- This file is the op walked through in `dispatch-and-op-implementation.md`; read that for the
  dispatch macros, and the apple-silicon `op-graduation-playbook.md` for the GPU-side recipe.
