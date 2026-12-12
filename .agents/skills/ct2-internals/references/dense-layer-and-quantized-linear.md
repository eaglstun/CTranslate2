---
topic_id: "v2:BHHN"
topic_path: "ct2-internals/core-compute"
semantic_id: "HlJi7IKFH2MIZlTP4G45rK4xq7Bn8AAD"
related_ids:
  - "KlN6zMhjHzNkdw-PxWQYrKaQqpnnoAAN"
  - "gxL2cgiEDyocIwXM0Ow4DP8QoDs3oAAC"
---
# The Dense Layer & Quantized Linear Orchestration

How `layers::Dense` decides between plain GEMM and the quantize→gemm→dequantize pipeline,
entirely from model state, with zero device- or backend-specific code.

**Sources (read these, all citations below are from real lines):**

- `include/ctranslate2/layers/common.h` (the `Dense` class, `:127-161`)
- `src/layers/common.cc` (`Dense` ctor + `operator()` + `forward_with_post_layer_norm`, `:270-471`)
- `src/cpu/backend.cc` (`prefer_u8s8s32_gemm`), plus the op references this builds on:
  `quantization-scheme-and-ops.md`, `gemm-op-and-dtype-dispatch.md`

---

## 1. Member state — everything is decided at construction, from model variables

The real members (`include/ctranslate2/layers/common.h:143-160`): `_packed_weight`,
`_weight`, `_bias`, `_qscale`, `_qzero`, `_u8_shift_compensation`, the four `_partial_*`
StorageViews, `_output_type`, `_quant_method`, `_quantized_gemm`, and the three
pre-constructed ops `_gemm_op` / `_quantize_op` / `_dequantize_op`.

The ctor (`src/layers/common.cc:270-307`) resolves them all by **looking up model
variables by scope name**:

- `_weight` ← `{scope}/weight_packed` if present (pre-packed CPU weights), else
  `{scope}/weight` (`get_linear_weight`, `common.cc:258-268`).
- `_bias` ← `{scope}/bias` (optional, `:276`).
- `_qscale` ← `{scope}/weight_scale` (optional, `:277`) — the static per-output-row weight
  scales written by the converter (see `quantization-scheme-and-ops.md` §1).
- `_qzero` ← `{scope}/weight_zero` (optional, `:278`) — present only for AWQ models.
- `_u8_shift_compensation` ← `{scope}/weight_compensation`, loaded **only** when
  `weight.device() == CPU && weight.dtype() == INT8 && cpu::prefer_u8s8s32_gemm()`
  (`common.cc:279-283`) — i.e. only for the MKL/DNNL u8s8s32 CPU backends
  (`src/cpu/backend.cc:96-99`); on every signed-int8 backend it stays null.
- **`_quantized_gemm = (_weight.dtype() == INT16 || INT8)`** (`common.cc:290`) — the
  single bit that selects the pipeline. It's a _dtype_ test on the loaded weight; nothing
  about devices.

The three ops are configured once, consistently with that bit:

- `_gemm_op` (`common.cc:291-297`): `alpha=1, beta=0, trans_a=false, trans_b=true`
  (weights are stored `[output_dim, input_dim]`), and — key detail — the activation is
  passed **only when not quantized**: `_quantized_gemm ? nullptr : activation_type`.
- `_quantize_op` (`common.cc:298-302`): int16 scale type from
  `model.use_global_int16_scale()`; `shift_to_uint8 = bool(_u8_shift_compensation)` (the
  u8 shift exists iff the compensation term does); `round_before_cast` from
  `model.round_before_cast_in_quantization()`.
- `_dequantize_op` (`common.cc:303`): gets the activation type — in the quantized
  pipeline the activation (and bias) are fused into the dequantize epilogue, since an
  int32 accumulator can't take a float bias.

## 2. `operator()` — the decision tree

`Dense::operator()` (`src/layers/common.cc:343-452`):

1. **Partial-weight overrides** (`:345-350`): each of weight/bias/qscale/compensation is
   swapped for its `_partial_*` counterpart when non-empty. The partials are filled by
   `select_weights` (`common.cc:317-341`), which `Gather`s a row subset of the weight,
   bias, compensation, and (non-scalar) qscale — used for restricted target vocabularies.
   Because the qscale is per-output-row, selecting rows of the weight just selects the
   same rows of the scale (`:333-334`) — the quantization scheme survives slicing.
2. Tensor-parallel bookkeeping (`:352-356`, plus the `affected_by_tp` gather/slide block
   `:374-396`): orthogonal to quantization, skipped here.
3. **The three-way branch**:

```cpp
// src/layers/common.cc:357-451 (condensed)
if (_quantized_gemm) {
  if (!affected_by_tp && qscale && _output_type == input.dtype()
      && _gemm_op.try_weight_only_int8(input, *weight, *qscale, output,
                                       _activation_type, bias, residual))
    return;                                                        // :360-370, MPS only
  StorageView qinput(_weight.dtype(), device);        // int8 activations
  StorageView qinput_scale(_qscale->dtype(), device); // per-row dynamic scales
  _quantize_op(input, qinput, qinput_scale);                       // :398
  StorageView qoutput(DataType::INT32, device);       // int32 accumulator
  _gemm_op(qinput, *weight, qoutput, compensation);                // :402
  _dequantize_op(qoutput, qinput_scale, *qscale,
                 /*trans_a=*/false, /*trans_b=*/true,
                 output, bias);                                    // :403-409
  if (residual) ops::Add()(*residual, output, output);             // :410-411
} else if (_qzero && _qscale) {
  // AWQ (asymmetric, packed int4) — a DIFFERENT scheme: GemmAwq / GemvAwq /
  // DequantizeAwq, switched on model.quant_method()                  :412-448
} else {
  _gemm_op(input, *weight, output, nullptr, bias, residual);       // :450
}
```

- **Quantized path** (`:357-411`): the pipeline diagram in
  `quantization-scheme-and-ops.md` §4, with one exception. `Gemm::try_weight_only_int8`
  (`src/ops/gemm.cc`) gets first refusal. On `Device::MPS` (`gemm_mps.mm`, fp16 only) it multiplies
  fp16 activations by the int8 weight + scale directly, so there is no activation
  quantization; CPU/CUDA/Metal return false and fall through. Bias + activation ride the `_dequantize_op` call
  (its gemm-output overload); `compensation` is forwarded into Gemm and is null everywhere
  except the MKL/DNNL CPU case.
- **Plain path** (`:449-451`): one Gemm call; bias, activation (ctor) and residual are
  fused into Gemm's own `apply_bias_and_activation` epilogue (`src/ops/gemm.cc:224`).

**`forward_with_post_layer_norm`** (`common.cc:454-471`) is the post-norm entry point used
by attention and FFN output projections (non-TP). If the norm supports it
(`LayerNorm::supports_fused_bias_residual`, which is true only on `Device::MPS`) and the layer is a
plain float Dense with a bias and no activation, it runs a bias-less GEMM and then one fused
bias+residual+LayerNorm kernel. Otherwise it is exactly `operator()(…, &residual)` followed
by the norm.
- The temporaries are local `StorageView`s constructed with the right dtype/device and
  sized by the ops themselves — the caching allocator absorbs the churn (see
  `storageview.md`).

## 3. Device/dtype agnosticism — verified, not asserted

Nothing in `Dense` mentions a device beyond `input.device()` for temporaries (`:358`).
Quantize/Gemm/Dequantize each do their own device+dtype dispatch (and their own targeted
GPU routing) below this layer. The evidence that the layering works: the entire int8-Metal
project (branch `fable/int8-metal`, 8 commits from base `cf7ad783` through native int8
GPU GEMM/GEMV, downstream validation, etc.) shipped with

```text
git diff cf7ad783..HEAD -- src/layers/common.cc   # → empty (verified 2026-06-11)
```

**zero changes to this file.** All Metal int8 work landed in `src/ops/{quantize,dequantize,gemm}.cc`
routing and `src/metal/`. (The Metal code that _is_ in `common.cc`,
`LayerNorm::add_norm` (`:503-543`), is earlier op-fusion work, not quantization plumbing.)
That claim is about the int8-Metal branch. Upstream later did touch `common.cc`: the MPS
merge (#2077) added the `try_weight_only_int8` hook and `forward_with_post_layer_norm`,
both device-dispatched below the layer, and #2185 rewrote the TP input gather.

## 4. The other wrappers in this file (one-liners)

- **`Embeddings`** shares the _simple_ dequantize plumbing: for int8/int16 embedding
  tables it Gathers the quantized rows (and, for non-scalar scales, the matching scale
  rows) and runs `ops::Dequantize()` (`common.cc:71-84`). No Quantize, no GEMM.
- **`Conv1D`** just forwards its `{scope}/weight_scale` pointer into the Conv1D op
  (`common.cc:575`, `Conv1D::operator()` `:590-595`); the op handles dequantization internally.
- **`LayerNorm`** has no quantization plumbing.

---

### Relevance to the Metal backend

- This file is the **proof of the layering**: int8 on Metal required no `Dense` changes —
  the per-op targeted routing (`quantize.cc` / `gemm.cc` / `dequantize.cc`) slid in under
  an unchanged orchestrator (§3 above).
- `_u8_shift_compensation` is constructed null on Metal (the `device() == Device::CPU`
  test at `common.cc:279-283`), so the quantized path naturally calls the GPU GEMM with
  `compensation == nullptr` — matching the Metal route's `!a_shift_compensation` guard
  (`src/ops/gemm.cc:187`).
- The fused dequantize epilogue Dense relies on (scales+bias+activation in one call,
  `common.cc:403-409`) maps to a single MSL kernel launch
  (`metal::dequantize_gemm_output_s8`) — one of the wins that made int8 decode beat fp16;
  see the `apple-silicon` skill and `METAL_BENCHMARKS.md`.
