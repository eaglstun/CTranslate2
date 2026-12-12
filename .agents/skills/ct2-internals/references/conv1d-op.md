---
topic_id: "v2:BHPL"
topic_path: "ct2-internals/core-compute"
semantic_id: "JhZSxtgk_GO8eu8yfWAoLBIVqtBD8AAL"
related_ids:
  - "GFKY_JglDuOtUuyw-UgoLPeT7_EH8AAP"
  - "AhJzyp4kLngUKs2SqmMoPLsU6Dj14AAD"
---

# The Conv1D Op

The general 1-D convolution: interface, the backend strategies (im2col+GEMM, DNNL
direct, cuDNN, MPS im2col), its dtype story — including the quantization exclusion and
the two backends that DO run int8 conv — and who uses it. (Two narrower conv ops,
`ConvTranspose1D` and `CausalDepthwiseConv1D`, were added for audio-codec / gated-delta
models — `include/ctranslate2/ops/conv_transpose1d.h:9`, `causal_depthwise_conv1d.h:9` —
and are out of scope here.)

**Sources (read these, all citations below are from real lines):**

- `include/ctranslate2/ops/conv1d.h`, `src/ops/conv1d.cc`
- `src/ops/conv1d_cpu.cc` (two impls: DNNL vs im2col+GEMM), `src/ops/conv1d_gpu.cu`,
  `src/ops/conv1d_cudnn_gpu.cu`, `src/ops/conv1d_mps.mm`,
  `CMakeLists.txt:185,198,282,687-688,893`
- `src/layers/common.cc:565-596` (the layer wrapper), `src/models/model.cc:216-239` (load guard)

---

## 1. Interface

```cpp
// include/ctranslate2/ops/conv1d.h:11-26
Conv1D(dim_t stride = 1, dim_t padding = 0, dim_t dilation = 1, dim_t groups = 1,
       const ActivationType* activation_type = nullptr);
void operator()(input, weight, bias, output, const StorageView* qscale = nullptr);
void operator()(input, weight, output, const StorageView* qscale = nullptr);  // no bias
```

Shapes: input `[batch, in_channels, time]`, weight `[out_channels, in_channels/groups,
kernel]`, output `[batch, out_channels, out_time]` with `out_time = (time + 2*padding -
(dilation*(kernel-1)+1)) / stride + 1` (`src/ops/conv1d.cc:42-49`). The activation is a
ctor option fused into the epilogue, like Gemm's. The private `operator()` resizes the
output, then `DEVICE_AND_FLOAT_DISPATCH` into `compute<D, T>` (`conv1d.cc:74-75`).

## 2. CPU: im2col+GEMM by default, DNNL direct when built with it

`src/ops/conv1d_cpu.cc` is one file with two complete implementations switched by
`#ifdef CT2_WITH_DNNL` (`conv1d_cpu.cc:3,119`):

- **Default (no DNNL): im2col + GEMM.** `im2col_transposed` (`conv1d_cpu.cc:212-240`)
  unrolls windows into `[batch, groups, out_time, in_ch_per_group*kernel]` —
  **transposed** on purpose: the GEMM runs `weight × patches^T` (`Gemm(1.0, 0.0, false,
true)`, `:172`), and since `Quantize` is per-row, the patch rows line up with the
  columns being contracted, making input quantization legal (the design comment,
  `:147-156`). Per `(batch×group)` slice in a `cpu::parallel_for` (`:178-209`): with a
  `qscale`, dynamically quantize the patches, run the **int8 GEMM**, and
  `Dequantize(weight_group_scale, input_scale)` (`:195-204`); without, a plain float GEMM
  (`:206`). Bias+activation via `apply_bias_and_activation(..., axis=-2)` (`:135`).
  Dilation is supported (since #2117): the window uses `effective_kernel_size =
_dilation * (kernel_size - 1) + 1` and taps `k * _dilation + ti` (`:218,231`).
- **DNNL build: direct convolution** (`dnnl::algorithm::convolution_direct`,
  `conv1d_cpu.cc:52-77`) with memory-format reorders and dilation (passed to DNNL as
  `_dilation - 1`, `:39`) — but `qscale` throws `"Quantization is not supported in this
Conv1D implementation"` (`:15-16`).

## 3. CUDA: cuDNN when available, else the same im2col+GEMM

CMake swaps the source file: `WITH_CUDNN` replaces `conv1d_gpu.cu` with
`conv1d_cudnn_gpu.cu` (`CMakeLists.txt:687-688`).

- **cuDNN path** (`src/ops/conv1d_cudnn_gpu.cu`): NCHW descriptors with height 1,
  IMPLICIT(\_PRECOMP)\_GEMM algo (`:59-62`), tensor-op math for fp16 (`:54-56`), workspace
  from the CUDA caching allocator. `qscale` throws (`:14-15`).
- **Plain CUDA path** (`src/ops/conv1d_gpu.cu`): an `im2col_transposed_kernel` (`:12-53`)
  then per-group `primitives<Device::CUDA>::gemm_batch_strided` (`:104-112`) — float
  only; the `qscale` parameter is unnamed/ignored (`:62`) and instantiations are
  float/fp16/bf16 (`:126-128`).

**MPS** (upstream's `Device::MPS`, a real `DEVICE_CASE`) has its own
`Conv1D::compute<Device::MPS, T>` (`src/ops/conv1d_mps.mm:52-195`): an `mps::im2col_conv1d`
kernel (with dilation) then per-group `primitives<Device::MPS>::gemm_batch_strided`;
instantiated for float/fp16/bf16 (`:205-206`).

## 4. Dtype: the quantization exclusion, and the int8-conv backends

The convert-time `_quantize` DOES quantize conv weights (it reshapes the 3D kernel to 2D
for per-out-channel scales, `python/ctranslate2/specs/model_spec.py:230-246`), and
`Conv1DSpec` carries `weight_scale` (`specs/common_spec.py:55-58`). What keeps conv
float at runtime is the **load-time guard** in `Model::set_compute_type`
(`src/models/model.cc:216-239`): for variables whose name contains `conv`, the target
dtype is forced to the _float_ dtype on CUDA, **Metal**, or any DNNL build
(`model.cc:226-233`), because those backends' conv impls reject/ignore `qscale` (§2-3).
MPS is deliberately not in that list. Full pipeline context:
`weight-loading-and-conversion.md` (this guard is what fixed the int8-Whisper load crash,
commit 351b1990).

**Answer to "does any backend run int8 conv?": yes, two** — (1) the CPU im2col+GEMM
path in a build _without_ DNNL (`conv1d_cpu.cc:195-204`): int8 weights with per-group
sliced scales, dynamically quantized inputs, int32 accumulation, fused dequantize; and
(2) MPS, which mirrors that recipe on the GPU — `Quantize` the im2col buffer, int8
`gemm_batch_strided<int8_t, int32_t>`, then per-(batch, group) `Dequantize`
(`conv1d_mps.mm:100-180`; it requires INT8 weights and FLOAT32 per-out-channel scales).
The test `Conv1DGroupNoBiasQuantized` pins this matrix down: skipped on DNNL builds and on
any device other than CPU (or MPS when built with it) (`tests/ops_test.cc:1655-1667`).

## 5. Users — audio models only

The `layers::Conv1D` wrapper (`src/layers/common.cc:565-596`) binds `{scope}/weight`,
optional bias and `weight_scale`, and forwards `_qscale` to the op (`:590-595`); note
`output_type()` returns the **weight's** dtype (`:578-580`). Users:

- **Whisper encoder stem**: `_conv1`/`_conv2` — stride 1 then 2, padding 1, GELU fused
  (`src/layers/whisper.cc:9-12`; members `include/ctranslate2/layers/whisper.h:46-47`).
- **wav2vec2**: feature-extraction conv stack (`include/ctranslate2/layers/wav2vec2.h:29,50`).
- **wav2vec2-BERT**: pointwise/depthwise convs in the conformer blocks
  (`include/ctranslate2/layers/wav2vec2bert.h:43-48,80-83`).
- **Drama3 TTS / Fish-DAC codec**: calls `ops::Conv1D` directly (not the layer wrapper),
  including dilated convs (`src/layers/drama/fish_dac.cc:111`,
  `fish_dac_encoder.cc:47`, `fish_dac_upsample.cc:100,110`).

No text transformer touches Conv1D — it is an audio op.

---

### Relevance to the Metal backend

- Metal has **no conv kernel**; `Device::METAL` falls into the CPU-reference dispatch
  case. The fp32-only CPU reference would reject fp16 inputs, so `conv1d.cc:51-72`
  carries a Metal-specific fp16→fp32 upcast island (run CPU reference, downcast back) —
  this is what made fp16 Whisper work end-to-end (see the Whisper-on-Metal memory).
- The load guard (§4) includes `Device::METAL` precisely because this CPU-reference path
  has `qscale == nullptr` for the float stems — int8 conv weights would otherwise load
  int8 and crash/silently mismatch.
- Graduation options (MPSCNNConvolution vs MPSGraph vs hand-rolled im2col reusing the
  Metal GEMM) are weighed in the `apple-silicon` skill's `mps-convolution-options.md`.
- The im2col+GEMM strategy (§2) is the natural Metal port: it reduces conv to the GEMM
  the backend already owns — including, in principle, the int8 path. Upstream's MPS
  backend took exactly this route (`conv1d_mps.mm`, §3-4), a working reference for it.
