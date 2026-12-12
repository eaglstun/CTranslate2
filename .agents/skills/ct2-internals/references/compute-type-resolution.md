---
topic_id: "v2:BOGF"
topic_path: "ct2-internals"
semantic_id: "LBI8Vo7kKmCwA6XE725EqO-ZrDhH4AAM"
related_ids:
  - "D0ogdJqFbwC0IuXFREhsoKeb7ThPwAAI"
  - "MFJ81pYkIno2A422XighHA-Z6Qjn4AAN"
---
# Compute-type resolution

How a requested compute type (`"auto"`, `"int8"`, `"int8_float16"`, `"float16"`, …) becomes
the effective per-weight dtypes a loaded model actually uses.

**Sources (all citations from real lines):**

- `include/ctranslate2/types.h` (the `ComputeType` / `DataType` enums)
- `src/types.cc` (`resolve_compute_type`, the `mayiuse_*` capability queries, conversions)
- `include/ctranslate2/models/model.h` / `src/models/model.cc` (the three per-model types)
- `src/cpu/backend.cc` (`has_gemm_backend` — what backs the CPU capability answer)
- `python/cpp/module.cc`, `python/cpp/utils.h` (the Python surface)

---

## 1. Three compute types per model

Every loaded model tracks three (`model.h:71-81`, set in `Model::set_compute_type`,
`model.cc:189-202`):

- **saved** — inferred from the dtypes of the serialized weights (`infer_compute_type`,
  `model.cc:384-399`, via `data_type_to_compute_type`, `types.cc:398-419`). Since the MPS
  merge, `set_compute_type` first calls the virtual `prepare_weights` hook (`model.cc:193`,
  `model.h`), so a model class can normalize its storage before the saved type is inferred.
- **requested** — what the user asked for (`ComputeType::DEFAULT` if nothing).
- **effective** — `resolve_compute_type(requested, saved, device, device_index)`
  (`model.cc:194-198`). This is the one that drives weight conversion.

The `ComputeType` enum (`types.h:28-39`) has two pseudo-values besides the concrete types:
`DEFAULT` ("keep what the model was saved with, fall back if unsupported") and `AUTO`
("pick the fastest supported type for this device"). String names map through
`str_to_compute_type` / `compute_type_to_str` (`types.cc:47-69`, `71-95`).

## 2. Device capability queries (`mayiuse_*`)

`resolve_compute_type` starts by asking four questions (`types.cc:205-208`):

- `mayiuse_bfloat16` (`types.cc:97-120`): CUDA compute capability ≥ 8 (or
  `CT2_CUDA_ALLOW_BF16`); `Device::MPS` → `mps::has_mps()` (`:108-116`). Not Metal.
- `mayiuse_float16` (`types.cc:122-153`): CUDA fp16 tensor cores (or
  `CT2_CUDA_ALLOW_FP16`); the fork's `Device::METAL` returns true under `CT2_WITH_METAL`
  (`:133-140`); `Device::MPS` → `mps::has_mps()` (`:141-149`).
- `mayiuse_int16` (`types.cc:155-162`): CPU only, via `cpu::has_gemm_backend(INT16)`.
- `mayiuse_int8` (`types.cc:164-193`): CUDA: `cuda::gpu_supports_int8`; CPU:
  `cpu::has_gemm_backend(INT8)`; Metal: true under `CT2_WITH_METAL` (`:175-181`, added by
  the int8-on-Metal branch); MPS: `mps::has_mps()` (`:182-189`).

On CPU the real answer is "is there a GEMM backend compiled in that can do this type":
`cpu::has_gemm_backend` (`backend.cc:92-94`) checks `get_gemm_backend`, which walks the
compiled backends in priority order (MKL → DNNL → Accelerate → OpenBLAS → Ruy,
`backend.cc:50-90`). So e.g. an Accelerate-only build has **no** int8 CPU GEMM unless Ruy
is also enabled.

## 3. The resolution logic (`resolve_compute_type`, `types.cc:200-375`)

A switch on the requested type; each case either returns a supported type, throws
`unsupported_compute_type` (`types.cc:195-198`) when `enable_fallback` is false, or walks
a fallback chain. Two Apple devices appear here and are **not** treated alike: the fork's
`Device::METAL` only special-cases `AUTO`; upstream's `Device::MPS` (a real `DEVICE_CASE`
with its own primitives and per-op `*_mps.mm` kernels) is steered toward FP16 because its
INT8 path is a memory saver, not a speed win.

| requested              | resolution                                                                                                                                                                                                                                                   |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `FLOAT32`              | always itself (`types.cc:212-214`)                                                                                                                                                                                                                           |
| `FLOAT16` / `BFLOAT16` | itself if supported; else throw, or `FLOAT32` under fallback (`types.cc:216-230`)                                                                                                                                                                            |
| `INT16`                | itself; else `INT8_FLOAT32` (CPU) / `FLOAT16` (CUDA or MPS) / `FLOAT32` (`types.cc:232-242`)                                                                                                                                                                 |
| `INT8`                 | **MPS: returns `FLOAT16` outright** (`types.cc:245-252`). Elsewhere: expands to `INT8_FLOAT32/16/BF16` from the **saved model's** float dtype (`:262-273`), re-resolves with fallback, then **throws if the resolved weight type is not int8** (`:282-285`) |
| `INT8_FLOAT32`         | itself; else `INT16` (CPU) / `FLOAT16` (CUDA or MPS) / `FLOAT32` (`types.cc:289-299`)                                                                                                                                                                        |
| `INT8_FLOAT16`         | **MPS: `FLOAT16`** (`types.cc:302-305`). Else itself; else `INT8_FLOAT32` → `FLOAT16` → `INT16` → `FLOAT32` (`:306-316`)                                                                                                                                     |
| `INT8_BFLOAT16`        | itself; else `INT8_FLOAT32` → `BFLOAT16` → `FLOAT32` (`types.cc:319-329`)                                                                                                                                                                                    |
| `AUTO`                 | Metal: `FLOAT32` (`types.cc:332-337`). MPS: `FLOAT16` → `INT8_FLOAT32` (`:341-346`). CUDA: `INT8_FLOAT16` → `INT8_FLOAT32` → `FLOAT16` (`:347-354`). CPU: `INT8_FLOAT32` → `INT16` (`:355-360`). Anything else: `FLOAT32` (`:361`)                       |
| `DEFAULT`              | recurse with the **saved** type and `enable_fallback=true` (`types.cc:364-372`): any model loads anywhere, silently upgraded/downgraded as needed                                                                                                           |

So the "plain `"int8"` never silently un-quantizes" rule holds everywhere **except MPS**,
where both `int8` and `int8_float16` deliberately resolve to `float16` (saved int8 weights
are dequantized once at load). The second MPS branch inside the `INT8` case (`:260-261`) is
unreachable because of the early return. `int8_float32` and `int8_bfloat16` still resolve to
real int8 on MPS. `ModelLoader::load` warns when this happens (`model.cc:928-935`), and
always warns that MPS is experimental (`:918-920`).

When `DEFAULT` resolution had to change the type, `ModelLoader::load` logs a warning
("the model weights have been automatically converted…", `model.cc:939-947`). The chosen
type is also logged at every load ("Selected compute type", `model.cc:915-916`).

## 4. From compute type to per-weight dtypes

`compute_type_to_data_type` (`types.cc:377-396`) maps the effective type to a
**(weight_dtype, float_dtype)** pair — e.g. `INT8_FLOAT16 → (INT8, FLOAT16)`. In
`Model::set_compute_type` (`model.cc:204-247`):

- quantizable variables (names ending in `"weight"`, `is_quantizable`,
  `model.cc:301-303`) are converted to `weight_dtype`;
- other convertible float variables (biases, norms — not scalars, not `_scale`,
  `is_convertible`, `model.cc:313-315`) are cast to `float_dtype`.

The actual quantize/dequantize/cast mechanics are in
`weight-loading-and-conversion.md` (`ensure_dtype`), including the conv-weight guard that
keeps conv weights at `float_dtype` on devices without quantized convolution.

`get_preferred_size_multiple` (`types.cc:425-451`) is the other consumer of the effective
type: it returns the vocab-padding multiple (8/16 on CUDA tensor cores, 8 for fp16/bf16 on
MPS (`:438-444`), else 1).

## 5. The Python surface

- `ctranslate2.Generator(path, device=..., compute_type=...)` (same for `Translator`,
  `Encoder`, `Whisper`): the `compute_type` argument is a string **or** a per-device dict,
  resolved by `ComputeTypeResolver` (`python/cpp/utils.h:28-49`) into
  `str_to_compute_type`, then stored on `ModelLoader.compute_type`
  (`python/cpp/replica_pool.h:59`; loader fields at `model.h:225-231`).
- `ctranslate2.get_supported_compute_types(device, device_index)` is built directly from
  the four `mayiuse_*` queries (`python/cpp/module.cc:13-45`): `float32` always, plus
  `int8`/`int8_float32` when int8 is supported, plus `int8_float16`/`int8_bfloat16` when
  the half types are also supported. On MPS this advertises `int8_float16` even though
  requesting it resolves to `float16` (§3).
- The resolved choice is observable as `generator.compute_type`, which returns
  `effective_compute_type()` as a string (`python/cpp/replica_pool.h:85-87`).

### Relevance to the Metal backend

- This branch made `mayiuse_int8` and `mayiuse_float16` return true for `Device::METAL`
  (`types.cc:175-181`, `133-140`), so `get_supported_compute_types("metal")` now reports
  the int8 family and explicit `compute_type="int8*"` requests resolve instead of falling
  back. (The in-code comment at `types.cc:177-179` describing a "cast shim" predates the
  Phase 2 native int8 GEMM/GEMV kernels.)
- `AUTO` on Metal deliberately resolves to `FLOAT32` (`types.cc:332-337`): int8 must be an
  explicit opt-in there, so pre-existing "auto" users see no behavior change.
- Resolving an int8 type makes load-time quantization apply to **all** `"weight"`
  variables — including conv weights, which Metal cannot run quantized; the guard that
  exempts them is in `weight-loading-and-conversion.md`.
- Backend-side detail (which int8 kernels exist, the ALU ceiling, perf) is the
  `apple-silicon` skill.
