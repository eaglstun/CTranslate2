---
topic_id: "v2:BLFL"
topic_path: "ct2-internals/weight-loading"
semantic_id: "D0ogdJqFbwC0IuXFREhsoKeb7ThPwAAI"
related_ids:
  - "LBI8Vo7kKmCwA6XE725EqO-ZrDhH4AAM"
  - "HlJi7IKFH2MIZlTP4G45rK4xq7Bn8AAD"
---
# Weight loading & conversion

The model-load weight pipeline in `src/models/model.cc`: binary read → variable index →
per-variable dtype conversion (quantize / dequantize / cast) → device placement. The
compute-type decision feeding this is `compute-type-resolution.md`; the on-disk bytes are
`model-binary-format.md`.

**Sources (all citations from real lines):**

- `src/models/model.cc` (`Model::load`, `set_compute_type`, `ensure_dtype`)
- `include/ctranslate2/models/model.h` (the virtual hooks — incl. `load_variable`/`prepare_weights` — and `_variable_index`)
- `src/ops/conv1d.cc`, `src/storage_view.cc` (the conv-guard failure path)
- commit `351b1990` + `METAL_BACKEND.md` (downstream-validation section, the bug story)

---

## 1. The load pipeline (`Model::load`, `model.cc:574-819`)

Ordered steps, all on the **CPU** until the device move near the end:

1. Read header: binary version, spec name, spec revision (`model.cc:606-617`);
   `create_model(spec)` instantiates the right `Model` subclass (`model.cc:619`);
   `check_version` enforces backward-only compatibility (`model.cc:471-483`).
2. Parse `config.json` if present (`model.cc:627-631`); `quantization_type` in the config
   selects `QUANTIZATION_TYPE` (CT2 vs AWQ, `model.cc:648-649`).
3. **Variable loop** (`model.cc:651-779`): for each of `num_variables`, read name, rank,
   dims, dtype, byte count; **validate before allocating** — shape-product overflow and
   `num_bytes` vs. the bytes actually left in the stream, found by `tellg`/`seekg(end)`
   (`model.cc:670-692`, #2091) — then hand the payload to the virtual
   `load_variable(reader, name, shape, dtype, num_bytes, stream)` (`model.cc:694-695`).
   The default (`Model::load_variable`, `model.cc:182-187`) `consume`s the raw bytes into
   a fresh `StorageView`; `Drama3Model` overrides it to serve its int8 expert weights
   from an mmap-backed checkpoint store (`src/models/drama3.cc:91-101`). (Tensor-parallel
   builds split/concat the variable across ranks here, `model.cc:696-776`.) Each ends in
   `register_variable(name, variable)` (`model.cc:778`).
4. **Dtype conversion**: `set_compute_type(compute_type, device, device_index)`
   (`model.cc:781-795`) — for CT2-quantized models; AWQ models instead pin `FLOAT16` with
   `update_weight=false`.
5. **Device placement**: `set_device(device, device_index)` (`model.cc:797-798`).
6. Register **aliases** (binary version ≥ 3, `model.cc:800-811`) — including auto-aliasing
   `{alias}_scale` / `{alias}_zero` to the target's scale/zero.
7. Finalize: `process_linear_weights()` + the model's `initialize(model_reader)` hook
   under a `ScopedDeviceSetter` (`model.cc:813-818`).

## 2. The variable index and its hooks

Variables live in `_variable_index`, a name → `shared_ptr<StorageView>` map
(`model.h:198`). `register_variable` emplaces (`model.cc:286-288`);
`register_variable_alias` inserts a second name pointing at the **same** `shared_ptr`
(`model.cc:290-295`) — aliases cost no memory. These are `virtual` (`model.h:166-168`)
precisely so a model subclass can remap names when a newer spec revision renamed a weight.
Two newer virtual hooks sit beside them: `load_variable` (custom checkpoint storage,
`model.h:176-178`) and `prepare_weights` (model-specific weight normalization before the
generic dtype pass, `model.h:181`, called first thing in `set_compute_type`,
`model.cc:193`).

## 3. Per-variable conversion (`set_compute_type`, `model.cc:189-246`)

`compute_type_to_data_type(effective)` yields `(weight_dtype, float_dtype)`
(`model.cc:204-207`), then one pass over the index:

- `is_quantizable(name)` — name ends with `"weight"` (`model.cc:301-303`) → convert to
  `weight_dtype` via `ensure_dtype` (with the conv exception, §5).
- else `is_convertible` (not a scalar, name lacks `"_scale"`, `model.cc:313-315`) and
  float → cast to `float_dtype` (`model.cc:241-244`). Scales and int attributes pass
  through untouched.

## 4. `ensure_dtype` — quantize / dequantize / cast (`model.cc:317-382`)

The scale variable is paired by naming convention: `{name}_scale` (`model.cc:320`). A
non-float stored weight **must** have one (int16 models without it get the legacy global
scale, `model.cc:325-329`; otherwise throw, `model.cc:331`). If the dtype already matches
the target, return immediately (`model.cc:336-337`). Otherwise four paths:

- **float → float**: plain `variable.to(target_dtype)` (`model.cc:346-348`).
- **int8/int16 → float**: `Dequantize` with the saved scale, then drop the now-useless
  scale variable (`model.cc:349-358`).
- **float → int8/int16**: `Quantize` (same logic as `model_spec.py`'s converter-side
  quantization; `round_before_cast` keyed to binary version ≥ 5, `model.cc:339-342`,
  `model.h:87-89`), then `register_variable` the new `{name}_scale` (`model.cc:361-369`).
- **int → int**: dequantize to float32, requantize, swap the scale (`model.cc:371-379`).

## 5. The conv-weight guard (the centerpiece gotcha)

Conv weights are 3D `(out, in, kernel)`. Inside the quantizable branch
(`model.cc:218-240`) they are temporarily reshaped to 2D for scale handling, and — the
guard — **forced to stay float on devices without quantized convolution**:

```cpp
// model.cc:226-233
// For CUDA, Metal, and DNNL backend, quantized convolution is not supported. Hence, convert to float_dtype.
if (device == Device::CUDA
  || device == Device::METAL
#ifdef CT2_WITH_DNNL
  || true
#endif
  ) {
  variable_weight_dtype = float_dtype;
}
```

So on those devices a conv weight's target is `float_dtype`, not `weight_dtype`: an
int8-saved conv weight takes `ensure_dtype`'s **dequantize** path back to float at load,
while every linear weight stays/becomes int8.

The guard has **no `Device::MPS` case**. Upstream's MPS backend sidesteps it in compute-type
resolution instead: a generic `int8` request on MPS resolves to `FLOAT16`
(`resolve_compute_type`, `types.cc:244-251`), so saved int8 weights, conv included, are
dequantized once at load. `Model::load` logs the downgrade (`model.cc:928-936`).

**The bug this branch fixed** (commit `351b1990`, found by the downstream harness — see
`METAL_BACKEND.md` "downstream validation"): once `mayiuse_int8` returned true for Metal,
int8 compute types resolved there, but the guard only listed CUDA/DNNL. An int8-converted
Whisper model's conv weights therefore matched the target dtype and `ensure_dtype`
early-returned (`model.cc:336-337`) — conv weights stayed **int8 with no dequantization**.
Conv1D on Metal runs via the CPU reference with an upcast that calls
`weight.to_float32()` (`conv1d.cc:59-61`), and `StorageView::to(DataType)` implements only
float↔float pairings, so Whisper died at first use with `Conversion from int8 to float32
is not yet implemented` (`storage_view.cc:121-123`). The fix is one line: add
`|| device == Device::METAL` to the guard.

**Why model.cc is the right layer**: load time is the only point where the saved
`{name}_scale` still exists alongside the weight, so the dequantize is a one-time, exact
inversion of the converter's quantization. Patching it downstream (in `Conv1D`) would mean
re-dequantizing a weight on every call for an op that has no quantized kernel anyway — and
the CUDA/DNNL precedent already lives here.

## 6. Device placement and finalize

- `set_device` → `move_variables` (`model.cc:105-127`): each non-scalar variable is
  replaced by `variable.to(device)` (`move_variables_to_device`, `model.cc:96-103` —
  scalars stay on CPU), then `synchronize_device` waits for asynchronous deallocations
  (`model.cc:126`). The same synchronize-on-teardown happens in `~Model`
  (`model.cc:165-170`).
- `process_linear_weights` (`model.cc:401-438`) is CPU-only (`model.cc:403-404`): it
  precomputes the u8s8s32 **compensation** term for int8 weights when the GEMM backend
  prefers unsigned input (`model.cc:421-428`, `cpu::prefer_u8s8s32_gemm`,
  `backend.cc:96-99`) and optionally **packs** 2D linear weights for MKL
  (`model.cc:430-436`).

### Relevance to the Metal backend

- The guard's Metal trigger is this branch's int8 work: advertising int8 in
  `mayiuse_int8` (Metal case `types.cc:175-180`) silently changed what model loading does to conv
  weights — capability flags and the load-time conversion table must move together.
- Conv1D on Metal is a CPU-reference op over unified memory (`METAL_BACKEND.md` "what runs
  where"), so "Metal lacks quantized conv" really means "the float32 CPU reference is the
  only conv there".
- The whole load pipeline (host-side `consume` into buffers, `ensure_dtype`, packing
  checks) needed **zero** Metal changes besides the guard: `variable.to(device)` lands the
  bytes in a real `MTLBuffer` via the Metal allocator, and unified memory keeps every
  CPU-side pointer valid. See the `apple-silicon` skill (`storage-and-synchronization.md`)
  for the buffer/storage-mode side.
