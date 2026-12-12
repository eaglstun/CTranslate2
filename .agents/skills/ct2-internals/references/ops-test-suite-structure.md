---
topic_id: "v2:BPII"
topic_path: "ct2-internals/parallelism-config"
semantic_id: "pxJ4W47NDmi2J0lq-1NY7PWV6ollgAAM"
related_ids:
  - "LBI8Vo7kKmCwA6XE725EqO-ZrDhH4AAM"
  - "AhJzyp4kLngUKs2SqmMoPLsU6Dj14AAD"
---
# The C++ Test Suite — Structure & Device Parameterization

How `tests/` is organized, how one test body runs on CPU/CUDA/METAL, and the tolerance
conventions — the oracle that any backend or quantization change lives and dies by.

**Sources (read these, all citations below are from real lines):**

- `tests/test_utils.h` / `tests/test_utils.cc` / `tests/test.cc`
- `tests/ops_test.cc` (the device-parameterized op suite + instantiations at the bottom)
- `tests/layers_test.cc`, `tests/model_test.cc`, `tests/translator_test.cc`
- `tests/CMakeLists.txt`

---

## 1. One binary, suite per layer

`ctranslate2_test` is a single Google Test binary built from all the suites
(`tests/CMakeLists.txt:7-38`): `ops_test.cc` (ops), `primitives_test.cc`,
`storage_view_test.cc`, `layers_test.cc`, `attention_test.cc`, `batching_test.cc`,
`decoding_test.cc`, `devices_test.cc`, `model_test.cc`, `translator_test.cc` (end-to-end),
`conv1d_dilation_test.cc`, model-family suites added upstream (`gated_delta_layer_test.cc`,
`moe_layer_test.cc`, the `drama*`/`fish_dac*` Drama3-TTS suites), plus `metal_test.cc`
(always compiled into the binary; its body is `#ifdef CT2_WITH_METAL`). There is no separate
MPS test file: MPS-specific tests live in `#ifdef CT2_WITH_MPS` blocks inside
`ops_test.cc:1755-2727` and `layers_test.cc:357-388`.
Run it with the data directory as argv[1] — `main` stores it in `g_data_dir` and throws
without it (`tests/test.cc:7-13`):

```bash
./tests/ctranslate2_test ../tests/data
```

`metal_test.cc` is the Metal-specific suite (allocator, kernels, e2e decode parity,
`DISABLED_Benchmark*` micro-benchmarks, e.g. `DISABLED_BenchmarkSdpaSplit` /
`DISABLED_BenchmarkGemm` at `metal_test.cc:1503,1606`) — covered by the
`apple-silicon` skill; everything below is the device-agnostic machinery.

## 2. Device parameterization — value-parameterized suites, not typed tests

Two fixture classes in `ops_test.cc` carry almost the whole op suite:

```cpp
// tests/ops_test.cc:138-142
class OpDeviceTest : public ::testing::TestWithParam<Device> {};
class OpDeviceFPTest : public ::testing::TestWithParam<FloatType> {};
```

`FloatType` is NOT a gtest typed-test — it's a plain struct bundling device + dtype +
**tolerance** (`tests/test_utils.h:73-77`: `Device device; DataType dtype; float error;`),
named in test output by dtype via `fp_test_name` (`test_utils.h:79-81`).

`INSTANTIATE_TEST_SUITE_P` at the **bottom of the file** decides what actually runs
(`ops_test.cc:3842-3869`):

- CPU: always — `OpDeviceTest` over `Device::CPU`; `OpDeviceFPTest` over
  `{CPU, FLOAT32, 1e-5}` (`:3842-3845`).
- CUDA: under `#if defined(CT2_WITH_CUDA) || defined(CT2_USE_HIP)` (ROCm builds reuse the
  CUDA suite) — fp32 `1e-5`, fp16 `1e-2`, bf16 `4e-2` (`:3846-3853`).
- METAL: under `#ifdef CT2_WITH_METAL` — fp32 `1e-5` only (`:3854-3861`; the comment at
  `:3855-3856` predates the fp16/int8 kernels — Metal fp16 parity is exercised in
  `metal_test.cc` instead).
- MPS: under `#ifdef CT2_WITH_MPS` — fp32 `1e-5`, fp16 `1e-2`, bf16 `4e-2`, same as CUDA
  (`:3862-3869`). Upstream's MPS is a real `DEVICE_CASE` with its own fp16/bf16 kernels, so
  the generic suite covers its reduced-precision paths directly.

`layers_test.cc` repeats the pattern for `LayerDeviceFPTest` (`layers_test.cc:321-388`,
CPU/CUDA/METAL/MPS); `StorageViewDeviceTest` (`storage_view_test.cc:188-197`, incl. METAL and
MPS) and `PrimitiveTest` (`primitives_test.cc:187-193`, CPU/CUDA/MPS — no METAL) parameterize
on bare `Device`.

**There are no GUARD/skip macros for unavailable devices.** Gating is (a) compile-time
`#ifdef` around the instantiations, and (b) runtime `GTEST_SKIP()` where needed: the
`MetalTest` fixture skips when `!metal::has_gpu()` (`tests/metal_test.cc:40-46`), and
individual tests skip unimplemented combos — e.g. quantized conv on DNNL or on any device
but CPU/MPS (`Conv1DGroupNoBiasQuantized`, `ops_test.cc:1656-1667`). (Dilated conv no longer
skips: `Conv1DDilation`, `ops_test.cc:1593`, runs everywhere since #2117.) A CUDA build
run without a GPU is simply not a supported test configuration.

Tests that don't depend on device/dtype are plain `TEST(OpTest, ...)` (shape ops,
`ops_test.cc:23-50`); int8 Quantize round-trips run per-device as
`TEST_P(OpDeviceTest, QuantizeINT8)` (`ops_test.cc:1100`).

## 3. `expect_storage_eq` and tolerances

The one comparison helper everything uses (`tests/test_utils.h:63-71`):

1. copies both StorageViews **to CPU** first (`got.to(Device::CPU)`) — so it works on any
   device, including Metal (unified memory makes this cheap);
2. asserts dtype and shape exactly;
3. `TYPE_DISPATCH`es into `expect_array_eq` element-wise.

Tolerance semantics (`test_utils.h:25-47`): `abs_diff == 0` means **exact** —
`EXPECT_EQ` for integer types, `EXPECT_FLOAT_EQ` for float (also used whenever the
expected value is non-finite); otherwise `EXPECT_NEAR(x, y, abs_diff)`. There is no
relative-epsilon mode — per-dtype slack comes entirely from the `FloatType.error`
injected by the instantiation (fp32 `1e-5`, fp16 `1e-2`, bf16 `4e-2`/`1e-2`), sometimes
widened per-test (`std::max(GetParam().error, float(3e-3))` for quantized conv,
`ops_test.cc:1669`). `ASSERT_RAISES(STMT, EXCEPT)` is the exception-checking macro
(`test_utils.h:14-23`).

## 4. Test data

`tests/data/models/` holds tiny real models used by `model_test.cc` and
`translator_test.cc`: `v1/` and `v2/` of `aren-transliteration` plus `-i16` and (v2)
`-i8` quantized variants. `default_model_dir()` returns
`<data_dir>/models/v2/aren-transliteration` (`tests/test_utils.cc:9-11`).
`ModelVariantTest` loads each variant × compute_type, checks effective weight dtypes, and
translates a fixed input (`translator_test.cc:86-97`) — this is the load-time
quantize/dequantize oracle (`weight-loading-and-conversion.md`). `tests/data/audio/`
(jfk/mr_quilter `.npy`) feeds Whisper-alignment tests; `tests/data/marian/` feeds the
Marian vocab converter test.

## 5. Recipe: an op test that covers all devices for free

1. Add `TEST_P(OpDeviceFPTest, MyOp)` in `ops_test.cc` (or `OpDeviceTest` if dtype-fixed).
2. Read `GetParam().device / .dtype / .error` (pattern at `MedianFilter`, `ops_test.cc:145-148`).
3. Build inputs as fp32 CPU `StorageView`s with literal expected values, then move:
   `input.to(device).to(dtype)` (see Conv1D tests, e.g. `Conv1DDilation`, `ops_test.cc:1593-1605`).
4. Compare with `expect_storage_eq(output.to_float32(), expected, error)`.
5. Done — the existing instantiations fan it out to CPU (+CUDA, +METAL, +MPS when built).
   `GTEST_SKIP()` inside the body for combos a backend legitimately lacks.

Filter one case: `--gtest_filter='*MyOp*'`; one device: `METAL/OpDeviceFPTest.*`.

---

### Relevance to the Metal backend

- A graduated Metal kernel needs **zero new tests** for baseline parity: the METAL
  instantiations (`ops_test.cc:3854-3861`) already run every `TEST_P` over
  `Device::METAL`, and `expect_storage_eq`'s to-CPU copy reads unified memory directly.
- The generic suite is fp32-only on Metal; fp16 and int8 behavior (including the int8
  GEMM's bit-exact int32 checks and decode parity) live in `tests/metal_test.cc` — see
  the `apple-silicon` skill for that suite's layout.
- The int8 work's loop was exactly §5: the per-device `QuantizeINT8` tests plus
  `ModelVariantTest`'s i8 model caught scheme regressions before any model-level run.
- Run on this machine: build with `-DBUILD_TESTS=ON -DWITH_METAL=ON` (Apple Silicon CMake
  recipe in CLAUDE.md), then `./tests/ctranslate2_test ../tests/data`.
