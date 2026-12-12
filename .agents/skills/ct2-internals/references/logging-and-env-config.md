---
topic_id: "v2:BNAF"
topic_path: "ct2-internals/device-runtime"
semantic_id: "FSIO64KkAsEeK80R8UNtvEeV6AsfIAAG"
related_ids:
  - "AwLfy4gBBu48O87IcGdtrDUrrjFDMAAJ"
  - "Mxq-Y5rlAXE0C7xFtcR9jc4H8DimAAAO"
---
# Logging & environment configuration

The operational debugging card: spdlog wiring, what each `CT2_VERBOSE` level prints, and
the (grepped) environment-variable surface of the engine — core, Metal, MPS.

**Sources (all citations from real lines):**

- `src/logging.cc`, `include/ctranslate2/logging.h`, `python/cpp/logging.cc`
- `src/env.cc` / `src/env.h` (`read_{string,bool,int}_from_env`)
- env-var read sites: `src/cpu/backend.cc`, `src/cpu/cpu_isa.cc`, `src/types.cc`,
  `src/utils.cc`, `src/cuda/allocator.cc`, `src/cuda/utils.cc`, `src/cuda/cublas_stub.cc`,
  `src/profiler.cc`; Metal: `src/metal/device.mm`, `src/metal/primitives.mm`,
  `src/metal/gemm.mm`, `src/layers/attention.cc`, `src/ops/{topk,multinomial,gumbel_max,topp_mask}.cc`;
  MPS: `src/mps/utils.mm`, `src/mps/kernels.mm`, `src/mps/primitives.mm`, `src/ops/*_mps.*`

## 1. spdlog wiring

`init_logger()` (`src/logging.cc:64-72`) creates a `stderr_logger_mt("ctranslate2")` once
(`std::once_flag`) with pattern `[date] [ctranslate2] [thread t] [level] msg` and sets the
level from `CT2_VERBOSE`. It's invoked lazily from `log_system_config`
(`src/utils.cc:29`, which runs on model load) and from `set_log_level`/`get_log_level`
(`logging.cc:74-82`) — also bound to Python as `ctranslate2.set_log_level(LogLevel)`
(`python/cpp/logging.cc:19-20`).

`LogLevel` (`include/ctranslate2/logging.h:5-13`) is numerically aligned with
`CT2_VERBOSE`: `Off=-3, Critical=-2, Error=-1, Warning=0, Info=1, Debug=2, Trace=3`.
`get_default_level` reads the int and rejects values outside [-3,3]
(`logging.cc:54-62`); **default is 0 = Warning**.

What each level adds (call-site survey):

- `0` Warning — compute-type fallback warnings (`ModelLoader::load`, `src/models/model.cc:938-948`), tensor-parallel
  caveats, and in `WITH_MPS` builds: "MPS backend is experimental", int8 requested on MPS
  resolving to float16, and a "try device=\"mps\"" tip printed on **every CPU model load on
  Apple Silicon** (`model.cc:918-937`). The quiet default.
- `1` Info — the load banner: model path/binary version/spec revision/selected compute type
  (`model.cc:909-916`) plus `log_system_config`'s CPU/ISA/GEMM-backend/GPU capability dump
  (`src/utils.cc:28-71`). **First thing to turn on** when a backend picks the wrong path.
- `2` Debug — per-batch tracing: "Running batch translation on N examples" / "Finished"
  (`src/translator.cc:176-190`, same in `generator.cc`).
- `3` Trace — reserved; effectively nothing beyond Debug in the engine today.

## 2. The env helpers

`src/env.cc:9-23`: `read_string_from_env` (getenv with default),
`read_bool_from_env` (via `string_to_bool` — "1"/"true"/"TRUE", `src/utils.cc:24-26`),
`read_int_from_env`. The core table below goes through these except
`CT2_CUDA_CACHING_ALLOCATOR_CONFIG`; the Metal, MPS and profiler switches (§4) use **raw
`getenv`** with their own parsing — usually "set and not starting with `0`" (e.g.
`env_flag`, `src/metal/device.mm:39-42`; `env_enabled`, `src/mps/utils.mm:130-133`), or
merely "set at all" for the `CT2_NO_METAL_*` kill switches.

## 3. The core env-var table

| Variable                            | Effect                                                                                                           | Read at                      |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| `CT2_VERBOSE`                       | Log level int −3…3 (see §1); default 0=Warning                                                                   | `src/logging.cc:55`          |
| `CT2_FORCE_CPU_ISA`                 | Force ISA: `AVX512`/`AVX2`/`AVX`/`NEON`/`GENERIC`; **AVX512 is env-only, never auto-selected** (`cpu_isa.cc:65`) | `src/cpu/cpu_isa.cc:45`      |
| `CT2_USE_MKL`                       | Force MKL on/off (default: genuine-Intel CPU only); throws if set truthy in a non-MKL build                      | `src/cpu/backend.cc:11`      |
| `CT2_PACKED_GEMM`                   | Enable MKL packed-GEMM weight prepacking (default **true**; only consulted when the GEMM backend is MKL)         | `src/cpu/backend.cc:104`     |
| `OMP_NUM_THREADS`                   | Fallback intra-op thread count when `intra_threads`=0 (then default `min(4, hw)`)                                | `src/utils.cc:87`            |
| `CT2_CUDA_ALLOW_FP16`               | Permit fp16 compute on pre-Tensor-Core GPUs                                                                      | `src/types.cc:126`           |
| `CT2_CUDA_ALLOW_BF16`               | Permit bf16 compute on pre-Ampere GPUs                                                                           | `src/types.cc:101`           |
| `CT2_CUDA_TRUE_FP16_GEMM`           | fp16 GEMM accumulates in fp16 (default true); set 0 for fp32 accumulation                                        | `src/cuda/utils.cc:260`      |
| `CT2_CUDA_ALLOCATOR`                | `cub_caching` vs `cuda_malloc_async` (default: malloc_async when supported; always cub on HIP)                   | `src/cuda/allocator.cc:163`  |
| `CT2_CUDA_CACHING_ALLOCATOR_CONFIG` | `bin_growth,min_bin,max_bin,max_cached_bytes` for the cub allocator (defaults 4,3,12,200MB); raw `getenv`        | `src/cuda/allocator.cc:43`   |
| `CUDA_PATH`                         | Search prefix when dlopen-ing cublas (`CUDA_DYNAMIC_LOADING` builds)                                             | `src/cuda/cublas_stub.cc:56` |
| `CT2_AUTO_PROFILE`                  | `cpu`/`cuda`/`metal`/`mps`: start the profiler at library load, dump at exit (profiling builds only)              | `src/profiler.cc:153`        |

Model-specific: the experimental Drama3 TTS model reads `CT2_DRAMA3_GPU_EXPERT_CACHE_GB`,
`CT2_DRAMA3_MAX_MEMORY_GB`, `CT2_DRAMA_GPU_RESIDENT_BACKBONE`, `CT2_DRAMA_GPU_WAVEFORM`,
`CT2_DRAMA3_CPU_MMAP` (`src/models/drama3.cc:322-340`, `src/models/drama3_memory.cc:29`).

Where the prompt-era folklore differs from reality: there is **no**
`CT2_USE_EXPERIMENTAL_PACKED_GEMM` (it's plain `CT2_PACKED_GEMM`, default-on), no
`CT2_CPU_BACKEND`, and no `CT2_TRANSLATORS_CORE_OFFSET` — core pinning is the
`ReplicaPoolConfig.cpu_core_offset` **API field**, not an env var (see
parallelism-and-thread-config.md §5).

## 4. GPU-backend switches (Metal and MPS)

These are tuning/bisection knobs, read once into `static const` locals (so they must be set
before the first use in the process). `grep -rn getenv src/metal src/mps src/ops src/layers`
is the source of truth — this list was re-grepped at 9368204c.

**Metal (`Device::METAL`, this fork):**

- Command-buffer batching (M21): `CT2_NO_METAL_CB_BATCH` (per-op commit), `CT2_METAL_CB_OPS`
  (ops per batch, default 8), `CT2_METAL_CB_TARGET_US` (GPU-time target, default 100),
  `CT2_METAL_CB_MAX_INFLIGHT`, `CT2_METAL_CB_EAGER`, `CT2_METAL_CB_SHARE_ENCODER`
  (`src/metal/device.mm:49-88`); `CT2_METAL_STATS` per-op stats (`:45`).
- Attention: `CT2_NO_METAL_SDPA`, `CT2_NO_METAL_KV_CACHE`, `CT2_NO_METAL_QKV_FUSION`
  (`src/layers/attention.cc:237`, `:670-674`, `:845-847`); split-K SDPA (M20):
  `CT2_NO_METAL_SDPA_SPLIT`, `CT2_METAL_SDPA_SPLIT_TGS`, `CT2_METAL_SDPA_SPLIT_MIN_CHUNK`
  (`src/metal/primitives.mm:235-240`).
- GEMM: `CT2_NO_MPP_GEMM` (disable the Metal-4 MPP int8 matmul, `src/metal/primitives.mm:1000`),
  `CT2_MPS_GEMV` (use MPS for GEMV — a Metal knob despite the name, `src/metal/gemm.mm:196`).
- Sampling: `CT2_NO_METAL_SAMPLING` (`src/ops/topk.cc:34`, also `multinomial.cc`,
  `gumbel_max.cc`, `topp_mask.cc`).

**MPS (`Device::MPS`, upstream):**

- Profiling/logging: `CT2_MPS_PROFILE` (`src/mps/utils.mm:136`), `CT2_MPS_LOG_SYNC` (`:687`),
  `CT2_MPS_LOG_GEMM` (`src/mps/kernels.mm:3616`).
- Submission limits: `CT2_MPS_MAX_COMPUTE_OPS` (default 16), `CT2_MPS_MAX_BLIT_OPS` (64),
  `CT2_MPS_MAX_INFLIGHT_COMMAND_BUFFERS` (8) (`src/mps/utils.mm:155-176`).
- Kernel selection: `CT2_MPS_USE_SIMDGROUP_GEMM`, `CT2_MPS_USE_WEIGHT_ONLY_INT8`,
  `CT2_MPS_USE_INT8_SIMDGROUP` (`src/mps/kernels.mm:3711`, `:4067`, `:4094`),
  `CT2_MPS_USE_GPU_REPETITION_PENALTY` (`src/mps/primitives.mm:420`), and op fusions
  `CT2_MPS_USE_FUSED_ATTENTION` / `_FUSED_POST_NORM` / `_FUSED_BEAM_SEARCH` (default off),
  `CT2_MPS_USE_CONCAT2` / `_FUSED_SPLIT` (default on) (`src/ops/*_mps.mm`, e.g.
  `fused_attention_mps.mm:10`).
- CPU-reference bisection: `CT2_MPS_REFERENCE_NORMS`, `CT2_MPS_REFERENCE_SOFTMAX`,
  `CT2_MPS_REFERENCE_LAYER_NORM` (`src/ops/softmax_mps.cc:17-18`, `layer_norm_mps.mm:18-19`).

`CT2_NO_MPS_ACT`, the per-op CPU-reference switch from the Gemma2 NaN hunt, **no longer
exists** — don't cite it as a live knob.

### Relevance to the Metal backend

- `CT2_VERBOSE=1` is the fastest check that a Metal run resolved the compute type you
  think it did ("Selected compute type", `model.cc:915-916`) — e.g. confirming int8 stayed
  int8 instead of falling back.
- On this machine's `OPENMP_RUNTIME=NONE` builds, `OMP_NUM_THREADS` still works — it feeds
  `cpu::set_num_threads` for the BS pool, sizing every CPU-reference op that runs on
  Metal-resident data.
- `CT2_FORCE_CPU_ISA=GENERIC` vs `NEON` is a useful A/B when bisecting whether a Metal
  parity failure is actually a NEON CPU-kernel issue on the reference side.
- The Metal backend's switches are the §4 list — mostly `CT2_NO_METAL_*` kill switches for
  A/B-ing a GPU path against the CPU reference, plus the M20/M21 tuning knobs and
  `CT2_METAL_STATS`. Temporary debugging toggles (like the late `CT2_NO_MPS_ACT`) do get
  removed, so re-grep before assuming one exists. Don't confuse `CT2_MPS_*` (upstream
  `Device::MPS`) with Metal knobs — `CT2_MPS_GEMV` is the one exception that is a Metal knob.
