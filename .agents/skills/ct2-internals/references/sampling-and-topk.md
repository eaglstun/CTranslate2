---
topic_id: "v2:BMCO"
topic_path: "ct2-internals/decoding-loop"
semantic_id: "AhrCVQhlCDi-I4RNmMI93hbP4r_rwAAD"
related_ids:
  - "IBrO0wnBIiMeIwXJuaYtnJ-D4Xl3wAAF"
  - "MxbG85jkpyIWYwXF8cw83J-Hqj3nwAAF"
---
# Sampling & TopK (BestSampler/RandomSampler, TopPMask, temperature, RNG)

CT2-architecture reference: how a row of (log-)scores becomes a token id. The decode loop
(`decoding-loop-and-beam-search.md`) hands the sampler post-processor logits; everything
here is the selection machinery below that hand-off.

Source: `src/sampling.cc`, `include/ctranslate2/sampling.h`,
`include/ctranslate2/ops/topk.h`, `src/ops/topk{,_cpu}.cc`,
`include/ctranslate2/ops/topp_mask.h`, `src/ops/topp_mask{,_cpu,_gpu}.{cc,cu}`,
`src/random.cc`. Lines verified 2026-12-11 against 9368204c.

## The `Sampler` interface

`Sampler` (`sampling.h:8-29`) is a tiny strategy class: `operator()(scores, sampled_ids,
sampled_scores, num_samples=1)`. The hard contract is in `Sampler::operator()`
(`sampling.cc:7-22`): **outputs must be CPU tensors** (it throws otherwise, `:11-12`).
If the scores live on a device, sampling runs on-device and the results are copied back
(`:16-20`) — so every decode step ends with a device→CPU copy of `[batch, k]` ids/scores.

A second virtual, `try_beam_search_topk(logits, beam_scores, beam_size, num_candidates,
ids, scores)` (`sampling.h:18-23`), lets a backend fuse the beam-search step. The base
returns false (`sampling.cc:24-31`); `BestSampler` forwards to the `ops::BeamSearchTopK` op
(`sampling.cc:33-45`), whose CPU and CUDA impls also return false
(`src/ops/beam_search_topk.cc:8-26`) — only MPS fp16 implements it
(`src/ops/beam_search_topk_mps.mm`). The decode loop calls it first for expanded beams
without prefix bias and, if it succeeds, skips log-softmax + beam-score add + flatten +
`sampler(...)` (`decoding.cc:536-579`).

`make_sampler` (`src/decoding.cc:1083-1091`) picks the concrete class:
**`BestSampler`** when `sampling_topk == 1` _or_ `sampling_temperature == 0` (temperature
0 = greedy), else **`RandomSampler(topk, topp, temperature)`**.

## `BestSampler` — deterministic argmax/top-k

`BestSampler::sample` (`sampling.cc:48-55`): literally `ops::TopK(num_samples)(scores,
sampled_scores, sampled_ids)`. Beam search uses this with `num_samples = 2*beam_size`
(`decoding.cc:579`); greedy with `num_samples = 1`.

## `RandomSampler` — the filtering pipeline (`RandomSampler::sample`, `sampling.cc:64-124`)

Order matters; each stage rebinds `final_scores`:

1. **top-k restrict** (`:77-80`): if `0 < _from_topk < vocab`, `ops::TopK(_from_topk)`
   shrinks the candidate set to `[batch, k]` (and keeps `top_ids` to map back later).
2. **temperature** (`:92-97`): `ops::Mul` by `1/_temperature` — applied to the
   (possibly top-k-reduced) _log-scores_, before top-p and before the softmax.
3. **top-p / nucleus** (`:99-105`): `ops::TopPMask(_topp)` — a dedicated **op**, not
   sampler-side logic (the name in the code is `TopPMask`).
4. **draw** (`:109-119`): `num_samples == 1` → `ops::SoftMax` + `ops::Multinomial`;
   `num_samples > 1` → `ops::LogSoftMax` + `ops::GumbelMax` (the Gumbel-max trick,
   because Multinomial samples _with_ replacement).
5. **id remap** (`:121-123`): two `ops::Gather` calls map sampled positions back to
   original vocabulary ids and fetch their original scores.

## The TopK op

`ops::TopK` (`topk.h:8-21`) takes `k` at construction; **only `axis = -1` is supported**
(ctor throws otherwise, `topk.cc:16-17`). `operator()` (`topk.cc:20`) resizes both
outputs to `{batch_size, k}` — it returns **values and indices** (int32). CPU impl
(`topk_cpu.cc`): `k == 1` is a `std::max_element` scan (`:23-31`); general `k` is
`std::iota` + `std::partial_sort` per row (`:33-54`), parallelized with
`cpu::parallel_for`. Ties resolve by index order (first occurrence wins). CUDA's stage-2
reduction now guards exhausted candidates (`topk_gpu.cu:262-264`, #2104).

## TopPMask — nucleus filtering as a masking op

`ops::TopPMask(p, mask_value = -inf)` (`topp_mask.h:10-27`) does _not_ shrink the tensor:
it writes `mask_value` over tokens outside the nucleus, preserving shape. `operator()`
(`topp_mask.cc:22-70`) first computes its own `ops::SoftMax` of the input (`:28-29`),
then dispatches the kernel. CPU kernel (`topp_mask_cpu.cc:12-40`): sort ids by descending
prob, keep a token while the cumulative prob _before_ it is `< p` (so the token that
crosses the threshold is kept), mask the rest.

**Capacity limit**: `TopPMask::max_num_classes(device)` — unlimited on CPU
(`topp_mask_cpu.cc:58-61`), `256 threads × 32 items = 8192` classes on CUDA
(`topp_mask_gpu.cu:15`, `:123-126`, block-radix-sort based); MPS reports
`mps::max_top_p_classes()` (`topp_mask_mps.mm:33-36`). That's why
`validate_decoding_options` (`decoding.cc:1073-1080`) requires `sampling_topk <=
max_num_classes` whenever `sampling_topp < 1` — on GPU you must top-k down to ≤8192
candidates before top-p can run.

## The RNG story

`src/random.cc` (11-line header `include/ctranslate2/random.h`):

- `set_random_seed(seed)` stores a global atomic **and bumps a seed generation counter**
  (`:11-14`); `get_random_seed()` returns the seed, or a fresh `std::random_device` draw if
  never set (`:16-19`); `get_random_seed_generation()` exposes the counter (`:21-23`).
- `get_random_generator()` (`:25-37`) returns a **`thread_local std::mt19937`**, (re)seeded
  with `get_random_seed()` on first use _and whenever the generation changed_ since this
  thread last seeded (#2193).

Determinism caveats: (1) every replica worker thread has its _own_ generator — same seed
⇒ identical streams per thread, but which thread runs which batch is scheduling-dependent
in a multi-replica pool; (2) calling `set_random_seed` later **does** reseed every
thread's generator on its next draw — and the CUDA curand states (`get_curand_states`
reseeds on a generation change, `src/cuda/random.cu:63-73`) and the MPS generator
(`src/mps/kernels.mm:6039-6044`) follow the same counter; (3) **CPU and CUDA draw from
different RNGs entirely** — CPU
`Multinomial` uses `std::discrete_distribution` (`multinomial_cpu.cc:14-23`), CPU
`GumbelMax` adds `-log(uniform)` noise (`gumbel_max_cpu.cc:14-24`), while CUDA uses
`curandStatePhilox4_32_10_t` states initialized from the same seed
(`init_curand_states_kernel` / `reseed`, `src/cuda/random.cu:15,37-44`; `:60`) — so sampled outputs are _not_ reproducible across
devices, only within one.

---

### Relevance to the Metal backend

- **Sampling runs on the GPU on Metal.** `TopK` (`metal::topk`, `topk.cc:26-58`),
  `TopPMask` (`metal::topp_mask`, `topp_mask.cc:33-66`), `Multinomial` (`metal::multinomial`,
  `multinomial.cc:32-65`, `sample_size == 1` only) and `GumbelMax`
  (`metal::add_gumbel_noise`, `gumbel_max.cc:27-42`) have native fp32/fp16 kernels
  (`ct2_topk_*`, `ct2_topp_mask_*`, `ct2_multinomial_*` in `src/metal/kernels/kernels_msl.h:1518-1799`).
  Each has a cap — `metal::topk_max_k()`, `topp_mask_max_depth()`,
  `multinomial_max_batch_size()` (`src/metal/primitives.h:228,237,247`) — above which, or
  with `CT2_NO_METAL_SAMPLING` set, it falls back to the CPU reference over unified memory
  after a `metal::synchronize()` flush.
- The `Sampler` CPU-output contract stays cheap on Apple Silicon: ids/scores are already
  CPU-addressable, so the only per-step cost is the final read — part of the per-op floor
  story in `apple-silicon`'s `dispatch-overlap-and-perf-model.md`.
- `TopPMask::max_num_classes` on Metal is still the CPU value (unlimited — `METAL_DEVICE_CASE`
  binds to CPU), because inputs past the GPU depth cap simply take the CPU path.
- `BeamSearchTopK` (the fused beam step) has no Metal route: Metal binds to the CPU case,
  which returns false, so the decode loop uses the unfused path.
- RNG: Metal draws its uniforms (Multinomial) and per-launch seed (GumbelMax) from the same
  host `get_random_generator()`, so `set_random_seed` reproducibility holds on Metal — but
  the **stream differs from the CPU kernels** (`multinomial.cc:33-37`, `gumbel_max.cc:29-31`).
  Sampled tokens are reproducible within Metal, not bit-identical to CPU; parity tests for
  these ops should compare distributions or use `CT2_NO_METAL_SAMPLING`.
