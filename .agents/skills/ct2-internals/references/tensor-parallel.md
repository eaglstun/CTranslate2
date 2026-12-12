---
topic_id: "v2:KJFB"
topic_path: "cuda-gpu/tensor-parallelism"
semantic_id: "8mv24oylSCKM6_tWENoPFJ0BuhrnwAAC"
related_ids:
  - "Zik2asZFTCSP7_neJMQO9XFwuz7ikAAN"
  - "ohJkzIhlAvsUm8kH1LlnvKgR6RsnwAAB"
---
# Tensor parallelism (WITH_TENSOR_PARALLEL: NCCL + MPI weight sharding)

CT2-architecture reference, survey level: the multi-GPU tensor-parallel mode — what
exists, where it lives, and what a change to Dense/attention/FFN must not break. CUDA-only
feature; everything here is inert unless built with `WITH_TENSOR_PARALLEL` _and_ launched
under MPI with `tensor_parallel=true`.

Source: `CMakeLists.txt`, `include/ctranslate2/devices.h`, `src/devices.cc`,
`src/models/model.cc`, `src/layers/common.cc`, `src/layers/attention_layer.cc`,
`src/layers/transformer.cc`, `src/ops/nccl_ops*`. Line numbers verified 2026-12-11 against
9368204c. Re-grep symbols before acting.

## Build & process model

`WITH_TENSOR_PARALLEL` (`CMakeLists.txt:26`, OFF) links NCCL + MPI and defines
`CT2_WITH_TENSOR_PARALLEL` (`:610`); incompatible with HIP (`:777-778`). One **process per
rank** (mpirun), each rank owning one GPU. `ScopedMPISetter` (`devices.h:66-86`) is the
lifecycle object: first construction runs `MPI_Init` (`devices.cc:271-274`) and registers
`MPI_Finalize` via `atexit` (`:292`, `:356`); `getNcclComm()` lazily does
`ncclCommInitRank` with an id broadcast over MPI (`:318-350`). Static accessors
`getNRanks()`/`getCurRank()` are queried _throughout the layers_ — they return 1/0 in a
non-MPI run, which is how the same binary stays correct single-GPU.

Hard constraints at load (`model.cc:865-871`): device must be CUDA (throws otherwise);
`device_index` is overridden by the MPI local rank (`model.cc:586-592`).

## Weight sharding at load (`Model::load`, `model.cc:675-775`)

Every variable is classified by name — `classify_variable` (`model.cc:485`, enum
`VARIABLE_TYPE` `:25-45`) — and split with `split_variables` (`:454`), each rank keeping its
slice (`:771-772`). The two parallel styles, by Megatron convention:

- **Column-parallel** (split the _output_ dim 0): attention `linear_0` (fused QKV) and FFN
  `linear_0`/`linear_0_noact` weights, scales, and biases. The QKV case is
  interleave-aware: it splits Q and K and V each into `world_size` parts and re-concats
  one (Qᵢ,Kᵢ,Vᵢ) bundle per rank (`:713-743`), with an MQA variant driven by the
  `multi_query_attention` config flag (`:637-644`) and a 2-way variant for enc-dec
  cross-attention `linear_1` K/V (`:745-762`).
- **Row-parallel** (split the _input_ dim 1): the sublayer output projections —
  `SELF_ATTN_LINEAR_1`, `ATTN_LINEAR_2`, `FFN_LINEAR_1` weights (`:702-712`).
  Their outputs are rank-partial sums.

Everything else (`OTHERS` — embeddings, norms, projection) is replicated... except the
`default:` branch splits any _other_ classified scale on dim 0 (`:764-769`).

## Runtime: divided heads + two collective ops

Layer ctors divide their geometry by rank count: `_num_heads`, `_d_model`, and
`_num_heads_kv` are all `SAFE_DIVIDE`d (`attention_layer.cc:120-138`); mask building in
the decoder does the same (`layers/transformer.cc:750-752`). The collectives are ordinary
ops wrapping NCCL (`include/ctranslate2/ops/nccl_ops.h:7,26`; `ncclAllReduce` /
`ncclAllGather` enqueued on the current CUDA stream with no host-side
`cudaStreamSynchronize` any more, `nccl_ops_gpu.cu:60,75`; CPU versions throw):

- **`ops::ReduceAll(SUM)` after each row-parallel projection** — attention output
  (`MultiHeadAttention::operator()`, `attention.cc:1026-1032`; flash
  `layers/flash_attention.cc:131-136`) and FFN output (`layers/transformer.cc:45-51`). These are
  THE allreduce points: one per sublayer. Because the post-norm must see the _reduced_
  sum, the fused `forward_with_post_layer_norm` path is disabled under TP
  (`fuse_post_norm = … && !_tensor_parallel`, `attention.cc:1020`, `layers/transformer.cc:39`).
- **`ops::GatherAll` in `Dense::operator()` for the lm head** — `_is_layer_out` Denses
  (`projection`, marked via the ctor's 4th arg, `common.h:133`) behave specially
  (`common.cc:352-356`): only rank 0 applies bias/residual, and the quantized path
  allgathers + transposes + re-slices the _input_ so each rank quantizes against the full
  activation before using its weight slice (`common.cc:374-396`). Since #2185 it flattens
  _all_ leading dims to `rows = size/depth` (packed/padded inputs included) and reshapes
  `qinput` back to the input shape; there is no B×L×D special case. The MPS
  weight-only-int8 shortcut is skipped when `affected_by_tp`.

`Model::tensor_parallel()` (`models/model.h`) is the runtime bit layers consult
(`FeedForwardNetwork` ctor `layers/transformer.cc:18`, `AttentionLayer` ctor
`attention_layer.cc:120`).

## What a contributor must not break

- **Name-based classification**: `classify_variable` matches scoped variable names
  (`linear_0`/`linear_1`/`linear_2` under `*attention*`/`ffn` scopes) — renaming spec
  weights or fusing layers differently silently changes sharding.
- **The reduce points**: any new code path around an attention/FFN output projection must
  keep the `ReduceAll` after the row-parallel GEMM (and the rank-0-only bias rule), and
  must not fuse the post-norm/residual before it, or multi-GPU outputs silently diverge.
- **`getNRanks()`-divided geometry**: head-count math added to attention must use the
  divided `_num_heads`, not the spec value.
- Not vestigial: maintained surface (`docs/parallel.md`, `tensor_parallel` args across
  the Python pools, `ScopedMPISetter` reads even in `Dense`'s hot path — a no-op
  `getNRanks()==1` check single-GPU).

---

### Relevance to the Metal backend

- **Non-Metal by definition**: load throws for `tensor_parallel` off-CUDA
  (`model.cc:869-871`), NCCL/MPI never initialize, and `getNRanks()` returns 1 — every
  `_tensor_parallel` branch in the layers is dead code on Metal.
- The one Metal-relevant touchpoint: layers Metal cares about (`Dense`,
  `FeedForwardNetwork`, attention) carry TP branches inline — when reading or editing
  those `operator()`s, the `if (_tensor_parallel)` / `affected_by_tp` blocks can be
  ignored, but must be left intact.
- Apple-Silicon multi-GPU doesn't exist (one SoC GPU), so there is no plausible Metal
  port of this machinery — parallelism on Metal means replicas, not tensor sharding.
