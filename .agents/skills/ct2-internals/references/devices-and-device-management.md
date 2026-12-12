---
topic_id: "v2:BPJF"
topic_path: "ct2-internals/parallelism-config"
semantic_id: "EhvL-omFBso0Iq2x60oyOP-D4jBlEAAB"
related_ids:
  - "ow7D8omHlrKVYsW7kdgiuDuH6Cpj8AAB"
  - "GFKY_JglDuOtUuyw-UgoLPeT7_EH8AAP"
---
# Devices & device management

The `Device` enum and the small set of functions that resolve, set, and synchronize devices. Short file — `src/devices.cc` is the whole story.

**Sources (all citations from real lines):**

- `include/ctranslate2/devices.h`
- `src/devices.cc`

---

## 1. The `Device` enum and string conversion

`devices.h:13-18`:

```cpp
enum class Device { CPU, CUDA, METAL, MPS };
```

`METAL` is the fork's backend (`src/metal/`); `MPS` is upstream's second Apple backend (`src/mps/`, `WITH_MPS`). They are independent devices and can be compiled together.

- `str_to_device` (`devices.cc:30-66`) accepts `"cpu"`, `"cuda"`, `"metal"`, `"mps"` (and uppercase), throwing if the binary wasn't compiled with that backend. `"auto"` resolves at runtime: CUDA if built with CUDA and `cuda::has_gpu()`, else Metal if built with Metal and `metal::has_gpu()`, else CPU (`devices.cc:51-64`). **`auto` never picks MPS** — it is an explicit opt-in so that building `WITH_MPS` doesn't change existing `device="auto"` behavior (comment at `devices.cc:60-62`).
- `device_to_str(Device)` → `"cpu"`/`"cuda"`/`"metal"`/`"mps"` (`devices.cc:68-80`); the 2-arg overload formats `"<device>:<index>"` (`devices.cc:82-84`). The load log ("Loaded model … on device cuda:1", `ModelLoader::load`, `src/models/model.cc:909-912`) prints the same form.
- `get_device_count` (`devices.cc:86-110`): `cuda::get_gpu_count()` / `metal::get_gpu_count()` / `mps::get_device_count()` per backend (0 when not compiled in), and always **1 for CPU**. MPS reports 0 or 1 (`src/mps/utils.mm:662-666`).

## 2. Device index: get/set per backend

The per-backend implementations are template specializations `get_device_index<D>()` / `set_device_index<D>(int)` (`devices.cc:112-166`):

- **CPU**: index is always 0; setting anything else throws (`devices.cc:117-126`).
- **CUDA**: `cudaGetDevice`/`cudaSetDevice` (`devices.cc:128-140`) — the index is _thread-global CUDA state_, which is why it must be set per worker thread.
- **METAL**: a single default device, index pinned to 0 (`devices.cc:142-154`).
- **MPS**: forwards to `mps::get_device_index`/`mps::set_device_index` (`devices.cc:156-166`), which also accepts only 0 ("single device only", `src/mps/utils.mm:672-676`).

The runtime wrappers `get_device_index(Device)` / `set_device_index(Device, int)` (`devices.cc:168-188`) are `DEVICE_DISPATCH` switches with a **Metal early-return before the macro** (`devices.cc:170-175` and `181-186`) so the dispatch never instantiates a Metal case (see `dispatch-and-op-implementation.md` §3). MPS needs no early return: it is a real `DEVICE_CASE`, so it goes through the macro like CUDA.

### `ScopedDeviceSetter`

Header-only RAII (`devices.h:39-60`): records `get_device_index(device)`, sets the new index if different, restores the previous one in the destructor. Used anywhere code must run "on device N" temporarily — e.g. `synchronize_device` below, and model loading.

## 3. How `device:index` threads through to replicas

A model is loaded once per entry in `device_indices` and then **copied** (`copy_to(device, device_index)`) rather than re-read for subsequent indices; each device's model is then shared by `num_replicas_per_device` replicas (`ModelLoader::load`, `src/models/model.cc:861-953`). Each replica lives in its own `ReplicaWorker`, which captures `model->device()` / `model->device_index()` at construction and, in `initialize()` (run **on the worker thread**), calls `set_device_index(_device, _device_index)` before anything else (`include/ctranslate2/replica_pool.h:330-340`, `363-372`). So the CUDA thread-global current device is established once per worker thread, and every op that thread runs inherits it. See `parallelism-and-thread-config.md` for the pool itself.

## 4. Synchronization semantics

Three functions, declared at `devices.h:29-35`, with per-backend meaning:

- **`synchronize_device(device, index)`** (`devices.cc:190-213`) — full-device barrier. CUDA: `cudaDeviceSynchronize()` under a `ScopedDeviceSetter` for that index. Metal: `metal::synchronize()` (index ignored — single device). MPS: `mps::synchronize_all_nothrow()` under a `ScopedDeviceSetter` — waits on **every** thread-local MPS stream and never throws, because it's called from `~Model`. CPU / unbuilt backends: no-op.
- **`synchronize_stream(device)`** (`devices.cc:215-232`) — current-stream barrier. CUDA: `cudaStreamSynchronize(cuda::get_cuda_stream())`. Metal: also `metal::synchronize()` (Metal has no separate stream granularity here). MPS: `mps::synchronize()` — the **calling thread's** stream only (MPS streams are thread-local, `src/mps/utils.h:16-20`). CPU: no-op.
- **`synchronize_stream_nothrow(device)`** (`devices.cc:234-242`) — same as `synchronize_stream`, except on MPS it calls `mps::synchronize_nothrow()`: a failed asynchronous command buffer is logged and kept on its stream, to be thrown by the next real operation there (`src/mps/utils.h:22-32`). For callers that cannot report errors.

Callers that matter: model loading synchronizes after moving weights to the device; `ReplicaWorker::idle()` calls `synchronize_stream_nothrow(_device)` when the work queue runs dry "so that the CudaAsyncAllocator can release some memory" — an exception there would kill the worker thread (`replica_pool.h:374-381`); `StorageView::copy_from(..., synchronous=true)` ends with `synchronize_stream` (`storage_view.cc:446-487`).

`destroy_context(device)` (`devices.cc:244-265`) is the per-thread teardown hook — on CUDA it frees the curand states; on Windows it also releases the thread's Ruy context (`cpu::clear_ruy_context`) and, in non-OpenMP builds, its BS thread pool (`cpu::clear_thread_pool`), because joining those at thread exit deadlocks. Called from `ReplicaWorker::finalize()` (`replica_pool.h:383-387`) and, for the loading thread, by `CallingThreadContextGuard` (`replica_pool.h:23-29`).

## 5. Tensor-parallel ranks (one paragraph)

`devices.h:62-86` also hosts `ScopedMPISetter` and the globals `my_rank` / `local_rank` / `n_ranks` (defined `devices.cc:267-269`). Under `CT2_WITH_TENSOR_PARALLEL` it initializes MPI, derives `local_rank` by hashing hostnames, and lazily creates one NCCL communicator per thread — a `static thread_local Comm` whose destructor finalizes/destroys it (`ScopedMPISetter::getNcclComm`, `devices.cc:318-351`). Without the flag everything is a no-op and the ranks stay 0/0/1. Unrelated to single-device work; just know it lives in this file.

### Relevance to the Metal backend

- Metal is a **single-device backend**: index is always 0 and `set_device_index<Device::METAL>` throws on anything else (`devices.cc:142-154`) — `device_indices=[0]` is the only valid configuration.
- `str_to_device("auto")` prefers Metal over CPU when the binary is built with `WITH_METAL` and a GPU is present (`devices.cc:56-59`); MPS is never auto-selected, so `auto` on a Metal+MPS build still means Metal.
- Both `synchronize_device` and `synchronize_stream` (and so `synchronize_stream_nothrow`) collapse to `metal::synchronize()` — the wait-for-all-committed-command-buffers point; the cheaper per-op coherence point is `metal::flush()` in `METAL_DEVICE_CASE` (see `apple-silicon` skill, `storage-and-synchronization.md`). MPS, by contrast, distinguishes the calling thread's stream from all streams.
- The runtime index getters/setters early-return for Metal before `DEVICE_DISPATCH` (`devices.cc:170-175`, `181-186`) for the same no-`primitives<Device::METAL>` reason as the allocator.
