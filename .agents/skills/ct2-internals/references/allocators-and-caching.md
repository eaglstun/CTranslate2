---
topic_id: "v2:BNKN"
topic_path: "ct2-internals/device-runtime"
semantic_id: "NwtVV7hFwnr2G6Xfy9R_zEqTqClm4AAE"
related_ids:
  - "JipTX6BEzivTH82Y8YXoeMuXr0jv4AAP"
  - "MxbG85jkpyIWYwXF8cw83J-Hqj3nwAAF"
---
# Allocators & caching

How device memory is allocated, cached, and handed to `StorageView`.

**Sources (all citations from real lines):**

- `include/ctranslate2/allocator.h` (the abstraction)
- `src/allocator.cc` (the runtime registry)
- `src/cpu/allocator.cc` (CPU aligned / MKL allocators)
- `src/cuda/allocator.cc` (cub caching + async CUDA allocators)
- `src/mps/allocator.mm` (upstream `Device::MPS` allocator)

The resize/reserve contract on the StorageView side is owned by `storageview.md`; this file covers what's behind `get_allocator()`.

---

## 1. The `Allocator` interface

`allocator.h:7-22` — three virtuals and two convenience overloads:

```cpp
class Allocator {
  virtual void* allocate(size_t size, int device_index) = 0;
  virtual void free(void* ptr, int device_index) = 0;
  virtual void clear_cache() {};          // default no-op
  void* allocate(size_t size) { return allocate(size, -1); }   // -1 = current device
  void free(void* ptr)        { free(ptr, -1); }
};
```

The contract is **pointer-based and typeless**: `allocate` returns a raw `void*` that `StorageView` stores in `_data`. There is no handle/object type — any backend whose memory can be addressed through a plain pointer fits (this is exactly what unified memory exploits, see the Metal bridge below).

## 2. The registry: `get_allocator`

Two forms (`allocator.h:24-26`): a compile-time `get_allocator<Device D>()` template (each backend file defines its specialization) and a runtime `get_allocator(Device)`.

The runtime form (`src/allocator.cc:7-20`) is a thin `DEVICE_DISPATCH` over the template — with one exception: **`Device::METAL` early-returns before the dispatch macro** (`allocator.cc:8-14`), because routing Metal through `DEVICE_DISPATCH` would require `primitives<Device::METAL>` to exist at every dispatch site (see `dispatch-and-op-implementation.md` §3). `Device::MPS` needs no exception — it is a real `DEVICE_CASE`, so the macro reaches `get_allocator<Device::MPS>()` directly.

Allocator instances are function-local statics — created once, never destroyed, shared by all StorageViews on that device.

## 3. CPU: aligned allocator (or MKL)

`src/cpu/allocator.cc:78-87` — `get_allocator<Device::CPU>()` returns one of two singletons, both with **64-byte alignment** (`constexpr size_t alignment = 64`, matching the StorageView header's "allocation is aligned by default to 64 bytes"):

- `cpu::AlignedAllocator` (`cpu/allocator.cc:16-46`): `posix_memalign` (or `_aligned_malloc` on Windows). No caching; `clear_cache()` is the base no-op.
- `cpu::MklAllocator` (`cpu/allocator.cc:49-73`, only under `CT2_WITH_MKL`): `mkl_malloc`/`mkl_free`; `clear_cache()` → `mkl_free_buffers()`.

## 4. CUDA: two allocators, selected at runtime

`src/cuda/allocator.cc` defines two implementations; `resolve_cuda_allocator()` (`cuda/allocator.cc:161-190`) picks one via the **`CT2_CUDA_ALLOCATOR`** env var (`"cub_caching"` or `"cuda_malloc_async"`), defaulting to `cuda_malloc_async` when every GPU reports `cudaDevAttrMemoryPoolsSupported` (`support_cuda_malloc_async`, `cuda/allocator.cc:142-154`), else `cub_caching`. **HIP builds always default to `cub_caching`** ("Avoid HIP asynchronous allocator exit crashes", `:164-170`). The choice is logged once (`spdlog::info("Using CUDA allocator: …")`, line 186).

### `CubCachingAllocator` (`cuda/allocator.cc:35-94`)

Wraps `cub::CachingDeviceAllocator`. Default config (`cuda/allocator.cc:38-41`):

| param              | default                    |
| ------------------ | -------------------------- |
| `bin_growth`       | 4                          |
| `min_bin`          | 3                          |
| `max_bin`          | 12                         |
| `max_cached_bytes` | 200 MB (`200 * (1 << 20)`) |

Overridable via the **`CT2_CUDA_CACHING_ALLOCATOR_CONFIG`** env var, format `bin_growth,min_bin,max_bin,max_cached_bytes` — exactly 4 comma-separated values or it throws (`cuda/allocator.cc:43-54`). `allocate` is stream-aware: `DeviceAllocate(device_index, &ptr, size, cuda::get_cuda_stream())` (line 64). `clear_cache()` → `FreeAllCached()` (lines 74-76). One instance **per thread** ("Use 1 allocator per thread for performance"), but heap-allocated and **reference-counted**: the thread holds one reference and every live allocation another, so buffers freed after the allocating thread exits stay valid; the thread's `thread_local unique_ptr` deleter calls `release_thread()`, which sets max cached bytes to 0 so late frees don't cache onto the thread's dead stream (`release`/`release_thread`, `:79-92`; `get_allocator<Device::CUDA>`, `:194-212`).

### `CudaAsyncAllocator` (`cuda/allocator.cc:96-140`)

`cudaMallocAsync`/`cudaFreeAsync` on the current CUDA stream (the driver's own memory pool does the caching). Requires CUDA ≥ 11.2 (`CT2_USE_ASYNC_ALLOC`, line 27); honors an explicit `device_index` by `cudaSetDevice`-ing around the call and restoring (lines 99-112). A single shared instance (`cuda/allocator.cc:209-210`). Because frees are stream-ordered, idle replica workers call `synchronize_stream_nothrow` so the pool can actually release memory (`ReplicaWorker::idle`, `replica_pool.h:374-381`).

(HIP builds reuse this file with `hipcub`/`hipMallocAsync` aliases, `cuda/allocator.cc:11-23`; async alloc is compiled out on Windows and not the default anywhere under HIP.)

## 4b. MPS: uncached shared buffers

`get_allocator<Device::MPS>()` (`src/mps/allocator.mm:49-53`) returns one static `MPSAllocator`. `allocate` asks `mps::allocate_buffer` for a **new** `MTLResourceStorageModeShared` buffer every time (`newBufferWithLength`, `src/mps/utils.mm:706-723`), records `contents → MTLBuffer` in a mutex-guarded `unordered_map`, and returns `contents`. `free` looks the buffer up and hands it to `mps::free_buffer`, which **defers** the release while a command buffer still uses it (`src/mps/utils.mm:740-765`). There is no caching and no `clear_cache()` override, so the "caching allocators make churn cheap" assumption does not hold on MPS.

## 5. Who owns the pointer — the StorageView contract

- `StorageView::reserve` lazily binds `_allocator = &get_allocator(_device)` and calls `allocate(size * item_size(), _device_index)` (`storage_view.cc:164-180`); `release()` frees through the same allocator at the same `_device_index`.
- A StorageView **owns** its buffer iff it allocated it: `owns_data()` ⇔ `_allocator != nullptr`; views over external buffers never touch an allocator (`storage_view.cc:420-434`).
- The allocator never tracks lifetimes — it's malloc/free semantics; `StorageView` is the owner, the caching layer just makes churn cheap.
- `ReplicaPool::clear_cache()` walks the workers and calls `allocator->clear_cache()` on each (`ReplicaPool::clear_cache`, `replica_pool.h:151-158`); each worker registered its device allocator in `ReplicaWorker::initialize()` (`replica_pool.h:371`).

Some primitives also use the allocator directly for scratch (e.g. the MKL batched-GEMM pointer array, `src/cpu/primitives.cc:1112-1130`, via the file-static `allocator` ref at `primitives.cc:36`).

### Relevance to the Metal backend

- `get_allocator(Device::METAL)` is an **early-return before `DEVICE_DISPATCH`** (`src/allocator.cc:8-14`) — Metal StorageViews get real `MTLBuffer`s, not CPU memory, without instantiating `primitives<Device::METAL>` anywhere.
- The Metal allocator (`src/metal/allocator.mm`, `MetalAllocator`) returns the `contents` pointer of a `MTLResourceStorageModeShared` buffer — CPU-addressable under unified memory, so it satisfies the same pointer-based contract; an address-ordered side table maps a pointer (or an offset into an allocation) back to its `MTLBuffer` for kernel dispatch.
- It is Objective-C++ **without ARC** (manual `[buffer release]` in `free`), and there is no `clear_cache()` override (the base no-op applies).
- Buffer storage modes and CPU↔GPU coherence details: `apple-silicon` skill, `storage-and-synchronization.md`.
