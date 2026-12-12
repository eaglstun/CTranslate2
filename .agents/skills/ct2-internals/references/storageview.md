---
topic_id: "v2:BNKJ"
topic_path: "ct2-internals/device-runtime"
semantic_id: "JipTX6BEzivTH82Y8YXoeMuXr0jv4AAP"
related_ids:
  - "NwtVV7hFwnr2G6Xfy9R_zEqTqClm4AAE"
  - "NUryw5Lk5KM_q82auuFlmKu_6cAp4AAE"
---
# StorageView — the core data structure

Source:

- `include/ctranslate2/storage_view.h` (full interface)
- `src/storage_view.cc` (implementation)

## 1. What it is

`StorageView` is a light wrapper around an allocated, row-major buffer that adds shape information. It is **tensor-like storage without math semantics** — it holds data + shape and supports resize/reshape/copy/view, but does not implement arithmetic (math lives in `primitives`/`ops`). Crucially, **dtype and device are resolved at runtime**, not as template parameters, so heterogeneous storages can live in the same collection.

The header comment states the contract (`storage_view.h:63-69`):

```cpp
// This class is a light wrapper around an allocated buffer which adds shape information.
//
// 1. it can be resized, reshaped, copied, and assigned;
// 2. it can view an existing buffer to avoid memory copy;
// 3. the buffer can be of any type and uses dynamic type dispatch (to allow collections
//    of heterogeneous storages);
// 4. allocation is aligned by default to 64 bytes.
```

Class declaration (`storage_view.h:70-71`):

```cpp
class StorageView
{
```

Key members — runtime dtype/device, the allocator, the raw buffer pointer, capacity vs. logical size, and shape (`storage_view.h:258-266`):

```cpp
protected:
  DataType _dtype = DataType::FLOAT32;
  Device _device = Device::CPU;
  int _device_index = 0;
  Allocator* _allocator = nullptr;
  void* _data = nullptr;
  dim_t _allocated_size = 0;   // reserved capacity, in elements
  dim_t _size = 0;             // logical element count (product of _shape)
  Shape _shape;
```

Note `_data` is a typeless `void*`; the element type is only known via `_dtype` at runtime. `_allocated_size` (reserved capacity) is tracked separately from `_size` (the logical size) — this split is the basis of the allocation-reuse contract (section 3). `Shape` is just `std::vector<dim_t>` (`storage_view.h:30`).

Constructors set `_device_index` from the device via `get_device_index(device)` (e.g. `StorageView(DataType, Device)`, `storage_view.cc:13-17`). Typed constructors derive `_dtype` from the template parameter through `DataTypeToEnum<T>::value` (e.g. `StorageView(Shape, T init, Device)`, `storage_view.cc:32-40`).

## 2. Key methods and semantics

### Shape / metadata

- `rank()` → `_shape.size()` (`storage_view.h:133-135`).
- `shape()` → const ref to `_shape` (`storage_view.h:137-139`).
- `dim(d)` → size of dimension `d`; negative `d` wraps from the end, bounds-checked by `GUARD_DIM` (`storage_view.h:141-146`).
- `stride(d)` → row-major stride via `compute_stride` (`storage_view.h:148-153`, `compute_stride` at `storage_view.h:55-61`).
- `size()` → `_size`; `is_scalar()` ⇔ `_size == 1 && _shape.empty()`; `empty()` ⇔ `_size == 0` (`storage_view.h:155-167`).
- `item_size()` → `sizeof(T)` for the runtime dtype, via `TYPE_DISPATCH` (`storage_view.cc:185-189`).

### reshape vs. resize

- `reshape(new_shape)` only **reinterprets** `_shape`; it never reallocates and never changes `_size`. It supports a single `-1` dimension inferred from the existing `_size`, and throws if the new shape's element count is incompatible with the current `_size`. A zero dimension makes the size 0 (and combined with `-1` throws, since the unknown dimension can't be inferred); products are overflow-checked (`storage_view.cc:191-247`).
- `resize(new_shape)` changes the logical size: it computes the new element count, calls `reserve(new_size)`, then sets `_size` and `_shape` (`storage_view.cc:270-276`). Convenience forms: `resize(dim, new_size)`, `grow(dim, size)`, `shrink(dim, size)`, `resize_as(other)` (`storage_view.cc:278-307`); `grow`/`shrink` reject negative sizes, overflow and shrinking below 0 (`:285-301`). `compute_size` itself throws on a negative dimension or an overflowing product, and returns 0 for any zero dimension (`storage_view.h:32-53`). `expand_dims`/`squeeze` insert/remove a size-1 axis without touching data (`storage_view.cc:249-268`).

### The allocation rule (reserve / capacity)

`reserve(size)` is the single point of (de)allocation and encodes the reuse policy (`storage_view.cc:164-180`):

```cpp
StorageView& StorageView::reserve(dim_t size) {
  if (size < 0)
    THROW_RUNTIME_ERROR("tensor size must be non-negative");
  if (size <= _allocated_size)
    return *this;              // shrinking / fitting: NO realloc
  const dim_t is = item_size();
  if (is <= 0 || size > std::numeric_limits<dim_t>::max() / is)
    THROW_RUNTIME_ERROR("tensor byte size overflows dim_t");
  release();
  _allocator = &get_allocator(_device);
  _data = _allocator->allocate(static_cast<size_t>(size * is), _device_index);
  if (_data == nullptr)
    THROW_RUNTIME_ERROR("failed to allocated memory");
  _allocated_size = size;
  return *this;
}
```

So: **resizing to a smaller (or equal) element count does not reallocate** — it keeps the existing buffer and only `_size`/`_shape` change. **Growing past the reserved capacity reallocates**, freeing the old buffer first; the new memory is uninitialized. The header documents the same policy on `reserve` (`storage_view.h:126-130`) and `reserved_memory()` returns `_allocated_size * item_size()` in bytes (`storage_view.cc:144-146`).

### data access

- `data<T>()` returns `static_cast<T*>(_data)` but first asserts the requested type matches `_dtype` via `ASSERT_DTYPE` (`storage_view.cc:354-365`, macro at `storage_view.h:13-19`). `buffer()` returns the raw `void*` with no type check (`storage_view.cc:346-353`).
- `index<T>({...})` computes a row-major offset from per-dim indices and bounds-checks against `_size` (`storage_view.cc:375-405`); `at<T>` / `as_scalar<T>` / `scalar_at<T>` build on it (`storage_view.h:207-241`).
- `to_vector<T>()` copies to host, routing through `to(Device::CPU)` first if the storage is off-device (`storage_view.cc:366-373`).

### copy / assignment

- `copy_from(other)` calls `resize_as(other)` then dispatches a typed element copy (`storage_view.cc:407-411`). The typed `copy_from(const T*, size, device, synchronous)` requires `size == _size` and handles cross-device copies explicitly: Metal↔CPU flushes pending Metal GPU work (`metal::flush()`) then does a plain CPU copy; CPU↔CUDA and CPU↔MPS go through `cross_device_primitives`; any other device pair throws `invalid_argument`. Same-device copies use `DEVICE_DISPATCH` → `primitives<D>::copy`. It optionally ends with `synchronize_stream` (`storage_view.cc:446-487`).
- `operator=(const StorageView&)` releases only if device/index differ, adopts the other's device/index/dtype, then `copy_from`s (`storage_view.cc:309-319`). The move-assign and move-ctor just swap/steal members (`storage_view.cc:321-331`, `75-86`).
- `shallow_copy(other)` makes this a non-owning **view** of another's buffer (via `view`), then adopts its device info (`storage_view.cc:333-340`).
- `view(data, shape)` points `_data` at an external buffer without copying: it `release()`s any owned memory, sets `_data`, and `_allocated_size = _size = compute_size(shape)`. Because no allocation happened, `_allocator` stays null (`storage_view.cc:420-434`). `owns_data()` is simply `_allocator != nullptr` (`storage_view.cc:181-183`), so views report `false`.

### to(Device) / to(DataType) / move_to

- `to(Device)` constructs a fresh `StorageView` on the target device and `copy_from`s into it (`storage_view.cc:92-96`).
- `to(DataType)` returns `*this` unchanged if already that dtype; otherwise allocates a converted storage and runs `primitives<D>::convert` via `DEVICE_DISPATCH`. Only the float16/float32/bfloat16 pairings are implemented; anything else throws (`storage_view.cc:98-126`). `to_float16`/`to_float32` are thin wrappers.
- `move_to(device, dtype)` converts dtype first (if needed) then device, reassigning `*this` (`storage_view.cc:136-142`).

### allocator acquisition

The storage does not own an allocator until it allocates: `reserve` lazily binds `_allocator = &get_allocator(_device)` on first allocation (`storage_view.cc:173`). `release()` frees through that allocator at `_device_index` and nulls everything (`storage_view.cc:154-162`); the destructor calls `release()` (`storage_view.cc:88-90`). Caching allocators are what make buffer reuse cheap (section 3).

## 3. The performance contract

Avoiding allocation churn is the entire point of separating `_allocated_size` from `_size`. The reuse paths:

- **Shrinking or re-fitting is free.** `reserve(size)` early-returns when `size <= _allocated_size` (`storage_view.cc:167-168`), so a `StorageView` reused across loop iterations with a varying-but-bounded size allocates at most once (at its high-water mark).
- **Capacity is preserved across `clear()`.** `clear()` zeroes `_size` and `_shape` but leaves `_data`/`_allocated_size` intact — "memory is still reserved" (`storage_view.h:122`, `storage_view.cc:148-152`). Only `release()` frees.
- **Caching allocators reuse buffers.** When a (re)allocation is unavoidable, `get_allocator(_device)` hands back a caching allocator so the underlying device buffer is recycled rather than returned to the OS/driver.

Per `CLAUDE.md`: resizing smaller does not reallocate, caching allocators reuse buffers, and **allocation churn should be treated as a bug**. The performance-critical idiom is to keep a long-lived `StorageView` and `resize`/`copy_from` into it, never reconstructing it per call.

## 4. Why dtype/device are runtime-resolved

`_dtype` and `_device` are plain runtime fields (`storage_view.h:259-260`), not template parameters. This enables heterogeneous collections (point 3 of the class comment) and a flag-free public header, but it means every operation that needs the concrete C++ type or device-specific code path must **dispatch at runtime**. That is exactly why the dispatch macros exist and are used throughout this file:

- `TYPE_DISPATCH(_dtype, ...)` — picks the C++ type `T` from the runtime `DataType` (e.g. `item_size`, the typeless `view`, `copy_from`, printing) (`storage_view.cc:187`, `431`, `409`, `503`).
- `DEVICE_DISPATCH(_device, ...)` — binds `constexpr Device D` to call `primitives<D>::…` (e.g. `fill`, `convert`, `copy`) (`storage_view.cc:103`, `437`, `479`).
- `DEVICE_AND_TYPE_DISPATCH(_device, _dtype, ...)` — both at once (`zero`, `scalar_at`) (`storage_view.cc:442`, `416`).
- `ASSERT_DTYPE` guards `data<T>()` so a typed access against the wrong runtime dtype throws instead of silently reinterpreting bytes (`storage_view.h:13-19`, `storage_view.cc:356`).

See `dispatch-and-op-implementation.md` for how these macros expand and how ops layer dispatch on top of `StorageView`.

### Relevance to the Metal backend

On `Device::METAL`, a `StorageView`'s buffer is a shared-storage `MTLBuffer` whose `contents` pointer is CPU-addressable thanks to Apple Silicon's **unified memory**. That CPU-addressable pointer satisfies the same pointer-based `Allocator`/`StorageView` contract the CPU path expects, which is what lets the (CPU-bound) reference kernels operate directly on Metal-resident data. Allocation is routed to the **real Metal allocator** (not CPU memory) because `src/allocator.cc` and `src/devices.cc` early-return for `Device::METAL` — so `reserve`/`release` here hit `MTLBuffer`s, while compute dispatch is bound to the CPU case in `device_dispatch.h`. Host↔Metal copies in `copy_from` call `metal::flush()` first so queued GPU writes land before the CPU touches either buffer (`storage_view.cc:452-459`). See the `apple-silicon` skill's `storage-and-synchronization.md` for the buffer storage modes and CPU↔GPU synchronization details.

Upstream's `Device::MPS` StorageViews are also shared-`MTLBuffer` `contents` pointers, but with the opposite dispatch: `_device == MPS` binds a real `D = Device::MPS`, so `fill`/`convert`/`copy` run `primitives<Device::MPS>`, and host copies go through `cross_device_primitives<Device::CPU/MPS, ...>` (`storage_view.cc:467-471`). A Metal↔MPS copy is not supported and throws.
