---
topic_id: "v2:BDJE"
topic_path: "ct2-internals/python-bindings"
semantic_id: "JQLTUYhuR-u0i0QD12F_6Lwj8PvH4AAI"
related_ids:
  - "ZQLzgYtjZ6_Am0WD5ifXvL-t9drNYAAL"
  - "JRJy142AR2s7o8UL1Gttqbc3-djlQAAC"
---
# Python bindings architecture

How `python/cpp/*.cc` wraps the C++ engine into the `ctranslate2` package: module layout,
the GIL discipline, the async-result wrappers, the StorageView array-interface bridge, and
the build linkage reality (the extension links the _installed_ `libctranslate2`).

**Sources (all citations from real lines):**

- `python/cpp/module.cc` (the `_ext` module), `python/cpp/utils.h` (`AsyncResult`, resolvers)
- `python/cpp/replica_pool.h` (`ReplicaPoolHelper` — shared base of the replica-pool wrappers)
- `python/cpp/translator.cc`, `generator.cc`, `encoder.cc`, `whisper.cc`, `storage_view.cc`, `logging.cc`, `python/cpp/drama3.cc`
- `python/setup.py` (linkage), `python/tools/prepare_build_environment_macos.sh` (stock wheel flags), `tests/downstream/README.md` (the install-into-consumers rig)

## 1. Module layout

`PYBIND11_MODULE(_ext, m)` (`module.cc:48-98`) registers a handful of free functions
(`contains_model`, `get_cuda_device_count`, `get_mps_device_count` (`module.cc:59-62`),
`get_supported_compute_types` — built from the `mayiuse_*` capability queries,
`module.cc:13-45` — and `set_random_seed`), then calls one `register_*` per translation
unit: logging, storage_view, translation/scoring/generation results, translator,
generator, encoder, drama3, whisper, wav2vec2(+bert), mpi (`module.cc:84-97`). The
pure-Python package re-exports `_ext` (importing `get_mps_device_count` only if the
build has it, `python/ctranslate2/__init__.py:55-58`) and adds the converters/specs on top.

The replica-pool model classes all have the same shape: a `*Wrapper` class deriving from
`ReplicaPoolHelper<T>` (e.g. `TranslatorWrapper : ReplicaPoolHelper<Translator>`,
`python/cpp/translator.cc:24`). `ReplicaPoolHelper` (`python/cpp/replica_pool.h:39-195`) owns the
ctor argument mapping — `inter_threads` → `model_loader.num_replicas_per_device`,
`intra_threads` → `_pool_config.num_threads_per_replica`, `compute_type` (string OR
per-device dict) via `ComputeTypeResolver` (`:57-66`, resolvers in `python/cpp/utils.h:28-60`) — plus
the `unload_model`/`load_model` CPU-cache dance (`:110-157`) guarded by a `shared_mutex`
(readers = inference calls, writer = load/unload, `:169-172`). The `files` ctor arg builds
a `ModelMemoryReader` so a model can be loaded from in-memory bytes (`:11-36`).
**Exception:** the experimental `Drama3` TTS class binds `models::Drama3` directly with its
own `py::init` and per-method GIL releases, not through `ReplicaPoolHelper`
(`python/cpp/drama3.cc:67-75`).

## 2. The GIL story

Three distinct release points, all real:

1. **Blocking method calls** use `py::call_guard<py::gil_scoped_release>()` on the `def`
   (e.g. `translate_batch` at `python/cpp/translator.cc:368`, same pattern in
   `python/cpp/generator.cc:215`, `python/cpp/encoder.cc:129`, `python/cpp/whisper.cc:229`,
   `python/cpp/storage_view.cc:213`) — the GIL is dropped for the
   whole C++ call, so worker threads and other Python threads run freely.
2. **`AsyncResult<T>::result()`** re-acquires lazily: it releases the GIL only around
   `_future.get()` (`python/cpp/utils.h:70-85`), catching the exception into an `exception_ptr` and
   rethrowing once the GIL is back.
3. **Model load/unload**: `ReplicaPoolHelper`'s constructor and destructor both take
   `gil_scoped_release` (`python/cpp/replica_pool.h:55,73`) — model loading is long.

Inverse direction: the streaming `callback` option is a `std::function` wrapping a Python
callable (`python/cpp/translator.cc:152,181`); pybind11's functional caster re-acquires the GIL when
the decode loop invokes it from a worker thread.

## 3. Async results

`asynchronous=True` doesn't change the C++ call — `maybe_wait_on_futures`
(`python/cpp/utils.h:108-120`) either drains the `std::future`s (sync) or moves each into an
`AsyncResult<T>` (`python/cpp/utils.h:62-97`) exposing `.result()` (blocking, rethrows) and `.done()`
(non-blocking poll, `:87-90`). `declare_async_wrapper` (`python/cpp/utils.h:122-134`) stamps out the
Python classes (`AsyncTranslationResult` etc., declared in each `register_*`).

## 4. StorageView exposure

`python/cpp/storage_view.cc` exposes `DataType`, `Device`, and `StorageView` via the
**array interface protocols, not DLPack**:

- `StorageView.from_array(obj)` reads `__array_interface__` or
  `__cuda_array_interface__` (`python/cpp/storage_view.cc:58-85`) — zero-copy view over the caller's
  memory (`view.view((void*)ptr, shape)`, `:82-84`; `py::keep_alive` ties lifetimes,
  `:144-145`). Non-contiguous and read-only arrays are rejected (`:70-71,79-80`).
- `__array_interface__` / `__cuda_array_interface__` properties (`:176-191`) export the
  raw pointer + typestr so numpy/torch wrap it without copy. `__array_interface__`
  refuses only CUDA storage (`:177-179`); `__cuda_array_interface__` refuses CPU and,
  since the v4.9 merge, any non-CUDA device (`:184-189`).
- Methods `to(dtype)` and `to_device(device)` (`:205-241`) copy-convert and synchronize.
- **The Python `Device` enum has `cpu`, `cuda`, and `mps`** (`python/cpp/storage_view.cc:109-113`).
  `mps` is upstream's `Device::MPS`; the fork's `Device::METAL` is **not** in the enum, so
  Python code addresses Metal models only via the constructor `device="metal"` string
  (`str_to_device`, `src/devices.cc:39`).

## 5. Build linkage reality

The extension is **not** self-contained: `setup.py` compiles `python/cpp/*.cc` and links
`libraries=["ctranslate2"]` (`Extension`, `setup.py:73-81`) against a prebuilt install.
`CTRANSLATE2_ROOT` is honored by `_maybe_add_library_root("CTRANSLATE2")` (`setup.py:39-50`),
adding `$ROOT/include` and the first existing `$ROOT/lib{,64}`. Since the v4.9 merge
that lib dir is **also baked in as an rpath** on macOS and Linux (`_add_library_dir` /
`library_rpaths`, `setup.py:13-20`, emitted at `:58-59` and `:69-70`), ahead of the
fallback `-Wl,-rpath,/usr/local/lib` (`:60`). Linux builds also strip debug info from
`_ext` (`-g0`, `--strip-debug`, `setup.py:67-68`). Consequences (the CLAUDE.md rule):

- A C++ change is invisible from Python until the C++ library is rebuilt/installed **and**
  the wheel is rebuilt against it.
- At import time the loader must find `libctranslate2` on an rpath. A wheel built with
  `CTRANSLATE2_ROOT=<prefix>` now carries `<prefix>/lib` itself; a wheel built without it
  relies on `/usr/local/lib` or `DYLD_LIBRARY_PATH` (and SIP strips the latter through
  `/usr/bin/env`).
- This project's downstream rig automates the rebuild: build → `cmake --install` to a
  pinned prefix → rebuild wheel with `CTRANSLATE2_ROOT=<prefix>` → `uv pip` force-reinstall
  into each consumer venv, plus an `install_name_tool -add_rpath` step
  (`tests/downstream/README.md:17-22`). Given the setup.py change, that rpath patch is
  **likely redundant now**. The script's `fix_rpath` is idempotent (it skips if `otool`
  already shows the path), so it should no-op. This is from reading the code, not
  verified by a run.

**Stock wheels vs. this fork.** The official macOS arm64 wheel is built with
`-DWITH_MPS=ON` (not `WITH_METAL`, `python/tools/prepare_build_environment_macos.sh:28`),
so a pip-installed `ctranslate2` exposes `device="mps"`. `device="metal"` needs a local
fork build installed as above; otherwise `str_to_device` throws "not compiled with Metal
support" (`src/devices.cc:39-43`).

### Relevance to the Metal backend

- The Python surface needs **zero Metal-specific bindings**: `device="metal"` flows as a
  string through `str_to_device` in `ReplicaPoolHelper` (`python/cpp/replica_pool.h:57`),
  and `get_supported_compute_types("metal")` works through the same `mayiuse_*` queries.
  Upstream MPS needed a little more Python surface (the `Device.mps` enum value,
  `get_mps_device_count`). That is because `Device::MPS` is a real device with its own
  allocator, `primitives<Device::MPS>` (`src/mps/primitives.mm`) and per-op `*_mps.mm`
  kernels (throwing stubs for unported ops, `src/mps/ops_stubs.mm`), the opposite of
  Metal's CPU-bound dispatch.
- `StorageView.__array_interface__` works on Metal-resident tensors _because of unified
  memory_ — the buffer pointer is CPU-addressable — and the property only refuses CUDA
  storage (`view.device() == Device::CUDA` is false → CPU path), so numpy
  reads Metal buffers directly; ensure GPU work is flushed first (the
  `metal::flush()` coherence rule in dispatch-and-op-implementation.md §3).
  `__cuda_array_interface__` now raises for Metal (and MPS) storage.
- The wheel-rebuild rule bites hardest here: Metal kernel changes live in
  `libctranslate2.dylib`, so a stale consumer venv silently runs old kernels — the
  downstream rig's force-reinstall exists because of this. A stock PyPI wheel in the same
  venv would silently shadow the fork build and drop `metal` support entirely.
