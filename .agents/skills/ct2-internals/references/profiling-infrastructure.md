---
topic_id: "v2:BHAJ"
topic_path: "ct2-internals/core-compute"
semantic_id: "QkLK5QDnRkqkO70JmRt9hdkX6hEncAAL"
related_ids:
  - "gwLDlSHhV0kVo00JFv7tjJ8maPEzQAAC"
  - "EhvL-omFBso0Iq2x60oyOP-D4jBlEAAB"
---
# Profiling infrastructure

The integrated profiler behind `--log_profiling`: a compile-time-gated, RAII scoped-timer
system with per-name aggregation, plus the `--log_throughput` tokens/sec metric. These two
CLI flags are the numbers maintainers use to gate performance changes (CLAUDE.md).

**Sources (all citations from real lines):**

- `include/ctranslate2/profiler.h` (the `PROFILE` macro + public API)
- `src/profiler.cc` (both builds: stub and real)
- `cli/translator.cc` (the CLI surface), `include/ctranslate2/translator.h` (`ExecutionStats`)
- `CMakeLists.txt:22,34-36` (`ENABLE_PROFILING` → `-DCT2_ENABLE_PROFILING`)

## 1. Compile flag and zero-cost when off

CMake `ENABLE_PROFILING` (default OFF, `CMakeLists.txt:22`) defines
`CT2_ENABLE_PROFILING` (`:34-36`). Without it:

- `PROFILE(NAME)` expands to `do {} while(0)` (`profiler.h:27`) — **zero cost**, the name
  string isn't even constructed.
- `init_profiling` **throws** "CTranslate2 was not compiled with profiling support"
  (`profiler.cc:9-12`); `dump_profiling` silently no-ops (`:14-15`). So `--log_profiling`
  on a normal build fails loudly at startup, not quietly with empty output.

`PROFILE_FUN` (`profiler.h:30`) is the file:function variant and survives both builds.

## 2. PROFILE() mechanics (profiling build)

`PROFILE("Add")` declares a stack `ScopeProfiler` (`profiler.h:12`); ~55 files in `src/`
carry one, typically as the first line of an op's `operator()` (`src/ops/add.cc:13`,
`concat.cc:18`, …). Mechanics in `src/profiler.cc`:

- A single global `Profiler` exists between `init_profiling`/`dump_profiling`
  (`profiler.cc:130-142`); if it's absent every `ScopeProfiler` is a no-op (`:165-166`, `:175-176`).
- **Nesting** is tracked with a `thread_local ScopeProfiler* current_scope` (`:162`); the
  destructor adds the elapsed time to its own name and _subtracts_ it from the parent's
  self-time (`Profiler::add_scope_time`, `:70-81`) — so the table separates time-in-scope from
  time-in-scope-and-callees.
- **Aggregation is by name across all threads** (mutex-guarded map, `:49-50,73`): two ops
  with the same `PROFILE` string accumulate together ("Times of profilers created in
  different threads with the same name are accumulated", `profiler.h:14`).
- **Device sync**: both constructor and destructor call
  `synchronize_stream(profiler->device())` (`:169,177`) so async GPU work is charged to
  the op that issued it. This is also why profiling distorts pipelined backends: it
  serializes the stream at every scope boundary. On `Device::MPS` this is `mps::synchronize()`,
  which waits only on the calling thread's MPS stream; MPS also keeps its own counters
  behind `CT2_MPS_PROFILE` (`src/mps/utils.mm:135-138`).

## 3. Output format

`dump_profiling(os)` (`Profiler::dump`, `:83-126,137-142`) sorts by self-time descending and prints one row
per name:

```text
 %self  %total  %cum  name  self_ms
```

i.e. self-time ratio, self+callees ratio, running cumulative self ratio, the scope name
(left-padded to the longest), and self-time in ms (`:117-124`). The denominator is wall
time since `init_profiling` **multiplied by `num_threads`** (`:87-89`) — pass the worker
count (the CLI passes `translator_pool.num_replicas()`, `cli/translator.cc:186`) or the
percentages are inflated. `dump_profiling` destroys the profiler after printing (`:140`).

## 4. CLI surface and the throughput metric

`cli/translator.cc` (installed as `ct2-translator`):

- `--log_profiling` (`:24`) → `init_profiling(device, num_replicas)` before the run
  (`:184-186`) and `dump_profiling(std::cerr)` after (`:248-249`).
- `--log_throughput` (`:22`) → prints `stats.num_tokens / (stats.total_time_in_ms / 1000)`
  to stderr (`:258-259`). `ExecutionStats` (`translator.h:9-13`) is filled by the
  file-translation writer: `num_tokens += hypotheses[0].size()` per example
  (`translator.h:176-182`) — i.e. **generated target tokens of the best hypothesis**, over
  end-to-end wall time including batching/IO (`:190-208`). Higher is better; compare runs
  on identical inputs only, since tokenization and output length change the numerator.

Python exposure: `init_profiling`/`dump_profiling` are not bound in `python/cpp/`. Instead,
in a profiling build, **`CT2_AUTO_PROFILE=<device>`** starts a profiler at library load
(`init_profiling(str_to_device(env), 1)`) and dumps it to stderr at process exit — the way to
profile from Python or any embedding (`AutoProfile`, `profiler.cc:145-159`). The device
picks the sync behavior: `cpu` keeps GPU submission asynchronous (wall-clock attribution;
queue stalls land in whichever scope flushes), a GPU device syncs at every scope boundary.

The CLI also accepts `--device mps` and an `--mps_compute_type` override
(`cli/translator.cc:33`, `:47-48`, `:144-147`).

## 5. Complementing per-op GPU timing

This profiler answers "where does wall time go across the whole engine" with op-name
granularity, at the price of a stream sync per scope. It cannot separate kernel time from
dispatch/commit overhead inside one op — for that the Metal work uses targeted
micro-benchmarks (`tests/metal_test.cc` `DISABLED_Benchmark*` cases) and signpost/capture
tooling; see the apple-silicon skill's `benchmarking-and-profiling.md`. Use both: this
table to find the hot op, the GPU tools to explain it.

### Relevance to the Metal backend

- The per-scope `synchronize_stream` (`profiler.cc:169,177`) maps to a full
  `metal::synchronize()` on Metal — profiling **destroys the async-commit overlap** that
  the backend's perf depends on, so absolute Metal numbers under `--log_profiling` are
  pessimistic; trust the _ranking_, not the magnitudes.
- A `metal::`-routed op still gets charged correctly (the `PROFILE` sits in the shared
  `operator()` before the device check — e.g. `softmax.cc` profiles before routing).
- For decode-loop analysis prefer `--log_throughput` deltas + the metal_test
  micro-benchmarks; reserve this profiler for CPU-reference-path hotspot hunting.
- `CT2_AUTO_PROFILE=cpu` vs `=metal` is the Python-side A/B: `cpu` keeps the Metal command
  buffers async (so time lands in the scope that flushes), `metal` gives per-op
  GPU-inclusive times at the cost of overlap.
