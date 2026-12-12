# Metal Backend — Open Follow-ups

Prepared upstream contributions and optional writeup/discussion follow-ups live here.
The fork's ranked engineering backlog lives in
[`METAL_NEXT_STEPS.md`](../../METAL_NEXT_STEPS.md).

## Open upstream threads (as of 2026-12-11)

| Thread                                                                              | What                                                                     | Waiting on             |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------- |
| [#1923](https://github.com/OpenNMT/CTranslate2/pull/1923)                           | Review of the suppression-token speedup, plus two commits on the fork    | rjames-0 / maintainers |
| [TBO22/CTranslate2#5](https://github.com/TBO22/CTranslate2/pull/5)                  | MPS KV-cache beam-reorder tests and benchmark for #2163                  | TBO22                  |
| [#2018](https://github.com/OpenNMT/CTranslate2/pull/2018)                           | Beam-search logits findings and patch (comment)                          | Author / maintainers   |
| [#2063](https://github.com/OpenNMT/CTranslate2/issues/2063)                         | Apple Silicon threading sweep (comment)                                  | Replies                |
| [#2165](https://github.com/OpenNMT/CTranslate2/issues/2165#issuecomment-7636048302) | Gemma 2 status: asked TBO22 to split softcap + window fixes out of #2163 | TBO22                  |

Candidate next issues, triaged 2026-12-11: #2206 (batch jobs continue after a call throws;
needs a maintainer answer on wait-then-rethrow before a PR), #2209 (macOS release-gate
CPU noise; a measurement comment drawing on the #2063 thread sweep), #1736 / PR #1739
(Python profiler access; design comment first, since wheels build without
`ENABLE_PROFILING`). A #2206 comment proposing wait-then-rethrow is drafted (not posted).

#2165 is not resolved: #2164 fixed Gemma 3 query scaling and RoPE scaling and Gemma 2
query scaling and final softcapping, but Gemma 2 `attn_logit_softcapping` (unimplemented
in CT2; Gemma 2 configs use 50.0) and Gemma 2 `sliding_window` (not exported) remain.
#2163 implements both (generic `dot_product_attention` softcap; shared
`_set_decoder_attention_windows`). The #2188 tests disable attention softcapping, so they
don't cover full Gemma 2 fidelity. Offered to extend them if TBO22 splits the fixes out.

Fork sync: upstream `master` through `7e2abe65` (v4.9.2) was merged into the fork's
`main` via [eaglstun/CTranslate2#11](https://github.com/eaglstun/CTranslate2/pull/11)
(`d5a1c214`) on 2026-12-11. The fork's `master` branch is still a stale mirror at 4.8.1,
and the fork CI triggers on `master`, so it does not run for PRs into `main`.

## Prepared contribution: PR #2018 beam-search logits

**Handoff recorded 2026-12-03. Code ready locally; branch not pushed. Findings and patch posted to the existing PR.**

- Branch: `tests/beam-logits-2018`; worktree: `/private/tmp/ct2-pr2018`.
- Base: upstream master `f06e9845`.
- Tests: `a1068f12` — six download-free cases in `tests/decoding_test.cc`.
  This test-only commit intentionally fails before the fix.
- Fix: `a21673ea` — select the actual parent row using `gather_indices`, construct
  an explicit one-row result vector, and copy rows shared by finished hypotheses.
- Related [PR #2018](https://github.com/OpenNMT/CTranslate2/pull/2018), reviewed head
  `70af98bc921b114139cf9c1eb129bd7393d6bdd7`.

The maintainer requested independent logits checks with multiple batches/beams and
hypotheses finishing immediately and later. Tests also force parent-rank changes,
multiple children from one parent, batch compaction, and both CPU first-step expansion
paths. Expected logits are recomputed from returned hypothesis prefixes, not gathered
from the search's own row indices.

On current upstream, all six fail. Applying #2018's proposed replacement line to that
same base also fails all six: passing a `StorageView` to the result vector constructor
converts through bool and creates an empty row. Fixing construction but selecting by
candidate rank fails four cases; selecting the correct parent but moving its row fails
four shared-parent cases. The final fix passes all six and the full CPU suite:
**377 passed, 16 skipped**, Release Accelerate/Ruy on M4 Max. GPU execution was not
validated for this contribution. AI assistance is disclosed in both commits.

**Published:** [findings, full regression-test patch, fix, and AI disclosure](https://github.com/OpenNMT/CTranslate2/pull/2018#issuecomment-7402773289).

**Next action:** check the author/maintainer response and coordinate adoption. The two
commits allow taking coverage separately from the fix; do not assume the original
one-line change is sufficient. No separate PR has been opened. Local branch/commit
objects are the recovery points if the temporary worktree or validation logs disappear.

## Prepared contribution: upstream PR #2163 cache-reordering coverage

**Handoff recorded 2026-12-03. Submitted 2026-12-11 as TBO22/CTranslate2#5 (see below).**

- Branch: `tests/mps-kv-beam-reorder-2163`
- Commit: `fc434621` — `Test MPS beam cache reordering across spare capacity and growth`
- Base: upstream [PR #2163](https://github.com/OpenNMT/CTranslate2/pull/2163),
  exact head `1c98da4ba20920fc0aa67d6f45eb9039a6754b21`. This contribution depends on
  that draft PR's MPS cache implementation; it is not based directly on upstream master.
- Existing worktree: `/private/tmp/ct2-pr2163`. The local Git branch and commit are
  the durable recovery points; do not depend on temporary worktree or log files surviving.
- Already published: [profiling report and synthetic reproduction](https://github.com/OpenNMT/CTranslate2/pull/2163#issuecomment-7402134871).

**Rebased 2026-12-11 onto the moved PR head.** On 2026-12-11 TBO22 merged nerln's encoder
prefill kernel (TBO22/CTranslate2#4) into the PR, moving its head to `42c90f7d`, and
named "the decoder KV gathering overhead" as a useful next target. The commit
cherry-picked cleanly (auto-merged in `tests/mps_flash_attention_test.cc` and
`docs/mps_decoder_inference.md`):

- Branch: `tests/mps-kv-beam-reorder-2163-v2`, commit `64a495a6` (amended from `b0469eda` to
  restate validation for the new head), on `42c90f7d`. Pushed to the fork as
  `origin/tests/mps-kv-beam-reorder-2163`.
  The original branch/commit above is kept unchanged as a recovery point.
- The Dec 3 `/private/tmp/ct2-pr2163` worktree was wiped by temp cleanup on 2026-12-08
  (only an empty `build-mps/` remained); the v2 build used a scratchpad worktree.
- Build: Release, `WITH_MPS=ON WITH_ACCELERATE=ON WITH_RUY=ON WITH_MKL=OFF`
  `OPENMP_RUNTIME=NONE BUILD_TESTS=ON BUILD_CLI=OFF`, plus
  `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` (CMake 4 rejects ruy's vendored `clog`).
  `DYLD_PRINT_LIBRARIES` confirmed the test binary loaded the worktree's own dylib.
- M4 Max, 64 GiB, macOS 27.2.1, one run: **655 native tests passed, 28 skipped, 0
  failed** (TBO22 reported 645 passed / 28 skipped on `42c90f7d`; +10 are ours). All 10
  `MPS/CacheBeamReorderTest.*` cases pass.
- `benchmark_mps kv-beam-reorder` (one invocation, 7 trials × 50 samples each, median
  with min–max): at live=16, gather cost tracks capacity, not live length:
  capacity 16 → 0.061 ms (0.052–0.077), 512 → 0.374 ms (0.350–0.448),
  1024 → 0.659 ms (0.630–0.681), 2048 → 1.372 ms (1.312–1.524). Live=64 and 128 at
  capacity 512 measure 0.350 and 0.364 ms, both about equal to live=16.

The commit adds 10 download-free cases in `tests/mps_flash_attention_test.cc`.
They exercise the production `Decoder::update_state` path with duplicated/reordered
beams, poisoned spare capacity, distinct subsequent appends, and cache growth across
512 positions. Formats: FP16, BF16, packed INT4/INT5/INT8. Host references independently
check live K/V history and attention; padding contents are deliberately not contractual.

It also adds `benchmark_mps kv-beam-reorder` and reproduction instructions in
`docs/mps_decoder_inference.md`. The benchmark measures both K and V gathers for
five beams, 20 heads, depth 64, and several live lengths/reserved capacities. Each
shape has seven trials of 50 samples after warm-up, reporting median/min/max.
Tightly sized storage is a reference layout, not a shipped live-prefix optimization.

Validation on M4 Max, 64 GiB, macOS 27.2.1, Release MPS/Accelerate/Ruy:
**654 native tests passed, 28 skipped**. Deliberately skipping key-cache beam reordering
made the new test fail; the production source was restored. No production runtime
change is included. AI assistance is disclosed in the commit message.

**Submitted 2026-12-11 as [TBO22/CTranslate2#5](https://github.com/TBO22/CTranslate2/pull/5)**
against `feature/mps-flash-attention-int4-moe`. **Next action:** watch #5 for TBO22's review;
if the PR head moves past `42c90f7d` before merge, rebase and rerun.
A later optimization should avoid gathering unused cache capacity while preserving
room for appends. The earlier 512-to-128 allocation-block change was a diagnostic
probe only, not an approved general solution.

Recovery and inspection:

```bash
git show --stat fc434621
git diff 1c98da4b..tests/mps-kv-beam-reorder-2163 -- tests/ docs/mps_decoder_inference.md
```

## Merged fix: #2190 MPS `Translator` logits (PR #2210)

**Opened 2026-12-11 as [OpenNMT/CTranslate2#2210](https://github.com/OpenNMT/CTranslate2/pull/2210);
merged by jordimas 2026-12-12 03:32 UTC (2026-12-11 20:32 MST), which closed issue #2190 as
completed.**

- Branch: `fix/mps-translator-logits-sync-2190`, commit `7e9f3efa`, on upstream `master`
  `7e2abe65`. Pushed to the fork.
- Fix: `EncoderDecoderReplica::run_translation` synchronizes the device stream after
  `decode()` when `return_logits_vocab` is set, matching #2188's `Generator` fix. It runs
  inside the scoped device setter, which matters for CUDA.
- Test: `test_mps_return_logits_vocab_matches_cpu` in `python/tests/test_translator.py`
  (opt-in `CT2_TEST_MPS=1`), 50 repeated requests compared with CPU.
- M4 Max, Release, one session: the #2190 reproduction went from 82/100 all-zero
  logits steps to 0/5,000 after the fix (non-zero steps match CPU within 3.8e-06). The
  new test fails with the fix reverted (43/43 mismatched). `test_translator.py` with MPS:
  61 passed, 3 skipped; C++ suite: 608 passed, 31 skipped. One early run of the new test
  failed on what should have been the fixed build, with no output captured; 40
  consecutive runs since passed. The PR description discloses this.
- Not included: `WhisperReplica::generate` has the same missing sync, but zeroed logits
  did not reproduce there (0/100, large-v3 FP16 on MPS).
- Gotchas: the Python suite silently skips without the downloaded
  `tests/data/models/transliteration-aren-all` fixture (CI's S3 URL). Run pytest from
  `python/tests`, not `python/`, or it imports the source package without the extension.

**Done.** Possible follow-up: the same missing sync in `WhisperReplica::generate` (above),
if it ever reproduces.

## Posted review: PR #1923 suppression-token speedup (#1566)

**Posted 2026-12-11:
[review comment](https://github.com/OpenNMT/CTranslate2/pull/1923#issuecomment-7635632174).**
rjames-0's PR had had no review since 2025-10-31.

- Branch: `review/pr-1923-on-master`, pushed to the fork: the PR merged onto `7e2abe65`
  (`1e68a17e`), a device-side `DisableTokens` test (`19aa0a79`), and dropping the
  sort/unique in `apply()` (`c91188b8`). Upstream head of the PR: `0b81fb28`.
- The changed path only runs off the CPU (CUDA, ROCm, MPS); on CPU `add()` writes logits
  directly. MPS exercises it.
- Micro-benchmark (C++ program linking each build; one decode step of `SuppressTokens` +
  `SuppressTokensBegin` + `apply()` on `[rows, 51866]` MPS logits; medians across runs):
  - add phase, 89 ids (large-v3 default + EOT): `master` 765 µs → PR 15.7 µs at 80 rows;
    2,504 → 31.8 µs at 160 rows. `master` grows quadratically, the PR linearly.
  - 845 ids (the PR author's size), total per step: 56.9 ms → 1.45 ms at 80 rows;
    268 ms → 2.8 ms at 160 rows.
  - Dropping sort/unique, CPU cost per step (adds + `apply()` call, sync excluded):
    89 ids at 80 rows 100 → 37 µs; 845 ids at 80 rows 1,208 → 189 µs. Duplicates are
    safe because the CUDA (`thrust::fill` through a permutation iterator) and MPS
    (`y[indices[gid]] = value`) fills only write a constant. ROCm not checked.
  - Checking the token id once per `add(token_id)` instead of per row saved about 5% at
    80–160 rows and was slower at 5 rows; reverted, not committed.
- Whisper large-v3 FP16 on MPS, beam 5: token ids identical between `master`, the PR and
  the no-sort variant. End-to-end timings were not reportable: DrawThings held 19 GB
  and the machine swapped about 30 GB, giving 67–84 s outliers at batch 16 (normal ~13 s).
- C++ suite with the PR and the new test: 609 passed, 31 skipped.

**Next action:** watch #1923 for the author's response; if they adopt `c91188b8`, check
the result on their branch.

The two optional follow-ups below were last reviewed after M18 on 2026-08-28.

## 1. Deep-dive writeup (portfolio value)

The perf-investigation arc is good content: profiling a real LLM and finding the `Add`
op had silently never been on the GPU (27× fp16 blowup); trying command-buffer reuse —
the "obvious" lever — and **measuring it neutral-to-negative** because batching kills
CPU/GPU overlap; then the M16 fused-attention and M17 Whisper wins where the real
culprits (per-batch-index MPS encodes; a CPU-reference `Transpose` draining the queue
~128×/token; a single-threaded gather) were nothing the priors predicted; then M18
showed why changing the KV-cache layout beat both attempted Concat micro-optimizations.
The through-line — _measure, don't guess_ — is a better story than a clean win.

Home is already scaffolded: `ai.ericeaglstun.com` has a `deep-dives/` Apple-Silicon
porting series (`~/Documents/web/ericeaglstun-ai/content/deep-dives/`:
`porting-ml-to-apple-silicon.md`, `reviving-pulse-apple-silicon.md`,
`audiocraft-apple-silicon.md`). The CTranslate2 Metal backend slots in as the next
entry and links straight into the existing glossary terms (`metal`, `mps`, `cuda`,
`tensor`).

## 2. Upstream Discussion (only if there's appetite)

If upstreaming is ever worth pursuing, open a GitHub **Discussion first — not a PR**:
"Working Metal backend, fp32/fp16/int8 end-to-end, parity with CPU on the op suite,
here's the design — is there appetite, and in what shape?" Costs an afternoon and tells
you whether a salami-sliced upstream attempt is even open. Per
[`CONTRIBUTING.md`](../../CONTRIBUTING.md) the work
must be disclosed as AI-assisted and every load-bearing choice defensible cold — the
unified-memory pointer contract, why METAL binds to the CPU dispatch case (avoiding ~50
dispatch-site instantiations), and the `allocator.cc` / `devices.cc` early-returns for
`Device::METAL`. All three are documented in
[`METAL_BACKEND.md`](../../METAL_BACKEND.md).
