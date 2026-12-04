# Metal Backend — Open Follow-ups

Prepared upstream contributions and optional writeup/discussion follow-ups live here.
The fork's ranked engineering backlog lives in
[`METAL_NEXT_STEPS.md`](../../METAL_NEXT_STEPS.md).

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

**Handoff recorded 2026-12-03. Ready locally; not pushed or submitted as a PR.**

- Branch: `tests/mps-kv-beam-reorder-2163`
- Commit: `fc434621` — `Test MPS beam cache reordering across spare capacity and growth`
- Base: upstream [PR #2163](https://github.com/OpenNMT/CTranslate2/pull/2163),
  exact head `1c98da4ba20920fc0aa67d6f45eb9039a6754b21`. This contribution depends on
  that draft PR's MPS cache implementation; it is not based directly on upstream master.
- Existing worktree: `/private/tmp/ct2-pr2163`. The local Git branch and commit are
  the durable recovery points; do not depend on temporary worktree or log files surviving.
- Already published: [profiling report and synthetic reproduction](https://github.com/OpenNMT/CTranslate2/pull/2163#issuecomment-7402134871).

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

**Next action:** check the author's response on #2163 and coordinate sharing this
coverage/benchmark commit. If the PR has moved, adapt and rerun against its new head.
A later optimization should avoid gathering unused cache capacity while preserving
room for appends. The earlier 512-to-128 allocation-block change was a diagnostic
probe only, not an approved general solution.

Recovery and inspection:

```bash
git show --stat fc434621
git diff 1c98da4b..tests/mps-kv-beam-reorder-2163 -- tests/ docs/mps_decoder_inference.md
```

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
