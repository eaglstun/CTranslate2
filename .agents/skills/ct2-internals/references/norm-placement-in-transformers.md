---
topic_id: "v2:BGOL"
topic_path: "ct2-internals/normalization-ops"
semantic_id: "BxLjwoyEDOFYD_fvHWBrvb2i5CsDwAAB"
related_ids:
  - "BhKCyZ-lDGAdE9-vPWAp7bGi5L2DAAAL"
  - "AwrjSI2HXmZYK1XitWht_DUw6DqjgAAC"
---
# Norm placement in CTranslate2 transformers (pre / post / pre-post sandwich)

CT2-architecture reference (not an Apple/Metal topic — but the norms work spans both,
so it lives here next to `math-functions-and-numeric-parity.md`, which covers the
kernel-side numerics). This file is about **where** a LayerNorm/RMSNorm sits in a
transformer block, not how it's computed.

**Line numbers below verified 2026-12-11 against 9368204c** (`transformer.cc` and the
converter both drift often; re-grep the symbol before acting). Model-family attributions
are intentionally NOT asserted — grep `pre_post_layer_norm=` / `pre_norm=` in the
converter to map a line to a family yourself; the subagent that first surfaced these
guessed some names.

## The mental model

`specs/` declares what placement a model has → `converters/` sets it per architecture →
`src/layers/transformer.cc` executes it. **Placement is pure CPU-side orchestration**:
it only decides the _order_ in which the norm op is called. None of these branches care
whether the norm ran on CPU or the Metal GPU — so the Metal backend (`rms_norm.cc` /
`layer_norm.cc` routing into the kernel) is orthogonal to all of it.

## 1. C++ runtime — `src/layers/transformer.cc` (+ `include/ctranslate2/layers/transformer.h`)

Where placement actually executes.

**Pre vs post, per sublayer** — `FeedForwardNetwork`, gated by a `_pre_norm` bool:

```cpp
// transformer.cc
:13   , _pre_norm(pre_norm)
:23   if (_layer_norm && _pre_norm) { ... }   // norm BEFORE the sublayer (pre-norm)
:39   const bool fuse_post_norm = _layer_norm && !_pre_norm && !_tensor_parallel;
:53   if (_layer_norm && !_pre_norm && !fuse_post_norm) ...  // norm AFTER the sublayer (post-norm)
```

**Pre-post "sandwich" (norm both before AND after each sublayer)** — supported, and
detected at runtime by the presence of all four norm objects:

```cpp
// TransformerEncoderLayer::operator(), layers/transformer.cc:91  "Check if using pre_post_layer_norm pattern (T5Gemma style)"
const bool pre_post_layer_norm = _input_layer_norm && _post_attention_layer_norm
                              && _pre_feedforward_layer_norm && _post_feedforward_layer_norm;
:95   if (pre_post_layer_norm) { ... }         // the sandwich execution path
```

The four `*_layer_norm` fields are built via `build_optional_layer<LayerNorm>` at
`:73`–`:76` (encoder layer) and `:174`–`:180` (decoder layer) — they're optional,
so absence = the model doesn't use the sandwich. The decoder also has a
**parallel-residual / shared-norm** variant in the same file, keyed on
`_shared_layer_norm` (`:173`) / `_input_layer_norm`. (The decoder layer's own sandwich
check, keyed on just the two feed-forward norms, is at `:219`.)

**Post-norm fusion:** with post-norm and no tensor parallelism, the attention and FFN
output projections call `Dense::forward_with_post_layer_norm` (`layers/transformer.cc:39-43`,
`attention.cc:1020-1024`). Placement is unchanged, but on `Device::MPS` the bias, residual
add and LayerNorm become one fused kernel (`dense-layer-and-quantized-linear.md`). The
sandwich path likewise uses `LayerNorm::add_norm` (fused add+norm) at `:120`/`:288`.

## 2. Python specs — `python/ctranslate2/specs/transformer_spec.py`

The declarative layout the converter fills and the C++ loader reads — the source of
truth for a model's placement.

```python
:15   pre_norm: bool = True                  # encoder (docstring :42 "Enable the pre-norm ... architecture")
:122  pre_norm: bool = True                  # decoder
:35   pre_post_layer_norm: bool = False      # encoder (docstring :68 "Add post layer norm for each pre norm layer")
:146  pre_post_layer_norm: bool = False      # decoder
:144  parallel_residual: bool = False        # decoder
```

When `pre_post_layer_norm=True`, the spec creates four `common_spec.LayerNormSpec`
fields per layer (`input_/post_attention_/pre_feedforward_/post_feedforward_layer_norm`)
and `delattr`s the single per-sublayer `layer_norm` — matching the four-field detection
in the C++ layer above. Related: attention's own norm toggle is `has_norm` in
`attention_spec.py` (plus `qk_norm` / `v_norm`); the norm primitive is
`common_spec.LayerNormSpec`, which carries the `rms_norm` flag (RMSNorm vs LayerNorm).

## 3. Converters — `python/ctranslate2/converters/transformers.py`

Where each architecture _declares_ its placement. `pre_post_layer_norm=True` is set at
lines **2267, 2595, 2856, 4563, 4587, 4828** (verified 2026-12-11). Standard pre-norm models pass
`pre_norm=True` and post-norm models (e.g. BERT-style) pass `pre_norm=False`. Grep
`pre_norm=` / `pre_post_layer_norm=` to see which loader sets what.

---

### Relevance to the Metal backend

- **None of this is Metal's concern.** Placement is CPU orchestration that calls the norm
  op N times in some order; the op then routes to the GPU kernel (or CPU reference) via
  the usual `if (x.device()==METAL)` branch in `rms_norm.cc` / `layer_norm.cc`. A
  pre-post sandwich just means the same `metal::rms_norm` / `metal::layer_norm` entry
  point fires more times per block — no new kernel needed.
- **Coverage caveat that DOES touch Metal:** `layer_norm.cc` only routes the common case
  (last-axis, with gamma+beta) to the GPU kernel; general-axis / no-affine norms fall to
  the CPU reference (see the milestone notes). All the placement variants here use
  last-axis affine norms, so they hit the GPU path — but if a new arch needs a no-affine
  or non-last-axis norm, that's a CPU-reference fallback, not a placement issue.
- So a norms task that's really about _placement_ (pre/post/sandwich/parallel-residual)
  is done entirely in the three files above and never opens `src/metal/`. A norms task
  about the _kernel_ (parity, fp16, reductions) is the inverse — that lives in the
  **`apple-silicon` skill** (`math-functions-and-numeric-parity.md` and
  `simd-group-functions.md`), not here.
