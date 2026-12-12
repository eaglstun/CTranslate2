---
topic_id: "v2:BIBP"
topic_path: "ct2-internals/position-encodings"
semantic_id: "B1vnxgnBz3CVQwV79WRYXC--yymnwAAB"
related_ids:
  - "IU_i8ImJB2JUYw0Iouc53Dy66nH3AAAC"
  - "Bt524hhhjnBAZymBNW2hnC6WuQnz0AAO"
---
# Position encodings (sinusoidal/learned, ALiBi, relative bias, RoPE variants)

CT2-architecture reference: the position-encoding family. `attention-and-kv-cache.md`
owns _where RoPE is applied_ in the attention data flow (the `offset` trick); this file
owns the family tree — additive encoders, ALiBi, T5/Transformer-relative, and the RoPE
_variant/option_ surface — and where each comes from in the spec.

Source: `src/layers/common.cc`, `include/ctranslate2/layers/common.h`,
`src/layers/attention_layer.cc`, `include/ctranslate2/layers/attention_layer.h`,
`src/layers/attention.cc`, `src/layers/transformer.cc`,
`python/ctranslate2/specs/attention_spec.py`, `transformer_spec.py`,
`converters/transformers.py`. Lines verified 2026-12-11 against 9368204c.

## Additive input encoders: `PositionEncoder` (`common.h:92-125`)

Base class `PositionEncoder::operator()(input, index)` (`common.cc:155-178`): slices rows
`[index, index+time)` from a `[max_positions, depth]` table and **adds** them to the
embedded input via `primitives<D>::add_batch_broadcast` (`:173-177`). `index` is the
decode-step offset (decoder passes `step`, `TransformerDecoder::decode`, `src/layers/transformer.cc:681-682`). Two concrete types:

- **`PositionEmbedding`** (learned) — table is the model variable
  `{scope}/position_encodings/encodings` (`common.cc:186-189`); positions beyond the
  table throw (`:162-166`). Spec side: converters call
  `set_position_encodings` and the spec stores the matrix; used by BART/M2M100/GPT-2-style
  families.
- **`SinusoidalPositionEncoder`** — computed, OpenNMT-tf compatible: log-spaced
  timescales, `concat(sin | cos)` on the depth axis, **positions start at 1** (`i + 1`,
  `common.cc:220`); the table is built for 500 positions up front and lazily regrown
  (`:235-247`). Used when the model has _no_ encodings variable.

Wiring (`src/layers/transformer.cc:376-386`, `build_position_encoder`): if `{scope}/encodings`
exists → learned, else sinusoidal. Built **only when attention has no positional
mechanism of its own**: `has_positional_embeddings` = relative keys ‖ relative bias ‖
rotary ‖ alibi (`attention.h:48`), checked at `src/layers/transformer.cc:451-453` (encoder) and
`:542-544` (decoder).

## ALiBi (`attention_layer.cc:13-52`, `Alibi::apply` `:384-397`)

- **Slopes** (`build_alibi`, `:13-52`): geometric per head, `base =
2^(-2^-(log2(closest_pow2)-3))` (`:20`), with the interleaved extra-slope rule for
  non-power-of-2 head counts (`:27-35`). Positions are `0..L-1` or `-(L-1)..0` depending
  on `use_positive_positions` (`:37-40`). The result is a `[1, heads, 1, key_len]` fp32
  tensor built on CPU, rebuilt only when the key length grows (`:388-392`), and moved to the
  scores' device/dtype on **every** call (`:395`), since the score dtype can differ between
  calls (e.g. FP32 scores on CUDA).
- **Addition point**: in `dot_product_attention`, **after** the QK^T score GEMM and
  before SoftMax: `alibi->apply(scores, queries_scale)` (`dot_product_attention`,
  `attention.cc:413-414`) using the dedicated `ops::AlibiAdd` (`attention_layer.h:162`),
  which also handles masking semantics. `scale_alibi` multiplies the slopes by the query
  scale (`:391`). ALiBi disables the MPS `FusedAttention` and Metal fused-SDPA shortcuts.
- **Config**: model flags `{scope}/alibi`, `alibi_use_positive_positions`, `scale_alibi`
  read in `make_alibi` (`src/layers/transformer.cc:507-517`); spec booleans in
  `TransformerDecoderSpec` (`transformer_spec.py:134-136`, stored `:230-232`). Users:
  BLOOM (`converters/transformers.py:2016`, positive positions), MPT (`:2093`), Falcon/RW
  (`:3798-3800`, `scale_alibi=True`).

## Relative positions — two distinct schemes (`src/layers/attention.cc`)

Resolved as optional model variables in the `MultiHeadAttention` ctor
(`attention.cc:458-461`); max distances at `:475-488`.

- **T5-style `relative_attention_bias`**: a learned `[num_buckets, heads]` table.
  `get_relative_position_bucket` (`:64`) computes log-bucketed relative distances;
  `compute_relative_bias` (`:115`) gathers and transposes to `[heads, q_len, k_len]`,
  added to scores by `add_batch_broadcast` (`:406-410`). It is **cached across layers**
  via the `position_bias` out-param (`:381-392`; layer 0 computes, others reuse) **only
  when every layer's table is the same aliased tensor** (T5). UMT5 gives each layer its
  own table, so `has_shared_position_bias` (`src/layers/transformer.cc:416-433`) makes the
  encoder/decoder pass a null `position_bias` and each layer computes its own (`:493`, `:766`). Spec:
  `relative_attention_bias=True` → `relative_attention_bias` +
  `relative_attention_max_distance` (`attention_spec.py:60-62`); user: T5
  (`transformers.py:1814`).
- **Shaw-style `relative_position_keys`/`relative_position_values`** (OpenNMT
  `max_relative_position`): `make_relative_positions` (`:29`) builds a clipped relative
  index matrix; `add_relative_representations` (`:161-178`) gathers embedding rows and
  matmuls them into the scores (keys) and the context (values), applied at `:364-369`
  and `:432-437`. Spec: `relative_position=True` (`attention_spec.py:56-58`). An
  **asymmetric** variant (`relative_asymmetric_position_keys` with separate
  left/right max positions, `:371-376`, ctor `:478-482`) exists for eole/OpenNMT-py
  models.

## RoPE — the variant/option surface

Application mechanics (offset, lazy sin/cos growth) are in `attention-and-kv-cache.md`.
Construction is `make_rotary_embeddings` (`attention_layer.cc:68-109`), reading model
attributes; scaling is realized in `RotaryEmbeddings::initialize`
(`attention_layer.cc:275-373`). Enum: `RotaryScalingType { None=-1, Linear, Su, Llama3 }`
(`attention_layer.h:72-77`), mirrored in `attention_spec.py:9-14`; HF `rope_scaling.type`
maps via `transformers.py:48-51`; note **"longrope" maps to Su**.

| Model attribute (`{scope}/...`)                                | Spec field (`attention_spec.py`)   | Effect in `initialize`                                                   |
| -------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------ |
| `rotary_dim` (-1 = off; 0 = full head dim)                     | `rotary_dim` (`:81`)               | how many dims get rotated (`apply`, `:217`)                              |
| `rotary_interleave` (default true)                             | `rotary_interleave` (`:82`)        | GPT-NeoX pairwise vs GPT-J half-split layout (`:331-341`)                |
| `rotary_base` (default 10000)                                  | `rotary_base` (`:83`)              | inverse-frequency base (`:293`)                                          |
| `rotary_scaling_type`                                          | `rotary_scaling_type` (`:85-86`)   | selects the branch below                                                 |
| `rotary_scaling_factor` (Linear)                               | `rotary_scaling_factor` (`:87-90`) | positions divided by factor (`:324`)                                     |
| `rotary_scaling_{long,short}_factor` (Su/longrope)             | variables (`:91-93`)               | per-dim inv-freq divisors, long vs short context (`:280-290`)            |
| `rotary_{low,high}_freq_factor` (Llama3)                       | variables (`:94-96`)               | wavelength-smoothed frequency rescale (`:294-317`)                       |
| `original_max_position_embeddings` / `max_position_embeddings` | scalars (`:71-78`)                 | Su context switch + the sqrt-log magnitude scale on sin/cos (`:352-362`) |

Users: most decoder LLM converters (Llama/Mistral/Qwen/Gemma pass `rotary_dim=0,
interleave=False`; GPT-NeoX-family pass partial `rotary_dim` with interleave).

Notes:

- The sqrt-log magnitude scale is applied to the **fp32** sin/cos tables _before_ the cast to
  the compute dtype (`:347-362`, #2146), matching the reference implementations.
- `rotary_scaling_type`/`rotary_scaling_factor` are also declared OPTIONAL at the top of
  `MultiHeadAttentionSpec.__init__` (`attention_spec.py:42-43`), so a converter can set them
  per layer after construction. Gemma 3 uses this to give only its `full_attention` layers
  Linear RoPE scaling (`Gemma3Loader`, `transformers.py:2610-2625`), and (with Gemma 2) to set
  `queries_scale = query_pre_attn_scalar**-0.5` per layer (#2164).

---

### Relevance to the Metal backend

- **RoPE has a native Metal kernel** (`ct2_rotary_float/half` in
  `src/metal/kernels/kernels_msl.h`) with a parity test in `tests/metal_test.cc`; all
  scaling variants are upstream of it (they only change the `_sin`/`_cos` tables, built
  once via generic ops), so a new scaling type needs no Metal work.
- Additive `PositionEncoder` runs through `primitives<D>::add_batch_broadcast` — on Metal
  that's the CPU reference over unified memory (no dedicated kernel); same for the T5
  relative-bias addition.
- ALiBi tables and relative-position index matrices are **built on CPU** then moved to
  the device (`attention_layer.cc:388-395`, `attention.cc:336-345`) — fine on unified memory,
  but they are per-length lazy rebuilds: a growth step mid-decode is a host-side stall.
- The `has_positional_embeddings` switch decides whether a Metal forward even contains
  the additive-encoder op — RoPE/ALiBi models skip it entirely.
