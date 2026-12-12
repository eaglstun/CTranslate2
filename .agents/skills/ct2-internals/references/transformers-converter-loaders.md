---
topic_id: "v2:BDHC"
topic_path: "ct2-internals/python-bindings"
semantic_id: "BUrS-5mkZuN141UY3njlmZ-34UA0QAAG"
related_ids:
  - "NUryw5Lk5KM_q82auuFlmKu_6cAp4AAE"
  - "JRJy142AR2s7o8UL1Gttqbc3-djlQAAC"
---
# The HuggingFace converter: loader registry & ModelLoader anatomy

The internal architecture of `python/ctranslate2/converters/transformers.py` — the
converter every new HF model goes through. `specs-and-converters.md` owns the overall
pipeline (spec tree, `Converter.convert()`, C++ factory); this card is the level below:
the loader registry, the `ModelLoader` contract, the version-coupling reality, and one
loader walked end-to-end (Qwen2).

**Sources (all citations from real lines):**

- `python/ctranslate2/converters/transformers.py` (~5000 lines, 43 `@register_loader`
  decorators — several loaders register more than one config name)
- `python/setup.py` (the `ct2-transformers-converter` console script)

## 1. The registry: one loader per HF _config class name_

`_MODEL_LOADERS = {}` (`transformers.py:59`) is keyed by the **name of the HF config
class**, not the model name: `register_loader("Qwen2Config")` etc. The decorator
`register_loader` _instantiates_ the class at import time (`_MODEL_LOADERS[config_name] = cls()`,
`transformers.py:62-69`) — loaders are stateless singletons, all registered the
moment the module imports. A class may stack several decorators (e.g. `Gemma3Loader`
takes `Gemma3TextConfig` + `Gemma3Config`, `transformers.py:2495-2497`).

`TransformersConverter._load()` (`transformers.py:176-249`) resolves the loader:

0. **Drama 3 pre-check (not a registry entry).** `_get_drama3_path()`
   (`transformers.py:111-131`) returns a path only for a _local_ directory whose
   `config.json` has `model_type == "fish_omni"` (Fish Speech); `_load` then builds the
   spec with `Drama3Loader` and returns before touching `AutoConfig` (`:177-183`). The
   same hook backs `inspect()`/`write_report()` (`:134-174`) and the `--dry-run` /
   `--report` CLI flags (`main`, `:4358-4365`).
1. `AutoConfig.from_pretrained(...)`, then `config_name = config.__class__.__name__`
   and `_MODEL_LOADERS.get(config_name)` (`:186-191`).
2. **Miss → hard error**: `"No conversion is registered for the model configuration X
(supported configurations are: ...)"` (`:193-198`).
3. The HF model class comes from `getattr(transformers, loader.architecture_name)`
   (`:200`), overridable via optional `get_model_class`/`get_model_kwargs` hooks on the
   loader (`:201-207`). Model/tokenizer instantiation goes through the overridable
   `load_model`/`load_tokenizer` methods (`:251-255`).
4. dtype: `--quantization float16/int8_float16` sets `load_as_float16` (`main()`,
   `transformers.py:4371`; console script `python/setup.py:134`), i.e.
   `from_pretrained(dtype=torch.float16)`; otherwise the checkpoint's own
   `dtype`/`torch_dtype` (`:209-216`).
5. `spec = loader(model, tokenizer)` (`:237`), then optional SmoothQuant scales
   (`loader.smooth_activation`, `:239-243`) and `--copy_files` registration (`:245-247`).

### Version coupling (the stale-install trap)

**A loader exists ⇔ this converter version supports the architecture.** Apart from the
Drama 3 directory sniff above, there is no fallback path, no "generic transformer"
loader — for every HF checkpoint the registry lookup at `:191` is the single gate. So
`ct2-transformers-converter` from a stale install (old wheel shadowing a fresh build)
fails on any newer architecture with the `:193-198` error, _or worse_, silently converts
with an older loader whose spec options the local runtime disagrees with (the Gemma 2/3
fixes in §5 are exactly this kind of silent difference). This project hit it converting
Qwen2 (see the int8-metal project memory and `converter-quantization-and-fusion.md`'s
venv gotcha): always check `which ct2-transformers-converter` resolves into the venv
whose wheel matches the C++ tree.

## 2. The `ModelLoader` contract (`ModelLoader`, `transformers.py:277-368`)

`__call__(model, tokenizer)` (`:288-295`) fixes the hook order:

```python
spec = self.get_model_spec(model)          # abstract (:284-286) — the only required method
self.set_config(spec.config, model, tokenizer)   # default no-op (:308)
tokens = self.get_vocabulary(model, tokenizer)   # default: tokenizer vocab sorted by id (:297-303)
self.set_vocabulary(spec, tokens)                # default no-op (:305)
```

- `architecture_name` (property, default `None`, `:280-282`) — the `transformers`
  attribute naming the model class to instantiate (e.g. `"Qwen2ForCausalLM"`).
- The `set_*` weight idioms (`set_layer_norm`/`set_linear`/`set_embeddings`/
  `set_position_encodings`, `:311-335`) are direct attribute assignment onto leaf specs
  — covered in `specs-and-converters.md` §3; the AWQ branch of `set_linear`
  (qweight/scales/qzeros) in `converter-quantization-and-fusion.md` §1. One detail
  neither names: `set_linear` transposes `transformers.Conv1D` modules (`:323-324`,
  GPT-2-style linears stored transposed).
- `get_rotary_params(config, default_rope_theta)` (`:342-368`) — shared RoPE-config
  reader: parses `config.rope_scaling` (`type` or `rope_type` key); `"default"` means no
  scaling (`:347-348`); otherwise maps through `_SUPPORTED_ROPE_SCALING` (`:47-52`:
  linear/su/llama3, `"longrope"→Su`) and raises `NotImplementedError` on unknown types.
  `rope_theta` is taken from inside `rope_scaling` first, then the top-level config,
  then the default (`:358-362`, #2173). Returns `(scaling_type, factor, rope_theta)`.

Three module-level translation tables feed every loader:
`_SUPPORTED_ACTIVATIONS` (`:35-45`, HF activation strings → `common_spec.Activation`;
note `gelu_fast`/`gelu_new`/`gelu_pytorch_tanh` all → `GELUTanh`, `silu`/`swish` →
`SWISH`), `_SUPPORTED_ROPE_SCALING` (`:47-52`), and `_SUPPORTED_QUANTIZATION`
(`:54-57`, AWQ `gemm`/`gemv` only).

## 3. Worked anatomy: `Qwen2Loader` (`transformers.py:3192-3330`)

`Qwen2Loader.get_model_spec` (`:3198-3252`) shows the full decision surface a
decoder-only loader owns:

- **GQA**: `num_heads_kv = getattr(config, "num_key_value_heads", num_heads)`,
  normalized to `None` when equal to `num_heads` (`:3201-3204`) — MHA models don't set
  the spec option at all.
- **RoPE**: `self.get_rotary_params(config, 10_000)` (`:3206-3208`).
- **Pre-quantized detection**: `config.quantization_config` → AWQ version lookup in
  `_SUPPORTED_QUANTIZATION`, else `Quantization.CT2` (`:3210-3230`).
- **The spec call** (`:3232-3248`): `TransformerDecoderModelSpec.from_config(num_layers,
num_heads, activation=SWISH, pre_norm=True, ffn_glu=True, rms_norm=True, rotary_dim=0,
rotary_interleave=False, rotary_scaling_*, rotary_base=rope_theta, num_heads_kv=...,
quant_*)` — every llama-family architectural choice is a keyword here.
- Then `set_decoder(spec.decoder, model.model, quant_type)` and
  `set_linear(spec.decoder.projection, model.lm_head)` (`:3250-3251`).

`Qwen2Loader.set_decoder` (`:3280-3330`) is the per-layer zip: `input_layernorm` →
`self_attention.layer_norm`, `post_attention_layernorm` → `ffn.layer_norm`
(`:3285-3291`); q/k/v into three temp `LinearSpec`s then `utils.fuse_linear` into
`self_attention.linear[0]` (or `fuse_linear_prequant` with the AWQ-GEMM-vs-GEMV concat
dim, `:3293-3310`); `o_proj` → `linear[1]`; gate/up/down →
`linear_0`/`linear_0_noact`/`linear_1` (`:3318-3326`). After each layer it
`delattr(layer, "self_attn")`/`delattr(layer, "mlp")` + `gc.collect()` (`:3328-3330`)
— the converter frees HF tensors as it goes so peak RSS ≈ one model, not two.

The other hooks: `get_vocabulary` pads to `config.vocab_size` with `<extra_id_%d>`
tokens (`:3254-3260`); `set_config` maps `bos_token` (falling back to the pad token),
`eos_token`, `unk_token` (fallback `""`), and `layer_norm_epsilon = rms_norm_eps`
(`:3265-3275`); `set_layer_norm` is overridden gamma-only for RMSNorm (`:3277-3278`).

Many loaders subclass other loaders instead of `ModelLoader` (e.g.
`MarianMTLoader(BartLoader)` `:984-985`, `WhisperLoader(BartLoader)` `:1502-1503`,
`UMT5Loader(T5Loader)` `:1944-1945`) and override only what differs.

## 4. Adding a new architecture: the realistic diff surface

For a model that is "llama-family with a twist", the entire diff is **one new
`@register_loader("NewConfig")` class** — usually copying or subclassing the nearest
existing loader and overriding `architecture_name` + the divergent `set_*`/`get_model_spec`
bits. Compare `Qwen3Loader` right below Qwen2 (`transformers.py:3333`): it is a separate
`ModelLoader` subclass (not a Qwen2 subclass) that adds `head_dim` (`:3343-3345`) and
assigns the q/k norms inline in its `set_decoder` (`:3424`, `q_norm` at `:3438`). No
spec or C++ change is needed as long as every structural choice maps to an existing
`from_config` keyword or spec attribute. Only a genuinely new structural option
requires the full three-file checklist (`specs-and-converters.md` §5: spec field +
revision bump, loader, C++ layer wiring).

## 5. Recent loader changes worth knowing (v4.8–v4.9.2 merge)

- **Gemma 2/3 scaling (#2164).** `Gemma2Loader.get_model_spec` sets
  `queries_scale = query_pre_attn_scalar**-0.5` on every layer and
  `final_logit_softcapping` on the decoder (`transformers.py:2270-2281`);
  `Gemma3Loader` does the same and, for `full_attention` layers, writes per-layer
  linear RoPE scaling into the new `MultiHeadAttentionSpec.rotary_scaling_type`/
  `rotary_scaling_factor` fields (`:2605-2622`; spec fields `attention_spec.py:42-43`).
  Models converted before this fix are silently different — reconvert.
- **UMT5 (#2103).** `UMT5Loader(T5Loader)` (`:1945`): per-layer relative attention bias
  instead of T5/mT5's first-layer-shared bias.
- **Drama 3 (#2123).** `Drama3Loader(ModelLoader)` (`:371`) converts Fish Speech
  checkpoints read directly from disk (no HF AutoModel); routed by the §1 step-0 sniff,
  not the registry.
- **Regression tests:** `python/tests/test_gemma_conversion.py` (#2188),
  `python/tests/test_t5gemma_conversion.py`, and the real-model conversion cases in
  `python/tests/test_transformers.py` (#2170).

### Relevance to the Metal backend

- The converter is 100% device-agnostic — nothing here knows about Metal (or upstream's
  `Device::MPS`); a model converted once runs on CPU/CUDA/MPS/Metal unchanged.
- But the **version coupling bites Metal work hardest**: the Metal runtime is always a
  local build, so the converter must be the wheel built against the same tree
  (`python-bindings-architecture.md` §5, the downstream rig's force-reinstall).
- `Qwen2Loader` is the loader behind the int8-Metal canonical model (Qwen2.5-0.5B):
  the spec options it sets (`num_heads_kv`, `rms_norm`, `ffn_glu`, rotary) are exactly
  what `tests/downstream/drivers/qwen_driver.py` exercises on `Device::METAL`.
