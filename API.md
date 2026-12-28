# Tcl-Llama API Reference

Current command and behavior reference for the `tclllama` Tcl extension.

## Optional execution profiles (Tcl 8.6)

`package require tclllama::profile` loads a standalone Tcl script at the
project package version. It needs only the Tcl core. Loading it does not
load the binding, inspect a model, start a server or enumerate devices.
An execution profile is an ordinary flat Tcl dictionary. The caller owns
all values and can use `dict create`, `dict merge`, `dict set` and
`dict remove` directly. The five commands live in `::tclllama::profile`.

```tcl
package require tclllama::profile
namespace import ::tclllama::profile::*
set base [dict create n_gpu_layers 0 load_mode 1 n_threads 4 n_ctx 4096]
set small [dict merge $base {n_batch 128 n_ubatch 32}]
set bounded [limit $small {n_threads 2 n_threads_batch 1} clamp]
set loadOptions [resolve $bounded model_load]
set contextOptions [resolve $bounded context_create]
# With the binding loaded separately and path set by the application:
# set model [llama::model_load $path -options $loadOptions]
# set ctx [llama::context_create $model [dict get $bounded n_ctx] -options $contextOptions]
```

### Dictionary contract

- `check profile` checks dictionary form and key ownership and returns the
  supplied entries in the order below. Ordinary Tcl dictionary semantics
  apply, including the last value for a repeated key. Values remain opaque.
  The native call validates ranges, combinations and backend support.
- `targets` lists six exact names in the order below.
- `resolve profile target` checks the whole profile and returns the subset
  for the target's **options dictionary**. Known keys outside its scope are
  omitted. The result contains neither `-options` nor positional arguments.
  An empty projection is an empty dictionary. Merge operation-specific
  inputs (e.g. plan `max_tokens`, FIM sampling, embedding pooling) separately.
  Do not override bounded resources when adding operation arguments.
- `identity profile` returns the model-load portion in canonical order
  except for `check_tensors`, a verification step. The file digest, size and
  recipe tag remain the caller's responsibility. Values, including ordered
  device and override lists, retain their original representations.
  Explicit CPU recipes yield exactly `n_gpu_layers 0 load_mode 0` (read) or
  `n_gpu_layers 0 load_mode 1` (mapped) regardless of insertion order.
  Missing keys stay absent. No defaults or device aliases are synthesized.

| Target | Profile resources projected |
|---|---|
| `model_load` | Model keys, including `check_tensors` |
| `context_create` | Shared counters and context keys, plus `sequence_sampling` |
| `embedding_context_create` | Shared counters and context keys |
| `generate_plan` | `n_ctx` and shared counters |
| `fim_generate` | `n_ctx` and shared counters for `llama::fim generate` |
| `projector_open` | `projector_threads` translated to `threads` |

The canonical vocabulary, in order, is:

1. Model: `n_gpu_layers load_mode main_gpu split_mode devices tensor_split
   kv_overrides lazy_mode use_extra_bufts no_host load_mtp check_tensors`.
2. Capacity: `n_ctx`. Pass it positionally for both context constructors.
3. Shared counters: `n_batch n_ubatch n_threads n_threads_batch`.
4. Context: `n_seq_max`, then the decoder-only `sequence_sampling`, then
   `offload_kqv flash_attn flash_attn_type type_k type_v no_perf op_offload
   swa_full kv_unified n_outputs_max n_outputs_max_per_seq rope_scaling_type
   rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor
   yarn_beta_fast yarn_beta_slow yarn_orig_ctx`.
5. Projector: `projector_threads`.

An execution profile is distinct from a resident accounting estimate
and the version tag on a weight recipe. It describes requested resources.
Use native inspection for effective settings. Availability of a projection
is independent of the features compiled into a binding.

### Resource policy

`limit requested ceiling ?mode?` checks both dictionaries and returns a
canonical request. The default mode `reject` fails on excess. Only explicit
`clamp` reduces counts. The original values remain available to the caller.
An ordered ceiling is a strict Tcl integer, even for a key absent from the
request. Ordered counts must be positive when compared. Their native upper
ranges still apply at the destination.

- Ordered counts are `n_ctx n_batch n_ubatch n_threads n_threads_batch
  n_seq_max projector_threads`. `n_gpu_layers` additionally allows zero.
  A request of -1 means automatic offload. Against any finite layer ceiling
  it exceeds the budget, so rejection or replacement by that ceiling applies.
  A negative ceiling is always invalid.
- All remaining keys lack a supported ceiling order. These include numerically
  encoded modes, flags, device indices, structured lists, cache types, scaling
  parameters and output options with engine-dependent zero semantics.
  Supplying one as a ceiling fails even if the corresponding request is absent.
- Partial policies leave uncapped values alone, subject to the dependencies
  below. Omitted requests stay omitted. An application enforcing a hard
  budget must merge explicit defaults before calling `limit` (especially
  `n_gpu_layers 0` for CPU). A ceiling alone never supplies a native default.
- Plan and FIM inherit a missing `n_threads_batch` from `n_threads`.
  After bounding the latter, an explicit batch-thread cap also applies to
  the inherited count. Clamping writes a separate batch count only when
  needed. Explicit counts are independent. For direct contexts, specify
  both to control both native thread pools.
- With explicit `n_batch`, the resulting batch bounds both `n_ubatch` and
  `n_seq_max`. A positive `n_outputs_max` must also fit the batch and
  bounds the sequence count. Zero follows the batch. Reducing the sequence
  count to one while sequence sampling is enabled fails even in clamp mode.
  Embed-specific capacity, omitted engine defaults and other cross-option
  checks remain binding responsibilities.

For example, `limit {n_batch 128 n_ubatch 32 n_seq_max 4} {n_batch 2} clamp`
returns `n_batch 2 n_ubatch 2 n_seq_max 2`. The same call without `clamp`
raises an error with `-errorcode {TCLLLAMA PROFILE LIMIT n_batch}`.

Errors start with `TCLLLAMA PROFILE` and end with `FORM` (bad dictionary),
`KEY key` (unknown key), `TARGET target`, `MODE`, `CEILING key` (unsupported
or invalid ceiling), `VALUE key` (invalid compared request) or `LIMIT key`
(excess or incompatible reduction).

## Handle lifecycle (current implementation)

### Backend and device discovery

`llama::devices` needs no model or handle. It returns a list of dictionaries
for devices in the ggml registry. Each includes an enumeration `index`, a
`type` (`cpu`, `gpu`, `igpu`, `accelerator`, `meta` or `unknown`), and a
`capabilities` dictionary with Tcl booleans `async`, `host_buffer`,
`buffer_from_host_ptr`, `events` and `mmap_support`. When reported, `name`,
`description`, `backend`, `device_id`, `memory_free` and `memory_total` are
included. Memory values are upstream-reported bytes at query time; zero or
equal free/total values need not indicate accurate available memory.

`llama::backend_info` returns `backends` (a list of registry names and their
upstream `features` string dictionaries) and upstream boolean support queries
`mmap`, `mlock`, `gpu_offload` and `rpc`. Feature names and values are supplied
by each backend; they can reflect build options or runtime detection and are
not a portable promise about a particular CPU instruction or inference path.
An empty feature dictionary may mean the backend does not expose the query.
Support queries may cause upstream to load available backends when its registry
is empty. Neither command runs inference or verifies a device.

Device enumeration indices are not a portable mapping to `main_gpu`, which is
passed to llama.cpp's model parameters and depends on its device selection and
split mode. `n_gpu_layers` requests offload; a detected GPU or a true support
flag does not prove that offload will run successfully. The initialization
options and defaults are unchanged.

`llama::engine_info` requires no model and returns llama.cpp's native `version`,
`system_info`, `max_parallel_sequences` and `max_tensor_buft_overrides`.
These limits are engine-wide native bounds, not the effective `n_seq_max` or
tensor override count of a particular context or model load. `system_info` is
upstream backend/build feature text; it is neither a benchmark nor a guarantee
that a reported acceleration path is active for inference. The binding
serializes the native query and copies its feature text before releasing the
lock. Independent Tcl interpreters in separate threads may call this command
through the same loaded extension. `llama::version` reports tclllama
package/build metadata.

`llama::chat_templates` returns the list of built-in template names from
`llama_chat_builtin_templates`, in the native order. This catalog is separate
from a model's default or named GGUF templates and does not assert that a model
can use every built-in template. Query a model using
`llama::model_template $modelHandle` for its default template or
`llama::model_template $modelHandle $name` for a named template. The command
copies the native string into Tcl and errors when no default or named template
is available. Empty names and names containing NUL are rejected. A named
template miss does not trigger substitutions or fallback behavior.

The binding registers namespaced commands and operates on explicit, opaque
handles:

```tcl
set h [llama::init model.gguf 512]
set tokens [llama::tokenize $h "Hello"]
llama::free $h
```

`llama::init path ?n_ctx? ?-options init_dict?` remains the compatible
single-call form: it loads a model, creates one context, and returns a context
handle. `llama::free $h` deletes that handle and releases its context and its
private model owner. Removing the handle command or deleting its interpreter
uses the same deferred cleanup path.

For explicit model reuse, use the additive API:

```tcl
set model [llama::model_load model.gguf -options {n_gpu_layers 0}]
set ctxA [llama::context_create $model 512 -options {n_threads 4}]
set ctxB [llama::context_create $model 1024 -options {n_threads 4}]

set answerA [llama::generate $ctxA "Context A prompt" -max_tokens 16]
set answerB [llama::generate $ctxB "Context B prompt" -max_tokens 16]

llama::context_free $ctxA
llama::context_free $ctxB
llama::model_free $model
```

`llama::model_load path ?-options modelOptions?` loads one native
`llama_model` and returns an opaque model handle. `modelOptions` accepts model
loading keys, including `n_gpu_layers`, `main_gpu`, `check_tensors` and the
[advanced native loading options](#advanced-native-model-loading).
`llama::context_create modelHandle ?n_ctx? ?-options contextOptions?` creates
an independent native context from that exact model object. `n_ctx` has the
same 512–32768 range and 4096 default as `llama::init`. Context options accept
context creation keys (`n_threads`, `n_threads_batch`, `n_batch`, `n_ubatch`,
`n_seq_max`, `sequence_sampling`, `offload_kqv`, `flash_attn`); model loading
keys are rejected. The legacy `llama::init` continues to accept the combined
option dictionary it previously supported.

Each context owns its native KV memory, sampler state, logits, sequence table,
persistent inference options and in-memory snapshot. Freeing a context leaves
the shared model loaded while its model handle or another context retains it.
`llama::model_free modelHandle` returns a Tcl error and leaves the model handle
valid while any context still references the model. Deleting/renaming the model
command drops its explicit reference; existing contexts remain valid and the
native model is freed when the last reference is released. A context and model
handle are interpreter-local; handles cannot be transferred between Tcl
interpreters. Legacy context handles are also interpreter-local.

Inference operations using contexts from the same shared model are serialized.
During a callback from one context, a reentrant inference or state operation on
a sibling context returns `Model is busy in another context`. This is a
single-interpreter reentrancy guard, not a general thread-safety guarantee or a
concurrent inference facility. No scheduler or cross-interpreter sharing is
provided.

### Native text embeddings

Embedding contexts use the same model handles and reference-counted ownership
as generation contexts, while remaining a distinct context kind:

```tcl
set model [llama::model_load all-minilm.gguf]
set ctx [llama::embedding_context_create $model -options {
    pooling_type model attention_type model n_threads 2
}]
set vector [llama::embed $ctx "Un texto para representar"]
set unitVector [llama::embed $ctx "Otro texto" -normalize l2]
llama::context_free $ctx
llama::model_free $model
```

`llama::embedding_context_create modelHandle ?n_ctx? ?-options contextOptions?`
creates a native context with `embeddings` enabled. `n_ctx` defaults to the
model's training context and may be set from 1 through that value. The optional
context dictionary accepts the normal context options plus symbolic
`pooling_type` values `model`, `none`, `mean`, `cls`, `last`, `rank` and
`attention_type` values `model`, `causal`, `non_causal`. `default` is also
accepted as an alias for `model`; both preserve the engine/model default.
`llama::info` reports `context_kind embedding` and the effective native pooling
and attention settings.

`llama::embed handle text ?-normalize none|l2? ?-format list|f32le? ?-add_special boolean? ?-parse_special boolean? ?-details boolean?`
tokenizes one nonempty Tcl string, evaluates it natively and returns a Tcl list
of finite output-dimension floating-point values. Special-token defaults match
`llama::tokenize`: add specials and do not parse special spellings. Input is
rejected when its tokenized length exceeds context, batch or microbatch
capacity; it is never silently truncated. The default normalization is `none`;
`l2` is applied after copying the native vector and rejects a zero/non-finite
norm.

Embedding evaluation uses non-causal `llama_encode` for native encoders and
contexts without native inference memory, including BERT-family encoders in the
pinned engine. The `llama-embed` architecture also uses encode when its
effective attention is non-causal, including when that is the model default.
Other supported contexts with inference memory use causal `llama_decode`.
Context creation checks effective attention, including the model default, and
returns a Tcl error before publishing a handle if it conflicts with the
evaluation route. Encoder-decoder models are not admitted.
The engine performs requested sequence pooling; `mean`, `cls` and `last` can
produce one vector. `none` produces per-token outputs and `rank` produces
ranking scores, so `llama::embed` rejects both instead of fabricating a sequence
vector. Each call clears native inference memory before and after evaluation so
texts are independent. Native output is copied before cleanup.

Embedding context creation also accepts the native capacity options
`n_seq_max`, `n_batch`, and `n_ubatch`. `n_seq_max` defaults to 1, preserving
the single-text context contract; use a value of at least 2 to enable
`llama::embed_batch`. The effective per-sequence position capacity is reported
by `llama::info` as `n_ctx_seq`.

`llama::embed handle text ... ?-format list|f32le?` adds an opt-in binary
representation. `list` remains the default and preserves the historical return
type. `f32le` returns a Tcl ByteArray containing exactly four little-endian
IEEE-754 Float32 bytes per output dimension, in native dimension order, with no
header. The byte array owns its bytes independently of the context.
`llama::info $handle` reports the output dimension at the nested key
`model n_embd_out`.

`llama::embed_batch handle texts ?-normalize none|l2? ?-format list|f32le? ?-add_special boolean? ?-parse_special boolean? ?-details boolean? ?-max_input_tokens count? ?-truncate boolean? ?-dimensions count?`
evaluates multiple texts using distinct native sequence IDs and one `llama_encode` or
`llama_decode` call for the whole collection. Returned vectors preserve input
order; repeated text values are allowed. An empty list returns an empty list
without native evaluation, while any empty text in a nonempty collection is an
error. The collection cannot exceed the context's `n_seq_max`; no automatic
sub-batching is performed. Before evaluation, each tokenized text must fit
`n_ctx_seq`, `n_batch` and `n_ubatch`, and the combined token count must fit
`n_ctx`, `n_batch` and `n_ubatch`. These conservative limits ensure encoder
models meet llama.cpp's requirement that an encode batch fit one microbatch.
Validation and batch allocation complete before native context state is touched.
An allocation failure releases the partial batch before evaluation. Once
evaluation starts, the binding clears context inference memory before and
after the native call. The Tcl list is published only after all vectors are
ready, and any conversion error releases the partial list.
The same normalization and tokenization options as `llama::embed` apply to all
items. A positive `-max_input_tokens` tightens the native per-sequence limit.
With `-truncate true`, each overlong sequence keeps the token prefix up to
that limit, including special tokens already in the prefix. The default
rejects overlong sequences. The aggregate capacity still applies.
`{TCLLLAMA EMBEDDING CAPACITY}` identifies a capacity rejection.
A positive `-dimensions` up to the native output width selects a vector
prefix before normalization. The default returns the entire vector.
L2 normalization uses the returned components. The binding accepts a
numeric prefix width and leaves the model's supported widths to the caller.
`{TCLLLAMA EMBEDDING DIMENSIONS}` identifies a requested width above the
native width. With `-format f32le`, each result list element is an independent Tcl
ByteArray with the same per-vector format described above.

Both embedding commands accept `-details true`. The result contains
`output` in the usual representation and a `telemetry` dictionary.
`inputs` counts evaluated texts and `input_tokens` counts their total evaluated
tokens, including inserted specials. An empty batch returns an empty output
and four zero metrics. Errors keep their Tcl diagnostics and return no detail
dictionary. See [Operation metrics](#operation-metrics) for timing boundaries.

The repository includes `tests/embeddings_benchmark.tcl`, which compares
individual calls against native batches of 2, 4 and 8 texts. It writes TSV to
stdout and reports model hash, effective context capacities, setup/cold/warm
times, median and median absolute deviation, per-vector throughput, RSS, and
the number of native evaluation calls implied by each Tcl operation. Results
are CPU/model-specific measurements, not performance guarantees.

Embedding contexts support `llama::embed`, `llama::embed_batch`, `llama::info`, read-only vocabulary
and tokenization queries, and context release. Generation, sampling, snapshots,
native state operations and KV/sequence manipulation are rejected. This first
cut does not provide per-token output, ranking scores, automatic model-specific task prefixes (including Nomic's
`search_query:`/`search_document:`), or vector storage/retrieval. Supply a task
prefix explicitly in the input when required by the selected model.

After deletion, an explicit handle is invalid; passing it or an unrelated Tcl
command returns `Invalid handle` (model handles return `Invalid model handle`).
A renamed handle remains usable under its new command name. Treat handle names
as opaque and do not assume their representation.

During `llama::generate` or `llama::chat`, other operations on the same handle
return `Handle is busy` from a reentrant callback. A callback may free or
delete that handle; the active operation then returns `Handle was deleted
during callback`, and destruction is deferred until it stops using the state.
Callback errors are propagated. These contracts do not establish general
thread safety or guarantee behavior for every Tcl extension interaction.

## Current argument and option contract

The parser implemented by this checkout accepts these forms:

```tcl
set h [llama::init model.gguf ?n_ctx? ?-options init_dict?]
llama::generate $h prompt ?-callback command? ?-options dict? \
    ?-reset boolean? ?-stop_ids list? ?-system text? ?-max_tokens integer?
llama::chat $h messages ?-callback command? ?-options dict? \
    ?-stop_ids list? ?-max_tokens integer?
```

`n_ctx` defaults to 4096 and must be an integer from 512 through 32768.
The sampling dictionary accepts `temperature` (0–2), `top_k` (1–1000),
`top_p` and `min_p` (0–1), `repeat_penalty` (1e-6–2), `repeat_last_n`
(0–2048), `frequency_penalty` and `presence_penalty` (-2–2), `num_predict`
(-1 or a positive integer), `mirostat` (0–2), `mirostat_tau` (0–10),
`mirostat_eta` (0–1), `seed` (-1 or a nonnegative integer),
`temperature_delta`, `temperature_exponent`, `top_n_sigma`,
`adaptive_p_target` and `adaptive_p_decay`. Unknown keys,
duplicate dictionary keys, malformed values, and out-of-range values return a
Tcl error. Integer arguments are checked at their exact Tcl value before
conversion to a native width. Grammar, JSON Schema and DRY breaker strings
reject logical NUL. The command switches are likewise checked; a switch may appear at
most once, and `-max_tokens` cannot be combined with `-options num_predict`.
Stop token IDs must be integers in the loaded model vocabulary range.
For `generate` and `chat`, `-stops list` adds up to eight case-sensitive
markers of 1–128 UTF-8 bytes. The marker is excluded from streamed and fixed
text. `-fit_context true` reduces the requested positive output cap to the
space remaining after prompt tokenization.
If `generate` tokenizes the resulting prompt to zero tokens, it returns a Tcl
error before changing the active context or applying sampling overrides.
In causal generation, `generate` and `chat` accept prompts longer than the
effective `n_batch` by decoding consecutive batches. The engine applies
`n_ubatch` within each native batch. The full tokenized input must fit in
the remaining context and leave at least one position for generation.
If prompt decoding fails, active inference is reset, including any prompt
prefix already decoded.
For both `generate` and `chat`, prompt-batch allocation and any replacement
sampler are prepared before changing options, resetting context or decoding.
A preparation failure preserves the active context, sampler and settings.
Successful sampling updates install the prepared chain and its options together.
Updates that leave the chain equivalent preserve its history.

Defaults for the principal sampling options are:

| Key | Default | Accepted range |
| --- | ---: | --- |
| `temperature` | `0.8` | `0`–`2` |
| `top_k` | `40` | `1`–`1000` |
| `top_p` | `0.95` | `0`–`1` |
| `min_p` | `0.05` | `0`–`1` |
| `repeat_penalty` | `1.1` | `1e-6` through `2` |
| `repeat_last_n` | `64` | `0`–`2048` |
| `frequency_penalty`, `presence_penalty` | `0` | `-2`–`2` |
| `num_predict` | `-1` | `-1` or a positive 32-bit integer |
| `mirostat` | `0` | `0`–`2` |
| `mirostat_tau` | `5` | `0`–`10` |
| `mirostat_eta` | `0.1` | `0`–`1` |
| `seed` | `-1` | `-1` or a nonnegative 32-bit integer |
| `temperature_delta` | `0` | finite and nonnegative; positive enables native dynamic temperature |
| `temperature_exponent` | `1` | finite and at least `1e-6` |
| `top_n_sigma` | `0` | finite and nonnegative; zero disables the native filter |
| `adaptive_p_target` | `-1` | `-1` disables; otherwise `0`–`1` |
| `adaptive_p_decay` | `0.9` | `0`–`0.99` |

Dynamic temperature uses `llama_sampler_init_temp_ext(temperature,
temperature_delta, temperature_exponent)` only when the delta is positive;
otherwise the historical `llama_sampler_init_temp` path is preserved. A positive
delta requires temperature greater than zero. Temperature zero remains greedy
and cannot be combined with dynamic temperature or Adaptive-P. The exponent is
stored when the delta is zero, but changing that inactive value does not rebuild
the current sampler or reset its RNG; it takes effect if a later call enables a
positive delta.

`top_n_sigma` uses the native filter before Top-K, matching llama.cpp's common
sampling order; `0` is a native no-op. It is rejected with Mirostat because the
current Mirostat chain does not run this filter. When disabled, the existing
sampler order is unchanged.

Adaptive-P uses the native terminal selector after temperature and replaces
the ordinary distribution/greedy selector. It is disabled by default. Its
target must be `-1` (disabled) or `0`–`1`, and its decay must be `0`–`0.99`;
the existing `seed` supplies its uint32 seed, with `-1` mapped to
`LLAMA_DEFAULT_SEED`. Adaptive-P is rejected with Mirostat and temperature
zero. Existing top-k/top-p/min-p settings retain their defaults; callers should
use only mild truncation before Adaptive-P, as recommended by the pinned engine.
When Adaptive-P is disabled, changing only its decay stores the option without
rebuilding or resetting the active sampler; the value takes effect when a later
call sets a nonnegative target.

In the pinned llama.cpp revision, `llama_sampler_clone` for Adaptive-P copies
its adaptive EMA and pending-token fields but reinitializes rather than copies
the advanced RNG state. Therefore tclllama allows direct generation with
Adaptive-P, but rejects `batch_step`, snapshots containing active Adaptive-P,
and forks that would clone an Adaptive-P sampler. These operations rely on sampler
clones and cannot preserve its RNG contract with this upstream implementation.
The clone discrepancy is characterized in `CHARACTERIZATION.md`; the binding
does not implement a substitute sampler or RNG serialization format.

### Generate from native prompt IDs

`llama::generate handle {} -prompt_ids tokenList ?switches?` accepts a
nonempty vocabulary ID list and an empty positional prompt. Omit
`-system`. Pass IDs from the same model, for example the result of
`dict get [$plan tokenize -policy structured] tokenIds`. The binding
uses the IDs verbatim and leaves at least one position for generation.
Normal reset, generation, sampling, callback and telemetry semantics apply.
An invalid list, ID or capacity check fails before changing inference state.
Use a fresh context for an independent prompt.

### JSON Schema structured generation

`json_schema` is a JSON string in the persistent `-options` dictionary for
generate/chat. The binding parses it and calls llama.cpp's native converter,
forcing GBNF output. Empty strings disable either restriction mode. Active
`grammar` and `json_schema` are mutually exclusive, including persisted values;
switch explicitly, e.g. `-options [dict create grammar {} json_schema $schema]`.
Malformed JSON reports `JSON syntax error`; unsupported/invalid schemas report
`JSON Schema conversion error`. Both conversion errors set
`{TCLLLAMA GENERATION SCHEMA}`. Configuration errors preserve the active
context and sampler. Sampling/termination errors follow the GBNF contract.

The supported subset is deliberately narrower than the native converter:

- Every schema node must be an object with an explicit single string `type`:
  object, array, string, integer, number, boolean, or null.
- Objects require a `properties` object and explicit `additionalProperties:false`.
  Optional `required` is an array of unique names declared in properties.
- Arrays require a single `items` schema. Optional `minItems`/`maxItems` are
  integers from 0 to 64, with minimum no larger than maximum. Omission of
  maxItems leaves the native grammar unbounded; it does not insert a maximum.
- Primitive types allow either `enum` (1 to 64 values) or `const`, with values
  matching that type. They cannot be combined with structural constraints.
- String `title` and `description` are permitted annotations. Other keywords
  are rejected, including refs, composition, pattern/format, numeric bounds,
  string length, uniqueItems, and schema version declarations. Boolean schemas
  and union type arrays are not accepted. Nesting depth is limited to 16 and
  each properties map to 64 entries. These are binding acceptance limits.

The native converter, not this binding, builds the grammar. Accepted output
is governed by that grammar, not by a general JSON Schema validator. Object
property ordering and whitespace follow native conversion rules. The native
JSON parser's handling of duplicate JSON keys is not additionally validated.
Continuation, reset, sampler reconstruction, snapshots, UTF-8 and partial
output behave as for GBNF. Incomplete output after a token limit need not be
valid JSON. No external refs are fetched and no automatic schema repair occurs.

### GBNF grammar

The persistent sampling option `grammar` accepts a GBNF string whose start
rule is `root`. An empty string disables it:

```tcl
set reply [llama::generate $h "Answer" -reset 1 \
    -options [dict create grammar {root ::= "yes" | "no"}]]
```

The same option works with `llama::chat`. Invalid grammars return a Tcl error
before the new sampler is installed. The grammar is applied before other
sampling components; a lack of selectable candidates or an invalid selection
returns an error and clears the inference state. Tokens are accepted only after
selection is checked. Native grammar implementation assertions remain a limit;
no guarantee is made for every malformed grammar or model.

Grammar configuration persists on the handle. Without a reset the grammar
continues from its previous generated tokens; `-reset` and chat restart it.
Changing sampling parameters rebuilds the sampler and resets grammar progress;
changing only `num_predict` or `-max_tokens` does not. Snapshots preserve the
grammar and its progress along with the rest of the sampler. With a grammar,
textual stop marker filtering is disabled, while native control and EOG tokens
and `-stop_ids` remain in effect. Token/context limits and callback errors can
leave an incomplete grammatical prefix; callbacks may already have received
that prefix.

### Logit bias

`-options` accepts a persistent `logit_bias` dictionary mapping vocabulary
token IDs to finite logit adjustments or the literal `suppress`:

```tcl
set reply [llama::generate $h "Answer" -reset 1 \
    -options [dict create logit_bias [dict create 42 2.0 99 suppress]]]
```

IDs must be integers from zero through `n_vocab - 1`, each ID may occur only
once, and at most 4096 entries are accepted. Finite values are limited to
`-100` through `100`. The value `suppress` maps to negative infinity in the
native llama.cpp sampler; it removes that token from selection, unlike a large
finite negative adjustment. An empty dictionary clears the setting. Malformed
or out-of-range values return a Tcl error without replacing the active sampler.

Bias is applied after grammar filtering and before penalties, top-k/top-p/min-p,
temperature, and the selected final sampler. It therefore cannot re-enable a
token excluded by GBNF or JSON Schema. The same ordering is used with Mirostat;
the bias changes its input candidate logits, while Mirostat retains its native
adaptive state. If all candidates are suppressed, restricted sampling returns
a Tcl error and resets inference rather than passing an empty selection to a
native selector. Without grammar or bias, the existing native sampling path is
unchanged. With bias but without grammar, a validated candidate path is used to
detect an empty candidate set before accepting a token.

Bias settings persist on the handle, are reported under
`llama::info $h`'s `sampling logit_bias` dictionary, and are copied by snapshots
along with the sampler state. Snapshot restore reinstates both their values and
the sampler's adaptive/history state. Reset restarts the sampler while keeping
the configured bias. Selected EOS/control tokens and `-stop_ids` still stop
generation under the existing rules, although a bias can change how likely a
token is to be selected. Callback and partial-output policies are unchanged. A
synthetic native test checks the numeric effect on known logits; generated text
alone is not used to prove the adjustment.

### Typical, DRY, and XTC samplers

The `-options` dictionary also exposes three native llama.cpp samplers:

| Option | Default | Valid values / effect |
| --- | ---: | --- |
| `typical_p` | `1.0` | `0.0`–`1.0`; `1.0` disables locally typical sampling. |
| `dry_multiplier` | `0.0` | `0.0`–`100.0`; `0.0` disables DRY. |
| `dry_base` | `1.75` | `1.0`–`100.0`; DRY repetition growth base. |
| `dry_allowed_length` | `2` | Integer `0`–`2048`; repeated prefix length tolerated by DRY. |
| `dry_penalty_last_n` | `64` | Integer `0`–`2048`; DRY history window. Must be positive when `dry_multiplier` is positive. |
| `dry_sequence_breakers` | `{"\n" ":" "\"" "*"}` | Tcl list of at most 64 unique nonempty strings, each at most 40 UTF-8 bytes. `{}` removes all sequence breakers. |
| `xtc_probability` | `0.0` | `0.0`–`1.0`; `0.0` disables XTC. |
| `xtc_threshold` | `0.1` | `0.0`–`0.5`; XTC probability threshold. |

Typical and XTC use native `min_keep = 1`; the sampling seed is the handle's
existing `seed`. DRY uses llama.cpp's default sequence breakers above. Its
native initialization scans the vocabulary for each configured breaker, so
enabling/rebuilding DRY can take longer than the other sampler setups. Invalid
parameters and duplicate/oversized breakers return Tcl errors before changing
the active sampler. All settings persist and are exposed in the `sampling`
dictionary returned by `llama::info`.

The chain order is the existing order with DRY after penalties, Typical after
top-k and before top-p, and XTC after min-p and before temperature. These
positions follow llama.cpp's common sampling sequence. The strategies combine
with logit bias and GBNF/JSON Schema; grammar filtering remains first, so these
samplers cannot reintroduce grammar-excluded tokens. They also retain native
clone/reset behavior and are included in handle snapshots. When all three are
disabled, no new sampler component is added and the existing sampling path is
preserved.

llama.cpp's common Mirostat construction uses a separate chain that omits DRY,
Typical, and XTC. Therefore tclllama rejects a configuration with Mirostat 1 or
2 whenever any of these strategies is enabled, rather than silently ignoring
the requested strategy. Disable the strategy (for example, set `typical_p 1`,
`dry_multiplier 0`, or `xtc_probability 0`) before enabling Mirostat.

### `llama::info` model and context data

`llama::info $handle` preserves its existing top-level keys (`n_ctx`, `n_past`,
`n_ctx_used`, `n_ctx_available`, `n_batch`, `n_ubatch`, thread counts,
`model_desc`, `n_vocab`, `model_size`, `model_n_params`, `sampling` and
`telemetry`). It also reports `native_state_only`, true when a native
context/sequence restore could not be reconciled with the binding's logical
state; eligible restores may synchronize positions and use fresh sampling
after new input is decoded. `llama::clear_cache` or a complete tclllama
snapshot restore also clears the flag. The `model` subdictionary contains
loaded-model properties:

```tcl
set info [llama::info $handle]
set architecture [dict get $info model architecture]
set training_context [dict get $info model n_ctx_train]
set effective_context [dict get $info n_ctx]
```

The subdictionary provides `file_type`, `n_ctx_train`, `n_embd`, `n_embd_inp`,
`n_embd_out`, `n_layer`, `n_head`, `n_head_kv`, `vocab_type`, encoder/decoder
and recurrent/hybrid/diffusion flags, BOS/EOS/EOT token IDs, and tokenizer
add-BOS/add-EOS/add-SEP flags. Scalar metadata strings such as `architecture`,
`name`, `description`, `basename`, `finetune`, `size_label`, `tokenizer_model`
and `tokenizer_pre` are included only if present in the model. `model_desc`,
vocabulary count, logical model size and parameter count remain at their existing
top-level keys. `llama::info $model` accepts a live `model_load` handle and
returns those four keys and the same `model` dictionary without allocating a
context. Its `model load_us` field records the original native load call and is
shared by all contexts of that owner. Native `model_size` counts logical tensor
bytes. Use Tcl file size for bytes on disk. Negative special-token IDs are the
native API's sentinel for an unavailable token. Training context describes the
model metadata. Top-level `n_ctx` is the effective runtime context.
`n_ctx_available` retains the binding's requested capacity minus its current
logical position. Use `context effective` for the native capacity getters.

`llama::init` also accepts `-options` before or after the optional positional
context size. Its dictionary keys are `n_threads` (1–256), `n_threads_batch`
(1–256), `n_batch` (1–2048; default 2048 to preserve current behavior),
`n_ubatch` (1–2048 and no larger than `n_batch`), `n_gpu_layers` (-1–999;
native default -1), `main_gpu` (0–`llama_max_devices()-1`; native default 0), and boolean `check_tensors`,
`offload_kqv`, and `flash_attn`. The thread counts and boolean context keys
retain llama.cpp defaults unless specified. `n_ctx` remains positional and
defaults to 4096. Model-loading options are applied before context creation;
context-only keys configure each independent context. See the advanced loading
section for additional model options.
GPU configuration has not been verified on GPU hardware. Sampling options
passed to `-options` and `-max_tokens` are applied to
the handle and persist for later calls, matching the current implementation.
Whether these should instead be per-call settings remains an open API decision.
Initialization options and defaults are listed in the preceding paragraph;
unsupported legacy keys are rejected.

### Operation metrics

Durations are monotonic wall-clock intervals measured by the binding. Fields
ending in `_us` are integer microseconds, while legacy `_ms` fields are
floating-point milliseconds. Zero can indicate an unentered phase or work
below clock resolution. Counts describe work on the calling interpreter and
handle. CPU profiles are characterized. Native performance counters
configured by `no_perf` are independent.

| Source | Counts and duration boundaries |
|---|---|
| `info model load_us`, `$projector info load_us` | One successful native model load or MTMD initialization. Filesystem checks, registration and later calls are outside this interval. Reused owners retain the original load measurement. |
| `info $ctx telemetry` for `generate` or `chat` | `prepare_us` covers input preparation through the sampling update and any reset before prefill. `n_eval` counts tokens submitted for that call's prompt, including added specials. `t_eval_ms` covers prompt decode. `n_gen` counts ordinary decoded output tokens. `t_gen_ms` covers the output loop, including callbacks and final flush. Existing rate fields derive from the counts and times. Successful calls publish the sample together. An error preserves the prior sample. Explicit cache clear and native context replacement operations that reset telemetry clear the sample. |
| `embed` or `embed_batch -details true` | `prepare_us` covers validation, tokenization, batch preparation and initial memory clear after switch parsing. `embedding_us` covers the native evaluation and extraction into owned floats, including synchronization by the native getter. Normalization, serialization and final memory cleanup are outside those intervals. |
| `generate_plan` diagnostics | `prepare_us` covers plan inputs, restrictions and sampler preparation after the initial control check. `context_create_us` covers the disposable native context constructor. `prefill_us` covers text prefill including its checkpoints or, on MTMD, the native text and image decode intervals. `encode_us` covers MTMD projection only. `generation_us` covers the output loop and its callbacks. `release_us` covers destruction of the disposable native context, sampler and any chunks before the terminal event. |

Phase intervals in a plan do not overlap. Cancellation latencies
`cancelObserved_us` and `cancelToResult_us` span stages and are separate
observations. A cancel result counts only completed prefill rows and decoded
output tokens. For example, encode can finish before cancellation even when
zero image rows reach prefill. Normal termination or cancellation does not
close persistent model, context or projector handles. Plan error paths
preserve Tcl completion options and use scoped cleanup, with no terminal
metric dictionary on those paths. A terminal callback can itself fail after
receiving a result, in which case its error propagates. For persistent calls
measure explicit handle release, resident occupancy and total call latency
in Tcl. These CPU intervals do not force extra device synchronization.

Catalog code can consume declared GGUF metadata and descriptor pages directly.
Use model/context queries for loaded recipe properties and effective capacity.
Device memory and logical model size are inputs to admission estimates. Measure
resident process memory, peak loading usage, active leases and TTL in Tcl.
Combine these sources in the consumer when applying policy, deriving
end-to-end timing, or converting to a service contract. Count load time only
when the consumer actually loads an owner.

## Inference continuity (current implementation)

### Inspecting and truncating inference memory

`llama::memory_info $h` returns a dictionary with `sequence` (always 0),
`pos_min`, `pos_max`, `n_past` and `can_shift`. Native positions are inclusive;
an empty sequence reports -1 for both position bounds. `can_shift` reports a
native capability, not an exposed shift operation. Windowed caches can have a
nonzero minimum, so position bounds do not imply a physical KV cell count.

`llama::memory_truncate $h position` removes the suffix from `position`
inclusive onward and returns the new position. The integer must be between 0
and `n_past`. A position equal to `n_past` is a no-op. Partial truncation
requires proof that every position from 0 through `n_past - 1` is present.
The binding rejects partial truncation when it cannot establish this coverage.
Position 0 clears the sequence. The binding verifies the resulting prefix in
a temporary context before replacing the active context. On success the sampler
is reset, including grammar and random/penalty history, while persistent options remain;
telemetry is cleared. This intentionally does not reconstruct sampler history
for retained tokens. The next `generate` appends to the retained prefix.

The existing snapshot remains unchanged and can restore its saved context and
sampler. Memory operations reject busy and invalid handles. Temporary restore
requires additional memory. See `sequence memory` for guarded edits when a
simple suffix truncation does not apply.

### Native llama.cpp state APIs

These commands expose llama.cpp's native context and sequence state functions.
They return native state, not a portable tclllama conversation snapshot. The
binary commands use Tcl byte arrays and preserve arbitrary bytes, including NUL
and non-UTF-8 values.

```tcl
set bytes [llama::state_get $handle]
puts "native bytes: [llama::state_size $handle]"
llama::state_set $otherHandle $bytes

set tokens [llama::tokenize $handle {a short prompt}]
llama::state_save_file $handle state.bin $tokens
set loaded [llama::state_load_file $otherHandle state.bin]

set seqBytes [llama::state_seq_get $handle 1]
llama::state_seq_set $otherHandle 2 $seqBytes
```

Whole-context operations:

- `llama::state_size handle` returns the size reported for saving the current
  native context. In accordance with llama.cpp's header, this value must not be
  used to size a restore buffer.
- `llama::state_get handle` returns the context state as a Tcl byte array.
- `llama::state_set handle byteArray` restores into a compatible temporary
  context and replaces the active native context only when llama.cpp consumes
  the complete buffer. It returns the consumed byte count.
- `llama::state_save_file handle path tokens` writes llama.cpp's native session
  file, including the caller-supplied token list, and returns the token count.
  The caller is responsible for supplying the tokens corresponding to the
  context state.
- `llama::state_load_file handle path` loads into a temporary context, then
  returns a dictionary containing `tokens` and `token_count`.

Sequence operations are `llama::state_seq_size handle sequenceId ?-flags
none|partial_only?`, `llama::state_seq_get handle sequenceId ?-flags
none|partial_only?`, `llama::state_seq_set handle destinationSequenceId
byteArray ?-flags none|partial_only?`, `llama::state_seq_save_file handle
sequenceId path tokens`, and `llama::state_seq_load_file handle
destinationSequenceId path`. The `swa_only` spelling is accepted as an alias for
llama.cpp's `PARTIAL_ONLY` flag. Sequence load returns a dictionary with
`bytes_read`, `tokens`, and `token_count`; save returns the native byte count.
The native sequence-state format carries a source sequence ID; the set/load
commands use llama.cpp's destination-ID remapping behavior.
Sequence IDs must be within the context's native `n_seq_max` range; these raw
state commands do not require the ID to exist in tclllama's logical sequence
registry.

The `ON_DEVICE` extended flag is not exposed: it represents backend/device
state rather than a host byte array and has different lifetime rules. State
queries and saves are rejected while a fork's KV copy is pending. The native
functions do not serialize tclllama's sampler chains, grammar progress,
logits registry, options, sequence table or terminal flags. A successful
restore therefore does not restore the exact mutable sampling state.

For a full-context restore, tclllama can resume binding inference only when the
restored memory is a contiguous sequence 0 starting at position 0, the context
has `n_seq_max == 1`, and the model is the tested conventional decoder
architecture (`llama` or `qwen3`) without recurrent, hybrid or sliding-window
memory. In that case tclllama synchronizes `n_past` from native memory and
replaces the handle sampler with a fresh sampler built from the handle's
persistent options. After `state_set`, the caller must supply new prompt tokens
through `llama::generate` or `llama::prefill`; native state does not preserve
the output logits needed to sample immediately. A session loaded by
`state_load_file` is eligible only when its returned token count matches the
restored contiguous memory length.

For a full per-sequence restore using `-flags none`, tclllama can reconcile
only the destination sequence in an otherwise synchronized handle. It updates
that sequence's position and, in `independent` mode, prepares a fresh sampler
from that sequence's saved options while clearing its saved logits and
`sampling_started`/`finished` flags. The caller must run
`llama::sequence $h prefill $id $newTokenIds` before generation so llama.cpp
computes fresh logits. For a one-sequence handle restoring sequence 0, the
ordinary handle sampler and `n_past` are synchronized as for a full-context
restore. Sequence-file continuation additionally requires its returned token
count to match the restored native position.

`native_state_only` remains true when the restored state cannot be reconciled,
including multisequence full-context states, partial-only sequence states,
noncontiguous or shifted positions, unsupported memory architectures, and a
sequence restore layered on top of a prior unreconciled native state. In this
mode, binding inference remains blocked until `llama::clear_cache` resets the
context or `llama::snapshot_restore` restores a complete tclllama snapshot.
This status is reported by `llama::info`.

For conventional memory the binding checks both the native position range and
the occupied positions. It inspects cell metadata in a temporary per-sequence
serialization produced by the pinned engine from the restored context. Every
position from zero through the maximum must occur. Repeated positions (for
example after division) count once. This check may require copying native
tensor data into host memory. If the binding cannot establish coverage, it
keeps the handle in native-only mode.

Use the same effective model weights, vocabulary, and compatible context,
adapter and control settings when transferring native state. The native
context and sequence formats, including their file wrappers, carry no
verifiable identity of the producing weights. A native read can accept
different weights when the geometry and layout match. Successful import
and `native_state_only false` describe structural compatibility and binding
position reconciliation. They do not verify the origin or suitability of the
KV data for the destination model.

All supported continuation is **new sampling from the restored native prefix**,
not exact restoration of the old sampler. The sampler is newly initialized;
penalty/DRY history, grammar progress, RNG/adaptive sampler state and previously
saved logits are not restored. An active grammar starts from its initial state
for newly sampled tokens and does not validate the earlier restored prefix.
Deterministic equivalence with the pre-save continuation is not promised.

Restore commands use a temporary context (and, for sequence restore, a copy of
the active native context) to preserve the active context if preparation or
native validation fails. This costs additional memory during restore and does
not make upstream file writes atomic. Native session compatibility remains
subject to llama.cpp's format, model architecture, model/context configuration
and revision. Do not treat these files or byte arrays as portable across
arbitrary models or llama.cpp versions. The native implementation validates
less metadata than a general conversation archive would require.

The pinned header describes context state size as logits, embeddings and
memory. In the matching source, however, `llama_context::state_write_data`
writes model architecture metadata and delegates state serialization to the
native memory object; it does not serialize the context's output-logit or
embedding buffers in that function. Treat those output buffers as unverified
for restoration. Sequence state APIs serialize native memory for one sequence
and do not include tclllama sampler state. The binding only permits the
position-checked continuation cases described above, after new input is decoded
to produce logits.
`state_load_file` and `state_seq_load_file` return token history because the
native file APIs require caller-managed token buffers; those tokens do not
restore sampler history.

### Temporary snapshots

`llama::snapshot_save $h` replaces the handle's single private in-memory
snapshot and returns the native context state size in bytes. `llama::snapshot_restore $h`
restores it; `llama::snapshot_discard $h` releases it. Restore and discard
return an error if none exists. These operations reject a busy or invalid handle.
Snapshots are freed with the handle and cannot be transferred, saved to files,
or used in another process.

The snapshot includes native context memory, `n_past`, a cloned sampler and
the handle's persistent sampling parameters, including `num_predict`. Restore
reverts those parameters and clears the binding's telemetry. It creates a
temporary context with the same model and creation parameters, reads the native
state there, and swaps it in only after success. For conventional llama/qwen3 KV
memory, both save and restore verify that each saved sequence covers its full
logical prefix. Other legacy same-handle snapshots rely on the native engine
and capture only eligible binding-owned state. A successful restore clears
the pending KV flag for both single- and multi-sequence handles. Restore
temporarily requires additional context memory, besides the snapshot buffer. Snapshots do not change
the model or initialization options. State portability across different models,
contexts, backends or llama.cpp versions is not provided. Exact continuation is
not guaranteed for every model, backend or source of nondeterminism.

For supported multi-sequence decoder contexts, the same commands snapshot the
entire handle: native context/KV state, all sequence registrations and
positions, and (in `independent` mode) each sequence's persistent sampling
options, cloned mutable sampler, saved logits, `sampling_started` and `finished`
flags. Restoring replaces the current sequence registry with the saved one, so
sequences created later disappear and sequences deleted later reappear. It also
restores the handle-level sampling defaults. A save is rejected while a fork
copy is pending or when native memory positions do not match the binding's
contiguous sequence positions. Restoring a prior snapshot while a fork copy is
pending rolls back that fork by replacing the context.

Multi-sequence snapshots are currently restricted to `llama` and `qwen3`
decoder models with non-recurrent, non-hybrid memory and no sliding-window
attention. These are the decoder memory families exercised by this project;
other architectures and GPU backends are not thereby validated. Native
`llama_state_get_data` captures the whole context, while the binding separately
clones logical sampler state and copies sequence metadata. Save/restore is
in-memory only, handle-local and non-portable. Restore temporarily allocates a
second context and sampler copies; peak memory has not been benchmarked. Native
allocation or state-restore failures are reported before the active context is
replaced; process failure or an unrecoverable native-library fault is outside
this guarantee.

`generate` appends prompt and generated tokens to the current context. Its
`-reset true` clears context and sampler history first; `clear_cache` does
the same. Each `chat` call clears that history and evaluates the supplied
message list using the model template. A subsequent `generate` continues from
the context left by chat. Callers must supply the desired conversation history
to each chat call. Chat does not accept `-reset`.

Configuration values remain on the handle across resets. Supplying changed
sampling parameters rebuilds the sampler and persists the resulting values;
changing only `-max_tokens` or `num_predict`, or repeating identical sampling
parameters, preserves its history. Sampled stop tokens may
enter sampler history without entering the context. The exact relationship
between sampler history, prompt tokens and per-call options remains an API
design question. An error from a streaming callback or a decode failure clears
the inference context and sampler history so the handle can be reused. Input
validation errors preserve the prior context. Callback errors can occur after
partial text has already been delivered to the callback.

The normal sampling chain applies penalties, top-k, top-p, min-p and
temperature, followed by a distribution selector (greedy when temperature is
zero). Mirostat modes instead use penalties, temperature and the selected
Mirostat selector; top-k, top-p and min-p do not apply in those modes. The
prompt is not currently fed to the sampler's penalty history. Rebuilding after
a change to a sampling parameter discards that history. Sampled stopping tokens
are accepted by llama.cpp before the binding recognizes them as stops.

The llama.cpp completion example feeds prompt tokens into its common sampling
chain. This binding currently does not: choosing whether repetition penalties
should also apply to the prompt changes output behavior and remains undecided.
The native penalty sampler can be cloned with its history intact, but changing
penalty parameters, the history window, the random seed, or Mirostat requires
separate decisions about replay and adaptive/random state. A new sampler starts
with empty history; changing sampling parameters currently has that effect.
The synthetic native regression in `tests/sampler_history.cpp` demonstrates
the difference between accepted, cloned, rebuilt, and reset penalty state.

## Streaming and termination

`-callback command` invokes the Tcl command synchronously with each available
text fragment. On success, concatenating the fragments in order produces the
returned string. Chunk sizes are not fixed. Callback errors interrupt generation,
propagate to Tcl, and clear inference state if the handle remains live; already
delivered fragments cannot be recalled. A callback may also delete the handle,
as described above. There is no separate cancellation or completion callback.

Generation stops at llama.cpp EOG or control tokens, a `-stop_ids` token, the
token or context limit, or a recognized textual stop marker. Stop tokens are
not emitted or decoded, though the sampler has already accepted them. Textual
markers are filtered across token boundaries. Valid UTF-8 sequences are kept
intact across chunks; malformed or incomplete sequences are replaced with U+FFFD.
An unfinished textual marker prefix at the end is returned as ordinary text.
The control-token rule is broader than EOG and may stop at other control tokens;
the fixed set of textual markers cannot cover every model convention.


### Token logprobs

Ordinary text generation and legacy chat accept these call-local switches
in the conventional, advanced textual and advanced MTMD CPU builds:

```tcl
llama::generate $ctx $prompt -logprobs true -top_logprobs 5 -max_tokens 32
llama::chat $ctx $messages -logprobs true -logprob_callback $observer
```

- `-logprobs boolean` defaults to false. When true, the command returns the
  usual detailed result with an additional `logprobs` list. It leaves the
  context's persistent sampling options unchanged.
- `-top_logprobs N` defaults to zero and accepts 0 through 20. Zero reports
  the selected token only. Positive values require `-logprobs true`.
- `-logprob_callback commandPrefix` optionally receives one record at each
  completed sample. It requires `-logprobs true` and a nonempty Tcl list.
  The returned list also retains each record.

Each record has `index` (zero-based sample ordinal), `stage`, `decoded`,
`token` (the selected token) and `alternatives` (up to N ranked entries).
Each token entry contains a native integer `id`, a `bytes` Tcl ByteArray
and double values `probability` and `logprob`. The log probability uses the
natural logarithm. Its probability can underflow to zero while the log
probability remains finite. Top entries are ordered by decreasing score
with ascending ID as the tie break. The top list can include the selected
token. Its probabilities use the full finite support as denominator,
including candidates outside the list. Masked IDs are omitted from the
ranking.

`stage model_logits` means the original model row. With GBNF or JSON Schema,
`stage grammar_masked_logits` means the row after the binding's native grammar
stage, before bias, history penalties, temperature or candidate filters.
The binding computes a stable log-softmax from that stage. Greedy,
categorical selection and existing strategies still use their configured
selection paths. For example, greedy decoding can choose a token whose
preselection probability is below one. The selected ID can also differ from
the highest-ranked ID because of bias or sampling. This API reports no
post-filter probability and adds no sampling or acceptance step.

Sampled terminal IDs, including native EOG, controls, explicit stop IDs and a
token that completes a text stop marker, have `decoded false` and a `reason`.
Decoded samples have `decoded true`. Context and token limits and cancellation
between samples generate no additional records. ByteArrays remain usable
after the call or context teardown. A token piece can contain only part of a
UTF-8 scalar or bytes the legacy text stream filters or replaces.

The observer runs after decode or terminal classification, on the owning
interpreter thread while the context is busy. Its sample ordinals are
independent of the fragment boundaries passed to `-callback`. For example,
two sample records can supply bytes for one text fragment. Callback errors
propagate with their Tcl options. A successful observer that deletes the
active handle stops generation safely. Previously delivered text and
records remain with the caller.

Observation allows up to 4096 requested output tokens and a vocabulary of
up to 1,048,576 IDs. It caps each piece at 4096 bytes and the total copied
piece payload at 2 MiB, counting selected and ranked copies. Bounds, malformed
scores and unavailable native data cause an error rather than a partial
successful observation result. Observation costs a copied float row and a
vocabulary scan with a bounded top-N heap per sample. Observation errors
use `{TCLLLAMA GENERATION logprob_input}`, `logprob_distribution`,
`logprob_limit` or `logprob_callback_error` as applicable. Tcl conversions,
native sampling and callback completion use their own diagnostics. The
normal output and sampler result contract apply when observation is off.

Plans, FIM and multi-sequence generation retain their existing APIs.
The future A10 adapter owns text-fragment alignment, terminal filtering,
JSON-safe conversion and any reference-specific clipping. It can consume
the per-sample records directly to associate IDs, bytes and scores.

## Loading and command reference

Package loading rejects a conflicting provided version or an occupied
dispatcher name. Existing Tcl commands and namespaces are preserved.
If registration or package provision fails, the binding removes the commands
and namespaces created by that load attempt. The native backend is initialized
once per loaded extension.

Load the package with:

```tcl
package require tclllama 0.1.0
```

Applications can load `package require tclllama::catalog 0.1.0` in an
independent Tcl interpreter. The catalog uses explicit stores with
`registry` or flat `ollama` layouts. Its administration commands use Tcl
values and structured errors.

```tcl
::tclllama::catalog::openStore root ?aliases? ?layout?
::tclllama::catalog::normalize reference
::tclllama::catalog::listModels store ?check?
::tclllama::catalog::inspect store reference ?check? ?gguf?
::tclllama::catalog::referenceCounts store
::tclllama::catalog::copyModel store source destination
::tclllama::catalog::deleteModel store reference ?mode? ?protectedDigests?
::tclllama::catalog::recover store ?protectedDigests?
::tclllama::catalog::collectDeferred store ?protectedDigests?
```

The [catalog reference](MODEL_CATALOG.md) specifies selector and verification
rules, named publication and protection of shared components. Pull fetches
a flat manifest and verifies its prerequisites. Push publishes a verified
local model.

```tcl
::tclllama::catalog::pullModel store reference ?options?
::tclllama::catalog::pushModel store reference destination ?options?
```

Push requires a fully qualified remote tag and reads the remote manifest
back to confirm its digest. HTTPS uses verified TLS. Push requires explicit
repository authorization, and pull takes it when a scoped Bearer exchange is
needed. Both provide structured progress. Push distinguishes
confirmed, rejected and uncertain publication and checks remote state
before sending a manifest on a later call. See
[MODEL_CATALOG.md](MODEL_CATALOG.md#push-a-verified-model) for the Tcl
contracts, byte budgets and fixture profile. The operator can expose this
command through POST `/api/push` as described in [SERVER.md](SERVER.md).
Local creation uses these Tcl commands:

```tcl
::tclllama::catalog::importGGUF store source destination ?options?
::tclllama::catalog::createModel store destination modelfile ?options?
```

`importGGUF` checks and stores an authorized single-file GGUF. `createModel`
stores a Modelfile recipe based on a verified local model or explicitly
authorized GGUF. Both return `status`, manifest `path` and `digest`, and
`weightsReused`. `inspect` exposes stored settings with per-component
provenance. The caller selects the model and applies execution options when
loading native handles. See [MODEL_CATALOG.md](MODEL_CATALOG.md) for source
authorization, supported directives, integrity and recovery.

The same catalog exposes digest-addressed storage without loading a model:

```tcl
::tclllama::catalog::inspectBlob store digest ?check? ?expectedSize?
::tclllama::catalog::receiveBlob store digest maxBytes readCmd ?options?
```

`inspectBlob` defaults to metadata-only existence checks. The optional
`size` and `digest` levels validate the requested byte properties.
`receiveBlob` asks the caller's source prefix for bounded binary chunks
until explicit EOF, validates the incoming digest and closed stage, and
publishes or reuses the blob. The return dictionary contains `status`,
`path`, `digest` and `size`. Input channels remain caller-owned. Use
`createModel` with `-blob` to authorize a verified local GGUF by digest.
The [catalog reference](MODEL_CATALOG.md#inspect-and-receive-blobs-by-digest)
defines the callback protocol, limits and recovery. The
[HTTP service contract](SERVER.md#receive-blobs-and-create-local-models)
covers blob HEAD and POST and fixed creation from local sources.

The package registers these public commands:

| Command | Purpose |
| --- | --- |
| `llama::devices` | List registered devices without loading a model. |
| `llama::backend_info` | Query registered backends and native support flags. |
| `llama::engine_info` | Return llama.cpp version, system feature text and native general limits. |
| `llama::chat_templates` | List llama.cpp built-in chat-template names. |
| `llama::model_template modelHandle ?name?` | Query a model's default or named native chat template. |
| `llama::init model_path ?n_ctx? ?-options dict?` | Load a GGUF and create a Tcl handle. |
| `llama::free handle` | Delete a handle and release its native resources. |
| `llama::model_load model_path ?-options modelOptions?` | Load one native model object and return its model handle. |
| `llama::model_free modelHandle` | Release a model handle when no contexts reference it. |
| `llama::context_create modelHandle ?n_ctx? ?-options contextOptions?` | Create a separate inference context using that model object. |
| `llama::context_free contextHandle` | Release one context while retaining any still-referenced shared model. |
| `llama::generate handle prompt ?switches?` | Continue or reset text generation. |
| `llama::chat handle messages ?switches?` | Format messages and generate a response. |
| `llama::tokenize handle text ?-add_special boolean? ?-parse_special boolean?` | Return token IDs using llama.cpp tokenization flags; omitted flags retain legacy defaults. |
| `llama::detokenize handle token_list ?-native? ?-remove_special boolean? ?-unparse_special boolean?` | Keep legacy per-token text by default, or return native detokenized bytes explicitly. |
| `llama::info handle` | Describe a loaded model or report model, context, sampling and telemetry for a context handle. |
| `llama::get_context handle` | Return the current `n_past` token position. |
| `llama::memory_info handle` | Inspect native sequence 0 position bounds and shift capability. |
| `llama::memory_truncate handle position` | Remove a sequence 0 suffix and reset sampler history. |
| `llama::prefill handle tokenIds` | Decode a batch of prompt tokens into sequence 0. |
| `llama::batch_prefill handle entries` | Decode prompt tokens for multiple registered sequences in one native call. |
| `llama::sequence handle generate_text sequenceId ?switches?` | Generate text synchronously from an independently sampled sequence. |
| `llama::clear_cache handle` | Reset context, sampler history and telemetry. |
| `llama::snapshot_save handle` | Replace the handle's in-memory snapshot. |
| `llama::snapshot_restore handle` | Restore the saved snapshot. |
| `llama::snapshot_discard handle` | Discard the saved snapshot. |
| `llama::state_size handle` | Return native context-state size for saving. |
| `llama::state_get handle` / `llama::state_set handle bytes` | Read or restore native context state as a Tcl byte array. |
| `llama::state_save_file handle path tokens` / `llama::state_load_file handle path` | Save/load a llama.cpp native session file and token list. |
| `llama::state_seq_size handle id` / `llama::state_seq_get handle id` / `llama::state_seq_set handle destinationId bytes` | Read or restore native sequence state. |
| `llama::state_seq_save_file handle id path tokens` / `llama::state_seq_load_file handle destinationId path` | Save/load native sequence state and token list. |
| `llama::verbose handle ?boolean?` | Read or set per-handle diagnostic output. |
| `llama::version` | Return tclllama package/build metadata. |

A chat message is a Tcl dictionary with non-empty `role` and a `content` field.
The message list is formatted using the model's `tokenizer.chat_template` when
available; otherwise it renders each message as `role: content` followed by
a newline and appends `assistant: `. For a model template the two native render
passes must agree on the output length before decoding.
Template availability and behavior depend on the GGUF. `llama::chat` resets
inference state on each call, so pass the conversation history required for
that turn. A later `llama::generate` continues from the context left by chat.
The built-in template catalog, a model's default template and model-specific
named templates are separate queries. `llama::model_template` retrieves text;
it does not apply Jinja, process tool calls, or change `llama::chat`.

`llama::verbose` accepts Tcl booleans and returns the current boolean value; it
is not a multi-level logging control. `llama::version` returns `version`,
`edition` and `compiled`. Its `version` value is the Tcl package version
`0.1.0` and matches `package present tclllama`. The `edition` value is
`Universal Edition`. The `version` field from
`llama::engine_info` is reported by llama.cpp and is independent of the package
version. The historical internal progression `7.5` is retired as package
metadata. Public release `1.0.0` remains reserved for the joint tclllama and
`tclllama-server` release.

`llama::tokenize` and `llama::detokenize` require a loaded handle. Tokenization
uses the current model vocabulary; exact token IDs are model-specific. The
compatible call `llama::tokenize $handle $text` defaults to
`-add_special true -parse_special false`, matching the previous fixed native
arguments. Either option can be supplied once with a Tcl boolean value. Input
is passed with Tcl's explicit byte length, so embedded NUL bytes do not truncate
the text. Duplicate, malformed and unknown options are Tcl errors.
Native tokenizer exceptions return a Tcl error in `tokenize`, `embed`,
`embed_batch`, `generate` and `chat`. The failure precedes native evaluation
and changes to inference state. A failed embedding batch returns no partial list.

The compatible call `llama::detokenize $handle $tokenIds` retains the historic
per-token `llama_token_to_piece` path and its string result. It retries pieces
that exceed the initial buffer and preserves text after an interior NUL. To use the native
sequence operation explicitly, call:

```tcl
set bytes [llama::detokenize $handle $tokenIds -native \
    -remove_special false -unparse_special true]
```

The native path forwards `-remove_special` and `-unparse_special` to
`llama_detokenize`; both default to `false`. It validates every ID against the
handle's vocabulary before entering llama.cpp, grows the output buffer using
the native negative required-size result, and returns a Tcl ByteArray. The
ByteArray preserves exact output bytes, including NUL or byte sequences that
are not valid UTF-8; callers may decode it with Tcl's `encoding convertfrom`
when their model output is known to be UTF-8. The `-remove_special` and
`-unparse_special` switches require `-native`. The stored vocabulary spelling
from `llama::vocab` is also distinct from both an individual display piece and
the result of detokenizing a full token sequence. These queries do not alter
KV, positions or sampling state. `llama::info` separates model metadata
(including training context) from effective context settings. Fields whose GGUF
metadata is absent are omitted where the native query can detect absence.

The command options and failure behavior described above are the current
implementation contract. Historical singleton-style command examples and
superseded option tables are intentionally not part of this reference.

### Token batch prefill

`llama::prefill handle tokenIds` decodes a nonempty Tcl list of vocabulary token
IDs as prompt input in sequence 0 and returns the resulting `n_past`. Positions
are assigned consecutively starting at the current `n_past`; the batch cannot
exceed the effective `n_batch`, and at least one context position must remain.
The caller supplies any desired beginning-of-sequence token. The command does
not generate text, sample tokens or accept prompt tokens into the sampler;
this follows the existing `generate` prompt policy. It preserves persistent
sampling options and the sampler's current state. `generate` can append another
prompt and continue afterward. `chat` still resets inference as documented.

The list and token IDs are validated before decoding. Invalid input or failure
to prepare the batch leaves the state untouched. A native decode failure clears the active inference memory and
resets the sampler, as in `generate`, since native decode can partially modify
memory. Snapshots remain available; `snapshot_restore`, `clear_cache` and
`memory_truncate` retain their existing contracts. A busy or invalid handle is
rejected. The native batch is allocated and freed within the call. This API
supports only sequence 0; it does not expose independent sequences or their
samplers.

### Shared-context prefill sequences

Initialization accepts `n_seq_max` (1–64, default 1). A value greater than 1
selects **prefill-only multi-sequence mode** unless `sequence_sampling` is enabled.
For multi-sequence contexts, `n_batch` must be at least `n_seq_max`; this is
validated before native context creation because llama.cpp needs output capacity
for the configured sequence count.
The default retains
all existing behavior. `llama::info` adds `n_seq_max`, `n_ctx_seq` (effective native
capacity per sequence) and `sequence_mode` (`single`, `prefill_only` or `independent`). Native
rounding can change the effective total context allocation. Existing `n_past`,
`n_ctx_used` remain sequence-0 diagnostics, not aggregate KV occupancy.
`n_ctx_available` retains its legacy calculation (requested `n_ctx` minus
sequence-0 position); in multi mode it is not a usable per-sequence capacity.
Use the sequence query for per-sequence position and capacity.

```tcl
set h [llama::init $model 512 -options {n_seq_max 2}]
llama::sequence $h create 1
set ids [llama::tokenize $h {Hello world}]
llama::sequence $h prefill 0 $ids
llama::sequence $h prefill 1 $ids
puts [llama::sequence $h info 1]
llama::sequence $h delete 1
llama::free $h
```

`llama::sequence handle action sequenceId ?tokenIds?` requires multi-sequence
mode. IDs range from 0 through `n_seq_max - 1`; sequence 0 is registered at init.

- `create id`: registers an empty sequence, returns its ID; duplicates are errors.
- `info id`: returns a dict with `sequence`, `n_past`, `capacity`, `pos_min` and
  `pos_max`. Native empty positions are -1. Unregistered IDs are errors.
- `prefill id tokenIds`: appends a nonempty list of vocabulary token IDs at
  contiguous positions in that sequence. Returns its new `n_past`. It must fit
  the effective `n_batch` and leave one position within `n_ctx_seq`. No text or
  sampling is performed. Callers supply BOS tokens if desired.
- `delete id`: removes all native memory belonging to the registered sequence
  and unregisters it; returns an empty result. ID 0 cannot be deleted.

Validation or prefill batch-preparation errors preserve all sequence positions,
memory and cached logits. Native decode
failure resets **all** sequences because partially processed microbatches may
remain; registrations survive with position zero. `clear_cache` likewise clears
all native memory and resets registered positions. Memory queries and
`get_context` refer to sequence 0. Every sequence operation rejects busy handles.
All logical sequence state is released with the owning handle.

In multi-sequence mode, `generate`, `chat`, legacy `prefill` and `memory_truncate`
return an explicit error. Snapshots are available for the supported decoder
memories described above and capture the whole handle, including sequence
state. Tokenization, model queries and freeing remain available. In
`prefill_only`, no per-sequence sampler is created or mutated;
that mode provides shared-context prefill, not independent text generation,
general prefix branching or asynchronous execution. The joint `batch_prefill`
operation below is available in both multi-sequence modes. Support
beyond the two tested decoder models remains model and memory dependent.

### Joint prefill batch across sequences

`llama::batch_prefill handle entries` submits prompt tokens for at least two
distinct registered sequences through one `llama_decode` call. Each entry is a
two-element Tcl list containing a sequence ID and a nonempty token-ID list:

```tcl
set result [llama::batch_prefill $h {
    {0 {101 102 103}}
    {1 {201 202}}
}]
puts [dict get $result positions]
```

Entries with duplicate IDs, unregistered sequences, empty token lists, malformed
records or invalid vocabulary IDs are rejected. Tokens within each entry keep
their list order and receive consecutive positions starting at that sequence's
current position. The combined token count must fit `n_batch`; each sequence
must retain at least one position in its effective `n_ctx_seq`. An invalid
request leaves the inference state unchanged. A one-entry request is rejected
rather than routed through the ordinary `sequence ... prefill` path.

There is no Tcl-side chunking or loop of individual prefill calls. The native
`llama_decode` implementation may internally split this call into physical
microbatches according to `n_ubatch`; this remains one public batch operation
and one native decode invocation. For independent-sampling contexts, the final
token of each sequence requests logits and the binding copies each row into that
sequence's own logits storage. Sequences that have already begun sampling cannot
be included. After successful prefill, independent generation can continue on
each sequence separately.

The result is a dictionary with `positions` (a dictionary from sequence ID to
new `n_past`), `n_tokens` (combined input count), and `native_decode_calls` (1).
`native_decode_calls` reports the number of public `llama_decode` invocations;
it does not count llama.cpp's internal microbatches. If a fork has a pending KV
copy, joint prefill is rejected until a normal sequence decode or `clear_cache`
resolves it. Batch-preparation errors preserve the active sequences and their
sampling state. Any nonzero native decode status follows the established shared
context recovery policy and clears all sequence memory and positions; no
atomicity is promised for native failures.

This operation is synchronous batching of prefill tokens, not concurrent
generation, continuous batching, or asynchronous Tcl execution. Supported
snapshots capture the whole handle; partial truncation remains unavailable in
multi-sequence mode.

### Shared-round generation for independent sequences

`llama::batch_step handle sequenceIds ?-options optionsBySequence?` samples at
most one token for each listed sequence, then submits all ordinary tokens in one
native `llama_decode` call:

```tcl
set result [llama::batch_step $h {0 1} -options {
    0 {grammar {root ::= "x"} temperature 0 seed 7}
    1 {grammar {root ::= "y"} temperature 0 seed 19}
}]
puts [dict get $result sequences]
```

The handle must use `sequence_sampling true`. IDs must be distinct, registered,
prefilled, and their count must not exceed `min(n_seq_max, n_batch)`. One or more
IDs are accepted. `optionsBySequence`, when supplied, is a dictionary mapping
requested sequence IDs to the same sampling dictionaries accepted by
`sequence ... generate -options`. It can configure only sequences that have not
started sampling; configuration is persistent for that sequence. Distinct Tcl
keys that resolve to the same integer ID are rejected. When omitted,
the sequence's saved options are used, initially inherited from the handle at
prefill. No separate sampling-option format is introduced. `batch_step` always
advances at most one token per sequence, so it does not take `-max_tokens`.

The return value is a dictionary with `sequences`, `decoded_tokens`, and
`native_decode_calls`. `sequences` maps each ID to a dictionary containing
`token`, `finished`, `position`, and `status`. Status is `generated`, `terminal`,
`already_finished`, or `context_full`. A selected EOG/control token is reported
as its token ID and finishes only that sequence; it is accepted by its sampler
but is not inserted into KV memory and does not advance the position. A
previously finished sequence is not sampled again. A full sequence is marked
finished with an empty token. `native_decode_calls` is 1 when at least one
ordinary token was selected, otherwise 0. The count is public `llama_decode`
calls; llama.cpp may internally split the batch into `n_ubatch` microbatches.

Each participant uses its own saved logits and sampler. Samplers are cloned per
round so sampling acceptance, RNG, grammar, penalties, DRY and Mirostat state
remain provisional until the shared decode succeeds. New or explicitly
reconfigured samplers are constructed from that sequence's options. The binding
copies each requested logits row back to its owning sequence after decode;
nonparticipants retain their positions and logits. A successful decode also
resolves a pending fork copy. A terminal-only round makes no native decode call
and does not resolve a pending KV fork.

Validation, sampler-construction, sampling and batch-allocation errors leave
active sequence state unchanged. A nonzero native decode status or missing post-decode logits
resets all registered sequences, because llama.cpp can have processed internal
microbatches before failing. Native failures are not atomic. Supported snapshots
include each sequence's sampler and saved logits. This operation is synchronous shared-round
generation, not a scheduler, continuous batching, concurrent execution or an
event-loop worker. Sampling metadata cloned for each participant creates
temporary additional host memory during a round, especially for grammars; this
has not been benchmarked.

### Independent raw-token generation by sequence

Initialize with `-options {n_seq_max 2 sequence_sampling true}` to select
`sequence_mode independent`. `sequence_sampling` is a boolean, default false,
and requires `n_seq_max > 1`; the previous `prefill_only` mode remains available.
The new operation is:

```tcl
llama::sequence $h generate $id ?-options samplingDict? ?-max_tokens count?
```

It returns a **list of token IDs**, not a text string. Prefill the registered
sequence first. Each sequence owns its options, native sampler and a copy of its
last logits; alternating calls cannot use the other sequence's output logits.
New sequences inherit the immutable handle sampling defaults, never another
sequence's current options or sampler history. Native samplers are built fresh,
not cloned from a mutable sibling. Prompt tokens do not enter their histories.

The sampling dictionary uses the same validation and strategies as the existing
binding, including GBNF, JSON Schema, logit bias, DRY, Typical, XTC and Mirostat
with the existing combination restrictions. Configuration persists per sequence.
It may be set before the first sampling operation. After sampling starts,
`-options` is rejected; recreating the sequence or `clear_cache` allows new
configuration without silently discarding live grammar/RNG/history state.
`-max_tokens` is per call (1–4096); it does not rebuild the sampler. With no
explicit limit, a positive persistent `num_predict` is used, otherwise one token.
Changing `num_predict` together with `-max_tokens` is rejected.

Each ordinary token is decoded into its own sequence before being returned.
EOG/control tokens terminate the sequence, are accepted by its sampler but are
not decoded or returned. `info` adds booleans `sampling_started` and `finished`.
A finished sequence returns an empty token list on continuation. Capacity
exhaustion also returns an empty list. Partial output at the token limit need
not complete a grammar. Since this is a raw-token operation, textual markers are
not filtered and UTF-8 bytes are not independently decoded per token. Accumulate
the returned IDs and detokenize the full list to reconstruct text.

There is no `-callback`, `-stop_ids`, prompt argument or chat-template processing
on raw-token generation. Prefill after sampling starts is rejected; use clear/recreate.
Legacy `llama::generate`/`llama::chat` remain unavailable on multi-sequence handles.
Partial truncation remains unavailable in either multi mode. Supported snapshots
capture the whole multi-sequence handle.
`clear_cache` resets all positions, logits, grammar/history/RNG state and terminal
flags while retaining registrations and each sequence's persistent configuration.
Deleting a nonzero sequence frees its sampler/logits/options; recreation inherits
fresh defaults. Sequence 0 remains reserved and requires whole-context clear to
restart or change its frozen configuration. Sampling failure or native decode failure resets all sequences;
configuration validation/conversion errors preserve the previous active state.
This is synchronous independent sampling. It is distinct from the joint
multi-sequence prefill batch above and does not implement generated mixed-sequence
batches, continuous batching, concurrency or asynchronous inference.

### Independent text generation by sequence

For callers that want text rather than token IDs, use the synchronous text form:

```tcl
llama::sequence $h generate_text $id ?-options samplingDict? \
    ?-max_tokens count? ?-stop_ids tokenIds? ?-callback command?
```

It uses the same sequence-owned sampler, saved logits, persistent options,
position tracking and per-call token limit as `generate`. The result is one Tcl
string. If `-callback` names a Tcl command, available UTF-8 text fragments are
delivered synchronously in order, and concatenating them reconstructs the same
string. Callback reentry sees the handle as busy; callback failure resets all
sequence inference state using the existing shared-context recovery policy.

Token pieces are buffered across token boundaries until they form valid UTF-8.
Incomplete or malformed UTF-8 at the end of the call is replaced with U+FFFD.
Without GBNF or JSON Schema, the existing textual stop-marker set is filtered
across token boundaries. When either constraint is active, marker filtering is
disabled so grammar-valid literal text is preserved. Native EOG/control tokens
still finish the sequence, and `-stop_ids` still stop the current call. A
selected stop ID or recognized textual marker has already entered sampler
history but is not decoded into KV; a stop ID ends only that call and does not
mark the sequence finished. Context limits and `-max_tokens` may return a
partial grammar result.

This operation advances one sequence through individual native token decodes.
It does not convert `llama::batch_step` rounds into streamed text; `batch_step`
continues to return per-sequence token IDs. Raw `generate` retains its existing
token-list result and does not accept `-callback` or `-stop_ids`.

### Forking a sequence

`llama::sequence $h fork $source $destination` registers a new destination
and copies the source's complete contiguous native KV sequence. The source must
be registered, nonempty, within sequence capacity and contiguous from position
zero. The destination must be an unused nonzero ID. A finished independent
sequence is rejected, since it cannot perform the decode that materializes a
deferred cross-stream copy. The operation is limited to GGUF architectures
`llama` and `qwen3`; recurrent, hybrid and sliding-window models are rejected.

In `prefill_only` mode, the destination inherits the source position and KV
prefix. In `independent` mode it also inherits the persistent options, saved
next-token logits, `sampling_started` and `finished` state, and an independent
`llama_sampler_clone` copy whenever the source owns a sampler. A source that
has started sampling must have valid vocabulary-sized logits and a sampler;
otherwise fork returns an error before touching KV. Cloning preserves grammar,
JSON Schema, penalty/DRY history, strategy state and RNG state. The two branches
then own distinct mutable sampler objects; they may initially emit the same
tokens because their states were cloned identically. Sampling options remain
frozen on both started branches as specified by independent generation.
The destination adds one host-side vocabulary-sized float-logit copy (about
`4 * n_vocab` bytes) plus the cloned sampler state; the latter varies with the
active strategies and grammar and has not been measured.

In the selected native implementation, non-unified streams schedule an actual
buffer copy for the next decode. Until that decode succeeds, another fork,
sequence deletion and snapshot save are rejected; `clear_cache` clears the
context. After the copy materializes, both branches can generate individually,
participate in `batch_step`, and be captured by a whole-handle snapshot. The
operation proves source prefix coverage before the native copy and checks
destination bounds after it. Failed post-copy verification resets all sequence
states. If the native copy throws an exception, the binding deletes the handle
command and releases the context. If Tcl reports deletion failure, the
binding invalidates the handle and reports that its Tcl command must be removed.
Allocation, sampler-cloning and validation errors before the native call
preserve active state. No atomicity or physical memory savings are
promised; the branches remain in one native context.

## Native model controls and adapters

`llama::model_meta $model count` returns the native metadata entry count;
`keys` lists keys, `get $key` retrieves a scalar string, and `index $i` returns
`{key value}`. Missing scalar keys and out-of-range indices are errors. These
commands require a model handle from `model_load`. Use `info` with either a
loaded model or a context for model descriptors, and `gguf` for typed values
declared in the file.

For typed, read-only inspection of GGUF metadata without loading a `llama_model`
or creating an inference context, use a separate file handle:

```tcl
set gguf [llama::gguf_open model.gguf]
set info [llama::gguf $gguf info]
set architecture [llama::gguf $gguf get general.architecture]
set first_tokens [llama::gguf $gguf get tokenizer.ggml.tokens -offset 0 -limit 20]
set first_tensors [llama::gguf $gguf tensors -limit 20]
llama::gguf_close $gguf
```

`llama::gguf_open path` parses metadata with the public `gguf_init_from_file`
API using no tensor context; it does not load model weights or initialize
inference. `llama::gguf_open -prefix bytes` parses a caller-supplied byte array
of 1 to 8,388,608 bytes using the equivalent bounded buffer reader. Supply
the complete metadata and tensor descriptors, including padding up to the
data offset. An incomplete or malformed prefix returns a Tcl error. The
returned opaque command belongs to its creating Tcl interpreter and is also
released automatically when that interpreter is destroyed.
`llama::gguf $handle info` returns `version`, `alignment`, `key_count`,
`tensor_count` and `data_offset`. `keys ?-offset n? ?-limit n?` returns a
native-order slice of keys; `get $key` returns a dictionary `{type value}` for
a scalar, and `get $key ?-offset n? ?-limit n?` returns `{type array
element_type count offset values}` for an array. Offset defaults to zero,
limit defaults to 100, and each query is capped at 10,000 returned items.
Use `info key_count` or the array's `count` to learn the total before paging.

`llama::gguf $handle tensors ?-offset n? ?-limit n?` returns a list of
descriptors in GGUF file order. Each dictionary contains `name`, `type`
(the GGML storage type), `shape` (four native dimensions in axis order,
padded with ones), `bytes` (logical payload bytes, excluding alignment padding)
and `offset` (bytes relative to `info data_offset`). The pin does not expose
the original serialized rank. Offsets and limits for paging count descriptors
and use the same defaults and cap as `keys`. Use `info tensor_count` as the
page total. Offset equal to the count and zero limit return an empty page.
An offset beyond the count is an error. Each descriptor is copied into Tcl
and remains usable after closing the handle. The read-only file parser skips
tensor payloads. A descriptor page does not validate that those bytes are
present or establish that a model can load.

The type names distinguish all GGUF scalar and array element types: `uint8`,
`int8`, `uint16`, `int16`, `uint32`, `int32`, `uint64`, `int64`, `float32`,
`float64`, `bool` and `string`. Tcl doubles represent the native IEEE floating
values. `uint64` is returned as an exact decimal Tcl string, including values
above Tcl 8.6's signed `Tcl_WideInt` range. The GGUF C string getters provide
NUL-terminated pointers without lengths, so these public functions cannot
promise preservation of embedded NUL bytes in metadata strings. Returned
values are copied and do not retain pointers into the GGUF handle. A handle
retains its identity through a Tcl command rename. Closure checks the original
command token. A closed, foreign or invalid handle returns a Tcl error.
The binding owns parsed metadata until it publishes the handle. A publication
failure releases it. Generated identities skip occupied names and report
exhaustion without wrapping. This file reader complements
`llama::model_meta`; it does not change its scalar-string contract or report
effective inference capabilities.

```tcl
set model [llama::model_load model.gguf]
set ctx [llama::context_create $model 512]
set adapter [llama::lora load $model adapter.gguf]
llama::lora apply $ctx [list [list $adapter 0.75]]
set metadata [llama::lora info $adapter]
# Perform inference, then clear its memory before changing the adapter set.
llama::clear_cache $ctx
llama::lora apply $ctx {}
llama::lora free $adapter
llama::context_free $ctx
llama::model_free $model
```

`lora apply` replaces the entire adapter set; `{}` removes it. Entries are
`{adapterHandle finiteFloat32Scale}`; duplicate adapters and adapters from another
native model are rejected. Zero scales are accepted (upstream disables their
contribution). `info` returns `metadata` (scalar strings) and `invocation_tokens`
(aLoRA token IDs, empty for ordinary LoRA). Inspecting aLoRA tokens does not
implement automatic invocation detection or activation scheduling.

Adapters retain their model; each attached context retains its adapters.
Explicit `lora free` rejects attached adapters; explicit `model_free` rejects
models retained by contexts or adapters. Renaming preserves identity. Deleting
an adapter or model command releases its command reference; native destruction
is deferred until all internal owners release it. Handles are interpreter-local.
The binding retains the model and adapter through handle publication and
releases them if publication fails. Generated identities skip occupied command
names and do not wrap. Explicit closure uses the verified Tcl command token.
Shared-model contexts can have different adapter sets and control vectors;
inference remains serial with the existing model busy guard.

`llama::context_control $ctx threads` returns `{generation batch}` thread counts;
`threads $generation $batch` accepts integers 1..256 and updates the creation
parameters used for subsequent context replacements. `synchronize` calls the
native synchronization function. All operations reject occupied handles.

`llama::context_control $ctx control_vector $floatList ?firstLayer lastLayer?`
applies a native control vector. A nonempty list must contain exactly
`n_embd * (n_layer - 1)` finite, float32-representable numbers, in native layer
order starting at layer 1. Layer bounds are inclusive: `1 <= first <= last <
n_layer`; defaults cover that full range. An empty list removes the vector.
There is no new binary/file format or control-vector file loader.

Changing either adapter set or control vector requires empty native memory,
synchronized binding state, no pending fork copy and no saved snapshot.
Call `clear_cache` and discard the snapshot as needed. This avoids mixing KV
computed under different configurations. Validation and native application are
prepared on a temporary context; only success replaces the active context.
Temporary contexts created for native-state restore, snapshots and truncation
reapply the current adapters and control vector. These configurations are
context properties, not contents of llama.cpp's native state buffers/files.
Loading KV produced under incompatible adapter/vector settings remains the
caller's responsibility; the native format does not identify those settings.

Additional creation options preserve upstream defaults when omitted:

| Scope | Options | Values |
|---|---|---|
| Model | `use_extra_bufts`, `no_host`, `load_mtp` | Tcl booleans |
| Model | `split_mode` | 0 none, 1 layer, 2 row, 3 tensor |
| Model | `load_mode` | -1 auto, 0 none, 1 mmap, 2 mlock, 3 mmap+mlock, 4 direct I/O |
| Model | `lazy_mode` | 0 off, 1 auto, 2 on |
| Context | `op_offload`, `swa_full`, `kv_unified` | Tcl booleans |

Numeric enums match the pinned revision. Backend/model support is required;
accepting an option does not establish GPU, MTP, SWA or direct-I/O coverage.
`vocab_only`, `no_alloc`, and buffer overrides are not added by the adapter interface; see the advanced loading options below.

## Advanced native model loading

The same model-loading options work with `llama::model_load` and legacy
`llama::init`; `context_create` rejects them because it reuses loaded weights.

```tcl
# IDs are from llama::devices in this process; this example selects CPU.
set cpu {}
foreach dev [llama::devices] {
    if {[dict get $dev type] eq "cpu"} {set cpu [dict get $dev index]; break}
}
set model [llama::model_load model.gguf -options [list \
    devices [list $cpu] n_gpu_layers 0 split_mode 1 tensor_split {1} \
    kv_overrides {{llama.context_length int 2048}}]]
# Use the architecture-specific metadata key appropriate to your model.
llama::model_free $model
```

`devices` is a list of distinct integer `index` values from `llama::devices`.
Order is significant. Omission preserves llama.cpp's automatic selection;
`devices {}` passes an empty, NULL-terminated native list, explicitly selecting
no offload devices. CPU remains the engine's fallback. An explicitly selected
CPU device is also accepted. Registration and selection do not establish that
any tensors were placed on a GPU; only actual inference can verify a backend.
Indices are process-local and must not be persisted as portable device IDs.

`tensor_split` is a nonempty list with one finite, nonnegative float32 weight
per explicitly selected device. It requires `devices` and is rejected for
`split_mode 0` (none). The unused entries of the native array are zero-padded to
`llama_max_devices()`. Values are passed unchanged: upstream computes its
cumulative distribution; all-zero weights request its native fallback policy
(free-memory distribution in layer/row loading). The sum must fit finite
float32 to prevent overflow in native cumulative sums. Actual multi-device
placement and tensor-parallel behavior remain unverified on the CPU baseline.
`split_mode 3` is rejected when no non-CPU device is selected/available.
Explicit `main_gpu` indexes the **selected list**, not the registered-device
list, and is bounds-checked against it. Its use still follows native split-mode
semantics; it is not a portable GPU identifier.

`kv_overrides` is a list of `{key type value}` records. Types are exactly:

| Type | Value contract |
|---|---|
| `int` | Signed decimal int64, including both endpoints; no hex/exponent syntax |
| `float` | Finite native double |
| `bool` | Tcl boolean converted to native bool |
| `str` | At most 127 bytes in Tcl's UTF-8 representation |

Keys require 1..127 bytes, must be unique, and keys/values cannot contain NUL.
The binding preserves typed native structs and adds the native empty-key
terminator. An empty override list means no overrides. Native loading decides
whether a key/type is applicable; unknown or mismatched keys can be ignored
with upstream diagnostics. These overrides affect load-time interpretation,
not the original GGUF bytes. Metadata string queries need not echo overrides;
query effective properties such as `info`'s `model n_ctx_train` when appropriate.
Metadata overrides are unrelated to inference KV memory editing.

The model owner retains device arrays, padded weights and override structs for
the model's entire lifetime, including when only shared contexts retain it.
Validation completes before loading. Failed native loads return Tcl errors and
release temporary arrays. Existing model/context handles remain independent.

Omitted model options preserve native defaults. In particular, omission of
`n_gpu_layers` now preserves native `-1` (all possible layers), correcting the
historical binding override to zero. Request `n_gpu_layers 0` explicitly for CPU
weights. `load_mode`, `lazy_mode`, `split_mode` and `main_gpu` retain native
defaults unless specified; enum availability does not prove hardware support.

`progress_callback` and `tensor_buft_overrides` are not exposed in this cut.
A Tcl progress callback requires an explicit thread/reentry/interpreter-lifetime
contract; buffer overrides require valid backend buffer types and pattern
lifetimes. No unsafe callback, raw pointer or replacement loader is introduced.

## Native sequence-memory editing

The `memory` subcommand of `llama::sequence` is available on both legacy
single-sequence handles and contexts with registered sequences:

```tcl
llama::sequence $h memory info 0
llama::sequence $h memory rm 0 4 -1
# New input supplies new logits; the affected sampler starts fresh.
llama::prefill $h $newTokenIds
```

| Operation after `sequence $h memory` | Native operation / contract |
|---|---|
| `info id` | Queries native positions for that registered ID; allowed in native-only state |
| `rm id p0 p1` | Removes `[p0,p1)`; ID `-1` matches all sequences |
| `cp source destination p0 p1` | Copies KV prefix associations into a different, registered empty destination |
| `keep id` | Keeps that sequence's memory; clears others while retaining their registrations |
| `add id p0 p1 delta` | Whole-sequence nonpositive shift, `-capacity <= delta <= 0` |
| `div id p0 p1 divisor` | Whole-sequence native position division; divisor > 1 |

Position `-1` is the supported native sentinel: p0=-1 means zero, p1=-1 means
no upper bound. Other positions must be within per-sequence capacity and ordered
as a half-open interval. IDs must be registered (except rm's -1 wildcard).
These are positional memory operations, not text/prompt editing.

The result is a dictionary with `operation`, `synchronized`, `pending` and
`sequences` (a list of dictionaries containing `sequence`, `pos_min`, `pos_max`,
`next_position`). `info` lists only the requested sequence; edits report all
registered sequences. `next_position` is native max+1, not a count of occupied
cells or a free-memory estimate. Successful `rm` additionally returns
`native_return true`; native false becomes a Tcl error. Void native operations
do not acquire a fabricated native success return value.

Edits require synchronized conventional llama/qwen3 decoder memory with
proven prefix coverage, without recurrent, hybrid or SWA memory or a pending
native update. Changes run on a temporary context made with the same model and
current adapters/control vector.
Preparation failures, exceptions and observable postcondition failures preserve
the active context; arbitrary native aborts are not recoverable Tcl exceptions.
Queries avoid copying. Existing cheap full reset/delete operations remain
available when their contracts suffice; these protected edits serialize the
context and temporarily duplicate its memory.

Suffix/full `rm` preserves a zero-based contiguous prefix and synchronizes the
logical position. Prefix/interior removal can leave shifted ranges or holes;
it retains KV but marks the entire handle `native_state_only` and blocks binding
inference and further edits. Native state reads and memory queries remain
available; restoring a previously saved tclllama snapshot or explicit clear
recovers the binding. It does not automatically clear the user's edited KV.
The extrema can remain unchanged after interior deletion. Prefix coverage is
verified for synchronized results without deferred KV work.

`cp` always starts at zero (p0=-1 or 0). With unified memory it can copy a
short prefix; with separate native streams it requires p1=-1, because upstream
asserts on partial cross-stream copies. It does not create a registry entry,
inherit options or clone source sampler history. The destination's own options
are retained with a fresh sampler and no saved logits. Use new `sequence prefill`
tokens before generation. This differs from `sequence fork`, which clones logical
sampling state. Prefix copying is not a promise of physical RAM sharing.

`keep` invokes native keep and explicitly removes other sequence IDs, because
the pinned native implementation operates on the selected stream. Other
registrations remain empty and reusable, with their sampling state reset;
the kept sequence's sampler and saved per-sequence logits remain unchanged.

`add`/`div` require native `can_shift` and at most one populated sequence in the
context. This protects other sequences from shared-cell position changes.
The range must cover the whole selected sequence. Positive/partial shifts and
partial divisions are rejected before mutation. Negative shifts remove cells
that cross below zero and renumber retained positions. Division may leave
multiple cached cells at the same native position; logical position reduction
does not establish that physical KV cells were freed. Decoding can still hit
native memory capacity and then follows the existing decode-error policy.

Affected samplers are freshly built from their own persistent options; their
penalty/DRY, grammar, RNG and adaptive histories are not reconstructed from KV.
Unchanged sequences retain their samplers/logits. Copies and nonempty position
transforms may require a deferred native update: `pending true` blocks further
edits, state export, snapshot save and legacy truncation until successful prefill
or decode materializes it. Snapshot restore and clear remain explicit recovery
operations. Legacy empty-prompt generation while pending is rejected before
modifying memory. Snapshots already saved remain valid and restore the complete
previous handle state. No exact old-sampler continuation is promised after edits.

Reserve room for a new token before requesting a copy that needs deferred
materialization. If every usable sequence is already at its logical capacity,
new-token decoding cannot complete that update; further edits/export remain
blocked and explicit snapshot restore or clear is needed. Truncate before
copying when appropriate. This follows from the existing capacity/pending
contracts; it is not an assertion that copying allocates free KV capacity.

## Fill-in-the-middle generation

```tcl
llama::fim prepare modelHandle prefix suffix
llama::fim generate modelHandle prefix suffix ?-options dict? ?-control commandPrefix?
```

Both operations accept a live `model_load` handle in all three CPU profiles.
The admitted policy is single-file StarCoder2 PSM, with `starcoder2`
architecture, `gpt2` BPE, the `starcoder` pretokenizer and its canonical
prefix, suffix, middle, padding and end-of-text controls. The binding rejects
other architectures, incompatible control vocabularies, automatic EOS and
recognized repository framing variants. The presence of three FIM IDs alone
does not establish compatibility.

Each argument is independent Tcl text, with a limit of 64 KiB after conversion
to standard UTF-8. Empty literals are valid. NUL and unpaired surrogates are
errors. Tokenization turns off both automatic specials and parsing of control
spellings. The binding checks that content did not produce a reserved ID.
It then constructs the exact sequence below. BOS appears only when the
admitted vocabulary requests it. EOS is never appended to the input.

```text
[BOS if requested] FIM_PRE prefix-IDs FIM_SUF suffix-IDs FIM_MID
```

`prepare` returns `policy`, `prompt_ids`, `framing` (control IDs keyed by
role), `prefix_tokens` and `suffix_tokens`. It creates no context and retains
no plan. It can describe input beyond the budget of an inference call.

`generate` accepts these keys in `-options`:

| Key | Default and accepted range |
|---|---|
| `n_ctx` | Smaller of 4096 and the training context. Explicit values are 1 through the smaller of 32768 and the training context. |
| `n_batch`, `n_ubatch` | 512 and the native microbatch clipped to the batch. Explicit values are 1–2048. The microbatch must fit in the batch. |
| `n_threads`, `n_threads_batch` | Native defaults. Explicit values are 1–256. Supplying only `n_threads` sets both thread counts. |
| `max_tokens` | 64. Explicit values are 1–4096. |
| `fit_context` | Boolean, default false. Reduce the output cap to the space after the framed prompt. |
| `stops` | Up to eight case-sensitive insertion markers of 1–128 UTF-8 bytes. |
| `sampling` | Call-local native sampling dictionary. Excludes `grammar`, `json_schema` and `num_predict`. |
| `infill` | Boolean, default false. True adds the pinned infill filter after candidate filtering and before temperature and final selection. It requires `top_k` in 1–128, disables neither EOS nor controls, and is incompatible with Mirostat and Adaptive-P. |

The default sampler uses ordinary native selection. PSM framing itself does
not require the optional infill filter. The filter can change EOG selection
and merge token probabilities. Both requested and effective sequence capacity
must fit the entire frame plus the output reservation. Inputs are never
silently truncated.

The result contains `insertion` as a Tcl ByteArray of native decoded pieces,
`generated_ids`, `generated_tokens`, `reason`, `sampler`, `prepared` (the
same diagnostics as `prepare`), `prefill` and `telemetry`. The insertion
contains generated bytes only. Caller-supplied prefix and suffix are outside
the result bytes and can be joined by the application. The ByteArray preserves
partial UTF-8 if generation stops across a scalar boundary. Use
`encoding convertfrom utf-8` when the application has established text
integrity. Output is limited to 256 KiB.

Reasons are `eog`, `control_token`, `token_limit` and `cancelled`.
Terminal sampled IDs are reported separately as `sampled_stop_id` and do
not enter decoded output or its count. `prefill` counts only successfully
evaluated `rows` and reports `requested_n_ctx` and output `reserved`.
Effective `n_ctx` (per sequence), `n_batch`, `n_ubatch`, `n_threads` and
`n_threads_batch` are present after allocation. The copied `telemetry`
values are monotonic wall microseconds with the same phase boundaries as
[Operation metrics](#operation-metrics). The model is already loaded.

The control prefix is called synchronously with the number of decoded output
tokens, before creating the context, at prefill batch boundaries and before
sampling. False cancels at that checkpoint. Tcl callback errors and other
completion codes propagate. The model is retained and busy during execution.
A callback can rename it. Deletion aborts safely before further native work.
The context and sampler are disposable. All result values remain usable after
the model is freed. Binding errors use `{TCLLLAMA ADVANCED FIM REASON}`;
wrong argument counts use Tcl's usual error code.

See `examples/fim.tcl` for a standalone caller. The native formatter has been
checked against the pinned StarCoder2 vocabulary using a synthetic decoder.
Useful insertion with trained StarCoder2 weights remains unverified. The
future `suffix` adapter can pass the two literals and use `insertion` as the
generated middle. It owns model selection, option mapping and transport policy.

## Advanced text chat plans

The Linux ELF TEA profile configured with `--enable-static-common` adds
`llama::chat_render`. Test availability after loading `tclllama` with
`info commands ::llama::chat_render`. The command is absent in the conventional
profile. The package version, legacy `llama::chat`, and legacy
`llama::tokenize` keep their existing contracts.

```tcl
set model [llama::model_load model.gguf -options {n_gpu_layers 0}]
try {
    set messages [list [dict create role user content {Hola}]]
    set render [llama::chat_render $model $messages -options {tail prefix}]
    set plan [dict get $render plan]
    try {
        set ids [dict get [$plan tokenize -policy structured] tokenIds]
    } finally {
        $plan close
    }
} finally {
    llama::model_free $model
}
```

### Conversation and render options

`llama::chat_render modelHandle messages ?-options dict?` requires a live,
idle model command from `llama::model_load` in the current interpreter.
`messages` is an ordered, nonempty list of closed dictionaries. Each message
has a `role` and exactly one of `content` (Tcl text, possibly empty) or
`parts` (a nonempty ordered list of `{type text text VALUE}` dictionaries).
The selected Jinja template determines how those text parts are joined.
See [multimodal render and preparation](#multimodal-render-and-preparation)
for the MTMD profile and image parts.

- A conversation may start with one `system` or `developer` message. On the
  characterized templates, `developer` is rendered as `system`. Ordinary
  turns use `user` and `assistant`.
- An `assistant` can supply `reasoning` and a nonempty `toolCalls` list of
  `{id ID name NAME argumentsJson JSON}` dictionaries. A `tool` message
  requires textual `content` and `toolCallId`. Results immediately follow
  the call batch in call order. Each call ID is unique across the
  conversation and is consumed exactly once. A tool's name and ID can be
  represented by order or framing in families that omit IDs from the prompt.
  Names and IDs use 1–64 ASCII letters, digits, underscores or hyphens.

| Option | Accepted values and default |
| --- | --- |
| `template` | `default` by default, or a named GGUF Jinja variant such as `tool_use`. Names use the same character set as tool names. The requested source must be present. The `tts` variant is outside this text interface. |
| `templateSource` | Nonempty Jinja text from trusted application code. Mutually exclusive with `template`. Keep selection of this source under application control. |
| `tail` | `prefix` adds the generation marker, `none` renders completed turns, and `continue` opens a final assistant message with content or reasoning and without calls. Default `prefix`. Verified continuation is available on the characterized Qwen3 template. |
| `thinking` | `auto` uses the pinned renderer default. `on` and `off` require verified support from the selected template. Reasoning history that the template would discard is rejected. |
| `tools` | List of `{name NAME description TEXT parametersJson JSON}` dictionaries. Names must be unique. Defaults to an empty list. |
| `toolChoice` | `none\|auto\|required`. Defaults to `auto` for a nonempty catalogue, otherwise `none`. `auto` and `required` need a catalogue. `required` must produce a native grammar. `none` disables the requested generation constraint and can still render the catalogue. |
| `parallelTools` | Tcl boolean, default false. True requires a characterized supporting family and a choice of `auto` or `required`. |
| `rejectSpecialData` | Tcl boolean, default false. For text plans, true rejects message text, reasoning, tool arguments, descriptions and parameter objects whose token IDs change when the model recognizes special spellings. This is used by the service for advanced chat data that may enter a `flatSpecial` plan. |
| `responseSchemaJson` | Nonempty JSON object for a response-grammar request. Mutually exclusive with a nonempty tool catalogue. The native render must produce a grammar. |

The explicit JSON fields take one complete JSON object in a Tcl string.
Arrays and other typed JSON values can occur inside it. Duplicate decoded keys,
a BOM, invalid JSON, NUL, and isolated surrogates are rejected. Integer values
must fit signed 64-bit. Decimal or exponent values must round-trip to the
same decimal value through the pinned Jinja binary64 serializer. The binding
validates documents before forwarding their original UTF-8 bytes. The native
renderer may change whitespace and numeric spelling when it serializes them.

### Results and lifetime

The render result is the same diagnostic dictionary returned by `$plan info`,
with the additional `plan` key naming the new command. The diagnostics contain
`prompt` (Tcl text), `byteCount` (standard UTF-8 bytes), `modality`,
`template` (variant name or `explicit`), `tail`, `thinking`, `provenance`,
`parts`, `capabilities` and `restrictions`. When `provenance` is `verified`,
`parts` covers the prompt with adjacent runs `{origin input|template
byteStart N byteEnd N text TEXT}`. Byte ranges are half-open, measured in
standard UTF-8 even on Tcl 8.6. For `unknown` provenance, `parts` is empty.

`capabilities` reports `supported`, `unsupported` or `unknown` for
`systemRole`, `developerAsSystem`, `tools`, `toolHistory`, `parallelTools`,
`thinking`, `continuation`, `structured` and `images`. States describe the
selected template and, for `structured`, the concrete render and vocabulary.
`restrictions` reports the resolved `toolChoice`, `parallelTools`, native
`format`, `grammar`, `grammarLazy`, `grammarTriggers`, `parserAvailable`,
`thinkingStart`, `thinkingEnds`, `stops` and `preservedTokens`.
`grammarTriggers` is a list of dictionaries with `type` and `value`, with
`tokenId` for a token trigger. These values describe the render. The plan
holds the native parser snapshot independently of these diagnostics.

The plan retains the specific model instance and the independent render
snapshot. Renaming either command keeps its identity. Direct removal of the
model command invalidates that model name and leaves existing plans usable.
While a plan is alive, `llama::model_free` rejects freeing its model. `$plan close`
deletes the public command and returns an empty result. Each parser session
retains the plan and model independently. Direct command deletion and
interpreter teardown release each command's reference. Use commands on their
owner interpreter and thread. Result dictionaries can outlive the commands.
Editing a result value has no effect on the plan.

### Tokenization policies

`$plan tokenize ?-policy structured|literal|flatSpecial?` returns
`{tokenIds LIST spans LIST policy NAME}`. It reads the retained vocabulary
and the rendered prompt, including its tail once.

| Policy | Behavior |
| --- | --- |
| `structured` | Default. Requires verified provenance and a BPE or SPM vocabulary. Tokenizes each maximal same-origin run with automatic specials disabled, and parses control spellings on template runs only. Applies vocabulary BOS/EOS at the outer edges, deduplicating an already tokenized template edge. |
| `literal` | Tokenizes the flattened prompt with automatic specials and special parsing both disabled. |
| `flatSpecial` | Tokenizes the flattened prompt with both native flags enabled. Control spellings from input and duplicate boundary tokens are possible. |

Structured spans have `origin`, `byteStart`, `byteEnd`, `tokenStart` and
`tokenEnd`. Token intervals are half-open, also allowing zero-length spans.
Inserted tokens use `origin automatic`, a zero-width byte range and
`boundary bos|eos`. The flat policies return an empty `spans` list.

Structured provenance is accredited for exact characterized Llama 3.2 and
Qwen3 sources and the reference text fixtures. Structured mode accepts text
and characterized Qwen3 continuation. Tool catalogues, tool history, and
reasoning emitted in completed turns are rendered for supported templates
with unverified provenance. Other trusted Jinja sources may render plain text
with flat policies. `structured` rejects a prompt with unverified provenance.
The native tokenizer may recognize USER_DEFINED tokens even with special
parsing disabled. BPE merges stop at run boundaries and SPM may add a leading
space per run. Structured mode makes no general prompt-injection or
special-token isolation guarantee.

### Response parser

`$plan parse responseBytes` returns `{status complete message DICT}` and
does not change any open session. Pass only the response suffix as a Tcl
ByteArray containing standard UTF-8. Use `encoding convertto utf-8` for
text or read the bytes from a binary channel. The plan supplies the retained
generation prefix, including existing assistant text or reasoning when
continuing a message. Exclude transport stop markers from the suffix and
include the delimiters that belong to the response itself.

| Method | Result |
| --- | --- |
| `$plan parser` | Opens an independent session and returns its Tcl command. |
| `$parser feed responseBytes` | Returns `{event replace sequence N status preview pendingUtf8 N message DICT}`. Replace the entire previous view. A later view can contract or reclassify text. |
| `$parser finish complete\|truncated\|cancelled` | Returns `{event done sequence N status STATUS pendingUtf8 N message DICT}` once. A failed `complete` leaves the session open for another feed or a different finish status. |
| `$parser close` | Removes the session command and returns an empty result. Open sessions are discarded immediately. |

Sequences start at one and include the successful terminal event. An
incomplete UTF-8 scalar retains up to three bytes and reports their count in
`pendingUtf8`. Malformed UTF-8, NUL, wrong input type, quota errors and
failed final validation do not change the buffer, scalar boundary or
sequence. An unsuccessful transport can finish with pending bytes. A
completed session rejects further `feed` and `finish` calls with `STATE`.

Messages have `role assistant`, `content` and `reasoning` as Tcl text.
Provisional messages use `toolCandidates`, a list of entries with a
zero-based `index`, `name` and `argumentsRaw` ByteArray. A candidate's
position and bytes can change in the next view. Consolidated messages use
`toolCalls`, with `index`, `name`, `argumentsJson` (the complete UTF-8 JSON
object as a ByteArray), and a native `id` when present. Assign correlation IDs
in the application when the model supplies none. When feeding this JSON
into a later render's Tcl text field, use `encoding convertfrom utf-8`.

Final structured output requires strict PEG success and full byte
consumption. The exact Qwen3 source requires both outer tool tags and
closed thinking framing. The exact Llama 3.2 source accepts a single
native JSON call envelope with `name` and `parameters`. A final tool
call must match the retained catalogue, choice and parallelism policy.
JSON uses the lexical and numeric checks above, with at most 48 nested
containers including the envelope. A response-schema plan on a
characterized source can consolidate a complete JSON value in its PEG
framing. Schema semantics and tool execution authorization belong to
the caller. Explicit pure-content plans return the UTF-8 suffix as
text. Structured consolidation on uncharacterized sources returns
`UNSUPPORTED`. This byte interface has no token identities.

```tcl
set parser [$plan parser]
try {
    set view [$parser feed [encoding convertto utf-8 {Hola}]]
    set final [$parser finish complete]
    set text [dict get $final message content]
} finally {
    $parser close
}
```

Each interpreter can hold 32 live parser commands. Each session accepts up
to 64 KiB of response bytes, 65536 feeds and 64 observed calls. A one-shot
parse has the same byte and call limits. Both use a fresh PEG context per
observation.

### Native plan generation

```tcl
llama::generate_plan plan ?-projector projector? ?-options dict? ?-control commandPrefix? ?-events commandPrefix?
```

Available with `--enable-static-common`. Pass a live, native plan command and
keep its model command live. Renaming either command preserves identity.
Execution retains the immutable plan and its model on the owning Tcl thread.
An overlapping generation or another operation that needs the same model
returns a busy error. Deleting the plan or model during a successful callback
aborts the call with a handle error. The byte parser and tokenizer can still
use a retained plan after direct removal of its model command.

| Key | Accepted values and default |
| --- | --- |
| `max_tokens` | Required. 1–65536 decoded output tokens, reserved before prefill. |
| `fit_context` | Boolean, default false. Reduce the output cap to the space after prefill. |
| `report_requested_stop` | Boolean, default false. Report a matched caller marker as `requested_stop`, including when resolved at the final boundary. |
| `n_ctx` | 1–262144 requested positions, default 4096. The prompt and reserve must fit both this bound and the effective sequence capacity. |
| `n_batch` | 1–2048, default 512. Each prefill batch runs within native effective capacity. |
| `n_ubatch` | 1–2048, at most `n_batch`. Omission uses the native default capped by the requested batch. |
| `n_threads`, `n_threads_batch` | 1–256 when supplied. Defaults come from llama.cpp. When only `n_threads` is given, it applies to both kinds of work. |
| `tokenization` | Text plans use `structured` by default. Explicitly select `flatSpecial` or `literal` when appropriate. `literal` is rejected for a tool catalogue or a native grammar. Visual plans always use typed MTMD preparation and reject this option. |
| `diagnostics` | Tcl boolean. Enables a copied `diagnostics` dictionary on text plans. Visual plans always include these diagnostics. |
| `sampling` | Call-local dictionary of legacy sampling settings and ranges. `grammar`, `json_schema` and `num_predict` are reserved for the plan and explicit output budget. |
| `stops` | Additional case-sensitive text markers. Combined with native stops, up to 32 distinct markers of 1–256 UTF-8 bytes. |
| `stop_ids` | Up to 32 vocabulary IDs. A preserved parser token cannot be selected as an ID stop. EOG has precedence. |

The operation uses a fresh causal decoder context and sampler with one
sequence. Prefill writes contiguous positions starting at zero and requests
logits only for the last prompt row. The active native grammar advances over
the already rendered assistant prefix. A lazy grammar sees generated IDs
only. The native parser gets the plan's effective prefix, the generated
suffix and identities for wholly included native pieces. Tool policy and
JSON structure follow the strict parser above. The application validates
schema semantics and authorizes and invokes tool functions.

A required tool plan with an active grammar masks unpreserved vocabulary
controls that are neither EOG nor explicit `stop_ids`. The grammar can admit
a control's spelling as text even when the parser cannot receive that control
ID. The mask takes precedence over the caller's logit bias for those IDs.
Other plans retain the terminal behavior for unpreserved controls.

The result has `message`, `status`, `reason`, `generated_tokens`,
`buffered_bytes`, `parser_bytes` and `prefill`. When sampling hits a terminal
ID, `sampled_stop_id` records it. `prefill` contains successfully evaluated
`rows`, `text_tokens`, `image_rows`, `positions` and `batches`, effective
`n_ctx` (sequence capacity), `n_batch`, `n_ubatch`, output `reserved` and
tokenization `policy`. The two row counts add up to `rows`. Text counts
include inserted specials. Effective `n_threads` and `n_threads_batch` are
reported once a context exists. Earlier cancellation leaves zero capacities
and omits thread counts. For a text plan, opt in to phase timing with
`diagnostics true` in `-options`.

`generated_tokens` counts successfully decoded output IDs, including
preserved control IDs and any marker lookahead. EOG, an explicit stop ID and
an unpreserved control ID terminate before decode and contribute zero bytes.
`buffered_bytes` counts retained piece bytes before filtering, up to 64 KiB.
`parser_bytes` includes required framing and excludes hidden lookahead,
transport markers and pending UTF-8. Message content and reasoning are the
parser projection, which may include previous assistant text for
`tail continue`.

Text stops choose the earliest start and the longest matching marker at
that start, across piece boundaries. Markers inside recognized tool or schema
JSON documents are ignored. Exact Qwen closing tags retain their framing
for the parser. A stop at `</think>` or at a single tool call's
`</tool_call>` can end generation. With `parallelTools` enabled,
`</tool_call>` closes each envelope and is ignored as a stop, including
when explicitly listed. Stops overlapping protected response framing are
rejected. Resolving a tentative stop at finalization can hide bytes while
retaining the established transport reason and truncation status.
Bytearray observations use the existing strict UTF-8 validation.

| `reason` | Meaning |
| --- | --- |
| `eog`, `stop_id`, `text_marker` | Transport finished. Strict consumption and integrity determine `complete` or `truncated`. |
| `control_token` | An unpreserved control stopped transport. The message stays `truncated`. |
| `token_limit`, `byte_limit` | A generation budget was exhausted. The message stays `truncated`. |
| `cancelled` | Control returned false. The message stays `cancelled`. |

`-control` receives the number of decoded output tokens, zero during prefill.
It must return a Tcl boolean. The binding checks before preparing inference,
at prefill batch boundaries and before each sample. Running native work
returns before the next check. A failed Tcl callback propagates its return
code and options. Native failures use `{TCLLLAMA ADVANCED GENERATE REASON}`
with categories including `LIMIT`, `PREFILL`, `SAMPLING`, `DECODE`,
`CONTROL` and the shared advanced categories.

`-events` receives one dictionary per synchronous callback. `replace`
events have `status preview`, `sequence`, `message`, `generated_tokens`
and `pendingUtf8`. Each replaces the prior view. The binding coalesces previews
at intervals of at least eight decoded tokens and produces at most 16 previews
per invocation. One `done` event carries the result plus `sequence` and
`pendingUtf8` after native resources have been released on normal completion,
truncation or cancellation. Sequence numbers start at one. An error in a
callback aborts the call. Views and terminal results with any status other
than `complete` contain provisional `toolCandidates`.

```tcl
set render [llama::chat_render $model [list [dict create role user content {Say hello.}]]]
set plan [dict get $render plan]
try {
    set result [llama::generate_plan $plan -options {
        n_ctx 1024 max_tokens 64 sampling {temperature 0}
    }]
} finally {
    $plan close
}
```

The input limits are 128 KiB of serialized Tcl request, 128 messages, 64
parts per message, 32 catalogue entries, 32 calls per assistant message,
128 historical calls in total, 64 KiB of UTF-8 template source, and 32 KiB
and 48 nested containers per JSON document. The binding checks a 1 MiB
native UTF-8 diagnostic budget and up to 4096 prompt parts or diagnostic-list
entries. Tokenization is capped at 262144 IDs per call. Each interpreter can
hold 32 live plans, including plans retained only by parser sessions. Jinja
runs synchronously as trusted code, with the native
diagnostic quota checked after rendering.

Argument count errors use Tcl's `{TCL WRONGARGS}`. Binding errors use
`{TCLLLAMA ADVANCED STAGE REASON}`, with stage `RENDER`, `PLAN`, `TOKENIZE`,
`PARSE`, `PARSER` or `GENERATE`
and reason `INPUT`, `HANDLE`, `BUSY`, `MODEL`, `TEMPLATE`, `JSON`, `UNSUPPORTED`,
`LIMIT`, `UTF8`, `STATE`, `INTEGRITY` or `NATIVE` as applicable. Tcl resolves
deleted command names through its normal command lookup.

## Native images and CPU projectors

These commands are available in the advanced TEA profile built with
`--enable-static-common --enable-static-mtmd`. Use
`info commands ::llama::image_create` to check availability.

### Images

```tcl
llama::image_create rgb24 width height bytes
llama::image_create encoded bytes

$image info
$image rgb
$image close
```

Use a Tcl ByteArray, such as the result of `read` on a binary channel or
`binary decode hex`. RGB24 is tightly packed row-major RGB with exactly
`3 * width * height` bytes. Encoded inputs accept PNG and JPEG and must end
at the format's IEND or EOI marker. The binding checks the signature and
header before decoding, then verifies the decoded dimensions. The decoder
produces RGB24 without an alpha channel. Color management and EXIF
orientation are outside this contract.

The input limit is 4 MiB per encoded image. Each axis may contain up to
2048 pixels, with at most 1,048,576 pixels per image. Native image buffers
share a 32 MiB retained RGB budget per interpreter. The PNG/JPEG decoder
has a separate 32 MiB transient heap budget per decode, including its
decoded output and overlapping reallocation blocks. Tcl input and result
objects, retained bitmap storage and projector allocations are outside the
decoder heap budget.

The image owns its own RGB copy. `info` returns a dictionary with
`width`, `height`, `format rgb24`, and `byteCount`. `rgb` returns an
independent ByteArray. `close` deletes the command and returns an empty
result.

### Projectors

```tcl
llama::projector_open modelHandle path ?-options dict?

$projector info
$projector close
```

Supply a live local model command and a trusted local regular GGUF file.
Keep the file stable throughout the call. The closed options dictionary
accepts `threads` from 1 to 8, with a default of 2. The projector uses CPU
and the binding allows up to two live projectors per interpreter. This
count limits live handles. The trusted GGUF determines native tensor and
working memory usage.

Opening checks the visual GGUF declaration and the extent of its tensor
data, then asks MTMD to load it against the retained decoder and check
the projection width. `info` returns `backend`, `threads`, `load_us`, `vision`,
`opened`, `structuralCompatible`, `embeddingWidth`, `mrope`, and
`nonCausal`. It also returns copied `modelName`, `modelSource`,
`projectorName`, `projectorSource`, and `projectorType` metadata where
available. Missing strings are empty. A successful open reports
`pairing unverified`. The caller establishes the semantic identity of
the two files using trusted provenance such as a verified manifest.

Image and projector commands belong to the creating interpreter and
thread. Renaming preserves their identity. Deleting the command or its
interpreter releases its resources. A projector retains its model owner
even if the model command is removed using `rename $model {}`.
`llama::model_free` reports `TCLLLAMA VISION BUSY` while a projector
retains the model. Opening a projector also rejects a model currently
busy in another binding operation. Explicit projector `close` returns an
empty result and releases the native projector before its model reference.

Image and projector validation errors start with `TCLLLAMA VISION`.
Common categories are `INPUT`, `FORMAT`, `LIMIT`, `HANDLE`, `PATH`,
`BUSY`, `PROJECTOR`, and `NATIVE`.

## Multimodal render and preparation

The advanced MTMD profile extends `llama::chat_render` with ordered text
and image appearances. A visual conversation uses the original SmolVLM
Jinja template from the model GGUF. It accepts user and assistant messages,
with image parts in user messages, and `tail prefix` or `tail none`.
Visual rendering has no tools, schema, thinking, reasoning history or
continuation. Up to four image appearances may reference distinct images
or reuse an image command. Every image must resolve in the caller's
interpreter and thread at render time.

```tcl
set parts [list \
    [dict create type image image $image] \
    [dict create type text text {What is the main color in this image?}]]
set render [llama::chat_render $model [list [dict create role user parts $parts]]]
set plan [dict get $render plan]
try {
    set prepared [$plan prepare $projector]
} finally {
    $plan close
}
```

A visual render reports `modality image` and `imageCount`. The original
Jinja output is checked against the expected ranges of the accredited
template. Each image range in `parts` has `origin image` and a zero-based
`slot`. The displayed `<image>` occupies bytes in the rendered prompt.
Only ranges with an image slot become visual inputs. Literal spellings
such as `<image>` and `<__media__>` in user text remain text.

The plan retains each image's native bitmap and the specific model owner.
Closing or renaming an image after render leaves the plan usable. The
projector must be a live local command for the very same model instance.
Renaming a plan, model or projector preserves its identity. Explicit Tcl
deletion of the model command can leave existing plans and projectors
usable through their retained references. Deleting the projector leaves
the plan ready for a new projector with the same owner.

`$plan prepare $projector` admits the characterized CPU Idefics3
projector layout with 512-pixel tiles, ordinary positions, and causal
attention. It tokenizes template and input runs with separate
`parse_special` policies, passes images by slot to MTMD and applies
automatic vocabulary BOS/EOS once. Visual plan methods are `info`,
`prepare` and `close`. Pass the plan to `llama::generate_plan` to run it.

Preparation returns copied `chunks`, `chunkCount`, `rows`, `positions`,
`textTokens`, `imageRows`, `tiles`, `imageCount`, `addSpecial`, `addBos`
and `addEos`. Chunk entries have `type`, `rowStart`, `rows`,
`positionStart` and `positions`, plus `tokenIds` for text or `slot` for
images. Text chunks can include MTMD's own framing tokens. Visual rows
are eventual prefill inputs, with 64 per crop or overview for the admitted
layout. `tiles` counts the crops and overviews. Offsets start at zero for
a future empty prefill. This operation creates no decoder, advances no KV
state and computes no projected embeddings or logits.

Each preparation is limited to 16 visual crops and overviews, 64 chunks,
1,024 image rows, 2,048 total rows and 2,048 positions. The tiling budget
is checked before preprocessing. An interpreter may have one preparation
in progress, with exclusive use of the projector's model owner during
the operation. Errors use `TCLLLAMA ADVANCED PREPARE`, followed by the
failure category. A failed call releases its temporary native data.

### Disposable visual generation

`llama::generate_plan $plan -projector $projector -options $options`
requires the advanced MTMD profile for a visual plan. Supply the projector
for the same model owner. Text-only plans reject `-projector`. The plan,
its model command and the projector command must remain live throughout
generation. Rename preserves their identity. Deletion in a successful
callback aborts with a handle error and defers native cleanup until safe.

Generation owns and reuses a single set of native chunks and creates a
fresh context and sampler. It checks the requested and effective position
budgets before mutating KV and reserves space for `max_tokens`. The visual
path requires a causal Idefics3 layout with ordinary positions and a final
text chunk. It evaluates text chunks and projects image chunks in order.
It immediately consumes the projected embeddings and verifies that the
final text row provides valid logits before sampling. The initial visual
scope is the original SmolVLM template with the characterized CPU layout.
Visual render rejects thinking, tools, schema and reasoning history.

The existing `-control` callback polls before preparation, between native
chunks, after visual encode and before sampling. A successful false reply
returns a cancelled result. Native encode and decode finish before the next
checkpoint. Existing event rules and Tcl return options apply.

`diagnostics` copies `generatedIds` (successfully decoded output IDs),
`logitsSha256` (native final prefill float bytes, empty before a full
prefill), and `prepare_us`, `context_create_us`, `encode_us`, `prefill_us`,
`generation_us`, `release_us`. See [Operation metrics](#operation-metrics)
for the precise phase boundaries. A cancelled operation
reports `cancelObserved_us` from invocation start to the false callback
reply, and `cancelToResult_us` from that reply to result construction.
Visual diagnostics additionally include the copied `prepared` metadata
when available and `imageSlots` in the order of successfully decoded
visual chunks. Terminal sample IDs remain in `sampled_stop_id`.

## Advanced context configuration and native model features

New context-only keys are accepted by both `init ... -options` and
`context_create ... -options`. `model_load` rejects them. Existing positional
`n_ctx` and old defaults/ranges remain unchanged.

| Key | Default / accepted values |
|---|---|
| `n_outputs_max` | 0 (engine resolves to n_batch); explicit n_seq_max..n_batch |
| `n_outputs_max_per_seq` | Native 1; 0 requests the engine's global output cap |
| `flash_attn_type` | -1 auto, 0 disabled, 1 enabled; excludes legacy `flash_attn` in the same call |
| `attention_type` | -1 native/model default or 0 causal; noncausal mode remains unsupported |
| `pooling_type` | -1 native/model default or 0 none; embedding/ranking pooling remains unsupported |
| `rope_scaling_type` | -1 unspecified, 0 none, 1 linear, 2 YaRN; LongRoPE remains pending |
| `rope_freq_base` | 0 from model, otherwise finite float32 > 1 |
| `rope_freq_scale` | 0 from model, otherwise finite positive float32 |
| `yarn_ext_factor` | Native -1; negative resolves from model, nonnegative requests a factor |
| `yarn_attn_factor`, `yarn_beta_fast`, `yarn_beta_slow` | Native -1; negative resolves from model, explicit positive float32 |
| `yarn_orig_ctx` | 0 from engine/model, otherwise positive int32 |
| `type_k`, `type_v` | Native `f16`; accepts `f16` or `f32` |
| `no_perf` | Native true; false enables native performance collection |

Nonfinite numbers and float32 overflow/underflow are rejected. The base >1
restriction avoids a singular logarithm in native RoPE/YaRN correction math.
The int32 bounds reflect native counters/kernel representation; output limits
must cover the maximum sequences and cannot exceed tokens in n_batch. Upstream
clamps per-sequence output limits against its global limit. These settings do
not expose extra token-logit rows as a new Tcl output API.

**Pinned YaRN restriction:** `llama_init_from_model` mutates the shared model's
`n_ctx_train` when YaRN's resolved scale differs from training scale. To prevent
cross-context contamination, a nondefault scale must explicitly select none or
linear RoPE. YaRN and unspecified mode accept an explicit scale only when it
equals `llama_model_rope_freq_scale_train`; zero resolves from the model and is
accepted. The binding rejects the unsafe combination before retaining/creating
a context. It does not modify upstream or duplicate a model to hide that effect.
YaRN tuning changes numerical behavior; tests establish execution, not quality
at extended context lengths.

```tcl
set ctx [llama::context_create $model 512 -options {
    n_threads 2 n_threads_batch 2 n_batch 32 n_ubatch 16
    n_outputs_max 8 n_outputs_max_per_seq 0
    attention_type 0 pooling_type 0 flash_attn_type 0
    rope_scaling_type 1 rope_freq_base 10000 rope_freq_scale 0.5
    type_k f32 type_v f32 no_perf false
}]
set configured [dict get [llama::info $ctx] context requested]
set observed [dict get [llama::info $ctx] context effective]
set causal [llama::context_control $ctx causal_attn]
```

`info` preserves every previous key and adds `context requested` (the exposed parameters forwarded for
creation/recreation, including defaults and runtime thread updates) and `context
effective` (public getter results only: n_ctx, n_ctx_seq, n_batch, n_ubatch,
n_seq_max, threads, pooling_type, causal_attn). A requested zero/-1 is not an
assertion about the engine's resolved value. There are no public getters in
this revision for every resolved RoPE, YaRN, output or cache setting; they are
not fabricated in `effective`.

The configuration is captured in each handle's native context_params and reused
by snapshot/native-state restore and protected memory edits, including current
adapters/control vectors. Immutable creation parameters have no runtime setter.
`context_control causal_attn` is a read-only native query; threads/synchronize
retain their existing contracts. Embedding collection is available through the
separate embedding-context API above; those handles reject generation and state
operations. No runtime attention toggle is introduced, so mutable modes cannot
silently invalidate inference.

Native state data does not encode every RoPE/YaRN parameter: callers must use
compatible configurations when importing data between contexts. The native
reader rejects incompatible KV storage types on a temporary context; failure
preserves the active destination. This does not establish universal config
validation or portability. In-memory snapshots stay on the same handle with the
same immutable creation recipe.

The existing `model` dictionary adds native `n_layer_nextn`, `n_swa`,
`rope_type`, `rope_freq_scale_train`, `decoder_start_token`, and optional
`chat_template` (default template; omitted when null). Integer token -1 is the
native missing-token sentinel. `rope_type` reports the native enum: -1 none,
0 normal, 2 NeoX, 8 MRoPE, 24 vision, 40 IMRoPE in this pinned revision. The two
local decoder models do not validate inference for those other architectures.
Previously exposed dimensions, encoder/decoder and recurrent/hybrid/diffusion
flags and 64-bit size/count fields are retained without duplicate commands.

`model_meta` remains a scalar metadata interface. Use the separate read-only `gguf` file handle for
typed arrays and tensor descriptors. Model characteristics, raw GGUF strings and effective context
properties are different kinds of information; detection is not inference
support. Quantized/BF16 KV caches, recurrent rollback, MoE cache parameters,
MTP ctx_type and complex callbacks remain pending/model-specific. Embedding
contexts are available through the dedicated API described below; their
pooling and model support remain architecture-dependent.

### Cooperative generation control and termination details

`llama::generate`, `llama::chat`, `llama::sequence $h generate $id` and
`llama::sequence $h generate_text $id` accept two **call-local** options:

- `-control commandPrefix`: a nonempty Tcl command-prefix list. The binding
  appends one integer: ordinary tokens successfully decoded during this call.
  Return a Tcl boolean: true continues, false cancels the call normally. The
  callback runs synchronously in the interpreter thread, after prompt prefill
  (where applicable), before each next sampling operation. It does not interrupt
  prefill or an in-flight native decode, dispatch events or poll another thread.
- `-details boolean`: false by default. True wraps the usual string or raw-token
  list in `{output VALUE reason REASON generated_tokens COUNT}`. Existing return
  types and streaming callback arguments/results remain unchanged when omitted.

```tcl
proc continueUntil {limit decoded} {
    return [expr {$decoded < $limit}]
}
set result [llama::generate $ctx Hello -max_tokens 100 \
    -control [list continueUntil 3] -details true]
puts [dict get $result reason]
puts [dict get $result output]
```

Normal reasons are `cancelled`, `token_limit`, `context_limit`, `eog`,
`control_token`, `stop_id`, `text_marker`, and `already_finished` (independent
sequences only). The first condition encountered wins: capacity/finished checks
precede control polling, which precedes sampling; EOG and CONTROL precede stop
IDs and textual filtering. Reaching the token cap does not invoke another poll.
`generated_tokens` counts decoded ordinary tokens, not sampled terminal tokens,
characters, callback fragments or prompt tokens. If both caps are reached on the
last allowed token, `token_limit` wins. Raw sequence generation retains its
existing API (no textual filtering or `-stop_ids`). `batch_step` is unchanged.

Cancellation preserves decoded KV, positions, logits, sampler/RNG/grammar history
and sequence flags. It does not mark a sequence finished or reset peer sequences.
Continuation through the existing APIs does not roll back already emitted text;
traditional `generate` still processes its supplied prompt, while sequence
`generate` resumes saved logits without a new prompt. Immediate cancellation
therefore keeps the prefill, not the pre-call empty state. Chat still resets and
prefills according to its existing stateless contract before the first poll.

Control exceptions, nonboolean results and active-handle deletion are errors,
not cancellation. Control, streaming, sampling, conversion and decode failures
inside the generation loop retain Tcl error results and receive
`-errorcode {TCLLLAMA GENERATION control_error|callback_error|sampling_error|conversion_error|decode_error}`.
They use the existing global inference reset policy; emitted streaming data
cannot be retracted. Argument/configuration/prompt errors keep their existing
validation errors; `-details` does not wrap errors or promise a complete error
classification. A prompt too large is a validation error, not a normal
`context_limit` result. A native C++ exception handled by an outer command guard
also retains that existing error path.

EOG/CONTROL finish an independent sequence; repeated calls report
`already_finished`. Existing stop-ID/marker handling is preserved: the selected
stop token is accepted by sampling but excluded from KV, and a textual marker
may have emitted a visible prefix before stopping. This is **not** an exact
continuation boundary: use reset/recreation or a prior snapshot if exact sampler
and KV correspondence is required. Cooperative cancellation is deliberately
polled before sampling to avoid this mismatch. Snapshots themselves do not
include call-local control callbacks or detail formatting.

Streaming remains synchronous. Complete textual markers stay hidden without a
grammar; grammar/JSON Schema literals remain visible. Finishing a partial call
uses the existing UTF-8 buffer flush: incomplete byte sequences become U+FFFD,
and a suffix that only resembles the beginning of a marker is emitted as text.
Buffers do not span calls; concatenated textual calls need not reproduce a
single unbroken Unicode string if interruption split a character. Decoded token
continuity is separate from display-buffer continuity. Output may be an
incomplete grammar/JSON prefix after cancellation or token/context limits.
For supplementary Unicode scalars in GBNF on Tcl 8.6, prefer native grammar
escapes such as `\U0001f600`; a literal supplied via Tcl's internal string bytes
is not guaranteed to reach upstream as standard UTF-8.

### Native vocabulary queries

`llama::vocab $handle info` returns `{n_vocab N type NAME}`. Query one token
with `llama::vocab $handle token $id`; the dictionary contains `id`, native
vocabulary `text` (when non-null), `score`, integer attribute bitmask `attr`,
and booleans `eog` and `control`. The `text` field is stored vocabulary data,
not the display piece produced by `llama::detokenize`; it may represent a special
token or non-display bytes. Returned strings are copied into Tcl values during
the call and remain usable after freeing model/context handles.

`llama::vocab $handle special` returns native IDs for `bos`, `eos`, `eot`, `sep`,
`nl`, `pad`, `mask`, `fim_pre`, `fim_suf`, `fim_mid`, `fim_pad`, `fim_rep` and
`fim_sep`. Missing IDs retain llama.cpp's negative sentinel. Existing BOS/EOS/EOT
keys in `llama::info` are unchanged. `llama::vocab $handle suppress` returns
model-suppressed token IDs as a Tcl list, or `{}` when the native list is empty.
These read-only calls do not change inference state. Token IDs must be in
`[0, n_vocab)`.
