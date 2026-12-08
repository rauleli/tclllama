# Tcl-Llama foreground server

The optional Linux service listens on `127.0.0.1` using IPv4. The launcher
owns one Tcl host process. The host owns a service instance, its application
and listener, and an X1 supervisor when workers are enabled. Each invocation
has its own port, resource limits and counters. Loading the binding or any
package alone leaves the service stopped.

## Install and run

For TEA, configure with the existing options in [BUILDING.md](BUILDING.md)
and an explicit private `--prefix`. Then run `make install-server`. For a local
build, run `make -f Makefile.local install-server PREFIX="$PWD/service-install"`.
The local default prefix is `$(BUILD_DIR)/install`. Both targets support
`DESTDIR` and install the launcher, Tcl service files and H3 socket module
without running them. The server build needs the Tcl headers and stub
library. The server target builds without linking llama.cpp. Use the regular
binding installation alongside it to enable inference. For example, install
with `make install install-server` in a configured TEA build.

The executable lives in the versioned package directory so the whole prefix
can be moved. For example, from an arbitrary working directory:

```sh
/path/to/prefix/lib/tclllama0.1.0/tclllama-server --set port 0
```

The launcher uses `tclsh` from `PATH`, or the executable named by
`TCLLLAMA_SERVER_TCLSH`. Use Tcl 8.6 on Linux with a mounted procfs.
Enabling workers requires Thread 2.8. Their initialization does not load a
model. The service prints `tclllama-server ready 127.0.0.1:<port>` on stdout
after the listener and requested workers are ready. Diagnostics go to stderr
and omit request, model and environment data.

## Configuration

Precedence from lowest to highest is built-in defaults, the selected file,
`TCLLLAMA_SERVER_PORT`, and `--set key value` arguments. Select the file with
`TCLLLAMA_SERVER_CONFIG` or override its location with `--config path`. Without
a selection, startup reads no file. A file is a UTF-8 Tcl list of alternating
keys and values, up to 8192 bytes. For example:

```text
port 0
peers 32
idleMs 2500
workers 1
```

Numeric values are canonical decimal integers. Each source rejects malformed entries,
unknown or repeated keys, and out-of-range values, even if a higher layer
would override them. The effective `drainMs` must be at most `shutdownMs`.
Port `0` requests an ephemeral port. The address is fixed.

| Key | Default | Inclusive range | Meaning |
| --- | ---: | --- | --- |
| `port` | 11434 | 0–65535 | Local TCP port |
| `peers` | 64 | 1–4096 | Simultaneous physical TCP slots |
| `maxRequests` | 100 | 1–10000 | Requests per persistent connection |
| `headerBytes` | 8192 | 256–65536 | Request head octets |
| `bodyBytes` | 0, or 8192 with models | 0–65536 | Decoded transport request body octets. Text serving has an 8192-byte cap. A visual allowlist enables the higher ceiling |
| `headMs`, `bodyMs` | 900 each | 1–60000 | Request head and body deadlines in ms |
| `idleMs` | 5000 | 1–60000 | Idle connection deadline in ms |
| `drainMs` | 1000 | 1–10000 | HTTP retired drain window in ms |
| `shutdownMs` | 5000 | 100–10000 | Total in-host stop window in ms |
| `workers` | 0 | 0–16 | Native Thread owner count without models. With models, maximum distinct weight/projector recipes. X2 reserves one extra CPU thread per visual owner |
| `catalogRoot` | empty | up to 1024 characters | Operator-selected local catalog root, relative to the startup directory if relative |
| `catalogLayout` | `registry` | `registry`, `ollama` | Local manifest directory layout |
| `models` | empty | Tcl list, up to 16 named references and 4096 representation bytes | Authorized catalog model names, optionally manifest-pinned |
| `inferenceMs` | 60000 | 1000–600000 | Prepared HTTP and committed stream deadlines, applied separately. Also bounds X1 execution from dispatch |
| `residentMiB` | 2048 | 1–32768 | Estimated X2 memory budget in MiB |
| `residentCount` | 1 | 1–16 | Maximum simultaneously charged weight identities |
| `executionSlots` | 16 | 1–4096 | Application correlation slots |
| `queueCount` | 16 | 0–4096 | Maximum queued X1 jobs |
| `queueBytes` | 262144 | 0–16777216 | Maximum accounted X1 queue bytes |
| `cancelMs`, `releaseMs` | 2000 each | 1–60000 | X1 watchdogs for cancellation to return and return to release, in ms |

Other transport, application and execution limits inherit their respective
defaults. The total stop window also bounds shutdown when a configured X1
grace is longer.

## HTTP contract

| Method and path | Successful response |
| --- | --- |
| GET `/` | 200, `application/octet-stream`, body `Tcl-Llama is running` |
| HEAD `/` | Same response metadata with no body |
| GET `/api/version` | 200 JSON object with the Tcl-Llama service package `version` string |
| HEAD `/api/version` | Same response metadata with no body |
| GET `/api/status` | 200 JSON aggregate snapshot |
| GET, HEAD `/api/ps` | 200 JSON resident model array in `models`, empty before the first load. HEAD sends metadata only |
| POST `/api/generate` | 200 completion result or NDJSON stream when model serving is configured |
| POST `/api/chat` | 200 assistant result or NDJSON stream when model serving is configured |

The status response has string fields `state`, `reason`, `address` and
`executionState`. Its numeric fields are `port`, `occupied`, `accepted`,
`requests`, `completed`, `streams`, `correlations`, `owners`, `jobs` and
`queued`. `occupied` counts connection slots, including the current status
connection. `correlations` counts application execution receipts, and `jobs`
counts live X1 reservations including queued jobs. `owners` counts executor
slots. `reason` is empty in normal operation. The health and status handlers
can return 503 if they observe a fault before listener admission is closed.
HTTP routing, framing and peer retirement follow
[APPLICATION.md](APPLICATION.md) and [HTTP_TRANSPORT.md](HTTP_TRANSPORT.md).
The service remains on loopback and does not set a browser CORS policy.

## Authorize and serve local models

Select a trusted local store and explicitly authorize names in the startup
configuration. In this example, the operator has already populated the
catalog:

```text
port 0
catalogRoot /path/to/catalog
models {small:chat other:latest}
workers 2
residentCount 1
```

Run `tclllama-server --config /path/to/settings`. The catalog resolves names
and checks manifest and descriptor metadata at startup. The resulting
allowlist binds each name to a manifest digest and one complete GGUF
weight identity with an optional projector until restart. Names accept the catalog's short and fully
qualified forms. A request can supply a matching manifest pin. Names with the same weight and projector identities
share one owner and one `/api/ps` row, labeled with the first configured
name. The listener accepts model names only and does not open or hash weights.
The X1/X2 owner verifies and loads the selected blob when needed. With the
empty default allowlist, POST inference routes are absent and `/api/ps`
returns an empty array independently of Thread and the binding.

X2 charges weight bytes plus estimates of 64 MiB private model, 16 MiB context,
16 MiB KV, 32 MiB scratch and 32 MiB for cold acquisition, with a 32 MiB
executor margin and one simultaneous acquisition. These estimates govern
admission, not operating-system memory. A positive queue can wait for
authorized idle eviction and unload proof. X2 retains a resident after the job
releases its context. Text inference receives a fresh 512-token context and one CPU thread. Catalog configuration, system, template, message and sampling
layers do not override this profile. Rendered text uses the GGUF chat
template through the binding. Explicit text controls apply only to the
current inference request. A visual projector requires the profile below. Adapters and draft weights are outside the service profile.

## Visual requests

Build with `--enable-static-common --enable-static-mtmd`. Authorize a catalog
manifest in `models` with exactly one model layer and one projector layer.
The supported pair is SmolVLM-256M-Instruct Q8_0 and its Idefics3 Q8_0
projector. Startup checks both component digests against the qualified pair.
An optional manifest pin still matches the whole manifest. Client requests
select by model name. The worker checks projector bytes under shared catalog
protection on every visual job.

Send a JSON array of canonical Base64 strings in generate's `images`, or
in each chat user message's `images`. Images precede that message's text
in array order. Chat retains message order. An empty array follows the
text path. The worker accepts complete PNG and JPEG images through N4.
For example, with an authorized visual name and a local PNG:

```sh
python3 -c 'import base64,json,sys; print(json.dumps(dict(model=sys.argv[1], prompt="Name the main color.", stream=False, images=[base64.b64encode(open(sys.argv[2],"rb").read()).decode()])))' \
  smolvision:qualified fixture.png |
curl -s http://127.0.0.1:11434/api/generate -H 'Content-Type: application/json' --data-binary @-
```

There are at most two images per request, at most 32,768 Base64 characters
per image and 49,152 in total. These correspond to at most 24 KiB per
encoded PNG or JPEG and 36 KiB total before Base64. The default
`bodyBytes` remains 8192. Set `bodyBytes 65536` to use the full media
envelope. HTTP/JSON quotas produce 413. Invalid media and unsupported
request combinations produce 400. N4 also enforces its pixel, decoder
heap, tile and prefill limits. Visual inference uses a fresh 2048-position
context and two CPU threads. Raw prompts, format/schema controls, template
and system overrides, thinking and tools are outside this visual profile.
Visual sampling accepts `num_predict`, `seed`, `temperature`, `top_k`
and `top_p`.

The listener validates the bounded JSON envelope. X1 transfers up to 96 KiB,
including request metadata, and applies the queue byte and count limits.
The worker decodes the Base64 and images, opens the projector and runs N4
under X2's active memory charge. That charge includes 384 MiB plus the
projector size for scratch and 32 MiB each for context and KV. The projector,
image handles and plan are released before delivery. Only the weights may
remain resident under `keep_alive`. NDJSON emits settled text under delivery
credit before the terminal record. Set `inferenceMs` and `cancelMs` for
the local CPU. Cancellation is observed at N4 checkpoints between native
operations, so a running projection may delay release.

## Generate and chat

Send `Content-Type: application/json` with a string `model`. Generate
accepts a string `prompt` and Boolean `raw`. The default `raw:false`
renders the prompt as one user turn. Chat accepts an array of up to 32
messages with string `role` and `content`. Optional message fields follow the
visual and tool profiles. Send the desired prior messages on every chat request.

```sh
curl -s http://127.0.0.1:11434/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"small:chat","prompt":"Name one color.","stream":false,"options":{"num_predict":8}}'
```

Both routes accept Boolean `stream` (default true), `options` (object)
and `keep_alive`. The closed option set is:

| Option | Default | Type and range |
| --- | ---: | --- |
| `num_predict` | 16 | Integer, 1–128 |
| `seed` | 7 | Integer, 0–2147483647 |
| `temperature` | 0 | Finite number, 0–2 |
| `top_k` | 40 | Integer, 1–1000 |
| `top_p` | 0.95 | Finite number, 0–1 |
| `min_p` | 0.05 | Finite number, 0–1 |
| `repeat_last_n` | 64 | Integer, 0–2048 |
| `repeat_penalty` | 1.10 | Finite number, 0.000001–2 |
| `presence_penalty` | 0 | Finite number, −2–2 |
| `frequency_penalty` | 0 | Finite number, −2–2 |
| `typical_p` | 1 | Finite number, 0–1 |
| `mirostat` | 0 | Integer, 0–2 |
| `mirostat_tau` | 5 | Finite number, 0–10 |
| `mirostat_eta` | 0.1 | Finite number, 0–1 |

An explicit value overrides its request default or the binding default
shown above. Sampling settings are local to the new context. Mirostat modes
1 and 2 bypass top-k, top-p and min-p, and reject `typical_p < 1`. Modes 1
and 2 use tau and eta. Runner, context, batch, thread, arbitrary grammar
and stop options are outside this HTTP option set.

### Text rendering and structured output

On both routes, `template` selects a named text Jinja template embedded in
the authorized GGUF. Use `"default"` to select its default Jinja template
explicitly. Names contain 1–64 ASCII letters, digits, underscores or hyphens.
The selection requires the `--enable-static-common` binding and a template
and vocabulary with verified structured tokenization. The client supplies
a name only. Template input content is tokenized separately from template
control spellings. Omitting both `system` and `template` retains the S1
render path.

`system` is a UTF-8 string of at most 2048 bytes. On generate, a nonempty
value creates a leading system turn before the prompt. On chat, the explicit
value replaces the leading system turn or inserts one. An empty explicit
value removes the leading system turn. Omission preserves the chat history.
A supplied template takes precedence over the default template. With only
`system` present, the advanced renderer uses the default GGUF template.
The effective history must satisfy the selected renderer's role rules.
`raw:true` rejects the presence of either render control, including an
empty system string. Empty preload and unload requests reject render
controls, active format and the additional sampling options in this section.
The S1 option keys through `top_p` retain their preload and unload behavior.

`format` can be omitted or an empty string for ordinary text, `"json"`
for JSON object generation, or a JSON Schema object up to 4096 encoded bytes.
`"json"` uses the pinned JSON object grammar. Schema objects use the binding
subset in [API.md](API.md#json-schema-structured-generation). In particular,
objects require `properties` and `additionalProperties:false`. References,
composition and other keywords outside the subset are rejected. The service
accepts format with raw generation, the S1 render path, or explicit template
selection. For example:

```json
{"model":"small:chat","prompt":"Return an answer.","system":"Be brief.","template":"default","format":{"type":"string","enum":["yes","no"]},"stream":false}
```

The inner JSON stays in `response` or `message.content` as text. Join the
NDJSON fragments before parsing it. With `done_reason:"length"`, the token
or context budget may leave an incomplete document. On `stop`, the
service checks that the output parses as exactly one JSON value. It uses
the native grammar to constrain schema semantics. A malformed stopped
document yields a JSON error, or a terminal error record if NDJSON was
already committed. Unsupported schema or render input yields 400 before
any output fragments. The render plan and context are discarded at the
end of the request or on failure. Resident weights can be reused.

### Thinking

For a rendered text request, send `"think":true` to enable reasoning or
`"think":false` to disable it using the selected GGUF template. Both
values require the static-common build and a template with verified
thinking support. The original Qwen3 1.7B template is the qualified
profile. Llama 3.2 1B, unverified templates and the conventional build
return 400 for either explicit value. Capability is checked by the
native renderer against the loaded model and template, independent of
the catalog name. Ordinary requests that omit `think` retain the S2A
path and its undivided text response. Advanced chat uses the template's
automatic thinking policy when `think` is omitted.

The control accepts JSON booleans only. Levels, `null`, raw requests,
preload, unload and requests with an active `format` return 400.
`system`, a verified named GGUF variant and scalar sampling options
can be combined with thinking. Chat accepts structured tool history as
described below. The 512-token context budget must accommodate
both the rendered input and the requested output. Reasoning consumes
the same `num_predict` budget as the answer (default 16, maximum 128).
For example:

```json
{"model":"qwen3:1.7b","prompt":"Answer yes or no. Is 1+1 equal to 2?","think":true,"options":{"num_predict":128},"stream":false}
```

Generate places reasoning in `thinking` and answer text in `response`.
Chat uses `message.thinking` and `message.content`. Empty thinking
fields are omitted. In NDJSON, append each field independently in
record order. Native parser framing stays out of both fields. The
successful stream ends in one `done:true` record with empty text.
An exhausted token budget can end within reasoning and returns the
available parsed prefix with `done_reason:"length"`. An invalid stopped
parse returns the service's execution error. Disconnect and timeout
use the existing cancellation and drain policy.

Ollama v0.40.18 supports model-defined thinking levels and can enable
thinking by default on capable models. The reference accepts false
on ordinary text models and can stage structured output after
reasoning. This service accepts explicit thinking controls as Booleans on qualified
templates and rejects combined thinking and format controls.


### Chat tools

`POST /api/chat` accepts `tools` as an array of declarations with
`type:"function"` and a `function` object. Each function has a unique
`name`, optional string `description`, and a JSON object `parameters`.
With a nonempty catalogue, `tool_choice` defaults to `"auto"` and also
accepts `"required"` or `"none"`. `parallel_tool_calls` is a Boolean
and defaults to false. True requires a supporting Qwen3 template and
a tool choice of `auto` or `required`. Use a static-common build and a
tool-capable GGUF template. Capability comes from the selected template.
Llama 3.2 supports a single call. Explicit thinking with tools requires
a verified Qwen3 thinking template. Advanced chat excludes a nonempty
`format` and empty preload or unload requests.

```json
{"model":"qwen3:1.7b","think":false,"stream":false,"messages":[{"role":"user","content":"Call get_code now."}],"tools":[{"type":"function","function":{"name":"get_code","parameters":{"type":"object","properties":{},"additionalProperties":false}}}],"tool_choice":"required","options":{"num_predict":64}}
```

A successful assistant message may contain `tool_calls`. Each entry has
an `id` and `function` with `index`, `name` and an `arguments` object.
The zero-based index follows the batch order. Arguments retain their JSON
types, including nested values. Parameter schemas are handed to the N2/N3
generation grammar. The response verifies strict JSON object framing and
the declared name and cardinality. Clients control tool execution.

Replay the assistant message and append one `role:"tool"` message per
call in order, with the returned `tool_call_id` and string `content`.
The optional `tool_name` must match the call's name. IDs must be unique
within the supplied history. Each batch needs all its results before any
new turn or generation. Omit the catalogue on continuation to request a
text response. When replaying older Qwen3 messages, omit assistant
`thinking` once a newer user turn supersedes it. N2 rejects a reasoning
field that the selected template would discard. The service rejects
invalid message shapes, mismatched results, unsupported templates and
capacity violations before generation. A flat tool plan also rejects data
whose token IDs would change under special-token recognition.

With `stream:false`, the settled call batch shares the response's
assistant message with content and thinking. In NDJSON, text and reasoning
for advanced chat are delivered in credited segments after N3 settles
the generation. The complete call batch appears once, in the successful
`done:true` record. A client must read that record to retrieve calls.
Truncation reports `done_reason:"length"` without calls, including any
provisional calls seen by N3. Invalid stopped framing uses the existing
execution error path. Requests continue to use the existing context and
output budgets, cancellation hooks and resident model lease.

The native Ollama v0.40.18 reference also transports typed calls and tool
results. Its call IDs are optional on the wire and its model-dependent
parsers can emit calls on streamed records as they identify them. This
service requires correlated IDs on replay, fixes batch delivery to the
successful terminal record, and adds explicit selection and parallel
controls for its qualified native templates.

`keep_alive` defaults to five minutes. A numeric value specifies seconds,
rounded up to milliseconds. A string accepts an integer with `ms`, `s`,
`m` or `h`, or `"0"`. A negative duration requests indefinite retention.
Positive durations are capped at 2147483647 ms. The selected lifetime begins
on confirmed lease return after success. Zero with text makes weights
immediately eligible for unload after work release. Idle lifetime is subject
to the budget's eviction policy. Missing or empty `prompt` or `messages`
with a nonzero lifetime requests preload, returning a fixed object with
`done_reason:"load"`. The same empty request with zero asks X2 to unload
an idle model and returns a fixed `done_reason:"unload"` after confirmation.
Already unloaded weights complete idempotently. An unload request for an
owner with work reserved or queued returns 503.

Streaming sends `application/x-ndjson` with text fragments and a final
`done:true` line. Generate uses `response`, and chat uses
`message:{role:"assistant",content:…}`. The streaming terminal's text is
empty. With `stream:false` the same terminal shape carries the complete
text in one `application/json` response. Fields include `model`,
`created_at`, `done` and, on success at terminal, `done_reason`
(`stop` or `length` for inference). Duration fields use nanoseconds.
`total_duration` measures listener handling through terminal projection.
`load_duration` covers worker cold acquisition, including verification,
and is zero on reuse. Prompt and output token counts and durations
come from the disposable native context.

`/api/ps` includes `model`, `name`, manifest `digest`, on-disk weight
`size`, `size_vram:0`, `context_length:512`, `details.format:"gguf"` and
`expires_at`. A reserved or indefinitely retained object uses a year-9999
expiry; finite idle expiry is approximate UTC. Loaded objects remain
charged until X2 confirms unload.

Errors return a bounded JSON `error` string. Malformed input, unknown
fields and invalid types or options return 400. Unauthorized names or
nonmatching manifest pins return 404. The application and transport can
also return 413 for ingress limits and 415 for media type. Saturation,
unavailable catalog protection and execution timeouts can return 503.
Unexpected producer errors return 500. A producer failure after NDJSON
commitment is carried in a final error record. HTTP disconnect cancels
unfinished work. X1 release, X2 unload and physical connection retirement
each require their own confirmation.

### Fill-in-the-middle

On `POST /api/generate`, supplying a string `suffix` selects the N5B
single-file StarCoder2 PSM decoder. An empty `suffix` still selects FIM.
The independent prefix (`prompt`, default empty) and suffix are literal
UTF-8 text. The binding inserts PRE, SUF and MID in order, with optional
model-required BOS. The response contains the generated insertion. Keep
both literals in the caller when reconstructing the full text.

```json
{"model":"starcoder2:local","prompt":"let x = ","suffix":";","stream":false}
```

The worker uses ordinary native sampling, one CPU thread and a context
limited to the smaller of 512 and the training capacity. The entire frame
plus the requested output reservation must fit. The textual body remains
limited to 8192 octets. Unsupported models, invalid literals or capacity,
`raw:true`, nonempty media, active format, explicit thinking, system,
template and enabled logprobs are rejected. FIM is unavailable on chat.
The optional native infill sampler filter has no HTTP switch.

NDJSON publishes the settled UTF-8 insertion under X1 credit and then
one terminal record. Invalid or incomplete UTF-8 in the insertion
produces a controlled error. Prompt counts include FIM framing rows.
Sampled stopping controls are excluded from output and its token count.
The operator can select a native-supported model. The synthetic
StarCoder2 fixture qualifies framing and delivery. Insertion quality
with trained weights remains pending.

### Token log probabilities

Use `logprobs:true` on generate or chat to observe native preselection.
`top_logprobs` is an integer from 0 through 20 and defaults to zero.
A positive value requires `logprobs:true`. The product
`num_predict * (1 + top_logprobs)` must fit 64 token entries. For example:

```json
{"model":"small:chat","prompt":"Say hello.","raw":true,"logprobs":true,"top_logprobs":3,"options":{"num_predict":4},"stream":false}
```

The result array follows native sample order. Each entry has `index`,
`stage`, `decoded`, `token_id`, `token`, `bytes`, `logprob` and
`top_logprobs`. A classified terminal sample has `decoded:false` and a
`reason`. Alternatives supply the token identity, display text, bytes
and logprob. The unsigned byte array is exact. A piece that is not complete
UTF-8 has an empty display string. Use the text fields for rendered output
and the byte arrays for token-level analysis.

The logprob is natural-log softmax over the full finite model row, or
the grammar-masked row when a format is active. The stage names are
`model_logits` and `grammar_masked_logits`. Alternatives sort by
decreasing score and then increasing native ID. Sampling uses its
configured filters and random sequence independently of observation.
The ordinary text decoder supports raw and rendered text, including
qualified pretokenized render inputs. FIM, vision, thinking, advanced
tool history or calls, and preload or unload exclude observation.

Fixed JSON returns the array with complete text. NDJSON preserves its
credited text deltas and returns the array exactly once on the terminal.
The 16 KiB X1 result limit and the existing 512-value and 8192-octet
HTTP record or response limits apply. An observation response exceeding
the JSON limits returns `quotaExceeded` with HTTP 413 before commitment,
or as the last error record on an already committed stream. No partial
observation list is returned.

## Embeddings

Send a JSON object with a string `model` and `input` as a nonempty string
or an array of one or two nonempty strings. The service returns one fixed
JSON object and preserves input order, including repeated texts.

```sh
curl -s http://127.0.0.1:11434/api/embed \
  -H 'Content-Type: application/json' \
  -d '{"model":"all-minilm:latest","input":["First text","Second text"],"dimensions":384}'
```

`truncate` is Boolean and defaults to true. The service evaluates at most
128 tokens per text and 256 per request, including model-inserted special
tokens. The true mode retains a token prefix. The false mode returns 400
when a text exceeds capacity. Omit `dimensions` or use 0 for full width.
Full model widths through 768 are accepted. The profiled all-MiniLM width
is 384. Nomic Embed Text v1.5 (`nomic-bert`, width 768) also accepts
64, 128, 256 and 512. The binding L2-normalizes the chosen vector or
prefix, using model pooling. Task prefixes are supplied by the caller.
Other widths return 400. This route shares the residence lifetime policy.
Use an empty generate or chat request for preload and explicit unload.

The embedding route caps the body at 4,096 octets, the input at 16 JSON
values, and nesting at three levels. The global transport ingress cap
also applies. Its route response ceiling is 49,152 octets and 1,552 JSON
values. Two full-width vectors use 1,536 numeric values and at most 6,144
binary octets before Base64 encapsulation in the X1 result. The existing
16 KiB X1 result limit and 100,352 octet HTTP response limit apply.
Embedding uses a fresh CPU context per request and one native batch.

Responses contain `model`, `embeddings`, and `prompt_eval_count` summed
across evaluated texts. Durations are integer nanoseconds.
`load_duration` measures cold owner acquisition and is zero on reuse.
`context_duration` measures context creation, `prepare_duration` covers
binding preparation, and `embedding_duration` covers native evaluation
and extraction. L2 normalization and result packing follow these native
phases. `total_duration` runs from handler entry through terminal
projection, before JSON encode and socket output. See API.md for the
binding's timing boundaries.

`GET /api/status` adds aggregate `application_timings` by observed stage
(`decode`, `validate`, `handle`, `project`, `encode`). Each stage reports
a dimensionless `count` and elapsed microseconds as `lastUs`, `maxUs` and
`totalUs`. Values cover all routes and include failed stage invocations.
The stage snapshot precedes encoding of its own status response.

### Candidate Ollama v0.40.18 comparison

At revision `924cc286cc592f49c481fa84e15fa60dbc75989e`, Ollama also
defaults to streaming and five-minute retention. It supports Go duration
strings including compound units, wider options and model-specific defaults.
Its default sampling values include `num_predict:-1`, `seed:-1`,
`temperature:0.8`, `top_p:0.9` and `repeat_penalty:1.0`. It applies
model generation defaults and parameters before request overrides. Its
generate route compiles inline Go templates and uses model defaults when
system or template is empty. Its chat route uses a leading message or
model-level system text and has no matching top-level template or system
fields. This service selects GGUF Jinja templates by name and implements
explicit empty system semantics. Both support `"json"` and schema objects
as output format. The Tcl-Llama subset and terminal JSON check described
above define this service's guarantees. The candidate can select context
length and CPU/GPU resources dynamically. Tcl-Llama uses the fixed,
bounded CPU defaults above and reports a reduced model details object.
The candidate registers GET for `/api/ps`; this service also registers HEAD.
For embeddings, the candidate accepts empty and multimodal input forms,
runner options and model-dependent truncation and dimensions. It normalizes
full vectors and re-normalizes shorter prefixes. This service normalizes
the selected prefix once, uses explicit local bounds and adds contextual
stage durations. Comparison is documentary for this candidate revision.

Explicit idle unload here confirms release before success and rejects busy
owners. The candidate requests expiration and replies immediately.
The candidate treats a nonempty suffix as an insertion capability and
passes it through model prompt templating. This service selects a bounded
PSM decoder on field presence. Both expose token log probabilities and
ranked alternatives. Ollama can emit them alongside NDJSON fragments
and aggregates them in fixed responses. The Tcl-Llama array preserves
native IDs, sample classification and score stage, including sampled EOG.
Context token replay, remote selection and other API families are outside
this profile.

## Stop, escalation and restart

Send SIGINT or SIGTERM to the launcher. It tells the Tcl host to close
listener admission, retire connections, and cancel X1 work. The host runs
its event loop until application correlations and HTTP slots reach zero
and X1 reports closed. Exit 0 means the launcher collected the normally
stopped host. Invalid configuration, failed bind and other startup errors
return 2.

An H3 close without confirmation, X1 escalation, or timeout leaves those
resources charged inside the host. The launcher collects that process
generation and returns 3. Independently it enforces 15 seconds to readiness,
5 seconds without an event-loop pulse after readiness, and 12 seconds
after sending a stop request. When one of those deadlines passes it sends
SIGKILL and waits for collection. Final collection depends on Linux
returning the process from any kernel wait. In accordance with
[EXECUTION.md](EXECUTION.md), an operator may start a fresh process after
collection. This foreground launcher has a zero automatic restart budget
and never replays jobs.

For an embedding host, load `tclllama::server`, then call
`::tclllama::server::start ?settings? ?factoryCmd?`. The optional trusted
factory receives the positive worker count and X1 options and transfers a
new executor command on success. Use `info service` for a Tcl snapshot,
`stop service` to initiate cancellation, and `poll service` from event turns
to close admission on faults and advance shutdown. Call `destroy service`
once `poll` reports `stopped`. If `poll` reports `escalated`, the independent
embedding supervisor must collect the process. Call these procedures from
the creating interpreter.
