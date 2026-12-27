# Asynchronous execution

`package require tclllama::execution 0.1.0` loads the Tcl supervisor. Its time,
admission, ownership, wire validation and callback policies are transport
independent. `package require tclllama::execution::thread 0.1.0` explicitly loads
Thread 2.8. The binding and the catalog have their own package loaders.

## Start and close a supervisor

Use one Thread owner per configured specialization or replica. Each owner is a
joinable Thread interpreter. By default each assignment runs in a fresh child
interpreter on that thread. An explicit resident owner retains its native
producer interpreter across assignments. A trusted producer file defines the global `produce request`
command. It receives a copied request dict and returns a byte array. The
producer owns its resources and must keep them in its job interpreter or
release external resources on unwind. Never pass native handles or pointers
through requests, results or events. Producer files and adapters are trusted
application code in the same process.

```tcl
package require tclllama::execution::thread 0.1.0
set owners [dict create binary [dict create kinds copy \
    file examples/execution_producer.tcl]]
set executor [::tclllama::execution::thread::create $owners]

proc consume {event} {
    switch -- [dict get $event type] {
        delta {
            set data [dict get $event data]
            puts [binary encode hex $data]
            $::executor credit [dict get $event id] [dict get $event seq] \
                [string length $data] 1
        }
        released {set ::done 1}
    }
}
$executor submit [dict create id 1 kind copy data [binary format H* 00ff80c3]] consume
vwait done
$executor close drain [expr {[::tclllama::execution::now] + 2000}]
```

Run the event loop until `dict get [$executor info] state` is `closed`, then
call `$executor destroy`. See `examples/execution_demo.tcl` for the complete
sequence. Use the same interpreter for each executor invocation. Direct command
renaming, deletion, and teardown of the calling interpreter with active jobs are
outside the lifecycle contract.

`$executor close mode deadline` stops admission immediately and returns the
current info dict. The close advances asynchronously. `drain` lets admitted
jobs finish, including queued jobs. `cancel` requests cancellation of all
remaining jobs. Subsequent calls may strengthen the mode and shorten a finite
deadline. The deadline is absolute monotonic milliseconds, with zero for no
deadline. On expiry `timedOut` becomes true and remaining work receives a
cancellation request. The executor remains closing while any reservation or
owner remains. Once the jobs release, Thread owners leave their wait loops,
are joined, and the executor reports `closed`. A Thread that does not return
can keep an executor closing until its configured cancellation watchdog
escalates. A zero grace disables the corresponding watchdog.

## Admission and control

`$executor submit request eventCmd` takes a dict with numeric `id`, a `kind`
matching a configured owner capability, and byte-array `data`. Optional
fields are absolute `queueDeadline`, `runTimeout` in milliseconds from
dispatch, `initialBytes`, `initialEvents`, and per-request overrides
`cancelMilliseconds` and `releaseMilliseconds`. Zero disables the
corresponding deadline or watchdog. A managed resident job can also supply
`residentTtl`, in canonical milliseconds up to 2147483647 or `forever`.
The supervisor applies it only on successful return and confirmed lease
release. It remains with that loaded object until superseded or unloaded.
The queue deadline applies until assignment is dispatched. The
public `::tclllama::execution::now` uses Linux boot uptime with 10 ms
resolution. A common-only consumer may inject a trusted monotonic clock
prefix returning integer milliseconds in its adapter's clock domain.

The returned dict contains `state` and `epoch`. For `accepted` or `queued`
it also contains `id`. Accepted reserves an idle compatible owner, and queued
reserves FIFO count and byte budget. The oldest queue entry is considered
first, including when its kind has no idle compatible owner. Rejected
submissions have a `code` and reserve nothing. Codes are `closed`,
`invalidRequest`, `staleId`, `unsupportedKind`, `queueDeadline`,
`requestBytes` and `queueFull`. Use positive, canonical decimal IDs increasing
across admissions. Failed admission leaves the high-water ID unchanged. A
bounded tombstone retains the most recently released statuses. IDs remain
retired for the entire epoch even after tombstone eviction. A new executor
starts a fresh epoch within its interpreter and may start again at ID 1.
Across hosts, the external supervisor also scopes all messages to the process
generation and its own private channel.

`$executor cancel id reason` takes a nonempty reason of up to 128 UTF-8 bytes.
It returns `removed`, `requested`, `alreadyTerminal` or `unknown`. The first
intent wins. Removing a queued job still accounts for its reservation until the
local terminal and release notifications run. A reservation cancelled before
dispatch has no producer to observe the cancellation. A dispatched producer
observes the latch by calling `::tclllama::execution::checkpoint` or
`::tclllama::execution::emit`, including while waiting for delta credit. The
owner also checks the run deadline there. A checkpoint throws
`{EXECUTION PRODUCER CANCEL}` after observing cancellation. The wrapper
checks again on return. A cancellation that loses the race to terminal
publication can leave the outcome successful. Producers should let the
cancellation unwind promptly and use `try ... finally` for cleanup during the
call.

A trusted disposable Thread producer may call
`::tclllama::execution::beginEffect` before entering a journaled local
operation. The alias checks cancellation first. Once it returns, producer
and wrapper checkpoints leave completion classification to the producer. The
push producer uses this boundary before a remote manifest PUT. Its wire calls
use `checkpoint 1` to abort on cancellation or deadline after the boundary
without replacing the effect receipt with X1's sticky cancellation result.
The caller distinguishes a confirmed local effect from an uncertain result.
X1 still enforces its watchdogs and may report loss if the producer fails
to return or release. Resident producers retain their ordinary checkpoint
contract.

`$executor status id` provides a copied dict for a live or retained job, or
the empty dict. Time fields are `acceptedAt`, `assignedAt`, `startedAt`,
`cancelAt`, `cancelSeenAt`, `returnedAt`, `terminalAt`, and `releasedAt`.
Unset phases have empty values. `$executor info` provides the epoch, close
state, queue occupancy, owner reservations, limits, tombstone count, and
observed peaks for queue occupancy, active owners, per-owner poll batch,
and per-job unacknowledged delta cost. Status also reports the owner
`generation`, `lastStage`, `lastProgressAt`, advisory `progressQuiet`,
and any `lossAt` and `lossReason`. Info includes a slot's `fault`,
`retiredAt`, `recoverAt`, `restarts`, and `generation`.
The `peaks` dict also counts callback
and protocol failures. Invalid control arguments raise Tcl errors with
`EXECUTION CREDIT`, `EXECUTION CANCEL`, `EXECUTION ID`, `EXECUTION CLOSE`
or `EXECUTION OPEN` as appropriate.

## Events and credit

Every event is a Tcl dict with `version 1`, `epoch`, `id`, `seq` and `at`
in monotonic ms, plus `type` and its fields. Delivery sequence starts at 1.
The supervisor discards old identities and duplicate ordinals. A sequence gap,
unsupported version, impossible phase or malformed current event gives one
failed terminal, signals cancellation and waits for independent release.
An admitted job is never retried automatically.

| Type | Meaning and additional fields |
| --- | --- |
| `started` | The owner claimed the reservation. |
| `progress` | Advisory `data` dict with a nonempty `stage` and optionally both `count` (nonnegative integer) and `unit` (nonempty string). The producer may drop it when the data slot is occupied. |
| `delta` | Nonempty binary `data`. Costs its payload bytes and one event. |
| `result` | Complete binary `data`, including the empty result. At most one, immediately before a successful terminal in Thread. |
| `cancelSeen` | The owner observed cancellation. Includes `reason`. |
| `terminal` | Exactly one of `ok`, `cancelled`, `failed` or `lost` as `outcome`, plus `reason`, `returnedAt` (empty when no owner return is known) and `lastCommitted` (last delivered delta or result ordinal, or 0). A `lost` event has `source supervisor` and is never accepted from an owner. |
| `released` | The reservation has been returned. For dispatched Thread work, the job interpreter has been deleted and the producer stack has unwound. |

`$executor credit id throughSeq bytes events` acknowledges delivered events
through the ordinal and grants up to the cost of newly acknowledged deltas.
The frontier advances once. Granting less than the cost discards the remainder
of that credit. A duplicate or backward ACK cannot grant credit. A future
ordinal, excess grant or malformed integer raises `{EXECUTION CREDIT}` on a
live job eligible for credit. The reply is `granted`, `ignored` or `unknown`.
Only deltas consume this window. A zero initial event window or insufficient
byte window can leave an initial delta waiting until cancellation or a
deadline. This contract grants credit for consumption and has no unsolicited
credit operation.

The HTTP application adapter is one consumer of this interface. It uses
one data event at a time and acknowledges a delta only when the last
fragment of its NDJSON record drains locally. It can detach a delivery
while the job reservation remains charged. The result and terminal
remain available through the existing control slots. See
[X1 execution streams](APPLICATION.md#x1-execution-streams).

The callback prefix receives one event argument in the creating interpreter
from the supervisor timer. Tcl events are never delivered inline by
`submit`, `credit`, `cancel` or `close`. Callbacks may reenter executor
methods, including acknowledging the current delta, submitting work,
cancelling or initiating close. Nested event loops do not recursively invoke
the same executor's callback. A callback must return before more work from
that executor can be delivered. Any non-OK callback completion requests
cancellation if the job remains cancellable. Already published events,
terminal and release still receive delivery attempts. Callback failures
are counted without retaining the error text.

## Limits and adapter interface

Settings are a Tcl dict passed to the factory. Counts and sizes accept
canonical decimal integers up to 2147483647, with positive request, result,
delta and poll limits. These defaults are experimental.

| Setting | Default and unit |
| --- | --- |
| `requestBytes` | 16384 bytes, payload plus normalized request metadata encoded in UTF-8. |
| `resultBytes` | 16384 binary bytes per job. |
| `deltaBytes` | 2048 binary bytes per delta. |
| `creditBytes`, `creditEvents` | 2048 bytes and 1 event per job, by default the initial window. |
| `queueCount`, `queueBytes` | 16 jobs and 262144 accounted bytes. |
| `totalDeltaBytes`, `totalDeltas` | 1048576 binary bytes and 4096 deltas per job. |
| `progressEvents` | 1024 published progress events per job, 256 UTF-8 bytes each. |
| `tombstones` | 64 released status dicts. |
| `pollMilliseconds` | 2 ms supervisor timer period. |
| `progressMilliseconds` | 0 ms. If enabled, `progressQuiet` becomes true after this interval without published progress, starting at assignment. |
| `cancelMilliseconds` | 0 ms. From recorded cancellation to observed return. The individual request may override it. |
| `releaseMilliseconds` | 0 ms. From recorded producer return to confirmed release. The individual request may override it. |
| `monitorOwners` | 0 for common-only adapters. The Thread factory enables this adapter extension. |
| `ownerRestarts`, `ownerBackoff` | One successful replacement per slot and instance, with a 0 ms delay before recovery. |
| `recoveryMilliseconds` | 0 ms. Limit on a retired idle slot's recovery, including its backoff, when enabled. |
| `pollEvents` | 8 frames per adapter poll. Thread requires at least 4. |

Thread dispatch sends one wake-up containing no job data. TSV stores one
assignment, one data publication slot and independent slots for started,
cancellation observation, a final result and terminal pair, and release.
Cancellation and credit use fixed scalar slots. A blocked emit owns one pending
delta on the producer stack. Producer and consumer Tcl code can allocate
memory independently. The quotas bound executor retention and message
inventory, not interpreter heap sizes. Raw byte payloads operate on byte
arrays or byte-valued strings and preserve NUL and invalid UTF-8.

For a common-only adapter, `::tclllama::execution::create adapter ownerKinds
?options?` takes a prefix and a dict of owners to supported kind lists.
The supervisor invokes the following subcommands in its own interpreter.
Callbacks into the supervisor or nested event loops in the adapter are outside
this interface. An adapter owns its lifetime after successful attachment.

| Subcommand | Contract |
| --- | --- |
| `assign owner epoch request deadline limits` | Publish work once. Ordinary errors must precede publication or roll it back. Raise `{EXECUTION TRANSPORT UNSAFE}` when rollback or resource ownership is uncertain. The supervisor keeps the reservation and escalates. |
| `credit owner bytes events` | Atomically grant validated credit for the current reservation. |
| `cancel owner reason` | Set a bounded, idempotent cancellation latch. |
| `poll owner` | Return a dict with `frames` (bounded list) and `release` (empty or independent proof dict with `epoch`, `id`, `at`). Wire frames carry the consumer fields above except that terminal omits `lastCommitted` and release is sent only as proof. |
| `stop` | Begin or poll teardown after all reservations release. Return true only after owners are collected. |

The adapter must provide bounded, nonblocking poll and control operations and
publish a proof only after actual work cleanup. Thread recovers from scripted
producer exceptions and cooperative unwind by discarding the job interpreter.
An adapter opting into `monitorOwners` also implements `alive owner` to
observe independent owner liveness, `replace owner` to return true only after
the old owner is collected and its replacement is ready, and `confirm owner`
to finish transport-owned signal cleanup after proof validation. Its poll
batch may report `gone 1` if the owner was already absent before the batch
snapshot. The supervisor still processes committed frames and validates any
receipt in that snapshot.

## Fault policy and generations

| Observation | Supervisor action |
| --- | --- |
| Tcl error with normal unwind | Commit a failed terminal and wait for the validated release. The same owner may accept new work after cleanup. |
| Cancellation requested | Set the latch. The owner may publish `cancelSeen`; return and release each require their own evidence. |
| No recent progress | Report the diagnostic in status. A long valid native call and a stalled call can look identical. |
| Cancellation grace expires with no return | Retire instance admission and escalate with `missingReturn`. |
| Return observed and release grace expires | Keep the existing terminal and charge the reservation. Escalate with `missingRelease`. |
| Idle owner exits, or a faulted owner proves its job release | Retire the slot. Collect the Thread, delete its mailbox, and initialize a replacement under the next slot generation within budget. Independent healthy owners can continue. |
| Assigned owner disappears without valid release | Escalate with `ownerLost`. A Thread leaving the registry alone cannot attest to native cleanup. |
| Invalid current protocol message | Quarantine the slot, latch cancellation and commit one failed terminal. A valid independent release permits collection and replacement. |
| Trusted report of native inconsistency | `$executor integrityFailure` retires the instance immediately and disables further cooperative calls for the escalation. |
| Host crash or host event loop unavailable | The external supervisor observes process exit or applies its own process watchdog. Internal callbacks may be gone. |

Slot generations are visible in status and increase only after collection
and successful replacement. The Thread transport uses a fresh mailbox with
a serial for each start. Epoch and monotonically increasing IDs isolate
frames and receipts, including across replacement with the same owner name.
A Thread owner is never forcibly terminated within a native call as part of
recovery. Joining an exited Thread still depends on runtime teardown.

Adopt a run deadline and separate cancellation and release grace periods
for each supported workload. The common supervisor takes outstanding
publication before evaluating watchdogs. Poll and callback delays affect
observation. Progress does not extend any deadline. Use longer per-request
graces for stages that return only at coarse native boundaries. The
observed MTMD encode of approximately 58–60 seconds in X1B is one CPU
fixture measurement and supplies no deployment bound. GPU or other backend
paths need their own evidence.

## Escalation and host supervision

`info` reports `state escalated` and an `escalation` dict with `reason`,
`owner`, `at`, `cooperative`, and `notified`. Admission stops immediately.
The internal supervisor attempts cooperative cancellation of outstanding
calls when safe. In its event loop it commits one `lost` for each admitted
request lacking a terminal and preserves terminals already committed. It
returns queue or local reservations that were never dispatched. Dispatched
reservations, mailboxes and signal ownership remain charged in the frozen
instance. It publishes no fabricated owner return or release and performs
no replay. `close` reports the escalated state and cannot certify process
collection.

The external owner of the host must supervise a process generation
independently of its Thread callbacks, close the process cooperatively if
safe and possible, enforce a bounded termination policy, and collect the
process before reconciling any remaining charges. Discard all old process
messages, then start a clean generation under a bounded restart budget and
backoff. Reopen admission once the new host is ready. When the consumer and
internal supervisor disappear, an external observer can reconcile only the
admissions and committed events it recorded. A ledger entry for loss does
not deliver a terminal to an absent consumer. A blocked host event loop
cannot carry out an internal watchdog. The disposable-process laboratory
supervisor exercises this boundary. It is not an inference adapter.

## Native producer

`package require tclllama::execution::native 0.1.0` exposes the request
codec, a synchronous local runner and the producer for the Thread adapter.
The package loads the binding on first use. `run` also works in a Tcl
interpreter without Thread. For worker execution, build an owner spec with
`::tclllama::execution::native::ownerSpec {inference}` and submit a common
request with kind `inference`. The application chooses capability names.
`producerFile` identifies the installed script for a checkpoint-only
owner or an adapter implementing the same producer interface.

### Values and bounds

Encode the native request dict with `pack` and decode a result with
`unpack`. The envelope is a unique-key Tcl dictionary encoded as UTF-8
bytes. Text is data, including list syntax, brackets, and dollar signs.
Request fields never supply Tcl code, callback prefixes or native handles.
Filesystem paths identify local fixtures selected by the trusted
application. Path authorization belongs to the caller.

| Field | Contract |
| --- | --- |
| `operation` | `generate`, `chat`, `embed`, `plan`, or `vision`. The advanced operations require the corresponding static-common or MTMD build. |
| `model`, `text` | Required. Model path up to 1,024 Tcl characters. Text up to 8,192 Tcl characters. Both exclude U+0000. |
| `textContext` | Operator field for text generate/chat only. Aligned 512–32768 in steps of 256. With this field the absolute `maxTokens` bound is the smaller of 1024 and context minus one. |
| `maxTokens`, `seed` | Canonical decimal integers. Defaults 16 and 7. Ranges 1–128 without a text profile and 0–2147483647. Generation uses temperature 0. |
| `stream` | Boolean `0` or `1`. For `generate` and `chat`. Default 0. |
| `stopIds` | Up to 128 vocabulary IDs for `generate` and `chat`. The binding validates them against the loaded model. |
| `stops` | Up to eight nonempty stop strings of at most 128 UTF-8 bytes for `plan` and `vision`. |
| `texts`, `truncate`, `dimensions` | Optional batch schema for `embed`. Use empty `text`, one or two nonempty strings totaling at most 4,096 UTF-8 bytes, Boolean 0 or 1, and width 0 (full) or 1–768 subject to model policy. |
| `loadMode` | `mapped` (default) or `read`, selecting CPU tensor loading with or without mmap. |
| `projector`, `rgb128` | Required for `vision`. The path has the bound of `model`. Pixels use canonical Base64 for exactly 49,152 RGB24 bytes (128 × 128). Raise the common request and queue byte limits to admit this envelope. |
| `media` | Server generate/chat only, with a resident owner bound to a catalog projector. Maps zero-based user message indices (0 for generate) to ordered canonical Base64 images. Up to two strings of 32,768 characters each and 49,152 total. The worker decodes and closes the N4 resources before sending settled text. See SERVER.md for the HTTP profile. |

`generate` returns the detailed binding result. `chat` uses one user
message and the binding's basic chat path. Both return `{type text result
...}`. A `delta` contains a whole native text fragment encoded in UTF-8,
up to 2,048 bytes, under the common credit limit. Decode each fragment
with `encoding convertfrom utf-8`. A callback error or cancellation
can leave already-delivered bytes committed. `plan` renders one user
message with the producer's literal template. `vision` uses the model's
template, an RGB24 bitmap, and a CPU projector. Their `{type plan result
...}` results include the binding's generation diagnostics and prefill
metadata. `embed` uses mean pooling and returns `{type embedding format
f32le count ... data ...}`. Decode the Base64 value and use `binary scan
$bytes r* values` to recover the little-endian IEEE 754 floats in order.

With `texts`, the producer instead uses model pooling, L2 normalization,
two sequence slots, and batch and microbatch capacity 256. It evaluates
at most 128 tokens per text and returns `type embeddingBatch`, `format f32le`,
`count` vectors, `width` components per vector, one Base64 `data` field in
row order, acquisition `loadUs`, context creation `contextUs` and the
binding's `telemetry` dictionary. The maximum raw result is 6,144 bytes
and its Base64 field is 8,192 ASCII bytes. The owner returns
`rejectedInput` for model width or token capacity errors and leaves the
successful lease lifetime unchanged by the rejection.

The codec accepts envelopes up to 128 KiB. The producer caps results
at 16 KiB and embeddings at 1,024 components. Common limits also apply
to request size, accumulated deltas, result size and outstanding credit.
The text producer and inference server share a result sizing rule. The
16 KiB envelope grows by 64 bytes per authorized token above 128. The
producer uses the actual requested budget. The server sets the common
supervisor limit from the operator ceiling, keeping any larger existing
administrative allowance. A direct executor must provide its own
`resultBytes` when using an extended profile. The largest envelope at
1024 tokens is 73728 bytes. The codec ceiling, 2048-byte fragment,
one-event initial credit, 4096 accumulated deltas and 1 MiB cumulative
payload still bound the producer. These are byte limits independent of
the token count.

Within an active native execution scope, ordinary generate and chat
require a complete input and output reservation before decoding. The
binding tests the exact token count against both requested and effective
sequence capacity after rendering and tokenization. It reports
`TCLLLAMA GENERATION BUDGET` on overflow. The producer maps this result to
`rejectedInput`. Ordinary unscoped binding calls retain their existing
context termination behavior. The plan and FIM decoders perform their
own full prefill reservation. Each path uses the same resolved text
capacity and prediction count. The 64-entry observation bound continues
to apply after the operator default or request override is selected.

Contexts use one CPU thread, n_ctx 512, batch 128 and microbatch 32 by default.
Both visual paths use 2,048 positions and microbatch 128. Server `media`
uses two CPU threads. Native contexts and models consume additional
memory according to the selected fixture. Application limits should account
for the number of concurrently active owners.

A native exception produces a failed terminal with reason `nativeError`
and a bounded optional `diagnostic` dict containing `code` and `message`.
It is part of the failure notification, never a successful payload. The
common supervisor checks a 1,024-byte limit on the diagnostic. Its Tcl
error code comes from the failed call, with at most six elements, and its
message is truncated to 160 Tcl characters. Generic producers retain the
existing `producerError` and `producerLimit` outcomes.

Text requests can also select `render` for a single rendered generate turn,
or pass `messages` for a chat history with empty `text`. The optional
`temperature`, `topK`, and `topP` explicitly select basic sampling values.
The optional `sampling` dictionary carries the extra closed scalar options
in [SERVER.md](SERVER.md#generate-and-chat). The `format` field carries
either the literal `json` or a serialized schema object of up to 4096 UTF-8
bytes. The native sampler compiles the restriction before prefill. A rejected
schema returns `rejectedInput` through a Thread owner.

For a nonraw text request, optional `system` and `template` select the
static-common renderer. The system string replaces or clears the leading
system turn and is bounded to 2048 UTF-8 bytes. The template is a GGUF
variant name, defaulting to `default`. The worker tokenizes the transient
plan with structured provenance, closes it and passes the copied IDs into
the same disposable text context. Rejected render inputs return
`rejectedInput` through a Thread owner. The request fields carry no plan
or context handle.

For eligible rendered HTTP text with omitted `think`, the internal
`thinking auto` request reserves the same selector byte before dispatch.
The owner uses the selected plan's `capabilities.thinking` value.
Only `supported` selects the reasoning decoder automatically. Otherwise
the ordinary decoder emits content with selector `0` and a fixed result
can omit `reasoning`. A template or system override still requires its
original render plan. Tool jobs keep their own plan and parser.

`thinking on|off` selects the N2 render plan and N3 text decoder in
the owner interpreter. It requires rendered text and a verified
thinking template. It excludes active format, explicit stop IDs and
preload. The plan and decoder remain request-local. A fixed result
adds `reasoning` beside `output` inside the text result. A streaming
job carries one ASCII selector byte followed by UTF-8 in each X1
delta. Selector `1` carries reasoning and `0` carries content. Both
the selector and the payload count against the existing 2048-byte
delta cap and ACK cost. The producer sends only appended suffixes of
the N3 projections and fails if the parser retracts a delivered prefix.
The N3 final observation can supply a last suffix. X1 owns the terminal
and release events.

A chat job can carry `toolOptions` with N2 keys `tools`, `toolChoice`
and `parallelTools`. An empty dictionary selects N2/N3 for structured history
without a catalogue. The N2 worker contract validates the declaration
configuration, selected template, and correlation by call ID. Advanced chat
excludes preload, explicit stop IDs and active response format. A plan with
tool declarations or history lacking structured provenance uses N2's
`flatSpecial` policy with a render-time special-token check on data fields.

N3 previews never become tool output. A complete N3 result can add
`toolCalls` inside the native text result. Each record holds `id`, `name`
and UTF-8 JSON as Tcl text after verifying the original argument octets
round-trip. The server assigns IDs absent from the supplied history. In
advanced chat streams, settled reasoning and content use the existing
credited selectors. The call batch travels on the bounded X1 terminal.
Budget termination can retain text and reasoning and yields no call batch.
The model lease and plan stay owned by the existing X1/X2 path. The caller
runs any requested tool and returns its result in a subsequent request.

A generate job with `suffix` selects N5B FIM. It carries the literal
prefix in `text` and the independent suffix in the new field. The worker
checks the combined UTF-8 input budget and passes the output reservation
to the disposable decoder. FIM requires `render 0` and excludes
preload, stop IDs, media, structured rendering and logprob observation.
Context capacity is bounded by the training context and the text profile (default 512).
FIM reports the native prefill and decoded-token counters. Streaming
uses content selector `0` and the existing credit after the insertion
has passed UTF-8 validation. The N5B control prefix polls the same X1
generation checkpoint as ordinary work.

`logprobs 1` and optional `topLogprobs` enable N5C on ordinary generate
and chat, including the grammar-masked and pretokenized paths. The
normalized bounds are 0 through 20 alternatives and 64 selected or
alternative entries at the requested token ceiling. Plans, media,
FIM, thinking, tools and preload exclude observation. The native sample
list travels in `result logprobs` on the bounded X1 result. The payload
preserves the octets as one code unit per byte through the Tcl envelope.
Text callbacks and delta ACKs keep the same sequence and cost.

`metrics 1` adds the native context telemetry and the acquisition interval
(`loadUs`, zero when weights are reused). A resident text job with
`preload 1` borrows the model and returns `{type preload loadUs ...}`
without creating a context. These controls are driven by the server's closed
HTTP schema in [SERVER.md](SERVER.md).

### Ownership and closure

A disposable Thread owner stays alive between jobs. Each dispatched job gets a fresh
child interpreter. The producer loads the binding there and creates all
handles there. It releases plans, bitmaps, projectors, contexts and model
references in dependency order. On unwind the child is deleted before the
transport sends its release receipt. The binding registers commands per
interpreter. Native backend initialization is process-wide and runs once.
Interpreter teardown releases command-owned resources. The backend and its
allocators may remain process-wide after a release. Each Thread is joined
on executor close.

### Cancellation and engine boundaries

The owner observes the common intent via the mailbox latch. The
optional Thread bridge receives `create`, `request`, and `release` with a
copied correlation value derived from the reservation. It creates the signal
before dispatch and removes it after receiving the independent receipt.
The binding's internal scoped invocation resolves the value to a native
reference on entry. The native cell never enters TSV. The scope retains a
reference while the graph can call back. The CPU graph callback reads and
writes only atomics and has no Tcl or Thread dependency. With a signal
attached, the scoped evaluator synchronizes before unregistering the graph
callback. Half-completed batches, KV, sampler changes and committed text
can survive a cancelled native call. The producer destroys its contexts
in every outcome and creates a fresh one on retry.

| Phase | Checkpoint or abort mechanism on the pinned CPU build |
| --- | --- |
| Queue or before producer | Supervisor can remove the reservation with no native work. |
| Model loading | Owning-thread checkpoints before and after the call and at synchronous tensor progress callbacks. Metadata, setup, or a single tensor step can defer observation. |
| Context creation, render, and tokenization | Next checkpoint or return of the synchronous stage. |
| Text prefill, token decode, decoder embeddings | Scoped batch entry and return checkpoints. The bridge may also be observed by the CPU graph abort callback within the pinned engine. No deadline is guaranteed for a single graph node. |
| Encoder embeddings | Same scoped evaluator. In-call abort is conditional on the encoder's backend path reaching the hook. |
| Generation and credit | The existing `-control` checks each eligible generation step. Credit waits poll the common latch and the run deadline. |
| MTMD projector load, encode and visual prefill | Boundaries around each encode and the existing checks between chunks. The MTMD encode and helper decode calls have no scoped in-graph abort in this producer. |
| Other backends | In-call abort is qualified only for the measured CPU graph paths. Boundary checks and eventual return determine when cancellation is observed elsewhere. |

The bridge releases its registry reference only after the common supervisor
validates the independently published job receipt. A bridge release reports monotonic microseconds for signal request, graph
observation, synchronized native graph return, loader observation and loader
return. A zero stamp means that checkpoint did not observe the signal.
These observations are distinct from the common millisecond timestamps for
supervisor intent, producer `cancelSeen`, producer return and release receipt.
Advisory phase events may be coalesced. The supervisor may request
cancellation just before a natural return. Cancellation observed after
mutation discards the job context. The runner provides no KV restoration
contract.

### Direct Tcl invocation

```tcl
package require tclllama::execution::native 0.1.0
set request [dict create operation generate model [lindex $argv 0] \
    text {The capital of France is} maxTokens 8 seed 7]
set reply [::tclllama::execution::native::run $request]
puts [dict get $reply result output]
```

## Resident models on Thread

The optional package `tclllama::resident 0.1.0` defines artifact identity
and the interpreter-local resident slot. It loads independently of Thread,
the native binding, the catalog and the execution supervisor. The Thread
adapter routes a resident capability and carries copied control messages.
The supervisor still schedules jobs, manages credit and receives work
release receipts. The native producer owns inference and its temporary
handles within the persistent child. The catalog can supply descriptors
without participating in execution or tracking leases.

### Identity and affinity

`::tclllama::resident::identify path ?descriptor? ?loadMode? ?options?` reads a trusted
local file and returns its normalized path and immutable identity. The
identity consists of a profile discriminator, SHA-256 digest, byte size
and the effective model loading options. The initial profile uses the
pinned Linux CPU binding with `n_gpu_layers 0` and either `mapped` (default)
or `read` for `load_mode`. Each cold acquisition re-verifies the bytes
before native loading. Split GGUF files are rejected before model load.
Call the identification command outside latency-sensitive callbacks.
Owners require immutable, authorized local files during use. Ordinary
filesystem replacement is checked during verification and cold loading.
For caller-managed paths, the host coordinates modifications and deletion
throughout use. Catalog-backed recipes use the cooperative blob protocol
described below.

An optional descriptor is an L1–L2 `weights` component with its resolved
path, digest and byte size. Pass the already resolved path and component.
The library checks both declared digest and size against the bytes it
reads. Names, tags, aliases, manifest digests and path strings are
resolution data. Two catalog references can select the same weight
identity. The supported recipe uses one complete GGUF. With no resolved
options, the native producer uses its historical defaults. The caller selects the weight component and must
resolve any required extra components or catalog recipe behavior before
selecting an execution profile. The resident profile supports
`generate`, `chat` and `embed`. An authorized visual request borrows
resident weights and opens a job-local projector. Adapters and draft
weights remain outside this profile. The operation names `plan` and
`vision` retain the disposable native contract.

`::tclllama::resident::kind artifact` hashes the canonical identity into a
supervisor capability. `ownerSpec artifact ?capability?` binds one owner
to that kind. To configure multiple independent replicas of the same
artifact, give each additional replica a distinct capability and route
to it explicitly. A resident capability is unique across all owners of
the executor. Each replica loads its own model object. Context and sampling
choices such as seed, token cap and stream mode do not change the bound
weights. Resident request bodies omit `model` and `loadMode`; the selected
capability supplies them. Existing disposable request bodies retain their
path and load mode.

### Resolved owner options

The optional `options` argument is a dictionary keyed by binding target.
A caller may use `::tclllama::profile::targets` and `resolve` to populate it.
The resident and producer packages consume the resulting dictionaries as
ordinary Tcl data. The request body remains closed and carries no binding
options. A worker reads its recipe once at initialization.

Targets are `model_load`, `context_create`, `embedding_context_create`,
`generate_plan`, `fim_generate` and `projector_open`. Only the target
used by an operation is applied. Historic native options fill omissions.
Context constructors still take their context length by position. For
plans and FIM, a resolved length can lower the existing context ceiling.
The request still controls sampling and the permitted output length.

Pass load keys in the order emitted by `resolve`. The recipe supplies the
historic `n_gpu_layers 0` and the selected read or mapped default before
applying explicit load options. Weights use this effective dictionary at
cold load. `check_tensors` applies to cold acquisition and is excluded from
the identity. All other resolved load options belong to the identity.
Historical CPU load identities and capability hashes keep their exact
representation. An extended load recipe uses the `linux-gguf-v2` tag.
Mapped sharing remains limited to the historical mapped CPU recipe.

The caller is responsible for selecting valid devices within the process
and supplying compatible resource estimates when using X2. The executor
does not select a device or derive GPU budgets. An optional native command
such as `generate_plan` or `projector_open` still requires a binding with
that capability.

### Catalog-backed recipes

Use `::tclllama::resident::catalogRecipe store digest size ?loadMode? ?options?` with
the authorized weight component from `inspect`, or a previously authorized
blob digest and byte count. The recipe is cold configuration. It can be
constructed without opening or hashing the blob. A mutable name or tag
chooses a manifest, the manifest digest identifies its exact bytes, and its
weight descriptor identifies a separate persistent blob. A resident object
owns the loaded weights. Each work lease grants exclusive use of that
object to one job. The parked protection belongs to the replica and covers
verification, loading, work and the idle interval between leases.

```tcl
package require tclllama::catalog 0.1.0
package require tclllama::resident 0.1.0
set store [::tclllama::catalog::openStore /path/to/store]
set record [::tclllama::catalog::inspect $store team/model:stable size]
set digest [lindex [dict get $record weights] 0]
foreach component [dict get $record components] {
    if {[dict get $component role] eq "weights" && [dict get $component digest] eq $digest} {
        set recipe [::tclllama::resident::catalogRecipe $store $digest [dict get $component size]]
        set spec [::tclllama::resident::ownerSpec $recipe]
        break
    }
}
```

After budget reservation, the Thread transport acquires protection before
dispatch. The catalog takes the writer lock briefly, opens and locks the blob,
then releases the writer. Neither lock request waits for competing holders.
A protection failure returns a failed terminal with reason
`artifactUnavailable` and settles the undispatched reservation. A subsequent
request may retry the same digest. After acquisition the worker verifies the
expected size and SHA-256 before opening GGUF metadata and loading weights.
A queued cancellation can prevent dispatch. Cancellation after dispatch is
observed at the producer checkpoints.

Thread parks the unshared channel with `thread::detach`, removing it from
the acquiring interpreter and Thread while keeping the open description
alive in the process. The worker never owns that channel. The transport
reattaches and closes it after a proven pre-dispatch rollback, a matching job
receipt proving cold rollback, a matching unload receipt or confirmed shutdown.
A settled work lease for idle weights leaves the shared lock held. Each replica
holds its own description. A lost Thread or an uncertain cleanup retains the
parked channel and any charges still outstanding. The application must use
the normal executor close protocol and supervise loss at the process boundary.
Process exit closes the parked descriptions. The host must avoid long-lived
children that inherit descriptors without executing a new image.

See MODEL_CATALOG.md for collection and writer ordering, including deferred
collection and the limitations of cooperative access. Catalog, binding and
the domain packages can load without Thread. The parked-channel policy is
implemented by the Thread transport.

### Lease, unload and owner closure

The persistent child retains one weight handle and admits one assignment
at a time. The lease belongs to that identity and carries the owner name,
transport generation, supervisor epoch and job ID. A checkpoint before
the reservation handles early cancellation. `acquiring` means that work
may verify or load weights. `active` permits work against the model.
Context creation, KV, logits, sampling and the callback frame are
job-scoped. Context free precedes lease return. A repeat or mismatched
release cannot free a context or return the current lease. Acquisition
failure releases the lease after cleanup. A cold load cancelled before
installation rolls back any model created by that attempt. A cancellation
or ordinary native error after acquisition keeps the weights available
when cleanup completes. A missing or unsafe work release keeps the
reservation charged and causes escalation under the execution contract.

`$executor ownerControl name status` returns the latest copied snapshot.
The snapshot includes `identity`, `owner`, `generation`, `state`, current
`lease`, last reconciled `lastLease`, and the `object` creation ordinal
within that owner generation. Model and context create/free counters
advance after successful native operations. `loadUs` measures the native
model call, `verifyUs` covers hash verification, `availableUs` measures cold
acquisition up to installation, `contextUs` covers the last successful
context creation, and `unloadUs` measures model free. The optional `signal`
dict records the last confirmed native cancellation timing with its job
ID. `protectionUs`, present while a catalog blob lock is owned, measures
cold protection acquisition and parking. These are observations for diagnosis. Neither timing nor the ordinal
is a native address.

An `idle` resident has loaded weights and no lease. `unloaded` means the
owner has no model object. `$executor ownerControl name unload ?deadline?`
schedules explicit release and immediately returns a snapshot with state
`unloading`. The optional absolute monotonic deadline uses
`::tclllama::execution::now`; zero leaves the operation without an explicit
deadline, or uses the unload watchdog when a resource policy is enabled. Unload requires an open executor and rejects an active,
reserved or queued assignment for that owner. It also rejects a second
unload while the first is pending. Assignment waits while an unload is
pending. Poll status until `unloaded` with a confirmed receipt or inspect
the escalation in `info`. Repeating the operation on an already unloaded
owner performs no native free. A later job can load a new model object.

`released` confirms job cleanup and return of the work reservation.
During normal executor close, Thread additionally confirms model free and
persistent-child deletion, then releases and joins the Thread. `closed`
confirms those operations for every configured owner. A finite
`releaseMilliseconds` also bounds the wait for resident shutdown proof.
`uncertain` or `lost` invalidates reuse without releasing the weight
charge. A lost resident owner requires host reconciliation. The disposable
owner replacement policy still applies to disposable slots. The existence
of a recipe alone does not prove recovery. Automatic eviction, TTL and estimated budgets require the resource policy
below. Contexts are always job scoped.

### Recovery of catalog residency

Follow the process supervision contract above. A Thread exit or join
cannot prove release of the host's resident resources. The external
supervisor must stop routing to the process, collect that specific child
using its process handle, and reconcile only outstanding resources
attributed to the collected child. Charges for other processes remain.
Process collection identifies the reclaimed generation. It is separate
from any job receipt or unload proof produced inside a surviving process.

Start a clean instance subject to the same restart budget and readiness
watchdog. Create owners with immutable catalog recipes and normal resource
limits. The policy is lazy reloading on the first new admission. The host
may explicitly submit new authorized work to warm a model under the same
limits. A missing or invalid blob rejects the load in a controlled terminal;
the recipe never resolves a tag again. Require a new execution epoch and
new owner mailboxes, handles, leases and receipts. Preserve committed
terminals in the observing layer, record losses for unfinished work, and
admit only new requests. An internal process crash cannot deliver terminals
to consumers that died with it. No job or context state is restored.

### Direct Tcl use

```tcl
package require tclllama::resident 0.1.0
package require tclllama::execution::thread 0.1.0
set artifact [::tclllama::resident::identify [lindex $argv 0]]
set kind [::tclllama::resident::kind $artifact]
set executor [::tclllama::execution::thread::create \
    [dict create text [::tclllama::resident::ownerSpec $artifact]] \
    {queueCount 4 cancelMilliseconds 5000 releaseMilliseconds 4000}]

proc receive {event} {
    switch -- [dict get $event type] {
        result {
            set reply [::tclllama::execution::native::unpack [dict get $event data]]
            puts [dict get $reply result output]
        }
        terminal {set ::outcome [dict get $event outcome]}
        released {set ::done 1}
    }
}
foreach id {1 2} {
    set done 0
    set data [::tclllama::execution::native::pack \
        {operation generate text {The capital of France is} maxTokens 8}]
    set reply [$executor submit \
        [dict create id $id kind $kind data $data runTimeout 10000] receive]
    if {[dict get $reply state] ni {accepted queued}} {
        error "resident submission rejected: $reply"
    }
    while {!$done && [dict get [$executor info] state] ne "escalated"} {
        after 5
        update
    }
    if {!$done || $outcome ne "ok"} {
        error "resident job failed: [$executor status $id]"
    }
    puts [dict get [$executor ownerControl text status] object]
}
$executor close drain [expr {[::tclllama::execution::now] + 5000}]
while {[dict get [$executor info] state] eq "closing"} {
    after 5
    update
}
if {[dict get [$executor info] state] eq "closed"} {
    $executor destroy
}
```

### Resource budgets and admission

Thread accepts an optional `resourcePolicy` dict. Supply a profile for each
resident owner with `privateBytes`, `contextBytes`, `kvBytes`, `scratchBytes`,
`acquireBytes`, and `threads`. Independent models and replicas always pay
their own private-object and work charges. The verified weight-file byte
size is charged as `mappedBytes` or `readBytes`. Mapped replicas can opt
in to sharing that charge with `shareMapped 1`. In that case the identity,
mapped CPU recipe and original file stamp must match. Cold load checks the
stamp again. A catalog recipe with no usable startup stamp is charged
individually even if `shareMapped` was requested. Copies on different inodes
and read replicas pay full weight charges. Keep the files immutable for the owner's lifetime.

Set `limits` to a dict containing `memoryBytes`, `threads`, `residents`
and `acquisitions`. Memory is the sum of weight, private-object, work,
acquisition and `marginBytes` charges. A cold request reserves a resident
and acquisition slot plus work before dispatch. A matching active lease
can return the acquisition slot and peak charge once the model is ready.
A job receipt returns work, KV, scratch and thread charges. Model charges
persist through idle use and pending unload. A cold failure returns the
reservation after confirmed rollback. Configure the margin for runtime,
allocator arenas and other costs outside the ledger. The accounting
covers the configured CPU residents within one executor. Include other
executors, disposable work and process overhead in host provisioning.
Estimated quotas do not enforce operating-system memory or CPU limits.
Freeing weights may leave allocator memory and file pages resident.

One supervisor serializes reservations against the existing FIFO.
`accepted` means that the owner and costs are reserved. `queued` uses
the existing count and byte limits, with the earlier of the request's
queue deadline and the policy's `waitMilliseconds` from submission
(default 5000). The head may wait for an owner, budget, a confirmed
unload or an observed-memory gate. Costs that cannot fit even in an empty
ledger fail with `rejected` and code `budget`. A full queue can return
`budget` or `pressure` when one of those conditions caused the wait,
or the usual `queueFull`. Queued jobs can be cancelled normally. A policy
does not change the capability assigned to an owner or transparently
redirect work between replicas.

Optional limits `pssBytes` and `observedPrivateBytes` default to
`unlimited`. An enabled gate waits for an initial sample, then blocks
new resident reservations above its limit. Supply fresh observations
using `$executor observeResources` with a dict of `rssBytes`,
`pssBytes` and `privateBytes`. RSS is diagnostic. The last supplied
sample is used until replaced. The host defines sampling cadence and
scope. Pressure from observations gates new work and lets existing
leases run to completion.

### Lifetime and eviction

Set `ttl` to integer milliseconds or `forever` (default). A trusted
owner profile may override it. The timer begins when the supervisor
confirms the most recent lease return using its monotonic clock.
A local cancellation that never took a lease preserves the previous
deadline. A successful job's `residentTtl`, when supplied, replaces the object's
effective idle lifetime at release. A job without an override uses the current
object lifetime, or the profile default on the first load. Active, acquiring
and reserved owners have no running expiry.
`ttl 0` makes a resident eligible on the same scheduling turn after
lease release. At the exact deadline an idle owner expires before a
new reservation can reuse it. Expired residents unload in the timer
turn. Status queries have no scheduling side effects.

If the head needs more budget, the supervisor chooses the shortest
sufficient prefix of idle candidates ordered by oldest confirmed
lease return, then by owner name in ASCII order. It considers pending
unloads first and waits for their proof. The selected owner for a warm
request is preserved. Owners with live work, acquisition, pending
unload or uncertainty are ineligible. A head that cannot safely fit waits
until its queue deadline or cancellation. Later requests do not bypass it.
With the policy enabled, `unloadMilliseconds` (default 5000) supplies the
automatic unload watchdog and the default watchdog for manual unload.
A valid receipt matches epoch, owner, generation, object and unload
serial, with post-free counters and no lease. Uncertain work, loss of a
charged owner or unconfirmed unload retains charges and escalates to the
X1 host supervisor. Normal close clears the ledger when the adapter
confirms release and collection of all owners.

`$executor resources` returns estimates, limits, current and peak charges,
owner reservations and generations, lease and idle metadata, pending
receipts, counters, and copied adapter status. Estimated categories stay
separate from the last observed memory sample. No native addresses or
handles are returned.

For example, replace the executor construction in the Tcl example above
with the following configuration. The numbers are illustrative and
should be measured for the selected model and CPU build.

```tcl
set profile {privateBytes 67108864 contextBytes 16777216 kvBytes 16777216
    scratchBytes 33554432 acquireBytes 33554432 threads 1}
set limits {memoryBytes 536870912 marginBytes 33554432 threads 1
    residents 1 acquisitions 1}
set policy [dict create limits $limits profiles [dict create text $profile] ttl 30000]
set executor [::tclllama::execution::thread::create \
    [dict create text [::tclllama::resident::ownerSpec $artifact]] \
    [dict create resourcePolicy $policy queueCount 4 releaseMilliseconds 4000]]
puts [$executor resources]
```

Adapter authors can supply `resourcePolicy` directly to the common
supervisor with `ownerControls 1` and `monitorOwners 1`. Each policy
profile then supplies its canonical `identity` and, for mapped files,
an optional trusted `mapping` equivalence key. The adapter supplies
`ownerControl owner status`, `ownerControl owner unload token` and
`ownerControl owner reconcile`. Reconcile returns zero or empty while
waiting, or a dict with `token` and the settled `snapshot`. It returns an
error on unsafe cleanup or returns the matching token with empty settlement
metadata. Its status supplies the adapter owner generation, distinct from the
supervisor's per-slot restart count. See `tests/resident_policy.test` for an adapter
driven by a controlled clock. The policy and common supervisor load
independently of Thread.
