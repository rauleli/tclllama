# Loopback application adapter

`tclllama::application 0.1.0` combines the public
[HTTP transport](HTTP_TRANSPORT.md) and [JSON codec](JSON_CODEC.md) packages.
It runs in the calling Tcl 8.6 interpreter. Install through TEA or
`Makefile.local`, or place the generated package index and the HTTP, JSON
and application scripts together on `auto_path`.

```tcl
package require tclllama::application 0.1.0

proc echoJson {request} {
    return [list json 200 [dict get $request data]]
}

set app [::tclllama::application::create {limits {values 256}}]
::tclllama::application::route $app POST /echo echoJson {
    body json
    schema {fields {text {type string required 1}}}
    limits {requestBytes 2048}
}
set port [::tclllama::application::start $app]
# Service the owning Tcl event loop while accepting requests.
```

## Instance and routes

- `create ?options?` allocates an interpreter-local identity. Options are
  unique name/value pairs. `http` accepts the transport options, with
  `eventCmd` reserved for the adapter. `methods` selects the implemented
  subset of GET, HEAD, POST, PUT, DELETE, OPTIONS, TRACE and PATCH. The default
  includes all eight. `limits` overrides the application defaults.
  `executionSlots` bounds execution correlations across active and retired
  HTTP requests. It defaults to 16 and accepts integers from 1 through 4096.
- `route app method target handler ?options?` registers a method and target
  before start. Exact targets follow the restricted origin form. Register
  `/api/blobs/{digest}` to match the transport's canonical blob targets.
  The request passed to the handler retains the actual target.
  Repeated registrations are errors. Method and target matching are
  case-sensitive. Register HEAD and OPTIONS explicitly. Unknown resources get
  404, registered resources with an unregistered implemented method get 405
  with a sorted `Allow` field, and unimplemented methods get 501.
- `start app` freezes registration and opens one listener. It returns the
  actual port. An instance can start once. The listener binds to IPv4 loopback
  and admits one active request per connection, with Content-Length or chunked
  ingress. Valid requests can reuse the same HTTP/1.1 socket in arrival order.
  Use `http {maxRequests 1}` to select the single-request compatibility profile.
- `info app` reports `configured`, `running` or `stopped`, the route count,
  active stream count, retained record octets, scheduled application timers,
  global limits, metrics, execution correlations and the separate transport snapshot. The application
  state `stopped` records stop intent. Use the transport snapshot to check
  `occupied`, physical release and transport timers.
- `stop app` stops admission and asks HTTP to retire active connections. It
  returns the number of socket slots still occupied. Service the event loop
  until socket occupancy and the `executions` dict are empty. Then
  `destroy app` forgets the listener and removes the instance. Stopping is
  repeatable. A new instance has a fresh identity.

Prefixes supplied by the application owner are trusted Tcl lists. The adapter
appends arguments as list elements. Request values remain data. Invoke the
adapter from its owning interpreter. Handler, validator, producer and cleanup
callbacks can inspect the instance. They must return without blocking, mutating
its configuration or entering nested event loops.

## Request body and schema

Route options are `body`, `schema`, `validateCmd` and `limits`. Each handler
receives one dictionary containing `id`, `method`, `target`, `version`,
`headers`, `length`, `mode` and `data`. Headers are ordered pairs. The
transport completes framing before route selection and supplies the same body
octets and decoded length for either delimiter. Only the initial headers reach
the adapter. A route's byte limit applies to the decoded body.

| Body mode | Policy | Handler data |
| --- | --- | --- |
| `none` (default) | The body length must be zero | Empty value |
| `json` | One `application/json` field, optionally with `charset=utf-8` | Typed JSON root |
| `binary` | One `application/octet-stream` field | Original ByteArray |
| `blob` | One `application/octet-stream` or `application/json` field, on the blob template only | Original ByteArray |

Media types and the optional quoted or unquoted UTF-8 charset are
case-insensitive. Repeated Content-Type fields in a JSON or binary route give
400. Missing or unsupported media gives 415. The adapter checks the selected
route's byte quota before any decode. The codec checks strict UTF-8 and JSON
syntax, duplicate keys, depth and value count.

The JSON schema is a list of `root`, `fields` and `unknown` options. The
default root is `object`. Other roots can name any JSON tag. An object accepts
only declared keys by default (`unknown reject`). Use `unknown allow` to
preserve additional keys. Each member of `fields` maps a decoded name to
declaration options.

- `type` requires the exact JSON tag. `required 1` rejects absence.
  `nullable 1` permits a present null in addition to the named tag. Both
  flags default to 0. `type null` requires null when present.
- On number fields, `number int64` or `number double` selects the codec's
  checked conversion. `min` and `max` are inclusive endpoints in that
  mode. Double ranges compare rounded binary64 values. The request retains
  its typed node and original lexeme.
- `validateCmd` optionally receives the prepared request before the handler.
  Return normally to accept. Use `reject invalidRequest` or another controlled
  code to reject domain data. Use this boundary for nested structures or
  cross-field rules. The declarative validator covers the root and direct
  object fields.

A server using the incremental blob route admits its fixed X1 response
bridge after H2 validates the head. The buffered handler covers ordinary
routes. The framing receipt closes the binary source, while terminal
delivery and X1 release continue to use independent receipts. A route
may set `responseMs` to replace the default precommit deadline and,
for a streaming response, the duration once the first record commits.

| Application limit | Default | Scope |
| --- | ---: | --- |
| `requestBytes` | 8192 | Request body octets |
| `responseBytes` | 8192 | Fixed representation octets |
| `recordBytes` | 8192 | One serialized NDJSON value and its LF |
| `values` | 512 | JSON values per input document, fixed result or record |
| `depth` | 16 | JSON nesting per input document, fixed result or record |

Route overrides only tighten these values. The optional `requestValues`
route option further tightens the input value count independently of result
and record counts. Its default is the effective route `values` limit.
Global size ceilings are 16 MiB
per size option, 250000 values and 128 levels. The transport body ceiling is the
minimum of its explicit `body` option and the global request cap. Fixed
responses also respect the transport's `responseBody` cap. The codec's other
default quotas apply. The transport must allow at least 256 response head
octets, two response fields and 64 fixed body octets for controlled errors.
The error envelope has its own small fixed serialization budget.

The defaults target small documents in a synchronous event loop. Set smaller
route-specific quotas when practical. An initial chat route can use 4096
octets and 256 values, and a tool-argument route can use 2048 octets and 128
values, subject to measurement for its actual corpus. Large embedding arrays
can monopolize the interpreter even when they fit byte quotas. Treat the value
budget and the cost of actual field validation and encoding as separate inputs
to latency qualification. The adapter records count, last, maximum and total
microseconds for `decode`, schema/validator `validate`, handler `handle`,
X1-to-JSON `project` and codec `encode`. The handler includes its own
domain validation. Failed invocations contribute to elapsed stage counters. They provide no deadline or scheduling guarantee.

## Responses and producer lifecycle

Handlers return a Tcl list in one of these forms.

| Descriptor | Content |
| --- | --- |
| `{json status node}` | A typed JSON node serialized to UTF-8 |
| `{binary status bytes}` | ByteArray or octet-valued Tcl string |
| `{empty status}` | An empty response |
| `{stream status next cleanup terminalError}` | An NDJSON producer |
| `{execution status executor request}` | An X1 job consumed as binary-envelope NDJSON |
| `{executionJson status executor request mode projectCmd}` | An X1 job projected by a trusted callback to fixed JSON or NDJSON |

Use a final status in 200 through 599. Use `empty` for 204, 205 and 304.
HEAD may return a fixed hypothetical representation to calculate its length.
A HEAD request cannot start a stream.

For a valid stream descriptor, the adapter owns its two nonempty trusted
prefixes (up to 4096 Tcl representation bytes each). `next` takes no added
arguments and returns `{record node}` or `{finish}`. An error completion or
invalid descriptor fails production. The producer should generate one node
per pull and keep its own resources bounded. An uncommitted producer can
return `wait` to defer the next pull by 10 ms under the existing HTTP response
deadline, or return `{json status node}` to send one fixed representation.
The adapter serializes a complete
record before offering any of its bytes. An LF ends each record. Larger records
span HTTP chunks of at most the transport chunk limit. Chunk boundaries and
TCP segment boundaries carry no record semantics.

The first accepted send or finish commits the head. The adapter retains at
most one serialized record per live stream and an offset into it. An accepted
fragment advances the offset once. On `blocked`, the adapter retains the
same offer, including a pending finish, until the one-shot `onCredit`
notification allows another attempt. `closed` revokes the offer. An accepted
fragment schedules a later event turn.
`blockedSend`, `blockedFinish` and `peakRecordBytes` in `info` are separate
from transport buffering and operating-system memory.

`cleanup reason` receives one delivery retirement observation for a producer
owned by the adapter. It must discard producer data and cancel its work.
The adapter first cancels its own timer, drops pending bytes and revokes that
stream's request generation. The `connection` identity is diagnostic and
cannot control a producer. Before dispatching any buffered successor, the
transport emits `ended` and the application removes the producer receipt,
cancels its timer and calls cleanup. An `ended` reason of `complete` means transport
completion, including a delivered terminal error record. Physical socket
release is tracked only by HTTP. With the private Linux socket module, a
permanently blocked peer with pending Tcl output keeps its slot through the
retired drain window, then HTTP attempts an abortive close. Check transport
occupancy after stopping and before destroying the application.

## X1 execution streams

Return `[list execution 200 $executor $job]` from a trusted route. The
caller owns the X1 supervisor command in the application's interpreter
and allocates monotonically increasing job IDs within its epoch. For
example, a route that selects a configured copy owner can pass
`[dict create id $jobId kind copy data $bytes]`. The bridge stages HTTP
before calling `submit` once. An invalid descriptor or insufficient route
quota produces a controlled 500. A full bridge or rejected X1 admission
produces a fixed 503 with `{"error":"unavailable"}`.

X1 gets at most one initial delta event. The application caps the default
at one, honors an explicit zero or one, and uses the request's byte window
or the executor's default. Set route `recordBytes` to at least 512 plus twice
the larger of the configured X1 result size and the effective delta size.
The delta size is the lesser of its X1 limit and byte window, or zero when
the data event window is zero. The route also needs at least eight values
and depth two. For example, with X1's default result limit of 16,384 bytes,
set the application and route limits to allow at least 33,280 record bytes.

The response uses `application/x-ndjson`. Each X1 `delta`, `result` and
`terminal` that reaches the stream corresponds to exactly one record, in
X1 order. Records carry `type`, `epoch`, `id` (the X1 job), and `seq`.
Data records use `dataHex` for the exact binary bytes, including empty
results. A terminal record carries `outcome` and `lastCommitted`. Advisory
and release ordinals stay off the wire, so record sequences can have gaps.
Once execution is admitted, its terminal outcome is part of this stream
protocol, even if it was the first event selected for delivery. The last
record precedes the HTTP terminating chunk. The client's delivery can
still end before the terminal if the peer disconnects or fails to drain.

For `executionJson`, `mode` is `stream` or `fixed`. The trusted
`projectCmd event resultBytes` returns `{status node}`. It receives deltas
with an empty `resultBytes`, and the terminal with the single buffered X1
result or an empty value. Advisories and release stay internal. A stream
delivers each projected delta and its terminal in order. A failed
projection's returned status applies before commitment. After commitment a
terminal with a non-200 status contributes its node as the final NDJSON record.
The fixed mode grants zero delta credit and leaves the response uncommitted
under the HTTP response deadline. It encodes only the projected terminal
under the fixed response quota. A fixed projector may return a status
with an absent node to deliver an empty body. On a HEAD route, the transport emits the
projected status and representation headers and suppresses the body. The application still owns the
correlation after a terminal until delivery ends and X1 confirms release.

At most one delta can hold the data credit. A result and terminal can wait
in separate event slots, and the delivery adapter serializes one record at
a time. HTTP accepts at most one framed write at a time with zero prior
pending Tcl output. The X1 ACK names the original delta sequence and costs
exactly its payload octets and one event. After every fragment of that
record is accepted, a one-shot HTTP notification confirms zero pending Tcl
output before granting that ACK. When X1 has already reported terminal or
release, no grant is needed. These are local observations. The kernel and
peer can still have buffered bytes.

The `info app` field `executions` is keyed by HTTP request ID, with
`listener`, `connection`, X1 `id` and `epoch`, last observed `seq`,
`terminal` outcome, `delivery` (active or detached), and the `released`
receipt flag. The bridge discards the correlation once delivery has ended
and X1 has confirmed release. On `ended`, the application drops producer
state and requests cancellation of a job without a terminal in the same
epoch. On a prepared response deadline it does this at the transport's
503 rejection, before the failure reply drains. The bridge never transfers
authority to a reused HTTP or executor generation.

Producer retirement, X1 work release, X2 lease retirement, resident model
unload and physical socket release have independent ownership. X1 and X2
still own their cleanup when a peer vanishes or the listener stops. A
lost X1 reservation stays charged until proof or collection of its
containing process. The caller can admit explicitly selected work to a new
executor within the remaining bridge capacity. Lost jobs are not replayed.

## Error policy

`reject code` signals a typed application failure from a validator or handler.
The permitted codes are `invalidRequest` (400), `unsupportedMedia` (415),
`quotaExceeded` (413) and `internal` (500). Other generic routing codes are
`notFound`, `methodNotAllowed` and `notImplemented`. H1A handles malformed HTTP
framing and its own rejections directly. Application errors before commitment
use a complete fixed response with a JSON object such as
`{"error":"invalidRequest"}`. The adapter omits request values and callback
diagnostics from these responses.

After commitment the status is fixed. Set `terminalError` to 1 when the
consumer understands the generic terminal object `{"error":"internal"}`.
The adapter offers this record once at a complete record boundary and finishes
after acceptance. If the record cannot be encoded within the route quota,
the stream disallows it, a partial record prevents appending it, or delivery
fails, the adapter follows the transport abort policy. An abort has no
successful terminating chunk supplied by the adapter.

HTTP and JSON are the adapter's package dependencies. X1 is injected per
execution stream. JSON processing remains synchronous, including for large
documents. See `tests/application.test` and `tests/execution_http.test`.
