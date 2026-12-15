# HTTP/1.1 transport

The Tcl-Llama distribution includes the optional Tcl 8.6 package
`tclllama::http 0.1.0`. It uses only Tcl core. The installed
`pkgIndex.tcl`, `http_transport.tcl`, `http_wire.tcl` and `http_chunked.tcl` can be placed
together in a directory on `auto_path`. From a source checkout, source
`library/http_transport.tcl` or run `tclsh tests/http_transport.test`.

## Example

```tcl
package require tclllama::http 0.1.0

proc echoRequest {request} {
    set listener [dict get $request listener]
    set id [dict get $request id]
    if {[dict get $request target] ne "/echo"} {
        ::tclllama::http::respond $listener $id 404 {} {}
    } elseif {[dict get $request method] ni {POST HEAD}} {
        ::tclllama::http::respond $listener $id 405 {Allow {POST, HEAD}} {}
    } else {
        ::tclllama::http::respond $listener $id 200 \
            {Content-Type application/octet-stream} [dict get $request body]
    }
}

set listener [::tclllama::http::listen echoRequest {port 0}]
puts [dict get [::tclllama::http::info $listener] port]
# Keep the owning interpreter's event loop running while serving.
```

## Listener and request API

- `listen handlerCmd ?options?` starts a listener bound to IPv4 loopback
  and returns its interpreter-local identity. Port 0 selects an ephemeral port.
- `info listener` reports `address`, the actual `port`, effective `limits`,
  `state`, `occupied` and per-connection `connections`. States are
  `listening`, `stopping` and `stopped`. Counters `accepted`, `requests` and
  `completed` count admitted sockets, requests dispatched to the handler, and
  final responses drained from Tcl, including transport rejections.
- `stop listener` closes admission and immediately retires active producers.
  It returns the number of connection slots still occupied. Repeated calls are
  permitted. `forget listener` removes a stopped listener once that count is
  zero. A stopped listener can coexist with a new listener.
- The transport calls `{*}handlerCmd request` once per validated request.
  The dictionary contains `listener`, `connection`, `id`, `method`, `target`,
  `version`, `headers`, `length` and `body`. Header occurrences retain their
  original names, order and trimmed values after removing connection options
  and nominated fields.
  The body is a ByteArray and `length` is its decoded octet count for either
  delimiter. The original framing header stays in `headers`. Trailer fields
  are discarded. Values may be retained by the handler under Tcl's
  normal value ownership rules. The transport does not evaluate any of them.
- Use public calls only from the owning interpreter. The listener owns
  admission. The opaque physical `connection` identity remains stable from
  `accepted` through `released` and keys the `info connections` dictionary.
  Each request receives a fresh opaque `id`, which is also its generation
  for response, producer and credit operations. Pair it with `listener`.
  The connection identity and earlier request identities have no response
  authority. Timers also carry one-shot receipts to invalidate replaced
  schedules within a generation.
- Callback prefixes must be trusted Tcl lists. Callbacks may call the public
  API synchronously, including `stop` and `info`. Return promptly without
  running a nested event loop or operating directly on transport channels.

## HTTP profile

HTTP/1.1 connections are persistent by default. Set `maxRequests 1` for
the one-request compatibility profile. The request-target must be `/` or
slash-separated nonempty segments of ASCII letters, digits, underscore and
hyphen. The blob resource also accepts `/api/blobs/sha256:` followed by
exactly 64 lowercase hexadecimal digits. Query strings, percent escapes,
fragments, dot segments, trailing slash on non-root paths and other
characters are outside this profile. Absolute-,
authority- and asterisk-form targets and protocol upgrades are unsupported.

The transport combines repeated `Connection` fields into a case-insensitive
list of HTTP tokens. It ignores empty comma elements within the head budget and
rejects malformed tokens with 400. `close` takes precedence over all other
options. The transport rejects nominations of Host, Expect, Trailer,
Transfer-Encoding, Connection and any Content-* field. Other tokens may
nominate fields for removal from the handler's header list and bar those
names in trailers. Extra options do not extend limits or change framing.
The transport sends `Connection: close` when closure is known at commitment.
An I/O failure, administrative stop or FIN observed after commitment can also
end the connection.

One `Host` field is mandatory. Authority is `localhost` or `127.0.0.1`,
optionally with the exact listener port in canonical decimal. A method token
is case-sensitive. GET, HEAD, POST, PUT, DELETE, OPTIONS, TRACE and PATCH
can reach the application after validation. CONNECT cannot use the supported
target form. Other valid tokens return 501. The handler owns method policy
and routing, including 405 with `Allow` for a known resource and 404 when
appropriate.

Headers require CRLF and a terminating empty line. Input field names use the
HTTP token grammar. Values admit ASCII space, horizontal tab and visible ASCII.
Obsolete folding, invalid controls and malformed line endings are rejected.
The supported delimiters are one decimal Content-Length or a single
case-insensitive `Transfer-Encoding: chunked` field.
With neither Content-Length nor Transfer-Encoding, body length is zero.
Duplicate Content-Length, including identical values, and the combination of
Content-Length with Transfer-Encoding are rejected with 400. An otherwise
valid list of bare coding tokens with an unsupported coding followed by one
final chunked gets 501. Other transfer framing, including repeated fields,
repeated chunked, a non-final chunked, empty elements and coding parameters,
gets 400. Any Expect field gets 417 on an otherwise
valid framing path. Other ingress statuses include 408 for a reception
deadline, 413 for a body limit, 414 for a request-line limit, 431 for header
limits and 505 for a syntactically valid unsupported HTTP version.

### Chunked ingress

Each nonterminal chunk starts with one or more uppercase or lowercase ASCII
hexadecimal digits, optional extensions and CRLF. Exactly that many binary
octets follow, then CRLF. One or more zero digits mark the terminal chunk.
Its CRLF starts the trailer section, which ends with an empty CRLF line.
The transport enforces chunk and remaining body quotas while reading the digits.
It bounds each size and extension line and counts nonterminal chunks.

Extensions use the RFC 9112 token or quoted-string syntax, with SP or HTAB
around semicolons and equals signs as specified there. Quoted strings accept
quoted pairs and obs-text. The same grammar applies on the terminal chunk.
All valid extensions are ignored, including repeated or unknown names.
Malformed extensions or delimiters and premature EOF get 400. Chunk size,
count, size-line or total framing quota failures get 413.

Trailers use a token field name followed immediately by a colon, an optional
ASCII field value (HTAB, space or visible ASCII) and CRLF. Folding is invalid.
Each occurrence consumes its own line and field allowance, including repeated
names. The blank terminator consumes two trailer octets and no field slot.
The forbidden fields are `accept`, `accept-charset`, `accept-encoding`,
`accept-language`, `age`, `authorization`, `cache-control`, `connection`,
`cookie`, `date`, `etag`, `expect`, `expires`, `forwarded`, `host`,
`keep-alive`, `last-modified`, `location`, `max-forwards`, `origin`, `pragma`,
`proxy-authenticate`, `proxy-authorization`, `proxy-connection`, `range`,
`referer`, `retry-after`, `set-cookie`, `te`, `trailer`, `transfer-encoding`,
`upgrade`, `user-agent`, `vary`, `via`, `www-authenticate`, any `content-*`
or `if-*` field and names nominated by the initial Connection fields.
Comparisons are case-insensitive. Forbidden or malformed fields get 400.
Trailer line, field or octet quota failures get 431 unless the total framing
quota has already been exceeded. The initial Trailer field is advisory.
Trailer fields cannot affect decisions made from the initial head.

The private decoder starts in `size` with a caller-owned empty body. It accepts
binary fragments and EOF and returns the consumed octet count for each fragment.
It tracks `size`, `extension`, `sizeLF`, `data`, `dataCR`, `dataLF`,
`terminal`, `trailers`, `trailerLF`, `complete` and `error`. A cursor
advances directly through each fragment. Lengths and a single partial line
survive between reads. Body octets go to a separate accumulator. On completion,
the caller still owns any suffix beginning at the consumed offset. The
persistent listener can retain that suffix as raw input for a successor.
On error the decoder clears partial data and the listener sends the selected
rejection. Incomplete input and errors never reach the handler.

Ingress framing is parsed incrementally. The handler receives one complete
body. Body streaming to consumers is outside this profile.

### Ordered reuse and input pressure

The transport admits one request generation at a time on each channel. It
retains the raw bytes following an exact Content-Length, chunked or zero-body
boundary. It can also read raw input while a fixed or incremental response is
being produced or drained. It parses no successor until the first request has
ended and its observer has returned. Connections proceed independently.

Retained lookahead is limited to `readAhead` octets per connection. When it
fills, the transport removes read interest and resumes it when the successor
is admitted on a deferred turn. Tcl and the kernel may hold additional input
while reads are paused. FIN or RST behind retained data may only become
observable after reads resume, or through a write failure or applicable
deadline. At a closing request, further input is discarded in bounded reads.
No admission occurs after a framing error, incomplete stream, write or drain
failure, a closure request, an exhausted request budget or administrative
stop. Stop immediately cancels active production and discards lookahead.
The final budgeted request can still receive its response.

The compatibility profile sends `Connection: close`. It rejects surplus
received with the complete message before dispatch and may terminate active
production on subsequent input or read EOF. Already accepted output can
drain. The persistent profile keeps the response to a complete request
eligible for delivery after peer FIN. It then processes complete buffered
successors in order within its limits. A truncated head or body yields at
most one error response and is never dispatched. FIN between requests
retires the connection without creating a request. RST or read/write errors
end delivery and prevent reuse. A client must apply its own retry policy to
unanswered requests, accounting for method idempotency and possible execution.

## Responses and credit

- `respond listener id status headers body` stages and immediately submits one
  fixed response. It returns `accepted` or `closed`. A valid fixed response may
  replace a staged stream. Use a three-digit final status from 200 through 599.
  For HEAD, supply the hypothetical representation to compute Content-Length.
  Statuses 204 and 304 omit framing fields. Status 205 has Content-Length zero.
  Statuses 204, 205 and 304 require an empty body argument.
- `beginStream listener id status headers` stages a chunked head and returns
  `accepted` or `closed`. The first accepted `send` or `finish` commits the
  head exactly once. HEAD and statuses 204, 205 and 304 cannot stream.
- Headers use a flat name/value list. Field names are tokens, and values
  contain printable ASCII. Duplicate names and caller-supplied Date,
  Connection, Content-Length, Transfer-Encoding, Trailer or Upgrade are
  errors. The transport sets Date and owns the framing fields.
- `send listener id bytes` offers a nonempty chunk. `finish listener id`
  offers the terminal chunk. Both yield `accepted`, `blocked` or `closed`.
  `accepted` means the local output layer accepted the frame. `blocked`
  means the producer still owns the data and must retry. The transport keeps
  no copy of a declined offer. A blocked finish may be retried. Acceptance of
  finish invalidates all future output, including another finish.
- `onCredit listener id creditCmd` registers one trusted callback and returns
  `accepted` or `closed`. A second outstanding registration is an error.
  The deferred callback receives `listener id` once, with the registration
  removed first. It may retry the offer and register again after a block.
  Credit is an observation rather than a reservation. The transport rechecks
  the request generation, timer receipt and pending bytes before calling the
  prefix. Request end revokes any registration and cancels the queued notice.
  Later closure can still make a subsequent offer return `closed`.
- `abort listener id` applies the same failure policy as a handler or credit
  callback error. Before commitment it attempts one empty 500 response.
  After commitment it retires the connection without writing a second status
  or creating a terminal chunk. Once finish has already been accepted, its
  bytes can no longer be withdrawn. An abort during final drain retires the
  socket and prevents a successor.

A fixed response or an accepted terminal chunk enters final drain. Reuse
requires a complete, self-delimited response and zero pending Tcl output.
At that point `ended` revokes the old generation before a successor can
start. An observer may stop the listener in this interval. Local acceptance
means Tcl accepted a frame, and drain means Tcl reports no pending output.
Neither proves receipt or processing by the client. TCP bytes remain ordered
on the same socket, including bytes already queued in the kernel.

The X1 consumer in [APPLICATION.md](APPLICATION.md#x1-execution-streams)
uses `onCredit` after the last fragment of each delta record to observe
local drain. It reconciles the execution epoch, ordinal and payload cost
above the HTTP boundary. Ending a request revokes delivery and cancels
its credit prefix. Work, leases and the socket have separate release proofs.

Pass ByteArrays or Tcl strings consisting of octet-valued characters. Encode
text explicitly with `encoding convertto`. Lengths count octets on the wire.
Chunk boundaries carry no application-level meaning. Oversized or non-octet
payloads and invalid response metadata raise Tcl errors. A failed socket write
closes the delivery contract and may have emitted a partial frame.

## Limits, timers and release

| Option | Default | Meaning |
| --- | ---: | --- |
| `port` | 0 | IPv4 loopback port |
| `peers` | 16 | Admitted socket slots, including pending releases |
| `read` | 2048 | Buffered-route read size and Tcl channel buffer size |
| `readAhead` | 8192 | Raw retained surplus in the persistent profile, 1 through 1048576 octets |
| `maxRequests` | 100 | Maximum handler admissions per connection, 1 through 1073741824 |
| `idleMs` | 5000 | Maximum wait between requests when no successor input is staged |
| `header`, `line`, `fields` | 4096, 1024, 24 | Head bytes including final separator, per-line bytes excluding CRLF, field count |
| `body` | 8192 | Maximum decoded request body octets |
| `requestChunk`, `chunkCount` | 8192, 1024 | Per-chunk data octets and maximum nonterminal chunks |
| `chunkLine`, `chunkFraming` | 1024, 32768 | Size line with extensions excluding CRLF, and all chunked framing octets |
| `trailerLine`, `trailerFields`, `trailerBytes` | 1024, 16, 4096 | Line excluding CRLF, field occurrences and total trailer octets including CRLFs |
| `responseHeader`, `responseFields` | 2048, 16 | Response head bytes including framing and separator, application field count |
| `responseBody`, `chunk`, `output` | 8192, 4096, 12288 | Fixed body, chunk payload and single submitted frame bytes |
| `headMs`, `bodyMs` | 900, 900 | Head and body phase deadlines |
| `responseMs`, `streamMs` | 5000, 12000 | Time from dispatch to commitment, then absolute streaming duration |
| `stallMs`, `drainMs`, `lingerMs` | 1000, 1000, 180 | Pending write without observed progress, final response drain and separate retired drain window, final read-side linger |
| `eventCmd` | empty | Optional trusted observability callback |
| `blobIngress` | empty | Trusted incremental ingress profile for blob POST |

Size and timer settings use canonical decimal integers. The listener validates
options before opening a socket. Bounds include 4096 connection slots, 16–65536
bytes per read, at most 1 MiB of request head, at most 16 MiB of request body
and 16 MiB per output frame. The response head budget is at least 128 bytes.
The chunk budget is at most 16 MiB and cannot override the body budget.
The chunk count and trailer fields and octets are each capped at 65536,
framing at 1 MiB and both line bounds at 8192 octets. A zero chunk size or
count budget permits only a terminal chunk. A zero trailer field budget
permits the empty trailer section. Total framing counts each size line,
extension, delimiter, terminal line and trailer including the final CRLF.
For canonical blob POST, a configured `blobIngress` profile supplies
`bytes` (maximum 64 MiB), `bodyMs`, `idleMs`, `responseMs` and a trusted
`openCmd`. Every other route uses ordinary body buffering and quotas.
The prefix takes the validated head with transport identities and the
profile. It returns a sink command prefix or writes a fixed error. Sinks
accept `offer bytes complete`, `credit` and `close`. Offers are bounded
to 8192 decoded octets per read. With an outstanding offer, H2 removes
read interest and probes for credit every 2 ms. Completion means the
full framing boundary passed validation. A completed upload enters the
response phase without calling the buffered handler, and persistent
connections still keep their bounded successor lookahead. On rejection
or retirement, H2 cancels ingress timers and closes the sink.
An ingress rejection can occur before the owner has closed its stage.

The output budget must include the maximum response head plus room for either
the maximum fixed body or a maximum chunk plus its framing. Head validation
reserves space for `Connection: close` even when the field can be omitted. Use Tcl `after`
relative millisecond timers, with the running Tcl notifier's clock and scheduling
semantics. Deadlines are serviced only as the event loop runs. Long callbacks
can delay timeouts, writes and credit. A response deadline returns 503 before
commitment. A stream or stalled-write timeout ends production.
The initial head deadline starts at socket admission. A later head deadline
starts with the first admitted byte, including an already retained suffix at
turnover. Otherwise the idle deadline applies. Head and body deadlines are
absolute within their respective phases. The body deadline starts when the
complete head is validated. Partial reads do not renew either deadline.
Ingress expiration returns 408. Idle expiry retires the channel silently.

The transport retains at most one bounded ingress head or a bounded body plus
parsed metadata, or a bounded staged response head and bounded raw lookahead.
Chunked ingress also retains
at most one extension or trailer line, capped by the relevant line limit. Size
digits and delimiter progress are counters or states. Temporary reads, parsing
copies and framed writes also use memory within the stated byte budgets, subject
to Tcl object overhead and representation. Each admitted write requires an
empty observable Tcl output queue. The kernel TCP send queue is a separate
resource. A producer's blocked payload or retained request, the kernel queue
and the process's allocator/RSS/PSS are different measurements. The configured
byte limits do not measure or bound the whole process.

The observer receives `listener event id detail`. Request-scoped events use
the request generation. These include `dispatched` (method and target),
`rejected` (status), `backpressure` (pending Tcl output), and `ended`
(reason, peak pending output, declined offers, pending output, connection
identity). `ended` revokes ownership once and drives producer cleanup,
including on successful persistent responses. An idle connection has
no producer to retire.

Physical events use the connection identity. `accepted` and `released`
report occupied slots. `retired` reports pending output and the reason for
permanently ending admission on the socket. A physical retirement can
follow `ended` or occur while idle. `drainExpired` reports pending Tcl
output at the retirement deadline, and `unconfirmed` reports a failed close
confirmation. `refused` uses ID 0 and a rejection reason. Observer errors
are contained. Code consuming older diagnostics should use the connection
identity in `ended` to correlate request and physical events.

`info connections` provides phase, current request ID when active, dispatched
request count, retained raw `ahead` bytes, `readPaused`, `readEof`, Tcl
input/output counts, buffer accounting, observed peaks and timer count.
While a chunked decoder is active, `ingress` reports its `chunkState`, decoded
body octets, retained partial line octets and cumulative framing octets.
Counters exclude allocator overhead and memory held by callbacks.

A retired connection with pending Tcl output keeps its slot during a single
`drainMs` window. If it drains, the transport closes the channel
synchronously. A fully drained response can close the write half and briefly
consume input before full close. In these graceful paths the kernel can keep
TCP state or queued data after releasing the process descriptor.

With the private socket module on Linux IPv4, retirement of a permanently
blocked peer ends at the `drainMs` deadline, plus notifier and observer
scheduling time. The deadline emits `drainExpired`, then disconnects that
peer's TCP socket and lets Tcl discard pending output and close its
descriptor. Only confirmation that the original descriptor and Tcl
registration are gone emits `released` and returns the slot. A close that
cannot be confirmed emits `unconfirmed` and keeps the slot reserved.
This policy also applies after administrative `stop`. The peer can receive
a truncated response and a reset when the window expires.

The TEA and local builds put the socket module beside the HTTP scripts.
On platforms without the Linux command or when loading the Tcl sources
without the module, the slot can stay reserved past `drainExpired` until
there is a confirmed close. That profile has no saturated-peer release
deadline. In either profile the Tcl event loop and trusted observers must
continue to run for deadlines to be serviced.

The protocol rules are based on RFC 9110 (methods, fields, response semantics)
and RFC 9112 (message syntax, length, transfer coding and connection handling).
