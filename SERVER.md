# Tcl-Llama foreground server

The optional Linux service listens on `127.0.0.1` using IPv4. The launcher
owns one Tcl host process. The host owns a service instance, its application
and listener, and an X1 supervisor when inference workers or catalog HTTP
routes are enabled. Each invocation has its own port, resource limits and counters. Loading the binding or any
package alone leaves the service stopped.

## Install and run

For TEA, configure with the existing options in [BUILDING.md](BUILDING.md)
and an explicit private `--prefix`. Then run `make install-server`. For a local
build, run `make -f Makefile.local install-server PREFIX="$PWD/service-install"`.
The local default prefix is `$(BUILD_DIR)/install`. Both targets support
`DESTDIR` and install the launcher, Tcl service files and H3 socket module
without running them. The server build needs the Tcl headers and stub
library. The shared package index advertises the native binding, SHA-256,
catalog and resident packages only when their entry files are installed
alongside it. The server target builds without linking llama.cpp. Use the regular
binding installation alongside it to enable inference. For example, install
with `make install install-server` in a configured TEA build.

The executable lives in the versioned package directory so the whole prefix
can be moved. For example, from an arbitrary working directory:

```sh
/path/to/prefix/lib/tclllama0.1.0/tclllama-server --set port 0
```

The launcher uses `tclsh` from `PATH`, or the executable named by
`TCLLLAMA_SERVER_TCLSH`. Use Tcl 8.6 on Linux with a mounted procfs.
Enabling workers or catalog HTTP routes requires Thread 2.8. Worker startup
does not load a model. The service prints `tclllama-server ready 127.0.0.1:<port>` on stdout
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
| `bodyBytes` | 0, or 8192 with model or catalog routes | 0–65536 | Decoded transport request body octets. Text serving has an 8192-byte cap. A visual allowlist enables the higher ceiling |
| `blobBytes` | 0 | 0–67108864 | Decoded upload and temporary reservation ceiling for blob POST. Zero selects the existing 8192-byte profile, subject to a lower `bodyBytes` |
| `blobTransferMs` | 120000 | 1–600000 | Absolute blob ingress deadline after head validation with positive `blobBytes` |
| `blobIdleMs` | 5000 | 1–60000 | Maximum interval without accepted ingress, including a stalled stage writer, with positive `blobBytes` |
| `catalogVerifyMs` | 30000 | 1–120000 | Verification and execution budget for blob finalization, copy and create with positive `blobBytes` |
| `headMs`, `bodyMs` | 900 each | 1–60000 | Request head and body deadlines in ms |
| `idleMs` | 5000 | 1–60000 | Idle connection deadline in ms |
| `drainMs` | 1000 | 1–10000 | HTTP retired drain window in ms |
| `shutdownMs` | 5000 | 100–10000 | Total in-host stop window in ms |
| `workers` | 0 | 0–16 | Native Thread owner count without models. With models, maximum distinct weight/projector recipes. X2 reserves one extra CPU thread per visual owner |
| `threadBudget` | 0 | 0–128 | X2 CPU thread ceiling for resident work. Zero retains the historical `workers`-based budget |
| `catalogRoot` | empty | up to 1024 characters | Operator-selected local catalog root, relative to the startup directory if relative |
| `catalogLayout` | `registry` | `registry`, `ollama` | Local manifest directory layout |
| `adminRoot` | empty | up to 1024 characters | Explicit local administrative store. A relative root is anchored at startup |
| `adminLayout` | `registry` | `registry`, `ollama` | Administrative manifest directory layout |
| `adminAliases` | empty | up to 16 alias/selector pairs and 4096 representation bytes | Operator aliases scoped to the administrative store |
| `writeRoot` | empty | up to 1024 characters | Explicit writable catalog root, anchored at startup if relative |
| `writeLayout` | `registry` | `registry`, `ollama` | Writable manifest directory layout |
| `writeAliases` | empty | up to 16 alias/selector pairs and 4096 representation bytes | Aliases scoped to the writable store |
| `models` | empty | Tcl list, up to 16 named references and 4096 representation bytes | Authorized catalog model names, optionally manifest-pinned |
| `inferenceMs` | 60000 | 1000–600000 | Prepared HTTP and committed stream deadlines, applied separately. Also bounds X1 execution from dispatch |
| `textContext` | 512 | 512–32768 in multiples of 256 | Default and operator ceiling for text positions per disposable sequence, including prefill and completion |
| `textDefaultTokens` | 16 | 1–4096 | Text completion reservation when the request omits `options.num_predict` |
| `textMaxTokens` | 128 | 1–4096 | Operator ceiling for one textual completion |
| `residentMiB` | 2048 | 1–32768 | Estimated X2 memory budget in MiB |
| `gpuMiB` | 0 | 0–1048576 | Estimated per-process GPU memory budget in MiB. Zero disables GPU execution |
| `executionProfile` | empty | Closed `tclllama::profile` option dictionary, up to 4096 representation bytes | Operator-owned native resource options. The default selects CPU (`n_gpu_layers 0`). A GPU profile must name exactly one process-local GPU index in `devices`, set a positive `gpuMiB`, and pass startup inventory and free-memory checks. HTTP requests cannot alter this profile |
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
| GET, HEAD `/api/tags` | 200 JSON object with a `models` array when an administrative store is configured |
| POST `/api/show` | 200 JSON inspection record when an administrative store is configured |
| HEAD `/api/blobs/{digest}` | Empty 200 when the blob exists in the administrative store |
| POST `/api/blobs/{digest}` | Empty 201 for publication or empty 200 for verified reuse in the writable store |
| POST `/api/create` | 200 JSON creation receipt when a writable store is configured |
| POST `/api/copy` | 200 JSON publication receipt when a writable store is configured |
| DELETE `/api/delete` | 200 JSON deletion and cleanup receipt when a writable store is configured |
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

## Authorize catalog queries

Set `adminRoot` to make a trusted local store available to loopback clients.
This setting is independent of `catalogRoot`, `models` and `workers`. The
operator can use the same store for administration and inference. A discovered
model or an administrative alias has no effect on the startup inference
allowlist, manifest pins or resident weight/projector identities. Without
`adminRoot`, the administrative routes are absent. A configured empty store
returns `{"models":[]}`. Install both the regular package and the server.
For example:

```text
port 0
adminRoot /path/to/catalog
adminLayout ollama
adminAliases {small library/model:latest}
```

`GET /api/tags` orders rows by ASCII order of the canonical requested name,
including aliases. HEAD returns the same status and representation metadata
with no body. Rows carry both `name` and `model`, the requested `canonical`
name, `resolved` name and `alias_chain` when available. The `digest` is the
SHA-256 of the manifest bytes, including the `sha256:` prefix. `size` adds
declared config and layer sizes. `modified_at` is the manifest timestamp in
UTC. A row with no readable manifest can lack these three fields.

`POST /api/show` takes a JSON object such as
`{"model":"small","verbose":true}`. Accepts a name, alias, name pinned with
`@sha256:…`, or a unique manifest digest. The result adds ordered component
descriptors, `declared_capabilities` selected from stored configuration, and
`model_info` with selected GGUF metadata from the first readable weight.
`observed.gguf` records reader outcomes for eligible weights and projectors.
With `verbose`, it also includes selected fields with their native types.
Arrays report element type and count. Inference and projector compatibility
remain `unknown`. `accredited_profiles` is empty because this query runs
no profile validation. The service exposes neither storage paths nor raw
manifest, template, system, message, license or tokenizer text.

A readable manifest can report `incomplete`, `corrupt`, or `unsupported`
with HTTP 200. Blob verification covers existence and declared size. GGUF
read failures are reported separately from manifest and component status.
A missing reference or mismatched manifest pin returns 404. Ambiguous
digests, alias cycles and conflicting alias pins return 409. An invalid
selector or field returns 400, and inspection or response quotas return 413.
Failures use static diagnostic labels.

The administrative worker is a dedicated disposable X1 owner. Its route
admits one administrative job at a time with no administrative backlog.
A busy or unavailable owner, an existing X1 queue, or exhausted application
correlations can produce 503. Startup adds one application correlation slot for each catalog owner when
inference is configured, up to the hard limit of 4096. A catalog-only service
uses the configured slots for its first owner and one more for its second. Catalog traversal,
manifest hashing, component reads, GGUF parsing and response quota validation
run in the worker. The listener decodes the capped request and delivers a
capped JSON document. The worker has a 4000 ms run budget from dispatch,
with cancellation and release under the ordinary X1 watchdogs. A blocked
filesystem operation must return before its worker can acknowledge release.

| Administrative quota | Limit |
| --- | ---: |
| JSON request, model selector | 1024 bytes, 512 characters |
| Traversal, list rows including aliases | 256 visited entries, 64 rows |
| Manifest reads and size | 64 snapshots per query, 128 KiB each |
| Manifest layers, config blob | 32 layers plus optional config, 64 KiB per configuration blob |
| Eligible GGUF components, parser input | 2 components, 8 MiB prefix per component |
| JSON response | 16 KiB, 1552 values, depth 8 |

Enumeration counts entries before examining them. Tcl materializes one
directory's glob results before the count check. Use a local store maintained
by trusted writers. GGUF prefix exhaustion can be reported when the parser
fails and the file extends beyond the prefix. The reader does not verify the
weight blob hash or tensor payload.

## Authorize catalog mutations

Set `writeRoot` to enable the write routes for clients of this loopback
listener. An empty `writeRoot` leaves the routes absent. The setting is
independent of `adminRoot`, `catalogRoot` and the inference allowlist.
Select `writeLayout` and any `writeAliases` for the writable store at
startup. HTTP callers cannot select a root or change operator aliases.

```text
writeRoot /path/to/catalog
writeLayout ollama
writeAliases {small library/model:latest}
```

- POST `/api/copy` takes `{"source":"small","destination":"backup:latest"}`.
  The source may be a name, an alias, a named manifest pin or a unique
  manifest digest. The destination must be a new mutable name. After
  verifying all components by size and SHA-256, copy publishes the exact
  source manifest bytes and shares its blobs. A destination name or alias
  collision returns 409, including an identical manifest.
- DELETE `/api/delete` takes `{"model":"backup:latest"}`. The selector
  must be a persisted name and can include a manifest pin. Deletion removes
  that name atomically, then attempts collection only for blobs referenced
  by the deleted manifest. Still-referenced and protected blobs are retained.
  Verified, unreferenced blobs held by a resident are marked for deferred
  collection. The configured inference recipes remain fixed. A mutation can
  remove an artifact needed for a future cold acquisition, which then follows
  the normal artifact-unavailable path. A copied or re-created name cannot
  grant a new inference recipe.

Copy, deletion and creation accept only their documented JSON fields. See
[MODEL_CATALOG.md](MODEL_CATALOG.md) for the cooperative Linux locking
requirements and the operator's `recover` and `collectDeferred` procedures.
Run maintenance in a separate interpreter or process with the corresponding
store and layout. Recovery reconciles the reserved intent. Deferred
collection rechecks only marked candidates after confirmed release. The
service does not run a background collector or retry an unknown mutation.

| HTTP result | Meaning |
| --- | --- |
| 200 `status: published` | The copy was published and its exact manifest `digest` is known |
| 200 `status: deleted` | The name was removed and its manifest `digest` is known. `cleanup` describes the follow-up, `removed` lists unlinked digests, and `retained` maps digests to retention reasons when a cleanup receipt exists |
| 200 `cleanup: blocked` | The name was deleted. A complete reference scan or the verification budget could not be established, so this pass removed no blobs. `cleanup_error` is a static reason |
| 200 `cleanup: pending`, `recovery_required: true` | The rename was witnessed. A subsequent step failed. Reconcile the journal before retrying |
| 400, 404, 409, 413 | Invalid request, missing selector or mismatched pin, conflict or invalid manifest/blob, or quota exceeded before name mutation |
| 503 `cancelled` | X1 observed cancellation before the transaction began |
| 503 `recoveryRequired` | Reconcile the catalog before attempting another write |
| 503 `outcomeUnknown` | Publication or removal could not be classified. Inspect the name and reconcile any intent before retrying |
| 503 `unavailable` | Worker admission, a busy store, or retirement prevented dispatch or entry |

A dedicated disposable X1 owner admits one mutation at a time, with no
mutation backlog. The listener only admits and delivers bounded messages.
The owner checks cancellation immediately before writing the journal.
After this gate it classifies the local effect and returns any confirmed
receipt even if cancellation arrives. X1 retirement deadlines still apply.
A disconnect drops delivery and requests cancellation. An absent HTTP
response leaves the outcome unknown to the caller.

| Mutation quota | Limit |
| --- | ---: |
| Copy/delete JSON request and selector | 1024 bytes and 512 characters |
| Strict traversal and manifest count per scan | 256 visited entries and 64 manifests |
| Manifest size and descriptors | 128 KiB each, 32 layers plus optional config |
| Blob verification per operation | 256 MiB of declared bytes across unique eligible digests |
| JSON response | 16 KiB, 1552 values, depth 8 |
| Execution | 4000 ms from dispatch. Copy uses `catalogVerifyMs` with positive `blobBytes`. X1 cancellation and release deadlines also apply |

Tcl materializes one directory's glob before charging the entries.
A filesystem or hash operation must return before the owner acknowledges
release. The profile assumes trusted local storage and cooperative writers.

## Receive blobs and create local models

HEAD `/api/blobs/{digest}` uses `adminRoot` and checks for a regular file.
It returns empty 200 if present and 404 if absent. HEAD checks existence
at the time of the probe. POST uses `writeRoot`, verifies the complete
body and the closed stage against the canonical lowercase SHA-256 in the
target, and checks any existing destination before reuse. A conflicting
or corrupt existing blob is preserved. Both routes take a digest of the
form `sha256:` followed by 64 lowercase hexadecimal digits.

POST accepts octets under `application/octet-stream` or the
`application/json` media label used by the Ollama SDK. The latter
still supplies raw bytes on this route. Use one Content-Type field and
Content-Length or HTTP/1.1 chunked framing. H2 confirms the source EOF
only after consuming the declared length or the terminal chunk and trailers.
Malformed or truncated framing revokes delivery. The mutation owner cleans
up the unfinished stage before releasing admission.

POST `/api/create` accepts JSON with a required mutable `model` and
exactly one source. The `from` field selects a local name, alias, named
pin or unambiguous manifest digest in the writable store. The `files`
object takes one GGUF basename mapped to a canonical digest. The filename
is a label. Only the digest locates bytes in the writable store.

```json
{"model":"example:derived","from":"example:base","system":"Use plain language.","parameters":{"temperature":0.2,"stop":["<end>"]},"stream":false}
```

```json
{"model":"example:local","files":{"weights.gguf":"sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}}
```

The optional `template` and `system` are literal strings.
`parameters` accepts the L2A numeric keys and a nonempty string array
for `stop`. `license` is an ordered string array. `messages` is a
nonempty array of objects with `role` (`system`, `user` or `assistant`)
and `content` (string). Literal values must fit the Modelfile quoting and
newline rules. A supplied `stream` must be false. The response contains
`status` (`published` or `unchanged`), `digest` and `weights_reused`.
The same manifest is idempotent. A different manifest or a destination
alias returns 409. A missing source returns 404, malformed data or
GGUF returns 400, and a quota rejection returns 413. Inherited configuration
follows the Modelfile precedence rules. Persistent configuration remains
a declaration. Runtime options and model admission are operator policy.

A writable service can enable the larger upload profile with
`--set blobBytes 67108864`. The setting applies only to blob POST. Creation
JSON keeps its smaller 8192-byte or `bodyBytes` limit. Blob framing allows
up to 1 MiB per chunk and 4096 nonterminal chunks when the upload byte cap
exceeds 8192. Chunk metadata and trailers remain subject to H2 framing quotas.
Clients should omit `Expect` and use 64 KiB chunks for large chunked uploads.

One mutation owner admits one operation at a time without a mutation
backlog. A fixed upload reserves its declared length. A chunked upload
reserves the full configured cap. This is a logical temporary byte
reservation, backed by the exclusive writer lock and a single same-directory
stage. Disk space is allocated when written. A filesystem error aborts
reception and can require recovery if cleanup itself fails. Each handoff
holds one binary offer of up to 8192 bytes. The listener waits for worker
credit before reading again. The X1 job payload carries only bounded
metadata and the transfer key.

The default small profile uses `bodyMs` and the existing 4000 ms X1 run
budget. In the larger profile, X1 allows `blobTransferMs + catalogVerifyMs`
for the upload job and H2 allows `catalogVerifyMs + 1000` after framing
completion. Copy and create use `catalogVerifyMs` from X1 dispatch with a
route response deadline of `catalogVerifyMs + 1000`. Both retain the
256 MiB source verification quota and creation retains an 8 MiB GGUF
metadata prefix limit. A filesystem or native hash call must return before
the owner can acknowledge cancellation and release.

An HTTP error can arrive before X1 confirms release. Requests competing
for the slot receive 503 until release. A pre-framing-completion deadline
returns 408. A response-side deadline can leave the effect unknown.
Read routes and explicitly authorized inference use independent owners.

A blob publication closes the cancellation window immediately before
the final commit and records success on return from the rename. Creation
uses the same manifest journal gates and recovery receipts as copy. Blob
uploads can remain reachable by digest before they are referenced by any
name. The service does not enforce an aggregate per-store storage quota.
A newly created name becomes eligible for inference only when the
operator configures an authorized recipe at service startup.

## Pull from an authorized registry

POST `/api/pull` is enabled by a nonempty operator `pullSources` dictionary
and a configured `writeRoot`. Each of up to eight entries binds an exact
`authority/namespace/repository` to a profile. The request is JSON of up
to 1024 bytes and accepts `model` and optional `stream` only. Supply a
fully qualified model reference with an optional tag and named manifest
pin. Tags default to `latest`. The registry layout uses the namespace and
name in its local default host. The Ollama layout retains the remote host.
An identical name verifies as `unchanged`. A different manifest at that
name returns 409.

Anonymous HTTP requires literal `127.0.0.1`. HTTPS requires an absolute
`cafile` for TLS chain and hostname or IP verification. A Bearer profile
also requires exact `realm`, `service` and absolute `credentials`. Its
credential file must be a regular file owned by the service user with
no group or other access. It contains a two-element UTF-8 Tcl list
with username and password. The worker reads it on a matching challenge,
validates the exact repository's `pull` scope, sends Basic credentials
solely to the configured HTTPS issuer and uses the token solely against
the registry for this job. Keep the file and its containing directories
under operator control. Incoming HTTP fields and headers provide no
upstream credentials or transport configuration. The default profile
rejects redirects. Only an operator can enable them on an HTTPS pull
source. Push destinations accept neither of the following profile keys.

- `redirects` defaults to 0. Set 1 through 4 for a shared hop limit per
  resource attempt. A manifest remains on the registry origin. Authorized
  registry credentials remain scoped to their repository.
- `storagePeers` defaults to an empty dictionary. A nonempty dictionary
  requires a positive redirect limit. Each of at most eight entries binds
  an exact HTTPS origin to one approved public IPv4 address. The hostname
  is still verified by TLS. Only blob GETs may follow these external hops.
  Each uses a separate anonymous connection without forwarded cookies,
  authorization or private headers. Renew the binding explicitly when
  the operator verifies a CDN address change. See MODEL_CATALOG.md for
  signed request targets, exclusions and the isolated TLS fixture rule.

Example declarative configuration file for a controlled fixture:

```tcl
writeRoot /var/lib/tclllama/models
pullSources {
    127.0.0.1:9180/team/sample {scheme http}
}
```

```json
{"model":"127.0.0.1:9180/team/sample:latest","stream":false}
```

| Setting | Default | Bounds and scope |
| --- | ---: | --- |
| `pullSources` | Empty | Eight exact repositories; a source profile selects the transport and issuer |
| `pullBytes` | 67108864 | 1–9223372036854775807 declared bytes across unique blob digests, checked before any blob GET |
| `pullMs` | 60000 | 1000–86400000 ms from X1 dispatch; H2 uses this interval plus 1000 ms for precommit and stream phases |
| `pullRequestMs` | 15000 | 100–3600000 ms per upstream HTTP transaction, bounded by `pullMs` |
| `pullIdleMs` | Smaller of 30000 and `pullRequestMs` | 1–300000 ms for the first streamed GET body block and between blocks, at most `pullRequestMs` |
| `pullRetries` | 1 | 0–2 additional attempts per resource; 100 ms delay; each starts at byte zero |

Use positive canonical decimal byte counts without signs, leading zeroes
or units. The quota includes verified cache hits. Duplicate digests count
once. A plan above the quota fails with `quotaExceeded` before the first
blob GET (413 before HTTP commitment). The setting is a logical model
limit. Choose it to fit available disk space. A retry, redirect or token
exchange starts its own request clock within the same worker budget.
A progress record does not extend the worker deadline. The additional
second on the HTTP response timer allows terminal delivery. Client write
stalls, disconnects and shutdown still use their own lifecycle controls.
Wait for jobs, correlations and streams to retire before serial reuse.

For a controlled HTTPS deployment, save the following as `pull.conf`.
Replace the example registry, repository, CA path, origin and address
with approved values. The capitalized placeholders deliberately fail
validation until replaced. The quota admits 12 GiB and the time limits
allow two hours overall, 30 minutes per request and 90 seconds of silence.

```text
port 0
writeRoot /var/lib/tclllama/pull-lab
pullBytes 12884901888
pullMs 7200000
pullRequestMs 1800000
pullIdleMs 90000
pullRetries 1
pullSources {
    registry.example.org/team/model {
        scheme https cafile /etc/tclllama/registry-ca.pem
        redirects 2 storagePeers {https://STORAGE_HOST STORAGE_IPV4}
    }
}
```

Start the installed launcher with `tclllama-server --config pull.conf`.
Send `{"model":"registry.example.org/team/model:latest","stream":true}`
to POST `/api/pull` on the announced loopback port after updating the
reference. This grants no inference permission. For a self-contained
loopback run, set `TCLLLAMA_TEST_SERVER` to the absolute launcher path
and `TCLLIBPATH` to the installed package and dependencies. Run
`tclsh8.6 tests/server_pull.test` and `python3 -B tests/server_pull.py`
with the test dependencies from the registry fixtures. The latter creates
temporary trust material and supplies its own ports and catalogs.

The wire admits one final 32 KiB head, a manifest of up to 128 KiB
and bounded binary blocks of up to 64 KiB. The mutation owner allows
one acquisition or mutation at a time, with 503 on saturation. One
reserved local stage is bounded by the active resource. L1C retries
transient transport or eligible upstream status failures. Integrity,
scope, redirect and transaction failures are terminal. An exact Bearer
challenge can replay one definitively rejected GET with a scoped token.

The default NDJSON representation reports progress with `status`,
`event`, optional `digest`, `total` and `completed`, and attempt numbers.
Pull derives a byte stride once from the total unique declared bytes,
the maximum number of attempts, and the current worker's delta budget.
The stride applies separately to each blob attempt. A retry resets its
attempt counter. Completed bytes are for that attempt, while
downloadedBytes counts only fully verified blobs.

The worker reserves up to four records for operation phases, including
manifest resolution and publication. It divides the remaining count and
byte budgets between transfer samples and other control events. Each
record is charged at its encoded size and must fit the per-record limit.
When a group runs out of capacity, further updates in that group are
omitted. The terminal result has a separate execution slot. The worker
still checks cancellation on every catalog callback and while waiting
on the wire or for stream credit. Fixed JSON pulls keep the same terminal
counters without emitting deltas.
X1 holds at most one credited delta for H2. A committed stream reports
failure in its terminal record. Before commitment, failures can return
the corresponding HTTP status. With `stream:false`, the response is
fixed JSON. A successful terminal has `status: "success"`, `outcome`
(`published` or `unchanged`), the manifest `digest`, and byte counts for
declared, downloaded and reused data. Unknown or unverified data is
never credited as published.

A precommit cancellation closes the active registry request at a wire
or worker checkpoint. The local effect gate precedes the journal. A
confirmed rename can return `published` with `cleanup: "pending"`.
An uncertain rename returns `outcomeUnknown`; an unfinished journal
returns `recoveryRequired`. Inspect and run the trusted catalog
`recover` command to reconcile an unfinished effect. The server does
not retry publication. Acquisition and publication are independent
of inference admission, which still requires an authorized startup
recipe.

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
name. The listener accepts model names only. Extended text profiles inspect local
GGUF metadata before listening. The listener never loads model tensors.
The X1/X2 owner verifies and loads the selected blob when needed. With the
empty default allowlist, POST inference routes are absent and `/api/ps`
returns an empty array independently of Thread and the binding.

X2 charges weight bytes plus estimates of 64 MiB private model, 16 MiB context,
16 MiB KV, 32 MiB scratch and 32 MiB for cold acquisition, with a 32 MiB
executor margin and one simultaneous acquisition. These estimates govern
admission, not operating-system memory. A positive queue can wait for
authorized idle eviction and unload proof. X2 retains a resident after the job
releases its context. Text inference receives a fresh operator-sized context (512 positions by default) and one CPU thread. Catalog configuration, system, template, message and sampling
layers do not override this profile. Rendered text uses the GGUF chat
template through the binding. Explicit text controls apply only to the
current inference request. A visual projector requires the profile below. Adapters and draft weights are outside the service profile.

### Text inference budgets

Use the existing settings file or `--set` at startup. For example, add the
following lines to a configuration with an authorized text model:

```text
textContext 4096
textDefaultTokens 256
textMaxTokens 1024
inferenceMs 300000
```

The default must fit the maximum, and the maximum must leave at least one
position for input. The context uses aligned positions for one sequence.
A context longer than 512 requires the training capacity and scalar
attention geometry in each authorized GGUF. Unsupported geometry or a
shorter training context prevents startup. The worker checks the loaded
model again. Text-only owners advertise the selected context in `/api/ps`,
including while idle. A projector pair retains its 2048-position visual
advertisement. Each request creates a fresh context on the leased model.

For extended text profiles, X2 charges at least the larger of the existing
owner estimate and the following CPU estimates per active job:

- Context metadata starts at 16 MiB plus 4096 bytes per position above 512.
- F16 KV storage costs two bytes per position, layer and KV head times the
  sum of key and value widths. Each missing width defaults to embedding
  length divided by attention heads. Context and KV estimates are separate.
- The existing batch, microbatch, scratch, acquisition, weight and margin
  charges still apply. X2 can reject a cold or active lease with 503 if the
  configured memory cannot accommodate it. These charges are estimates.

Both routes use `textContext` when `options.num_ctx` is omitted. A request can
choose an aligned context of at least 512 positions in multiples of 256, up to
`textContext` and the model training capacity. Visual requests without an
override retain their 2048 positions. An explicit visual context also has a
2048-position ceiling. The request does not alter the resident model or
the settings of later requests. X2 uses the request's text context for its
context and KV estimates, with the existing floors for each category.
Visual work keeps its qualified resource reservation.

Omit `options.num_predict` to use the configured default. A positive value
reserves exactly that many decoded tokens after prefill and must fit the
effective context. Use `-1` to request no client output limit or the
historical `-2` mode to request all remaining context positions. Both become
the smaller of the space after prefill and the administrator's output cap.
They converge under this service's bounded policy. Unlike configurations of
Ollama that permit a longer completion, this server also enforces its existing
deadlines, memory, response byte and streaming quotas. Natural termination
and matching text stops produce `done_reason: "stop"`. Reaching the context
or output limit produces `"length"`. Reasoning and answer share the same
token budget. Empty load and unload requests create no decoder.

`options.stop` accepts a nonempty string or up to eight such strings,
each at most 128 UTF-8 bytes. An empty array adds no stops. Matching is
case sensitive across token boundaries. JSON and NDJSON exclude the marker
and subsequent text. A prefix that never completes is emitted at the end.
Overlaps resolve at the earliest start, holding a tentative longer match
until it resolves. Plan parsing protects tool framing and structured JSON,
and distinguishes reasoning from answer text. An explicit stop can end
a provisional plan without publishing unsettled tool calls.

The entire tokenized prompt plus the selected generation allowance must
fit. Count special tokens, role markers, the effective template, system
text, history and any other rendered inputs. Raw text uses the ordinary
tokenizer. A position exactly at the boundary is valid. Excess returns
HTTP 400 before the first delta. History is never trimmed to make room.
The full allowance is reserved even if an end token would arrive earlier.
The server uses the same allowance for fixed JSON and streaming NDJSON.
A completed stream has a single terminal record. `done_reason:"length"`
reports a token or context limit. A model can stop earlier.

The 8192-octet text body, 32-message limit, JSON quotas, X1 request
envelope, deadlines, stream credit and cancellation still apply. A larger
context alone cannot admit a larger HTTP body. Choose `inferenceMs` for
both prefill and generation on the intended CPU. The operator ceiling
sizes the text result envelope as described in EXECUTION.md. The fixed
response allowance is six times that envelope plus 2048 bytes for JSON
escaping and metadata. HTTP output adds 2048 bytes for framing. A token
limit cannot guarantee a particular byte count. Oversized pieces, packed
results, JSON schemas, observations and tool projections retain independent
failure paths.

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
Visual sampling accepts `num_ctx`, `stop`, `num_predict`, `seed`, `temperature`,
`top_k` and `top_p`. The visual output cap stays at 128 and its default at 16.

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
| `num_ctx` | `textContext` (2048 for visual) | Aligned integer within the limits above |
| `stop` | None | String or array of up to eight strings |
| `num_predict` | `textDefaultTokens` (16 for visual) | `-1`, `-2`, or a positive integer up to `textMaxTokens` (128 for visual) |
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
the catalog name. When you omit `think` on either text endpoint, the
worker uses the selected template's automatic policy if the native
renderer reports supported thinking. Fixed and streamed responses
then separate reasoning using the fields below. Templates with unknown
or unsupported capability and conventional builds retain ordinary text
delivery. Raw generation, structured format, logprob observation, FIM
and visual requests keep their dedicated paths. Advanced chat continues
to use the native automatic policy for tools and history.

With automatic thinking, reasoning can consume part or all of the request's
token budget. If it exhausts the budget during reasoning, the terminal
record reports `done_reason: "length"` and the answer can be empty.
Clients that omit `think` and hide reasoning may see a longer wait for
visible text or an empty answer.

The control accepts JSON booleans only. Levels, `null`, raw requests,
preload, unload and requests with an active `format` return 400.
`system`, a verified named GGUF variant and scalar sampling options
can be combined with thinking. Chat accepts structured tool history as
described below. The configured text context budget must accommodate
both the rendered input and the requested output. Reasoning consumes
the same `num_predict` budget as the answer (defaults 16 and a ceiling of 128).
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
`size`, `size_vram` (the conservative configured GPU-memory estimate, or zero for CPU),
`details.vram_estimated` and `details.vram_measured:false`, `context_length` (textContext, default 512), `details.format:"gguf"` and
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
limited to the smaller of `textContext` and the training capacity. The entire frame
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
The observation-specific 512-value and 8192-octet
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
16 KiB producer limit and the 100,352-octet baseline HTTP response limit apply.
Embedding uses a fresh context per request and one native batch. The
server reserves 512 context tokens, two sequences and 256 tokens per
batch and microbatch. General execution profile settings for `n_batch`,
`n_ubatch` and `n_seq_max` apply to text decoding. The embedding worker
retains its operation limits and shares the resolved device and thread policy.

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
factory receives the worker count and X1 options, plus the trusted catalog
owner specifications when catalog HTTP routes are configured. It transfers
a new executor command on success. Use `info service` for a Tcl snapshot,
`stop service` to initiate cancellation, and `poll service` from event turns
to close admission on faults and advance shutdown. Call `destroy service`
once `poll` reports `stopped`. If `poll` reports `escalated`, the independent
embedding supervisor must collect the process. Call these procedures from
the creating interpreter.

## Push to an authorized registry

Enable POST `/api/push` with `pushRoot` and a nonempty
`pushDestinations` dictionary. Configure `pushLayout` as `registry`
(default) or `ollama`. `pushAliases` accepts up to 16 local alias
pairs within 4096 representation bytes. The source catalog must support
the cooperating writer lock. These settings grant push access separately
from `writeRoot`, `pullSources` and the inference allowlist.

Each of up to eight destination entries authorizes one exact
`authority/namespace/repository` and its tags. The request accepts
`model`, optional `destination` and optional `stream`, within 1024 JSON
bytes. A separate destination allows a local name, alias, pin or digest in
`model`. When omitted, the fully qualified model name selects both ends.
The destination must be fully qualified and unpinned. Tags default to
`latest`. An occupied tag with a different manifest returns 409.

HTTP permits anonymous access to literal `127.0.0.1`. HTTPS requires
an absolute `cafile` and the exact `realm`, `service` and private
`credentials` file described for pull. The push profile must authorize
`repository:namespace/repository:pull,push` so the worker can verify the
blobs and read back the manifest. The scoped token belongs to one push
job. Incoming headers and JSON cannot provide upstream credentials or
transport controls. The registry may return only same-origin upload
locations under the authorized repository. Redirects are rejected.

```tcl
pushRoot /var/lib/tclllama/models
pushDestinations {
    127.0.0.1:9180/team/sample {scheme http}
}
```

```json
{"model":"local/sample","destination":"127.0.0.1:9180/team/sample","stream":false}
```

| Setting | Default | Bounds and scope |
| --- | ---: | --- |
| `pushBytes` | 67108864 | 1–67108864 bytes across unique local blob digests, checked before hashing and registry access |
| `pushTransmitBytes` | 67108864 | 1–67108864 bytes handed to HTTP for blob uploads, including whole-body retries and authorization replays |
| `pushMs` | 60000 | 1000–120000 ms from X1 dispatch. H2 allows this interval plus 1000 ms per response phase |
| `pushRequestMs` | 15000 | 100–60000 ms per registry transaction, bounded by `pushMs` |
| `pushRetries` | 1 | 0–2 additional whole-blob attempts with a 100 ms delay and a HEAD check before another body |

The wire caps the final head at 32 KiB and each manifest sent or read
back at 128 KiB. L2C verifies each local blob under the store lock and
uploads in blocks up to 64 KiB. Push shares the disposable mutation
owner with pull and local writes. A busy mutation owner returns 503.
Inference owners retain their own resident resources.

NDJSON is the default. Interim records report `event`, `status`,
component `digest`, `total`, `completed` and attempt fields where
applicable. X1 waits for H2 credit and samples byte progress every
256 KiB and at the end of the body. `stream:false` returns fixed JSON.
The terminal distinguishes declared bytes, transmitted blob bytes,
confirmed blobs and reused blobs. `transmittedBytes` measures body bytes
handed to HTTP. `confirmedBytes` and `confirmedBlobs` reflect digest and
length acknowledged by a subsequent HEAD and include already present
blobs. Manifest bytes are accounted for by their own cap.

A success carries `publication: "confirmed"`, an exact manifest
`digest`, and `outcome` of `published` or `unchanged`. A separate
GET of the tag must match the local manifest bytes. A response lost
during PUT can still be confirmed by GET. An unresolved attempt
returns `outcomeUnknown` and `publication: "uncertain"`. The service
does not repeat an ambiguous manifest PUT. A committed NDJSON stream
carries any error in its terminal record. Disconnect or deadline stops
work at the next cooperative checkpoint. If the manifest effect may
already have occurred, the worker reports an uncertain outcome when it
cannot confirm the remote tag. An already disconnected client receives
no terminal receipt.
