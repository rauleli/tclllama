# Local model catalog

Tcl applications can inspect and manage a local store with `tclllama::catalog`
0.1.0. The catalog takes an explicit store directory. It uses Tcl 8.6,
`rl_json` 0.15.7 or a compatible later 0.x release for typed manifests and
configuration, and either the installed SHA-256 2.0 provider or Tcllib
SHA-256 1.x. The optional GGUF reader loads the `tclllama` binding on demand.
Listing and inspection work without HTTP or TLS. Pull and push load their
transport on demand. The catalog works without Thread or a server.

TEA installs the Tcl scripts beside `pkgIndex.tcl`. `model_catalog.tcl`
implements the reader and loads `catalog_mutations.tcl` for mutation and
recovery, `catalog_pull.tcl` and `catalog_push.tcl` for verified transfer,
`catalog_create.tcl` and `catalog_modelfile.tcl` for local creation, and
`catalog_blobs.tcl` for blob lookup and reception. `registry_client.tcl` and
`registry_wire.tcl` provide the shared HTTP and authorization implementation.
The legacy `ollama_registry.tcl` shares SHA-256 operations through
`registry_sha256.tcl` and writer coordination through
`registry_transaction.tcl`. Keep the companion Tcl scripts together in a
manual deployment.

## List and inspect from tclsh

Set `TCLLIBPATH` to the installed package directory and provide the store root
and model reference as arguments. This example prints the canonical catalog
names and one selected record's weight digests and requested configuration.

```tcl
# Run with tclsh, passing the store root and model reference.
package require tclllama::catalog 0.1.0
if {[llength $argv] != 2} {
    puts stderr "usage: tclsh inspect_store.tcl store-root model-reference"
    exit 2
}

lassign $argv root reference
set store [::tclllama::catalog::openStore $root]
foreach row [::tclllama::catalog::listModels $store] {
    puts [list [dict get $row requested canonical] [dict get $row status]]
}

set row [::tclllama::catalog::inspect $store $reference]
puts [list status [dict get $row status]]
if {[dict exists $row weights]} {
    puts [list weights [dict get $row weights]]
}
if {[dict exists $row configuration requested]} {
    puts [list requested [dict get $row configuration requested]]
}
```

For example, save the script as `inspect_store.tcl` and run
`TCLLIBPATH=/path/to/lib/tclllama0.1.0 tclsh inspect_store.tcl /path/to/store team/model:stable`.
Add `size 1` after the reference in the `inspect` call to include GGUF file
metadata. Pass `digest` in place of `size` to verify the full bytes of every
referenced blob.

## Names and store configuration

| Command | Contract |
| --- | --- |
| `openStore root ?aliases? ?layout? ?policy?` | Capture a root, caller-configured aliases, layout and the optional read policy. Relative roots are anchored at open time. An absent root is an empty store. |
| `normalize reference` | Return a dictionary with `host`, `namespace`, `name`, `tag`, `canonical` and `manifestDigest`. A mutable name has an empty digest field. A standalone digest has an empty canonical name. |
| `listModels store ?check?` | Return summaries in ASCII order by the canonical requested name, including aliases. |
| `inspect store reference ?check? ?gguf?` | Resolve one record and read its requested configuration. The optional GGUF boolean defaults to false. |

The `default` policy retains the local Tcl contracts. The server selects
`administrative` for its read-only HTTP endpoints. That policy caps traversal,
manifest snapshots, descriptors and configuration reads, and accepts
`existence` or `size` verification. It caps GGUF input and returns selected
typed fields when metadata is requested. Quotas produce
`TCLLLAMA CATALOG LIMIT` for the whole query. See [SERVER.md](SERVER.md) for the
limits and HTTP projection. The read policy does not grant or revoke access to
the Tcl mutation commands.

Short names use `registry.ollama.ai`, `library` and `latest`. The accepted
named forms are `name[:tag]`, `namespace/name[:tag]`, and
`host/namespace/name[:tag]`. A name can be pinned by adding
`@sha256:<64 lowercase hex digits>` for the manifest bytes. A standalone
`sha256:<hex>` or `@sha256:<hex>` searches named manifests and requires a unique
match. Use a qualified name if the model is named `sha256` and needs an
explicit tag. Logical name, exact manifest digest and ordered weight digests
are separate values. Tags that refer to the same weight bytes can have
different configuration or manifests.

An alias is a named key in the store's configuration. Its target can be a
name, another alias or a manifest digest. For example, pass
`{small {team/model:q4}}` as the second argument of `openStore`. Keys are
normalized, duplicate normalized keys and collisions with persisted manifest
names are errors, and resolution rejects cycles and incompatible digest pins.
Aliases live in the supplied Tcl value for the duration of the application.
A dangling alias has an `incomplete` row in a listing.

The default `registry` layout uses `manifests/<namespace>/<model>/<tag>`
and restricts the local host to `registry.ollama.ai`. The explicit `ollama`
layout reads and writes the flat tree `manifests/<host>/<namespace>/<model>/<tag>`.
Both use `blobs/sha256-<hex>`. The layout never comes from an environment
variable or a search of global stores.

The name defaults and right-to-left component interpretation follow the
reference Ollama v0.40.18 revision. That revision recognizes
`registry.ollama.ai` and `ollama.com` as aliases for its public registry
identity. The catalog uses exact host spelling in the flat host layout and
offers explicit caller aliases. Local names keep their exact ASCII case
and allow the dotted namespaces accepted by the existing Tcl registry.
Namespace, model and tag are each 1–80 characters. The first character is
an ASCII letter, digit or underscore. Subsequent characters may also include
hyphens and dots. Hosts use the same alphabet up to 253 characters and can
include a numeric port suffix of one to five digits in the `ollama` layout.
Schemes, empty components, parent traversal, backslashes, absolute model
names and non-ASCII or whitespace characters in references are rejected.
This is a case-sensitive filesystem contract.

The catalog uses the flat schema-2 manifest representation from the existing
registry. It recognizes Docker and OCI image manifests and permits an omitted
top-level media type or config media type as used by older registry data.
Ollama's newer manifest indexes, digest redirects and runner/format selection
are outside this storage profile. The pinned Ollama source locations are
`types/model/name.go`, `manifest/manifest.go`, `manifest/paths.go`, `manifest/layer.go`,
`server/images.go`, `parser/parser.go` and `docs/modelfile.mdx`.

The optional server resolves its authorized selectors at startup with
`inspect` at `size` level. It records the resolved manifest digest and
builds one resident recipe per selected single-weight blob. It does not
re-resolve mutable names on request. X2's cold owner verifies the actual
weight bytes under catalog blob protection. See [SERVER.md](SERVER.md) and
[EXECUTION.md](EXECUTION.md).

## Storage and verification

`check` accepts `existence`, `size` (the default) or `digest`. It controls
whether blob verification checks regular-file presence, adds exact byte
length comparison or adds SHA-256 comparison. Every read manifest is hashed
from the exact bytes parsed. Default listing reads manifests and checks blob
sizes without reading weight content. Full verification hashes each distinct
blob path at most once per call. Text/JSON configuration is read only for
inspection and its byte size is checked independently of the listing policy.

| Field | Meaning and source |
| --- | --- |
| `requested`, `identity`, `aliasChain` | Input selector, resolved logical name and exact manifest digest, and ordered alias keys. |
| `manifest` | Absolute path, SHA-256 digest, length in bytes and filesystem mtime in seconds, plus schema and media type for supported envelopes. Runner, format and local recipe provenance appear when declared. |
| `components` | Ordered descriptors with position, role, media type, digest, declared byte size and local path. `verification` gives the observed status. `actualSize` and `actualDigest` are included when observed. |
| `weights` | Ordered digests of weight layers. The array can include weights in multiple descriptors. |
| `verification`, `status`, `diagnostics` | Requested check, overall storage status, and structured errors when available. Component-specific issues are available on their descriptors. |
| `configuration`, `declaredCapabilities` | Inspected stored recipe and capability claims. The values retain manifest/blob provenance. |
| `gguf`, `binding` | Optional file metadata and observed reader availability. Model and projector inference compatibility remain `unknown` in a catalog result. |

`valid` means usable for the selected storage checks. `incomplete` identifies
missing blobs, missing weights or unresolved aliases. `corrupt` identifies
malformed manifests or configuration, mismatched verification, and unsafe or
unreadable files. `unsupported` covers incompatible envelopes, component
roles or input limits. When several outcomes apply, the order is corrupt,
incomplete, unsupported. A malformed envelope may yield only manifest and
identity fields, and listing rows for inaccessible candidates retain the
requested name and a diagnostic.

Paths are checked with `lstat` at each level. Symbolic links, including
dangling links, and special files are rejected. Listing skips linked
directories. Use a trusted local filesystem with reads serialized against
external writers. Tcl path checks and subsequent opens are separate
operations. Listing and inspection create no directories, blobs, cache
files or manifests. No store handle or channel ownership passes to the caller.

Manifests and configuration reads are bounded at 4 MiB each and use UTF-8.
Inspection preserves the provider's last decoded value for repeated JSON members.
Malformed JSON, comments, wrong descriptor types and noncanonical size or
digest spellings are rejected. Component sizes are nonnegative decimal
integers through signed 64-bit maximum. Unsupported objects remain visible
in the catalog through status and diagnostics.

## Requested configuration and GGUF declarations

Configuration is a Tcl dictionary with `from`, `requested` and `effective`.
`from` is the ordered digest list of stored weights. An original Modelfile
`FROM` name, local path or glob can be absent from a stored manifest. The component
records preserve optional `from` and `name` labels as declarations and never
interpret them as paths. Template and system layers use the last
declared value, including an explicitly empty value. Parameters merge by key
in layer order. Later values replace earlier ones, including arrays. Repeated
Modelfile list parameters such as `stop` are meaningful within the stored
array, and each merged parameter retains its source digest and layer position.
An unreadable parameter layer clears the known merge at that point. Licenses
and adapter, projector and draft digests retain their order. The last message
layer supplies the recorded message history.

Config and parameter objects, message arrays and UTF-8 text are returned as
`type` and `value` records with `sourceDigest` and `position`. JSON objects
contain dictionaries of similarly typed values and arrays contain lists.
Numbers retain decimal lexemes, booleans use 0/1 and null has an empty Tcl
value with its own type. Unavailable inputs have type `unresolved`.
`CAPABILITY`, `REQUIRES`, renderer and parser fields are retained as stored
configuration when present. Applications receive these declarations and
templates as data. Execution-time
option validation, caller overrides, GGUF defaults and final template selection
are deferred. `effective status` is `deferred`.

GGUF inspection opens checked weight and projector candidates through
`llama::gguf_open` and closes them before returning. Each successful entry
copies the file summary and the first 10,000 metadata fields in file order
into a dictionary, with `keysTruncated` identifying a capped result.
Scalar values retain native types. Array records retain their element type
and count, with elements available through the binding's paged reader.
A per-file parse error appears in that entry. Stored configuration and GGUF
claims are independent. A readable GGUF header, verified blob digest or
declared vision capability establishes neither valid tensor payloads nor an
accredited model/projector pairing. Loaded-model and context facts come from
the applicable binding queries after an authorized load.

Callers can inspect Tcl error codes such as `TCLLLAMA CATALOG REFERENCE`,
`PATH`, `CHECK`, `ALIAS`, `NOT_FOUND`, `AMBIGUOUS`, `DIGEST` and `LIMIT`.
Filesystem errors, missing dependencies and native binding load errors can
also propagate. The catalog returns configuration and records as ordinary Tcl
values.

## Copy, delete, reference counts and recovery

These commands require Linux with util-linux `flock` on `PATH` and a trusted
local filesystem that supports advisory locks and atomic same-directory
rename. Copy and delete operate on the configured flat layout.
The [HTTP mutation routes](SERVER.md#authorize-catalog-mutations) use a
separately authorized store and bounded workers. HTTP deletion selects
`collect`. The operator retains responsibility for `recover` and
`collectDeferred`, which use the same writer lock as the service.

| Command | Success result |
| --- | --- |
| `copyModel store source destination` | `status published`, the new absolute `path` and exact manifest `digest`. |
| `deleteModel store reference ?mode? ?protectedDigests?` | `status deleted`, the removed manifest `digest`, `cleanup`, the `removed` digest list and the `retained` dictionary. A blocked scan includes a `diagnostic`. |
| `referenceCounts store` | Dictionary keyed by blob digest. Each entry has `count`, sorted canonical `names` and declared byte `size`. A repeated component counts once per named manifest. |
| `collectDeferred store ?protectedDigests?` | `cleanup complete` or `blocked`, `removed` and `retained`. A blocked scan includes a `diagnostic`. |
| `recover store ?protectedDigests?` | `status idle`, `aborted`, `published` or `deleted`. Recovered deletions include cleanup fields. A second call after an operation retires returns `idle`. |

```tcl
package require tclllama::catalog 0.1.0
set store [::tclllama::catalog::openStore /path/to/store]
set published [::tclllama::catalog::copyModel $store team/model:stable team/model:backup]
set counts [::tclllama::catalog::referenceCounts $store]
set removed [::tclllama::catalog::deleteModel $store team/model:backup]
```

Copy accepts a named source, an application alias, a named digest pin or a
unique manifest digest. The destination must be a mutable name. A persisted
destination or configured alias is a collision, including an identical
source and destination. Copy verifies the source manifest's syntax,
descriptor roles and all referenced blob contents before publishing the
exact original bytes. The new name owns a persistent manifest reference.
It shares the existing blobs and is independent of the application's aliases.

Delete accepts a direct persisted name with an optional matching digest pin.
Remove an application alias by changing the dictionary passed to
`openStore`. Delete rejects alias selectors and standalone digests. The
default mode `retain` removes the name and leaves its blobs. In mode
`collect`, the library considers only component digests listed by that
manifest, including configuration, templates, parameters and other auxiliary
components. It proves the complete set of remaining named references before
unlinking any candidate and verifies the size and SHA-256 of each otherwise
eligible file. Shared, protected, missing or unverifiable candidates are
reported under `retained`. An unrelated orphan is outside the operation.

`cleanup skipped` is a retain-only deletion. `cleanup complete` means all
candidates reached an outcome. `cleanup blocked` means the scan could not
prove reference completeness and no candidate was collected in that pass.
For a recovery after tombstone retirement, `cleanup retired` means the
original cleanup outcome is no longer available. Recovery reports the blobs
removed during that call. Empty manifest directories can remain.

A complete scan includes hidden entries and checks path type, syntax,
recognized flat envelopes and descriptor fields, and declared sizes for
shared digests. A linked, inaccessible, malformed or unknown manifest, an
unexpected tree entry, or a `manifests-v2` tree can block collection. The
mutation parser rejects duplicate object keys at every nesting level,
including keys equal after string escapes are decoded. The L1A inspection
interface keeps its prior JSON behavior. This mutation validation concerns
local manifest data and is independent of HTTP.

### Cooperative blob protection and deferred collection

`protectBlob store digest` uses a canonical blob SHA-256 and returns a binary
read channel with a shared kernel lock. Acquire it before verifying and using
the bytes. Close it only after all use and native cleanup have been confirmed.
The command checks the path and obtains the lock. Verification of length and
SHA-256 remains the consumer's responsibility. The registry and Ollama flat
layouts use the same digest-addressed blob path and coordination protocol.
Use one agreed layout per store root.

The lock order is the nonblocking store writer lock followed by a nonblocking
blob lock. During protection acquisition the writer lock covers path validation,
open and shared locking. The returned channel retains only the blob lock.
Collection holds the writer lock across the complete reference scan, verification,
exclusive locking of each candidate and unlink. Closing a shared protection
needs no writer lock. Each replica opens a separate description and closes it
independently. The kernel releases a flock when the last descriptor referring to
its open file description closes. The flock utility receives that description
as standard input and exits before the call returns.

Named manifests can change or disappear while weights remain protected. A
verified, unreferenced candidate that encounters a live shared lock is reported
as `protected` and receives a zero-byte retry marker in
`.tclllama-catalog/deferred/`. The marker records an authorized candidate. Only
kernel lock ownership determines whether it can be collected. An authorized
caller can explicitly run `collectDeferred` to recheck those candidates. Missing
or newly referenced blobs retire their marker. Invalid bytes and unknown files
are preserved. Normal recovery reconciles interrupted transactions. It may
create a retry marker when continuing a deletion, and does not sweep old markers.
The caller can authorize a subsequent retry after recovery.

Publishing a fresh blob or a manifest referencing a marked digest revokes its
retry marker before the atomic rename. An interrupted publication can therefore
leave an uncollected blob. The protocol preserves those bytes. An existing
verified blob can be reused by a matching receive or publication while protected.
Mismatches remain errors and preserve existing bytes.

The `protectedDigests` arguments additionally support callers with external
consumers. Journal recovery unions the protection recorded in the intent with
the current list. A digest retained solely by that list follows the existing
retain semantics and does not generate a retry marker. Consumers outside the
descriptor protocol must coordinate their list with collection or choose
`retain`. Direct filesystem edits and writers using other protocols are outside
the cooperative guarantee.

### Exclusion and publication

A cooperating writer opens a persistent lock inode at
`.tclllama-catalog/lock` and passes its file descriptor to util-linux
`flock`. The kernel lock remains on the Tcl channel's open file description
after the utility exits. A second writer receives `TCLLLAMA CATALOG BUSY`,
including a reentrant call, another interpreter in the same process or a
different process. Both the catalog and the legacy registry use this lock.
The channel closes on return or error, and process exit releases the
descriptor. Keep the lock inode in place and require all writers for this
store to participate. The protocol does not coordinate old implementations,
external writers or other filesystems with different lock semantics.

`listModels` and `inspect` remain lock-free. They observe complete manifest
bytes across atomic renames. A manifest and its referenced blobs can be
observed at different points in a concurrent delete. Coordinate these
readers externally when they need a stable view or will open returned blob
paths later. `referenceCounts` requires the writer lock for a consistent
reference scan and can create lock bookkeeping in an existing store.

Publication first writes and renames a bounded intent into
`.tclllama-catalog/journal`, then writes and closes a binary stage beside
the final name. Renaming the stage commits a new or replacement manifest.
A delete journals its intent, then renames the manifest to a tombstone in
the same directory. This commits removal of the name before optional blob
cleanup. Each eligible blob unlink is a separate operation. Recovery
validates the journal and compares the visible name or tombstone to the
recorded digest before acting. It discards incomplete owned stages and can
retry interrupted cleanup. An invalid or inconsistent journal is preserved
for investigation. Other writers receive `TCLLLAMA CATALOG PENDING` until
recovery retires the intent. `.tclllama-catalog`, `.tclllama-publish` and
`.tclllama-delete` are reserved transaction names.

The protocol was verified against process termination during a mutation.
Tcl closes and renames files without requesting an fsync for each file and
directory. Atomic visibility and the tested recovery behavior give no
guarantee that a reported commit survives power loss or filesystem failure.

### Legacy registry and compatibility with Ollama

The legacy registry retains its Tcl signatures, named layout, and return
shapes. Download, direct manifest publication and deletion cooperate with
the catalog lock, validate the supported manifest representation, and use
the shared publisher or collector. Both `download_model` and `pullModel` enter one
`pullOperation`
before taking the writer lock. Legacy downloads retain replacement, the
library layout, model/tag result and support for metadata-only manifests.
The catalog API still requires weights. Both save exact response bytes
without appending a newline. HTTP errors now use bounded catalog codes.
Only transient failures retry. The request timeout also bounds blob GETs,
with idle reads capped at 30 seconds and blocks at 65536 bytes. Progress
reports byte counts. The standalone URL resolver is a formatting helper
and grants no redirect authority.

Use `pullModel` with separate store values and option dictionaries for
independent consumers, credentials and approved storage peers. Legacy
settings are captured at entry. Extra `download_model` arguments remain
ignored. A changed CDN address requires an explicit new binding.

Legacy manifest writers and deletion load `rl_json` on demand.
Legacy delete returns 1 after name removal,
including when cleanup is blocked. It requests collection and requires
external coordination of active consumers. Use catalog deletion with
explicit protection to pass active digests. `recover` is available through
the catalog for intents left by either writer.

At Ollama v0.40.18, `CopyModel` can treat a same-name copy as a no-op,
write to an existing destination and narrow a manifest list to available
children. The catalog rejects such collisions, verifies the complete
supported source, and copies exact flat bytes. Its explicit cleanup policy,
protection input and journal are local Tcl contracts. Ollama v2 manifests
and selection among runner-specific manifest children remain outside the
supported layouts.

## Inspect and receive blobs by digest

```tcl
::tclllama::catalog::inspectBlob store digest ?check? ?expectedSize?
::tclllama::catalog::receiveBlob store digest maxBytes readCmd ?options?
```

Both commands take a value from `openStore` and an exact
`sha256:<64 lowercase hexadecimal digits>`. They address the blob itself
and accept no caller-supplied store-relative pathname. A symlink or
unsupported node in the blob path is never followed.

### Inspect a blob

The result dict has `digest`, `path`, `check`, `expectedSize` and
`verification`. It includes `actualSize` when a regular file was found,
`actualDigest` when hashed, and `diagnostic` on a path or read error.

| Level | Behavior for a regular file |
| --- | --- |
| `existence` (default) | Reports `present` and observed size. Leaves any expectation unchecked and reads no blob bytes. |
| `size` | Reports `size` for an observed length or a matching expectation, and `size_mismatch` when a supplied count differs. |
| `digest` | Checks the optional expected size and then hashes the file. Reports `digest` or `digest_mismatch`. A size mismatch stops the check before hashing. |

All levels distinguish `missing`, `invalid_type` and `unreadable` when
applicable. `invalid_type` covers a link or unexpected node in the path.
`unreadable` reports a failed stat, hash or digest-provider operation
required by the chosen level. This is a lock-free observation. When a
caller needs to open the returned path later, it must coordinate with
deletion and other writers. An administrative HEAD adapter can use the
metadata-only level and decide which failures to expose.

### Receive a binary stream

The required `maxBytes` is the authorized upper bound for this transfer.
It and the optional `-size` value are canonical nonnegative decimal byte
counts through the signed 64-bit maximum. The default `-size` is empty
(unknown). A supplied `-size` must be at most `maxBytes`. A zero-size blob
is valid with its matching SHA-256 and an explicit end of input.

`readCmd` is a Tcl command prefix that receives one argument, the maximum
number of octets to return. It returns a two-element list `{chunk bytes}`
or the one-element list `{eof}`. Supply bytes from a binary channel or a
Tcl value with exactly one character per octet and values in 0–255. NUL,
non-UTF-8 bytes and every other octet are preserved. The requested count
is at most 65,536 and can include a one-byte probe at the length boundary.
A conforming producer keeps its own memory bounded. Empty chunks are
allowed. More than 64 consecutive empty chunks abort with `SOURCE`.
Only the explicit `eof` marker finalizes the stream.

The optional `-progress` command prefix receives one event dict with
`event`, `digest`, `expectedSize`, `maxBytes`, `receivedBytes` and
`chunkBytes`. `start` precedes reading, `progress` follows each nonempty
chunk accepted into the stage and digest, and `verify` follows verification
of the closed stage and any existing blob. Return `continue` or an empty
result to proceed, or `cancel` to abort before publication. There is no
post-commit progress event. The optional trusted `-control` prefix
receives `rename digest` before the publication attempt and
`committed digest` after a successful rename. Reuse invokes neither
phase. Control callback errors propagate. A committed callback error
can follow a successful publication.

All prefixes run synchronously in the invoking interpreter with the writer
lock held. Callbacks must complete normally without yielding and must leave
the store's files alone. A callback can inspect a blob. Reentry into a
writer for the same store, including recovery, fails with
`TCLLLAMA CATALOG BUSY`. The caller opens and closes its input channels
and owns any input buffering, deadlines and transport state. The receiver
closes its stage channel, retires its digest context, cleans up its stage and
releases the lock. A slow source holds the lock for its full duration.
These are per-transfer bounds. Global storage quotas and admission remain
application policy.

### Integrity, errors and recovery

A successful call returns `status published` or `status reused`, along with
`path`, `digest` and `size`. The receiver always reads and verifies the
input, including when the target already exists. It incrementally hashes
the stream, closes the stage, independently checks the closed file's size
and SHA-256, then verifies a cache hit or renames to the absent target.
Invalid destination bytes are preserved. The operation does not read or
write manifests. An unreferenced complete blob remains available for future
use.

Input and transfer errors use `TCLLLAMA BLOB` followed by `DIGEST`,
`OPTION`, `SOURCE`, `SIZE`, `LIMIT`, `CANCELLED`, `CALLBACK`, or
`INTEGRITY`. An integrity error adds `STREAM`, `STAGE` or `EXISTING` to
identify which bytes failed. The size error covers short and overlong input
relative to an exact declared size. The limit error covers the authorized
maximum. Tcl errors from a callback propagate with their Tcl options.
Other completion codes or invalid progress responses raise `CALLBACK`.
POSIX and provider errors can also propagate. A cleanup error can supersede
an earlier error.

`blobs/.tclllama-receive.part` is reserved for the incoming stage. Ordinary
failure or cancellation removes it. After a process dies, `recover`
discards that checked regular file and returns `receiveDiscarded 1`.
A new reception can clear a stale stage if no manifest intent is pending.
Recovery leaves complete blobs and unrelated files in place. If the process
fails after the rename, the blob remains available. A retry validates the
same bytes and can report `reused`. The receiver uses the shared Linux
writer lock and retains the existing atomic-visibility and power-loss
limits. There is no manifest journal for a single blob rename.

### Receive and query from tclsh

Save this example as `receive_blob.tcl`. With the installed package on
`TCLLIBPATH`, run `tclsh receive_blob.tcl store-root sha256:digest max-bytes input-path`.
Supply the canonical digest of the authorized file.

```tcl
package require Tcl 8.6
package require tclllama::catalog 0.1.0

##########
# ::readBlobChunk
#
# Description: Read from a caller-owned binary file channel.
# Syntax: ::readBlobChunk input limit
# Arguments: input - Open binary channel. limit - Positive maximum byte count.
# Returns: Chunk and binary data, or the one-element eof marker.
# Errors: Tcl read errors propagate.
# Side effects: Advances the input channel.
# Execution cycle: receiveBlob calls synchronously until eof or failure.
proc ::readBlobChunk {input limit} {
    set bytes [read $input $limit]
    if {$bytes eq {} && [eof $input]} {
        return {eof}
    }
    return [list chunk $bytes]
}

if {[llength $argv] != 4} {
    puts stderr "usage: tclsh receive_blob.tcl store-root sha256:digest max-bytes input-path"
    exit 2
}
lassign $argv root digest maxBytes source
set store [::tclllama::catalog::openStore $root]
set input [open [file normalize $source] rb]
try {
    puts [::tclllama::catalog::receiveBlob $store $digest $maxBytes [list readBlobChunk $input]]
} finally {
    close $input
}
puts [::tclllama::catalog::inspectBlob $store $digest]
```

### Compose from a received GGUF

Supply `-blob` with the exact authorized digest appearing in `FROM`:

```tcl
::tclllama::catalog::createModel $store example:local \
    "FROM $digest\nSYSTEM Use plain language." [dict create -blob $digest]
```

Creation derives the blob path from the store and verifies the digest and
the existing single-file GGUF structure under the writer lock. It reuses the
same bytes and adds the named manifest and optional Modelfile configuration.
Without `-blob`, a bare digest in `FROM` continues to select a **manifest**
digest. The HTTP adapter authorizes the source in its operator-selected
writable store. A client-supplied filename is only a GGUF label. See
[SERVER.md](SERVER.md#receive-blobs-and-create-local-models) for the
transport, source and execution limits.

### Integration boundaries

Local file import, pull and reception use the same closed-stage verification
and final blob rename. Import retains its source snapshot checks. Pull
retains its HTTP framing, retry and progress policy. Creation can select a
verified GGUF from the local blob directory without another transfer.
Push selects the blobs from a verified manifest and holds the same store
lock against deletion until remote readback. H2 owns binary body decoding and
must signal EOF only after the complete body. Its adapter can feed a
bounded synchronous source or an authorized completed spool. S3 owns
admission, authorization and the mapping of lookup and reception outcomes
to HEAD and POST. Neither transport framing nor HTTP codes are part of
these Tcl results.

## Import a local GGUF or create a derived model

```tcl
::tclllama::catalog::importGGUF store source destination ?options?
::tclllama::catalog::createModel store destination modelfile ?options?
```

Both commands take a value from `openStore` and a mutable destination name
with an optional tag. Alias destinations and digest pins are rejected. Use
the same name and layout rules as other catalog mutations. An import can
initialize an absent store. Derivation looks up and verifies a source in the
selected store. It accepts an existing name, a configured alias or an
unambiguous manifest digest under the same rules as `copyModel`.

| Option | Default | Meaning |
| --- | --- | --- |
| `-replace` | `0` | Permit replacement of a different manifest. |
| `-size` | Empty | Expected exact file length in bytes. Applies to file input. |
| `-digest` | Empty | Expected file digest in canonical `sha256:<64 lowercase hex digits>` form. Applies to file input. |
| `-file` | Empty | For `createModel`, explicitly authorize the exact path operand in `FROM`. For `importGGUF`, the positional source supplies that authorization. |
| `-blob` | Empty | For `createModel`, explicitly authorize the exact received GGUF digest in `FROM`. Mutually exclusive with `-file`. |

On success the result dict has `status` (`published` or `unchanged`),
`path` (absolute manifest path), `digest` (SHA-256 of its bytes) and
`weightsReused` (boolean). An identical manifest is `unchanged` after its
components have been verified or a missing component has been installed
from the authorized input. A distinct occupied destination raises
`TCLLLAMA CATALOG COLLISION` without `-replace 1`. A corrupt blob occupying
the required digest path blocks creation and is preserved.

### Import an authorized file

Save as `import_gguf.tcl` and run with the installed package on
`TCLLIBPATH`: `tclsh import_gguf.tcl /path/to/store /path/to/model.gguf team/model:base`.

```tcl
package require tclllama::catalog 0.1.0
if {[llength $argv] != 3} {
    puts stderr "usage: tclsh import_gguf.tcl store-root gguf-path name:tag"
    exit 2
}
lassign $argv root source destination
set store [::tclllama::catalog::openStore $root]
puts [::tclllama::catalog::importGGUF $store $source $destination]
```

File input is an explicitly authorized regular pathname outside the store.
Relative paths are relative to the process working directory. The profile
rejects symlinks, parent traversal, tilde expansion, glob characters and URI
schemes. File content determines the format. An extension is optional.
The source remains read-only. Direct import publishes one weight descriptor
with a GGUF format declaration and no explicit request overrides. To attach
configuration in the same transaction, use `createModel` with `-file` and a
matching `FROM` operand.

The writer copies binary data to a closed snapshot with bounded memory.
It checks length and observable path identity and timestamps across the copy
and source hash, then verifies that the snapshot matches the source length
and SHA-256. A caller can pin the expected size and digest. Keep the source
stable throughout the operation. These checks detect observable changes and
a copy that disagrees with the independent source hash. They do not lock the
source or protect against non-cooperating writers controlling its path.
Import temporarily needs space for a complete snapshot even on a cache hit.

The N5A reader checks the GGUF structure without loading weights. Import
requires a nonempty tensor directory and checks every declared tensor range
against the file length. Split models and files declaring a non-model
`general.type` are rejected. These checks validate the header, descriptors
and extent of tensor data. SHA-256 establishes the identity of the file bytes.
Inference compatibility still depends on model loading and execution.
Import leaves the stored GGUF bytes unchanged.

### Create a derived model

Save as `derive_model.tcl`, then run
`tclsh derive_model.tcl /path/to/store team/model:base team/model:chat` with
the installed package on `TCLLIBPATH`.

```tcl
package require tclllama::catalog 0.1.0
if {[llength $argv] != 3} {
    puts stderr "usage: tclsh derive_model.tcl store-root base-reference destination"
    exit 2
}
lassign $argv root base destination
set store [::tclllama::catalog::openStore $root]
::tclllama::catalog::normalize $base
set modelfile [format {FROM %s
SYSTEM """Answer in one sentence.
Use plain language."""
PARAMETER temperature 0.2
PARAMETER stop "<end>"
PARAMETER stop "<turn>"
} $base]
puts [::tclllama::catalog::createModel $store $destination $modelfile]
set record [::tclllama::catalog::inspect $store $destination digest]
puts [dict get $record configuration requested]
```

A trusted `-control` prefix receives `verified` with an empty digest
after verification and collision checks and before installing any new
configuration blobs. On manifest publication it receives `prepare`,
`rename` and `committed` with the manifest digest. Callbacks run under
the writer lock and their errors propagate. A confirmed manifest rename
can precede a failure. A completed content-addressed configuration blob
can survive an aborted name publication.

Derivation verifies every inherited descriptor and reads its existing
configuration before publication. It keeps the config descriptor, when
present, and the original layer order, digests and labels. New
configuration layers follow the inherited layers. The derived manifest records
`recipe.parentManifest`, the exact source manifest digest, and
`recipe.inheritedLayers`, the number of inherited layers excluding the
optional config descriptor. These fields are provenance. They do not keep
the parent's name alive or make its manifest a required blob. Existing
adapter, projector and draft descriptors can be inherited as verified bytes
without a claim that the combination can run. `copyModel` instead preserves
the exact manifest bytes, including any provenance already present.

### Modelfile profile and precedence

The input is a Tcl string containing at most 4 MiB of UTF-8. Directive names
are case-insensitive. Blank lines and lines beginning with `#` after
indentation are ignored. An unquoted operand runs to end of line and keeps
literal `#` characters. Double quotes delimit a single-line literal, and
triple double quotes delimit a literal that can span lines. CRLF becomes LF.
The first NUL or bare carriage return raises a syntax error with its one-based
source line, including within multiline literals.
Quoted content preserves spaces and line breaks. Backslashes, template
expressions and Tcl syntax are literal. The parser performs no substitutions
or execution and never reads a Modelfile or expands a filename on its own.

| Directive | Stored behavior |
| --- | --- |
| `FROM` | Required exactly once. With neither source option, the operand is a local catalog reference. With `-file` or `-blob`, it must match the explicitly supplied pathname or blob digest. Each option selects its own source mode. |
| `TEMPLATE`, `SYSTEM` | Last directive of each kind supplies a text layer, including an explicitly empty quoted value. Omission inherits the existing value. |
| `PARAMETER name value` | Scalar values are typed and the last occurrence wins. Repeated `stop` values form one ordered string array. Overridden keys replace the corresponding inherited values, including a complete replacement of the inherited `stop` array. Other keys are inherited. |
| `LICENSE` | Each occurrence adds a text layer. Inherited licenses remain in order, followed by the new licenses in directive order. |
| `MESSAGE role value` | `system`, `user` and `assistant` messages form one ordered JSON array. When present, the new array replaces the selected inherited history. |

Parameter names are case-sensitive. The supported signed 32-bit decimal
integers are `num_ctx`, `num_predict`, `repeat_last_n`, `seed` and `top_k`.
Finite JSON decimal numbers are accepted for `temperature`, `top_p`,
`min_p`, `repeat_penalty`, `presence_penalty` and `frequency_penalty`.
`stop` takes literal text. These are storage types. Runtime option ranges
and implementation support are checked separately by an inference caller.
Configuration groups are emitted in order of their first appearance.
Inherited layer positions and per-setting provenance are visible in
`inspect`. Its effective configuration remains `deferred`.

Syntax and directive errors carry `TCLLLAMA CATALOG MODELFILE class line`,
with a one-based directive line. File and storage diagnostics include
`PATH`, `NOT_FOUND`, `SOURCE_CHANGED`, `GGUF`, `INTEGRITY`, `UNSUPPORTED`
and `LIMIT` under `TCLLLAMA CATALOG`. POSIX, package and provider errors
can propagate.

### Commit and recovery

Creation holds the shared L1 writer lock through source validation and
commit. Closed blobs pass size and digest checks before a same-directory
rename. The prior manifest stays visible until the new manifest's rename.
An error after that rename may be reported even though the new manifest
is visible. Call `recover` to reconcile the intent and confirm the result.

`blobs/.tclllama-import.part` is reserved for the current import or
configuration payload. `recover` discards this stage and reports
`importDiscarded 1` when applicable. A later local creation may clear a
stale stage when no journal is pending. Published complete blobs remain
reusable after an interruption. Replacement does not collect old or shared
components. The writer uses Linux `flock` and the existing L1B journal
and atomic visibility rules, with the same lack of an fsync or power-loss
durability guarantee.

### Differences from Ollama v0.40.18

The shared syntax covers the six directives above. At revision
`924cc286cc592f49c481fa84e15fa60dbc75989e`, Ollama's parser can also resolve
paths relative to a Modelfile, expand globs, collect file sets and accept
repeated `FROM` for splits. This catalog accepts one explicit file or an
existing local model. Ollama's layer composer replaces selected layers and
flattens parameter objects. This catalog appends overrides to preserve
inherited positions and per-setting sources, including the L1 rule that
later inherited parameter layers win. Empty template and system overrides
are explicit values here. The parent digest is Tcl-Llama provenance.
Ollama can infer renderer or template defaults and rewrite some GGUF
metadata on its create path. This profile stores explicit overrides and
retains the source file bytes. See `parser/parser.go`, `create/manifest.go`
and `server/create.go` at the pinned revision.

`ADAPTER`, `PROJECTOR`, `DRAFT`, `RENDERER`, `PARSER`, `REQUIRES` and
`CAPABILITY` are unsupported directives in this profile. New split sets,
runtime-specific components, Safetensors conversion and weight
transformation or quantization need separate contracts. The command pair
has no HTTP create entry point and does not resolve remote models.

## Pull a flat manifest from a registry

`::tclllama::catalog::pullModel store reference ?options?` takes a store from
`openStore`, a named remote reference, and an options dictionary. A named
`@sha256:<hex>` pin checks the exact fetched manifest bytes. The remote
authority and repository come from the reference. The pull uses the Docker
registry GET paths for that repository's manifest tag and blobs. A standalone
digest is insufficient to select the remote repository and tag.

| Option | Default | Meaning |
| --- | --- | --- |
| `-destination` | Remote namespace, name and tag | Mutable local name. The registry layout maps it to its default host. The flat Ollama layout retains the remote host unless overridden. |
| `-replace` | `0` | Allow atomic replacement of a different local manifest. An identical manifest is verified and returned as `unchanged`. |
| `-scheme` | `https` | Registry transport. `http` is supported only for anonymous use on literal `127.0.0.1`, with an optional port. |
| `-cafile` | System bundle | PEM trust bundle. See [Registry TLS and authorization](#registry-tls-and-authorization). |
| `-auth` | Empty | Exact Bearer authorization for the `pull` operation. |
| `-progress` | Empty | Tcl command prefix receiving one event dictionary. |
| `-retries` | `2` | Additional full attempts per resource, from 0 to 8. |
| `-retryDelay` | `200` | Delay between attempts in milliseconds. |
| `-timeout` | `300000` | Positive request timeout in milliseconds. |
| `-idleTimeout` | Empty | Optional 1–300000 ms, at most `-timeout`. Covers the initial wait for a streamed GET body and gaps between blocks, including authorized storage. When omitted, the existing 30-second cap after streaming starts remains in effect. |
| `-maxBytes` | Empty | Optional nonnegative signed 64-bit cap on the sum of unique declared blob sizes. The plan is charged before fetching blobs. |
| `-redirects` | `4` | Shared redirect limit per resource attempt, from 0 through 4. Zero rejects all redirects. |
| `-storagePeers` | Empty | Per-pull dictionary mapping exact HTTPS storage origins to fixed IPv4 addresses for blob GETs only. |
| `-checkpoint` | Empty | Optional no-argument prefix. An error cancels at wire entry or a 25 ms wire poll. This profile admits one final CRLF-framed head up to 32 KiB. |
| `-control` | Empty | Trusted publication phase prefix receiving `prepare`, `rename` or `committed` and the manifest digest while locked. |

Save this example as `pull_store.tcl` and run it with the installed package on
`TCLLIBPATH`. Pass the explicit store root and registry reference. The
optional third argument selects the scheme for a loopback fixture.

```tcl
package require tclllama::catalog 0.1.0

##########
# ::reportPull
#
# Description: Print credited bytes and the current pull phase.
# Syntax: ::reportPull event
# Arguments: event - Structured pull event dictionary.
# Returns: continue to keep the pull running.
# Errors: Output channel failures propagate to the pull callback boundary.
# Side effects: Writes one Tcl list to stdout.
# Execution cycle: Runs synchronously at each pull event.
proc ::reportPull {event} {
    puts [list [dict get $event event] [dict get $event downloadedBytes] \
        [dict get $event reusedBytes] [dict get $event declaredBytes]]
    return continue
}

if {[llength $argv] ni {2 3}} {
    puts stderr "usage: tclsh pull_store.tcl store-root registry-reference ?scheme?"
    exit 2
}
lassign $argv root reference scheme
set options [dict create -progress ::reportPull]
if {$scheme ne {}} {
    dict set options -scheme $scheme
}
set store [::tclllama::catalog::openStore $root]
set result [::tclllama::catalog::pullModel $store $reference $options]
puts [list [dict get $result status] [dict get $result manifestDigest]]
```

### Events, verification and retry

Every event includes `remote`, `destination`, `manifestDigest`,
`declaredBytes`, `downloadedBytes`, `reusedBytes` and `publication`. The
manifest digest and totals become available after validation. Declared bytes
are the sum over distinct blobs. Downloaded bytes are credited after a
verified blob is installed. Reused bytes are credited after checking a
cached blob's size and digest. Raw progress for the current attempt is
available separately as `attemptBytes` and resets between attempts.

| Event | Additional information |
| --- | --- |
| `transfer_recovered` | A stale stage was discarded under the lock. |
| `resolve_manifest`, `manifest_resolved` | Resolution starts, then reports exact manifest identity and ordered `components`. |
| `component_check` | Digest, declared component bytes and observed cache verification. |
| `transfer_start`, `progress` | Blob digest, one-based attempt, declared component bytes and attempt bytes. |
| `retry` | Resource, digest if applicable, retry reason and next attempt. |
| `verify`, `blob_ready` | Evidence from checking the closed stage and installing the verified blob. |
| `publish` | Destination path before the journaled publication begins. |
| `terminal` | `published`, `unchanged`, `cancelled` or `error` and the error code when applicable. |

The callback runs synchronously. Return an empty string or `continue` to
proceed, or `cancel` to stop cooperatively at that event. Other results and
callback errors abort the operation. Manifest requests can be cancelled
before resolution, at retry boundaries and after validation. Blob requests
also offer cancellation between positive streaming reads. The terminal
callback runs after releasing the writer lock. Its result or error cannot
change the operation's outcome. A successful call returns the terminal
dictionary. A failure raises its Tcl error after terminal notification.
Argument validation occurs before the event lifecycle starts.

Pull uses full HTTP 200 responses with identity encoding. Both transport
profiles require Content-Length for a successful GET and enforce the
operation's byte limit. Partial responses and unsupported framing are rejected.
Manifest input is bounded at 4 MiB. Pull compares the closed manifest's
length and SHA-256 with the streamed bytes before parsing it or checking a pin.
A blob stage is bounded by its declared size.
Strict manifest validation precedes blob requests. Size and SHA-256 of the
closed stage must match before the blob is published. An invalid final
cache entry is preserved and blocks the operation.

Transport errors, truncated bodies and HTTP 408, 429 and 5xx can retry from
byte zero. A length-policy error, wrong digest, invalid manifest, unsupported
response or callback stop terminates the operation. The redirect loop has a
five-hop bound per attempt including the original request, apart from scoped
authentication replay. HTTP stays on loopback. By default, redirects must be
root-relative or absolute on the original origin. Registry credentials remain
restricted to the selected repository. Verified cached blobs can be reused.

### Optional HTTPS storage for blobs

A trusted operator can select up to eight storage origins per HTTPS pull.
Each key must be a canonical lowercase HTTPS origin with no trailing slash,
userinfo, fragment or wildcard. An explicit port is part of the key. Supply
one independently approved, canonical public IPv4 address per DNS name.
Do not derive this policy automatically from an untrusted Location. Check
the current storage operator and routing before replacing an expired binding.

```tcl
# storageHost and storageIPv4 come from trusted operator configuration.
set peers [dict create "https://$storageHost" $storageIPv4]
set result [::tclllama::catalog::pullModel $store $pinnedReference \
    [dict create -storagePeers $peers -maxBytes $budget]]
```

Only a blob GET can leave the registry. Each storage hop is checked again,
including absolute redirects between two approved peers. A root-relative
redirect stays on its current storage origin. Cycles, downgrades, ambiguous
paths and returns to the registry are rejected. Manifest and issuer requests
never inherit this permission. The storage client has a fresh wire interpreter,
no registry headers, cookies, token or challenge handler. It dials the numeric
address directly without a second DNS lookup. Host, SNI and certificate
verification still use the approved DNS name. Trust uses the pull CA bundle.

Use ASCII request targets with valid percent escapes. The storage URL limit
is 8192 characters. Unescaped fragments, backslashes, double slashes in paths,
encoded path separators and dot segments are outside this profile. The query
is forwarded verbatim, including ordering, duplicate keys and escape spelling.
Keep signed locations out of logs. A transient failure restarts at the registry,
under the same retry budget. Completion still requires a full body, declared
length and SHA-256 check before publication.

Private and special-use networks are excluded from public address bindings.
For isolated TLS tests, a registry at localhost or 127.0.0.1 with an explicit
port may authorize a different loopback origin on a nonprivileged port with
the exact address 127.0.0.1. No other internal destinations are supported.
The HTTP server defaults to zero redirects. Only the operator can bind
`redirects` and `storagePeers` to an exact HTTPS repository in `pullSources`.
See SERVER.md for separate worker, request and idle deadlines. Request
JSON never selects a trust policy or a byte budget. Run `python3 -B tests/storage_redirect.py` with the
installed package on TCLLIBPATH and Tcl 8.6 on PATH to test the policy locally.

### Publication and recovery

Pull holds the same writer lock as copy, delete, recovery and legacy
publication from before the manifest request through blob verification,
retries and manifest publication. Other writers receive `TCLLLAMA CATALOG
BUSY` during a long transfer. The prior manifest stays visible until
the replacement commits. Existing and newly verified complete blobs remain
available, including after an error or cancellation.

The sole pull stage is `blobs/.tclllama-pull.part`. Active attempts overwrite
it under the lock. Ordinary errors and cancellation discard it. After
abrupt process exit, `recover` discards that reserved regular file and returns
`transferDiscarded 1`. It also reconciles any manifest publication journal.
A later pull can discard the abandoned stage and restart if no manifest
journal is pending. A terminal error with `publication pending` indicates
that the journal determines the outcome. The L1B power-loss durability
limits still apply. Pull performs no global blob collection.

Future transfer concurrency could stage outside the writer lock, with an
explicit reservation protocol and revalidation of the destination and blob
references under lock before publication. The Linux validation uses
util-linux `flock`. A portable equivalent remains open.

### Registry and application boundaries

Like Ollama v0.40.18, pull resolves descriptors, verifies blobs and publishes
the manifest after the required bytes are ready. That revision also selects
manifest-list children, handles registry authentication challenges, can
download and resume ranged parts, and may prune superseded layers.
Tcl-Llama's pull covers the supported flat manifest profile, serial full
downloads, explicit replacement and conservative retention.

The registry client owns HTTP transport and request state. The store owns
locks, staged bytes, the journal and the named commit. The catalog owns
identity, verification, typed results and progress events. L2 can reuse the
strict descriptor validation and writer publication protocol. S3 can adapt
the catalog's Tcl result and progress events to the server's administrative
contract, with HTTP encoding still owned by the server layer.

## Transfer accounting and ownership

| Operation | Bytes and commitment |
| --- | --- |
| `importGGUF` | Copies an authorized file, compares the closed stage with the independently checked source and publishes the manifest after the complete blob is available. |
| `receiveBlob` | `receivedBytes` counts binary input for this call, including input used to prove reuse. The receiver checks the stream, the closed stage and any existing destination before returning `published` or `reused`. The input channel remains caller-owned. |
| `pullModel` | `attemptBytes` counts body bytes in the current blob attempt. `downloadedBytes` credits installed, verified blobs and `reusedBytes` credits verified cached blobs. The two add up to `declaredBytes` on success. |
| `pushModel` | `transmittedBytes` counts blob bytes handed to HTTP, including repeats. `confirmedBytes` and `confirmedBlobs` credit complete blobs identified by registry metadata, including reused blobs. Tag confirmation requires a separate GET of the manifest. |

Pull and push count distinct blob digests. Their totals exclude manifest
bodies, HTTP overhead and token exchanges. The writer lock covers each
publication. Recovery reconciles local journal intents and removes only
reserved local stages. Remote upload sessions and ambiguous tag writes are
resolved through registry responses and readback.

## Push a verified model

`::tclllama::catalog::pushModel store reference destination ?options?` takes
an explicit `openStore` value, a local model reference, and a fully qualified
remote `host[:port]/owner/model:tag`. The local reference may be a name, an
alias, a pinned name or an unambiguous manifest digest. The remote tag, local
reference, digest of the exact manifest bytes, and digest of each component
are distinct. The call verifies the strict local manifest and every descriptor
by size and SHA-256 under the cooperating writer lock before connecting. It
reads blob files in binary blocks up to 64 KiB and keeps the lock through
remote confirmation. The local manifest stays byte-identical. An application
must protect the store from writers outside the cooperating lock.

| Option | Default | Meaning |
| --- | --- | --- |
| `-scheme` | `https` | HTTPS requires explicit `-auth`. Set `http` for the anonymous literal `127.0.0.1` fixture profile. |
| `-auth` | Empty | Exact authorization for this registry, repository and `push` operation. |
| `-cafile` | System bundle | PEM CA bundle used for the registry and token issuer. |
| `-replace` | `0` | Allow PUT over a different manifest observed at the remote tag when set true. |
| `-progress` | Empty | Synchronous Tcl prefix receiving one event dictionary. |
| `-retries` | `2` | Additional whole-blob attempts (0–8). HTTP 408, 429, 5xx and interrupted transport are eligible. |
| `-retryDelay` | `200` | Delay between blob attempts in milliseconds. |
| `-timeout` | `300000` | Timeout for each HTTP request in milliseconds. |
| `-maxBytes` | Empty | Optional quota on declared bytes across distinct local blob digests. |
| `-maxTransmitBytes` | Empty | Optional blob body quota including retries and auth replay. Before each body starts, its full length must fit the remaining budget. |
| `-manifestBytes` | `4194304` | Maximum local publication and remote readback manifest bytes, in the range 1–4194304. |
| `-checkpoint` | Empty | Trusted prefix checked before each descriptor and during the bounded wire request. A raised error requests cancellation. |
| `-beginPublish` | Empty | Trusted, synchronous prefix invoked after the publish event and just before the manifest request. A raised error prevents the PUT. |

The tested profile sends flat catalog manifests using the Docker schema 2
media type. The loopback fixture accepts the flat, config-less envelopes
produced by local GGUF creation. Other registries may require a config
descriptor or reject catalog recipe fields. The client
checks each distinct blob with HEAD. A complete response must identify the
requested digest and its exact length. A missing blob starts an empty upload
with POST to `/v2/<repository>/blobs/uploads/`. A 202 must return a same-origin
Location under that upload path, with a single session identifier and an
omitted or `0-0` starting Range. The client streams one PUT with the digest
query and requires HTTP 201 with the same content digest, followed by HEAD.
Registry metadata confirms existence and identity under the protocol. It
does not independently prove stored bytes at an untrusted registry. The
fixture validates the received bytes independently. The client leaves any
unfinished session to registry policy.

An identical remote manifest is returned as `unchanged` after verifying
the blob prerequisites. A different digest is a collision unless replacement
was explicitly authorized. The client checks the tag before transferring
blobs and again immediately before the manifest PUT. This profile has no
registry-side compare-and-swap. Competing writers can change the tag between
checking, writing and reading it. A positive result means a GET of the tag
returned the exact digest with the expected media type. Confirmation describes
the observed tag at readback.

A definitive manifest rejection is reported with `publication rejected`.
When the reply is lost or ambiguous, the client reads the tag before deciding
the result and never automatically repeats the uncertain PUT. A matching
digest confirms publication. Otherwise it raises `TCLLLAMA PUSH UNCERTAIN`
with `publication uncertain`. A subsequent call reads the tag before writing
anything. If the digest already matches, it verifies blob prerequisites and
returns `unchanged`. Partial uploads are restarted from the beginning with a
new session. If an interruption occurs after a blob completes, the next HEAD
can confirm and reuse it. Complete blobs can also survive manifest rejection,
cancellation or process exit. The client keeps no upload journal and sends no
remote DELETE. Registry-side cleanup, tag races and durability are governed by
the registry.

### Push progress and errors

Every event includes `local`, `remote`, `manifestDigest`, `publication`,
`declaredBytes`, `transmittedBytes`, `confirmedBytes`, `reusedBytes`,
`reusedBlobs` and `retries`. Declared, confirmed and reused bytes count
each digest once. `transmittedBytes` counts the blob data handed to Tcl HTTP
across attempts, including authentication replays. It may include locally
buffered bytes. `attemptBytes` is the count for the current request body,
reset on each HTTP body replay. The terminal event adds `authRetries`
to count HTTP replays after Bearer challenges. `retries` counts blob restarts.

| Event | Additional information |
| --- | --- |
| `manifest_resolved` | The distinct component digests after strict local verification. |
| `transfer_start`, `progress` | Blob digest, bytes, one-based attempt and current attempt bytes. |
| `retry` | Blob digest, reason and next attempt. |
| `blob_ready` | Blob digest and whether it was reused without an upload attempt. |
| `publish` | Last callback boundary before sending the manifest. |
| `terminal` | Status `published`, `unchanged`, `cancelled` or `error`, and the error code when applicable. |

Return an empty string or `continue` to proceed, or `cancel` to stop
cooperatively. Callback errors and unexpected results stop the transfer with a
fixed `TCLLLAMA PUSH CALLBACK` error. A cancellation during upload can leave
an incomplete session or a completed blob. After the final publish callback,
the client resolves the manifest outcome even if a caller no longer needs the
result. The terminal callback runs after the transport and lock have closed,
and its return value and errors are ignored. Validation of arguments precedes
the event lifecycle. Successful calls return the terminal dictionary. Failed
calls raise an error after terminal notification. Representative codes are
`TCLLLAMA PUSH DESTINATION`, `COLLISION`, `INTEGRITY`, `REJECTED <status>`,
`UNCERTAIN`, `CANCELLED` and `CALLBACK` under the same prefix.
Local catalog integrity and lock errors keep their existing codes.

### Standalone loopback example

Start the controlled fixture with a newly created empty state directory and
note its printed port. Use a model in your separate synthetic fixture store.

```sh
mkdir /tmp/tclllama-fixture-registry
python3 tests/registry_fixture.py /tmp/tclllama-fixture-registry
```

Save the following Tcl program as `push_store.tcl`. Run it from any directory
with the installed catalog on `TCLLIBPATH`, passing the explicit store, local
model and port.

```tcl
package require tclllama::catalog 0.1.0

if {[llength $argv] != 3} {
    puts stderr "usage: tclsh push_store.tcl store-root local-model fixture-port"
    exit 2
}
lassign $argv root local port
set store [::tclllama::catalog::openStore $root]
set destination "127.0.0.1:$port/team/model:latest"
set settings [dict create -scheme http -replace 0]
set result [::tclllama::catalog::pushModel $store $local $destination $settings]
puts [list [dict get $result status] [dict get $result manifestDigest]]
```

## Registry TLS and authorization

The catalog HTTP client for pull and push configures Tcl HTTP in a private
interpreter with direct connections and no inherited proxies, cookies or
keepalive state. Explicitly sourcing the legacy `ollama_registry.tcl`
utility leaves the caller’s HTTPS registration alone. Its downloads use
the same scoped TLS validation with the system trust bundle. HTTPS requests require a peer
chain verified by Tcl TLS, plus independent
verification of the actual leaf certificate's DNS name or IP address with
`openssl x509`. DNS destinations use SNI. The client enables TLS 1.2 and
TLS 1.3 and leaves algorithm selection to Tcl TLS and its OpenSSL. The
`openssl` executable on PATH is used for leaf identity checking. Supply a
CA bundle with `-cafile`. If omitted, the implementation checks the system
bundle locations used by Fedora and Debian. Missing trust material,
unverifiable identities and certificate errors fail closed. This transport
has no client certificate option or insecure override.

Set `-auth` to a dictionary with exactly `registry` (the configured authority,
lowercase hostname and optional port), `repository` (`owner/model`),
`operation` (`pull` or `push`), `realm` (the exact HTTPS token endpoint
without query or fragment), `service` (issuer service identifier), and
`provider` (a trusted synchronous Tcl prefix). For example, an application
with a controlled HTTPS fixture can configure:

```tcl
set authority "localhost:$fixturePort"
set auth [dict create registry $authority repository team/model operation push \
    realm "https://$authority/token" service catalog-fixture provider ::fixtureCredentials]
set options [dict create -auth $auth -cafile $fixtureCa -replace 0]
```

Only after a matching Bearer challenge does the client invoke the provider
with a dictionary containing `registry`, `repository`, `operation`, `realm`,
`service` and `scope`. A pull requires exactly `repository:owner/model:pull`.
A push requires both `pull` (HEAD and manifest readback) and `push` within
that repository. The provider returns either `{token ... expiresAt ...}` with
absolute Unix seconds, or `{username ... password ...}` for Basic
authentication at the pinned token endpoint. The provider must authorize
the checked context, use trusted local code, and keep secrets out of command
prefixes, URLs and diagnostics. Each authentication failure omits server
response bodies and provider exception values. The client discards its token,
authorization state and HTTP interpreter before terminal notification.
The token endpoint accepts `token` or `access_token`, expires after the
positive `expires_in` in seconds (60 if omitted), and accepts an optional
UTC whole-second `issued_at`. The client renews a missing, expired or
rejected token through a matching 401, with at most one replay per request.
A second 401 or a 403 is terminal. The registry remains responsible for
enforcing scope.

The client sends Basic credentials only to the configured HTTPS issuer and
follows no issuer redirects. Bearer tokens are sent only to the scoped
registry origin and repository. Push follows no HTTP redirects and rejects
cross-origin upload locations, URL credentials, fragments and server-supplied
queries. Authenticated registry requests stay on the same origin and repository.
A permitted storage hop starts an anonymous request. HTTPS-to-HTTP downgrade is rejected. Auth and TLS failures are
reported under `TCLLLAMA REGISTRY AUTH` and `TCLLLAMA REGISTRY TLS`.

This is a tested loopback profile based on Docker Distribution Bearer
challenges and the OCI/Docker monolithic upload pattern. The Ollama reference
uses additional protocol features, including signed token requests and
upload modes built around PATCH, redirects or direct upload URLs. Official
Ollama signing, manifests with variant lists, partial upload resume, and
interoperability with deployed registries require separate verification.

An administrative adapter can use the Tcl result and event dictionaries to
report confirmed, rejected and uncertain publication, and use the cancellation
action to stop before commitment. The adapter selects and authorizes the store,
repository, action and provider before calling the catalog. It must keep the
credential context and internal paths out of client-facing diagnostics.

## Verified coverage and open profiles

The isolated integration suite exercises both flat layouts from blob receipt
through local creation, named copying, authenticated loopback push, pull and
recovery. It compares manifests and components byte for byte and tests
rejection, local corruption and an uncertain tag write. The accredited
providers are SHA-256 2.0 and Tcllib SHA-256 1.0.4 with `rl_json` 0.15.7
and 0.17.8. Store writers require Linux `flock`.

The transfer client still requires complete downloads and monolithic uploads.
Manifest indexes and variant selection, Ollama's signed token requests,
automatic storage discovery and IPv6 storage bindings remain outside the
verified profile. Server policy supplies authorization, response
encoding and error mapping. H2 owns incoming body framing. X1 owns execution
coordination and X2 owns admission and the active-model protection supplied
to deletion and recovery.
