# ========================================================================
# server_catalog.tcl
# Project: Tcl-Llama
# Module: Administrative catalog queries and mutations
# License: See LICENSE.
# Description: Register bounded HTTP catalog operations and project safe results.
# Public API: None. Sourced by server.tcl and by the dedicated X1 producer.
# Dependencies: Tcl 8.6, Tcl-Llama application, execution, JSON and catalog.
# Files: Reads or mutates operator-selected stores through dedicated X1 owners.
# Configuration: Independent admin and write settings, described in SERVER.md.
# Lifecycle: A disposable owner interpreter handles each admitted operation.
# Restrictions: Local flat catalogs only. Mutations do not grant inference leases.
# ========================================================================


##########
##########
## Namespace: ::tclllama::server::administration
## Description: Route bounded local catalog operations to dedicated X1 owners.
## Public API: None.
## Internal groups: Route admission, safe projection and owner execution.
## State: Script location and route quotas. One binary handoff per admitted upload.
##    The disposable job interpreter holds only the current mutation receipt phase.
## Dependencies: Tcl-Llama catalog, JSON and execution packages.
## Lifecycle: Route callbacks live with the server. Producer commands live with the job.
## Restrictions: Only operator-selected stores reach the worker.
namespace eval ::tclllama::server::administration {
    namespace export
    variable SCRIPT [file normalize [info script]]
    variable REQUEST_LIMITS {requestBytes 8192}
    variable RESPONSE_LIMITS {responseBytes 16384 values 1552 depth 8}
}


# ---------- Configuration and admission ----------

##########
# ::tclllama::server::administration::configure
#
# Description: Capture explicit administrative authorization at startup.
# Syntax: configure settings access
# Arguments: settings - Validated server configuration. access - admin, write or push.
# Returns: Bounded catalog store, or empty when that access is disabled.
# Errors: Invalid store or aliases propagate before listener creation.
# Side effects: Performs local store and alias path checks.
proc ::tclllama::server::administration::configure {settings access} {
    set root [dict get $settings ${access}Root]
    if {$root eq {}} {
        return {}
    }
    package require -exact tclllama::catalog 0.1.0
    set store [::tclllama::catalog::openStore $root [dict get $settings ${access}Aliases] \
        [dict get $settings ${access}Layout] administrative]
    if {$access eq "write"} {
        dict set store limits hashBytes 268435456
        dict set store limits ggufPrefixBytes 8388608
    }
    return $store
}

##########
# ::tclllama::server::administration::owner
#
# Description: Describe the dedicated worker for a catalog job kind.
# Syntax: owner kind
# Arguments: kind - administration or mutation.
# Returns: One trusted X1 owner specification.
# Errors: None expected.
# Side effects: None.
proc ::tclllama::server::administration::owner {kind} {
    variable SCRIPT
    return [dict create kinds [list $kind] file $SCRIPT]
}

##########
# ::tclllama::server::administration::routes
#
# Description: Register catalog queries and blob existence checks.
# Syntax: routes app service
# Arguments: app and service - Owning application and server identities.
# Returns: Application route registration result.
# Errors: Registration errors propagate.
# Side effects: Registers four route keys before listener startup.
proc ::tclllama::server::administration::routes {app service} {
    variable RESPONSE_LIMITS
    foreach method {GET HEAD} {
        ::tclllama::application::route $app $method /api/tags \
            [list [namespace current]::request $service tags] \
            [dict create limits $RESPONSE_LIMITS]
    }
    ::tclllama::application::route $app HEAD {/api/blobs/{digest}} \
        [list [namespace current]::request $service headBlob] [dict create limits $RESPONSE_LIMITS]
    set fields {model {type string required 1} verbose {type boolean}}
    return [::tclllama::application::route $app POST /api/show \
        [list [namespace current]::request $service show] \
        [dict create body json schema [dict create fields $fields unknown reject] \
            limits [dict merge $RESPONSE_LIMITS {requestBytes 1024}] requestValues 8]]
}

##########
# ::tclllama::server::administration::writeRoutes
#
# Description: Register local copy, deletion, blob method metadata and creation.
# Syntax: writeRoutes app service settings
# Arguments: app and service - Owning identities; settings - Validated server settings.
# Returns: Empty string.
# Errors: Route registration errors propagate.
# Side effects: Registers four route keys before startup. H2 admits blob uploads.
proc ::tclllama::server::administration::writeRoutes {app service settings} {
    variable REQUEST_LIMITS
    variable RESPONSE_LIMITS
    set required {type string required 1}
    set verifyMs {}
    if {[dict get $settings blobBytes]} {
        set verifyMs [expr {[dict get $settings catalogVerifyMs] + 1000}]
    }
    foreach {method operation fields} [list POST copy \
            [dict create source $required destination $required] DELETE delete \
            [dict create model $required]] {
        ::tclllama::application::route $app $method /api/$operation \
            [list [namespace current]::request $service $operation] \
            [dict create body json schema [dict create fields $fields unknown reject] \
                limits [dict merge $RESPONSE_LIMITS {requestBytes 1024}] requestValues 8 \
                responseMs [expr {$operation eq "copy" ? $verifyMs : {}}]]
    }
    set limits [dict merge $RESPONSE_LIMITS $REQUEST_LIMITS]
    ::tclllama::application::route $app POST {/api/blobs/{digest}} \
        [list [namespace current]::request $service receiveBlob] \
        [dict create body blob limits $limits]
    set fields [dict create model $required from {type string} files {type object} \
        template {type string} system {type string} parameters {type object} \
        license {type array} messages {type array} stream {type boolean}]
    ::tclllama::application::route $app POST /api/create \
        [list [namespace current]::request $service create] \
        [dict create body json schema [dict create fields $fields unknown reject] \
            limits $limits requestValues 512 responseMs $verifyMs]
    return {}
}

##########
# ::tclllama::server::administration::request
#
# Description: Admit one local catalog operation using its authorized store.
# Syntax: request service operation request
# Arguments: service - Server identity. operation - Catalog operation.
#    request - Prepared application request carrying typed JSON, octets or no body.
# Returns: Fixed application error or an X1 fixed JSON descriptor.
# Errors: Malformed selectors return 400. Busy or retiring owners return 503.
# Side effects: Allocates a job ID for an available worker of the required kind.
# Processing flow: P1. Choose the authorized store and bounded arguments.
#    P2. Admit a job only while the designated owner is free.
# Execution cycle: Synchronous route callback on the listener interpreter. Catalog I/O
#    occurs only after admission on the job interpreter.
proc ::tclllama::server::administration::request {service operation request} {
    upvar #0 ::tclllama::server::instances($service) instance
    # --- P1. Select the store and extract request arguments
    if {$operation eq "receiveBlob"} {
        return [failure 500 internal]
    }
    set kind administration
    set store [dict get $instance adminStore]
    set fields {model}
    switch -- $operation {
        tags - headBlob - create {set fields {}}
        copy {set fields {source destination}}
    }
    if {$operation in {copy delete create}} {
        set kind mutation
        set store [dict get $instance writeStore]
    }
    set arguments {}
    if {[llength $fields]} {
        set values [lindex [dict get $request data] 1]
    }
    foreach field $fields {
        set reference [lindex [dict get $values $field] 1]
        if {[string length $reference] > 512 ||
                [catch {::tclllama::catalog::normalize $reference}]} {
            return [failure 400 invalidRequest]
        }
        lappend arguments $reference
    }
    if {$operation eq "show"} {
        lappend arguments [expr {[dict exists $values verbose] &&
            [lindex [dict get $values verbose] 1]}]
    }
    switch -- $operation {
        headBlob {lappend arguments [string range [dict get $request target] 11 end]}
        create {lappend arguments [lindex [dict get $request data] 1]}
    }

    # --- P2. Select a verification budget and admit only to an available owner
    set settings [dict get $instance settings]
    set runMs 4000
    if {$operation in {copy create} && [dict get $settings blobBytes]} {
        set runMs [dict get $settings catalogVerifyMs]
    }
    return [job $service $kind $store $operation $arguments $runMs]
}

##########
# ::tclllama::server::administration::job
#
# Description: Build a job descriptor only while the designated owner is available.
# Syntax: job service kind store operation arguments runMs ?mode? ?projectCmd?
# Arguments: service - Server identity; kind - X1 owner kind; store - Authorized catalog.
#    operation and arguments - Private producer inputs; runMs - Dispatch-to-terminal budget;
#    mode - fixed by default or stream; projectCmd - Optional trusted projection prefix.
# Returns: Fixed HTTP 503 descriptor or fixed X1 execution descriptor.
# Errors: Executor query errors propagate.
# Side effects: Allocates a service-local monotonic job identifier on admission.
proc ::tclllama::server::administration::job {
    service kind store operation arguments runMs {mode fixed} {projectCmd {}}
} {
    upvar #0 ::tclllama::server::instances($service) instance
    set executor [dict get $instance executor]
    set execution [$executor info]
    set owner [dict get $execution owners $kind]
    if {[dict get $instance state] ne "running" || [dict get $execution state] ne "open" ||
            [dict get $execution queueCount] || [dict get $owner id] ne {} ||
            [dict get $owner fault]} {
        return [failure 503 unavailable]
    }
    dict incr instance jobId
    set payload [encoding convertto utf-8 [list $operation $store {*}$arguments]]
    set job [dict create id [dict get $instance jobId] kind $kind \
        runTimeout $runMs data $payload]
    if {$projectCmd eq {}} {
        set projectCmd [list [namespace current]::project $kind]
    }
    return [list executionJson 200 $executor $job $mode $projectCmd]
}


# ---------- Binary ingress and storage reservation ----------

##########
# ::tclllama::server::administration::uploadProfile
#
# Description: Compute the exact-route transport profile for a writable service.
# Syntax: uploadProfile service settings
# Arguments: service - Server identity; settings - Validated startup settings.
# Returns: H2 binary ingress settings and its trusted admission prefix.
# Errors: None for validated settings.
# Side effects: None.
proc ::tclllama::server::administration::uploadProfile {service settings} {
    set bytes [dict get $settings blobBytes]
    if {!$bytes} {
        set bodyMs [dict get $settings bodyMs]
        return [dict create bytes [expr {min(8192, [dict get $settings bodyBytes])}] \
            bodyMs $bodyMs idleMs $bodyMs responseMs 5000 \
            openCmd [list [namespace current]::openUpload $service 4000]]
    }
    set bodyMs [dict get $settings blobTransferMs]
    set verifyMs [dict get $settings catalogVerifyMs]
    return [dict create bytes $bytes bodyMs $bodyMs idleMs [dict get $settings blobIdleMs] \
        responseMs [expr {$verifyMs + 1000}] openCmd \
        [list [namespace current]::openUpload $service [expr {$bodyMs + $verifyMs}]]]
}

##########
# ::tclllama::server::administration::openUpload
#
# Description: Admit exactly one upload using the mutation owner and reserve its stage quota.
# Syntax: openUpload service runMs request profile
# Arguments: service - Owning server; runMs - X1 run budget in milliseconds;
#    request - Validated H2 head and identities; profile - Route-specific ingress limits.
# Returns: The binary handoff prefix, or empty after an HTTP rejection.
# Errors: Invalid media returns 400 or 415; exhausted admission returns 503.
#    Unexpected submission errors propagate to H2 after releasing the handoff.
# Side effects: Reserves the declared Content-Length or the full chunked ceiling.
#    The single X1 mutation owner holds that logical quota through independent release.
#    L2B exclusively acquires the store lock and owns its reserved stage and SHA-256.
# Processing flow: P1. Validate the media and select the reservation.
#    P2. Bind the handoff to one admitted execution and unwind failed admission.
# Execution cycle: H2 calls this once at head completion, before delivering body octets.
proc ::tclllama::server::administration::openUpload {service runMs request profile} {
    variable RESPONSE_LIMITS
    upvar #0 ::tclllama::server::instances($service) instance
    set listener [dict get $request listener]
    set id [dict get $request id]
    set app [dict get $instance app]

    # --- P1. Check media before allocating the shared transfer
    try {
        ::tclllama::application::contentType [dict get $request headers] blob
    } trap {TCLLLAMA APPLICATION REQUEST} {message options} {
        ::tclllama::application::respondError $listener $id [lindex [dict get $options -errorcode] 3]
        return {}
    }
    set size {}
    set reservation [dict get $profile bytes]
    if {[dict get $request framing] eq "length"} {
        set size [dict get $request length]
        set reservation $size
    }
    set digest [string range [dict get $request target] 11 end]

    # --- P2. Reserve a process-unique handoff tied to the X1 delivery receipt
    set mailbox [tsv::incr tclllama-upload serial]
    tsv::set tclllama-upload $mailbox {}
    set admitted 0
    try {
        set descriptor [job $service mutation [dict get $instance writeStore] receiveBlob \
            [list $digest $size $reservation $mailbox] $runMs]
        ::tclllama::application::deliver $app $listener $id [dict get $request connection] \
            $RESPONSE_LIMITS $descriptor
        set admitted [expr {[::tclllama::http::phaseOf $listener $id] eq "body"}]
        if {$admitted} {
            return [list [namespace current]::uploadHandoff $mailbox]
        }
        return {}
    } finally {
        if {!$admitted} {
            tsv::unset tclllama-upload $mailbox
        }
    }
}

##########
# ::tclllama::server::administration::uploadHandoff
#
# Description: Maintain the listener side of a single binary credit slot.
# Syntax: uploadHandoff mailbox operation ?bytes complete?
# Arguments: mailbox - Unique live transfer key; operation - credit, offer or close;
#    bytes - At most 8192 binary octets; complete - H2's explicit framing receipt.
# Returns: Credit availability for credit, otherwise empty.
# Errors: The listener must hold credit before offering each binary block.
# Side effects: Shares the block or removes the handoff. No filesystem I/O.
# Execution cycle: H2 invokes this during body parsing, credit checks and request retirement.
proc ::tclllama::server::administration::uploadHandoff {mailbox operation args} {
    switch -- $operation {
        credit {return [expr {[tsv::get tclllama-upload $mailbox] eq {}}]}
        offer {
            if {[tsv::get tclllama-upload $mailbox] ne {}} {
                error "upload handoff has no credit"
            }
            tsv::set tclllama-upload $mailbox $args
        }
        close {tsv::unset tclllama-upload $mailbox}
        default {error "unknown upload handoff operation"}
    }
    return {}
}


# ---------- Path-free HTTP projection ----------

##########
# ::tclllama::server::administration::failure
#
# Description: Build a fixed failure without copying a catalog diagnostic.
# Syntax: failure status code
# Arguments: status - HTTP status. code - Static public error label.
# Returns: Fixed JSON descriptor.
# Errors: None expected.
# Side effects: None.
proc ::tclllama::server::administration::failure {status code} {
    return [list json $status [list object [list error [list string $code]]]]
}

##########
# ::tclllama::server::administration::summary
#
# Description: Copy catalog identity, status and size from an L1A record.
# Syntax: summary record
# Arguments: record - One catalog record or failed list row.
# Returns: Dict of typed name, identity, manifest and verification fields.
# Errors: Missing mandatory record fields are programming errors.
# Side effects: None.
proc ::tclllama::server::administration::summary {record} {
    set identity [dict get $record requested]
    if {[dict get $identity canonical] eq {}} {
        set identity [dict get $record identity]
    }
    set canonical [dict get $identity canonical]
    set display [::tclllama::catalog::displayName $identity]
    set name [list string $display]
    set row [dict create model $name name $name canonical [list string $canonical] \
        status [list string [dict get $record status]] verification {string size} \
        details {object {}}]
    if {[dict exists $record identity]} {
        dict set row resolved [list string [dict get $record identity canonical]]
        dict set row digest [list string [dict get $record identity manifestDigest]]
        dict set row modified_at [list string \
            [clock format [dict get $record manifest mtime] -gmt 1 -format {%Y-%m-%dT%H:%M:%SZ}]]
        set bytes 0
        foreach component [dict get $record components] {
            incr bytes [dict get $component size]
        }
        dict set row size [list number $bytes]
        if {[dict exists $record manifest format] && [dict get $record manifest format] eq "gguf"} {
            dict set row details {object {format {string gguf}}}
        }
    }
    set aliases {}
    if {[dict exists $record aliasChain]} {
        foreach alias [dict get $record aliasChain] {
            lappend aliases [list string $alias]
        }
    }
    dict set row alias_chain [list array $aliases]
    return $row
}

##########
# ::tclllama::server::administration::ggufValue
#
# Description: Project a selected native GGUF value into JSON.
# Syntax: ggufValue field
# Arguments: field - Type-tagged scalar or array summary.
# Returns: Typed JSON node, or empty for scalar values outside the projection.
# Errors: Invalid field shape is a programming error.
# Side effects: None.
proc ::tclllama::server::administration::ggufValue {field} {
    if {[dict get $field type] eq "array"} {
        return [list object [dict create element_type [list string [dict get $field element_type]] \
            count [list number [dict get $field count]]]]
    }
    set value [dict get $field value]
    switch -- [dict get $field type] {
        string {return [list string $value]}
        bool {return [list boolean [expr {$value ? {true} : {false}}]]}
        default {
            if {[string is entier -strict $value]} {
                return [list number $value]
            }
        }
    }
    return {}
}

##########
# ::tclllama::server::administration::details
#
# Description: Copy declarations, GGUF reader observations and profile status.
# Syntax: details record verbose
# Arguments: record - Detailed catalog record. verbose - Boolean for extended GGUF fields.
# Returns: Typed show response containing ordered component summaries.
# Errors: Invalid record shape is a programming error.
# Side effects: None.
proc ::tclllama::server::administration::details {record verbose} {
    set row [summary $record]
    set components {}
    foreach component [dict get $record components] {
        set entry {}
        foreach key {position role digest verification} {
            dict set entry $key [list string [dict get $component $key]]
        }
        dict set entry size [list number [dict get $component size]]
        lappend components [list object $entry]
    }
    dict set row components [list array $components]

    set declared {}
    if {[dict exists $record declaredCapabilities type] &&
            [dict get $record declaredCapabilities type] eq "array"} {
        foreach claim [dict get $record declaredCapabilities value] {
            if {[dict get $claim type] eq "string" &&
                    [dict get $claim value] in {completion vision tools insert embedding thinking}} {
                set value [list string [dict get $claim value]]
                if {$value ni $declared} {
                    lappend declared $value
                }
            }
        }
    }
    dict set row declared_capabilities [list array $declared]
    dict set row accredited_profiles {array {}}
    set metadata {}
    set observations {}
    set haveWeights 0
    if {[dict exists $record gguf entries]} {
        foreach entry [dict get $record gguf entries] {
            set observation {}
            foreach key {digest role status} {
                dict set observation $key [list string [dict get $entry $key]]
            }
            if {[dict get $entry status] eq "read"} {
                set fields {}
                set types {}
                dict for {key field} [dict get $entry fields] {
                    set node [ggufValue $field]
                    if {$node ne {}} {
                        dict set fields $key $node
                        dict set types $key [list string [dict get $field type]]
                    }
                }
                if {!$haveWeights && [dict get $entry role] eq "weights"} {
                    set metadata $fields
                    set haveWeights 1
                    dict set row details [list object {format {string gguf}}]
                }
                set info {}
                dict for {key number} [dict get $entry info] {
                    dict set info $key [list number $number]
                }
                dict set observation header [list object $info]
                dict set observation keys_truncated [list boolean \
                    [expr {[dict get $entry keysTruncated] ? {true} : {false}}]]
                if {$verbose} {
                    dict set observation fields [list object $fields]
                    dict set observation field_types [list object $types]
                }
            }
            lappend observations [list object $observation]
        }
    }
    dict set row model_info [list object $metadata]
    dict set row observed [list object [dict create inference {string unknown} \
        projector_compatibility {string unknown} gguf [list array $observations]]]
    return [list object $row]
}


# ---------- X1 producer and result handling ----------

##########
# ::tclllama::server::administration::query
#
# Description: Run a read-only L1A query and translate expected lookup failures.
# Syntax: query operation store ?reference? ?verbose?
# Arguments: operation - tags or show. store - Authorized read-only store.
#    reference - Model selector for show. verbose - Show extended metadata, default false.
# Returns: Fixed JSON descriptor.
# Errors: Unexpected storage or package errors become a generic 500.
# Side effects: Reads selected local files in the administrative owner.
proc ::tclllama::server::administration::query {operation store {reference {}} {verbose 0}} {
    try {
        if {$operation eq "tags"} {
            set models {}
            foreach record [::tclllama::catalog::listModels $store] {
                lappend models [list object [summary $record]]
            }
            return [list json 200 [list object [list models [list array $models]]]]
        }
        set record [::tclllama::catalog::inspect $store $reference size 1]
        return [list json 200 [details $record $verbose]]
    } trap {TCLLLAMA CATALOG NOT_FOUND} {} {
        return [failure 404 notFound]
    } trap {TCLLLAMA CATALOG DIGEST} {} {
        return [failure 404 notFound]
    } trap {TCLLLAMA CATALOG REFERENCE} {} {
        return [failure 400 invalidRequest]
    } trap {TCLLLAMA CATALOG AMBIGUOUS} {} {
        return [failure 409 ambiguousReference]
    } trap {TCLLLAMA CATALOG ALIAS} {} {
        return [failure 409 ambiguousReference]
    } trap {TCLLLAMA CATALOG LIMIT} {} {
        return [failure 413 quotaExceeded]
    } on error {} {
        return [failure 500 catalogUnavailable]
    }
}

##########
# ::tclllama::server::administration::project
#
# Description: Return a vetted terminal result to the fixed JSON application bridge.
# Syntax: project kind event data
# Arguments: kind - Catalog job kind. event - Terminal X1 event.
#    data - Bounded worker result bytes.
# Returns: HTTP status and typed JSON node.
# Errors: Invalid successful payload is a producer contract failure.
# Side effects: None.
proc ::tclllama::server::administration::project {kind event data} {
    set outcome [dict get $event outcome]
    if {$outcome ne "ok"} {
        set code unavailable
        if {$kind eq "mutation"} {
            set code [expr {$outcome eq "cancelled" ? "cancelled" : "outcomeUnknown"}]
        }
        return [lrange [failure 503 $code] 1 end]
    }
    return [lrange [encoding convertfrom utf-8 $data] 1 end]
}

# ---------- Mutation result and commit boundary ----------

##########
# ::tclllama::server::administration::mutationPhase
#
# Description: Track the point at which a named local effect can occur.
# Syntax: mutationPhase phase digest
# Arguments: phase - verified, prepare, rename or committed.
#    digest - Manifest/blob digest, or empty at verified.
# Returns: Empty string.
# Errors: A checkpoint or entry into the effect boundary can propagate cancellation.
# Side effects: Records progress in this disposable job interpreter.
# Execution cycle: Synchronous callback under the writer lock. The first prepare
#    or rename closes the cancellation window for the name or blob publication.
proc ::tclllama::server::administration::mutationPhase {phase digest} {
    variable mutation
    if {$phase eq "verified"} {
        return [::tclllama::execution::checkpoint]
    }
    if {$phase in {prepare rename} && $mutation eq {}} {
        ::tclllama::execution::beginEffect
    }
    set mutation [list $phase $digest]
    return {}
}

##########
# ::tclllama::server::administration::mutationReply
#
# Description: Project a confirmed name change and optional cleanup details.
# Syntax: mutationReply result
# Arguments: result - Catalog receipt or a confirmed name change with cleanup pending.
# Returns: Fixed JSON descriptor without storage paths or diagnostics.
# Errors: Invalid internal receipts are programming errors.
# Side effects: None.
proc ::tclllama::server::administration::mutationReply {result} {
    set fields [dict create status [list string [dict get $result status]] \
        digest [list string [dict get $result digest]]]
    if {[dict exists $result weightsReused]} {
        set reused [expr {[dict get $result weightsReused] ? "true" : "false"}]
        dict set fields weights_reused [list boolean $reused]
    }
    if {[dict exists $result cleanup]} {
        set cleanup [dict get $result cleanup]
        dict set fields cleanup [list string $cleanup]
        if {$cleanup eq "pending"} {
            dict set fields recovery_required {boolean true}
        }
    }
    if {[dict exists $result diagnostic]} {
        set reason collectionBlocked
        if {[dict get $result diagnostic code] eq {TCLLLAMA CATALOG LIMIT}} {
            set reason quotaExceeded
        }
        dict set fields cleanup_error [list string $reason]
    }
    if {[dict exists $result removed]} {
        set removed {}
        foreach digest [dict get $result removed] {
            lappend removed [list string $digest]
        }
        dict set fields removed [list array $removed]
        set retained {}
        dict for {digest reason} [dict get $result retained] {
            dict set retained $digest [list string $reason]
        }
        dict set fields retained [list object $retained]
    }
    return [list json 200 [list object $fields]]
}

##########
# ::tclllama::server::administration::mutate
#
# Description: Execute one local write and classify its transaction outcome.
# Syntax: mutate operation store args
# Arguments: operation - copy, delete, receiveBlob or create. store - Writable catalog.
#    args - Arguments extracted by request for the selected operation.
# Returns: Fixed JSON descriptor with a safe receipt or static failure.
# Errors: Pre-effect X1 cancellation propagates to the terminal frame.
# Side effects: May publish a blob or manifest, or remove a name and collect its candidates.
# Processing flow: P1. Invoke the authorized catalog operation. P2. Classify
#    failures using the recorded transaction phase. P3. Return the safe receipt.
proc ::tclllama::server::administration::mutate {operation store args} {
    variable mutation {}
    set controlCmd [namespace current]::mutationPhase
    # --- P1. Delegate to the catalog writer
    try {
        switch -- $operation {
            copy {set result [::tclllama::catalog::copyModel $store {*}$args $controlCmd]}
            delete {
                set result [::tclllama::catalog::deleteModel $store {*}$args collect {} $controlCmd]
            }
            receiveBlob {return [receive $store {*}$args $controlCmd]}
            create {set result [create $store {*}$args $controlCmd]}
        }
    } trap {EXECUTION PRODUCER CANCEL} {message options} {
        return -options $options $message
    } on error {message options} {
        # --- P2. Classify the failure using the witnessed phase
        lassign $mutation phase digest
        switch -- $phase {
            committed {
                if {$operation eq "receiveBlob"} {
                    return {empty 201}
                }
                set status [expr {$operation eq "delete" ? "deleted" : "published"}]
                return [mutationReply [dict create status $status digest $digest cleanup pending]]
            }
            rename {return [failure 503 outcomeUnknown]}
            prepare {return [failure 503 recoveryRequired]}
        }
        switch -- [lrange [dict get $options -errorcode] 0 2] {
            {TCLLLAMA CATALOG NOT_FOUND} -
            {TCLLLAMA CATALOG DIGEST} {return [failure 404 notFound]}
            {TCLLLAMA CATALOG REFERENCE} -
            {TCLLLAMA CATALOG MODELFILE} -
            {TCLLLAMA BLOB SIZE} {return [failure 400 invalidRequest]}
            {TCLLLAMA CATALOG GGUF} {return [failure 400 invalidGGUF]}
            {TCLLLAMA BLOB INTEGRITY} {
                if {[dict get $options -errorcode] eq {TCLLLAMA BLOB INTEGRITY STREAM}} {
                    return [failure 400 digestMismatch]
                }
                return [failure 409 invalidBlob]
            }
            {TCLLLAMA CATALOG COLLISION} {return [failure 409 destinationExists]}
            {TCLLLAMA CATALOG AMBIGUOUS} -
            {TCLLLAMA CATALOG ALIAS} {return [failure 409 ambiguousReference]}
            {TCLLLAMA CATALOG DUPLICATE_KEY} -
            {TCLLLAMA CATALOG INTEGRITY} -
            {TCLLLAMA CATALOG FORMAT} -
            {TCLLLAMA CATALOG UNSUPPORTED} {return [failure 409 invalidManifest]}
            {TCLLLAMA CATALOG LIMIT} -
            {TCLLLAMA BLOB LIMIT} {return [failure 413 quotaExceeded]}
            {TCLLLAMA CATALOG BUSY} {return [failure 503 unavailable]}
            {TCLLLAMA CATALOG PENDING} -
            {TCLLLAMA CATALOG RECOVERY} {return [failure 503 recoveryRequired]}
            default {return [failure 500 catalogUnavailable]}
        }
    }
    # --- P3. Project a successful named mutation
    return [mutationReply $result]
}


# ---------- Blob and recipe adapters ----------

##########
# ::tclllama::server::administration::headBlob
#
# Description: Probe a canonical digest in the authorized read store.
# Syntax: headBlob store digest
# Arguments: store - Read catalog. digest - Canonical SHA-256 name.
# Returns: Empty 200 for a regular file, or a path-free error descriptor.
# Errors: Missing is 404. A nonregular path or stat failure is 409 or 500.
# Side effects: Stats the blob without hashing it or locking out writers.
proc ::tclllama::server::administration::headBlob {store digest} {
    set found [::tclllama::catalog::inspectBlob $store $digest]
    switch -- [dict get $found verification] {
        present {return {empty 200}}
        missing {return [failure 404 notFound]}
        invalid_type {return [failure 409 invalidBlob]}
        default {return [failure 500 catalogUnavailable]}
    }
}

##########
# ::tclllama::server::administration::readUpload
#
# Description: Read one binary block and acknowledge the previous block after it was staged.
# Syntax: readUpload mailbox maximum
# Arguments: mailbox - Unique transfer key; maximum - L2B's current fragment bound.
# Returns: A binary chunk pair or eof, only after H2 accepted the final delimiter.
# Errors: X1 cancellation, retired input or a fragment beyond the reservation.
# Side effects: Frees the single credit on the next source call, after L2B has
#    written and hashed the previous block. Performs no socket access.
# Processing flow: P1. Acknowledge the staged offer. P2. Wait for the next offer or cancellation.
# Execution cycle: Called synchronously by L2B on the worker while holding the store lock.
#    A 1 ms sleep between empty polls leaves the listener and inference owners independent.
proc ::tclllama::server::administration::readUpload {mailbox maximum} {
    variable uploadState
    ::tclllama::execution::checkpoint

    # --- P1. Return credit only after L2B accepted the preceding offer
    if {$uploadState eq "complete"} {
        return eof
    }
    if {$uploadState eq "staged"} {
        tsv::lock tclllama-upload {
            if {[tsv::exists tclllama-upload $mailbox]} {
                tsv::set tclllama-upload $mailbox {}
            }
        }
    }

    # --- P2. Wait without entering the owner event loop
    while {1} {
        ::tclllama::execution::checkpoint
        if {![tsv::get tclllama-upload $mailbox packet]} {
            throw {EXECUTION PRODUCER CANCEL} "upload ingress was retired"
        }
        if {$packet ne {}} {
            break
        }
        after 1
    }
    lassign $packet bytes complete
    if {[string length $bytes] > $maximum} {
        throw {TCLLLAMA BLOB LIMIT} "ingress exceeded the upload reservation"
    }
    set uploadState [expr {$complete ? "complete" : "staged"}]
    if {$bytes eq {} && $complete} {
        return eof
    }
    return [list chunk $bytes]
}

##########
# ::tclllama::server::administration::receive
#
# Description: Stage an H2 upload incrementally and install or reuse its verified blob.
# Syntax: receive store digest size reservation mailbox controlCmd
# Arguments: store - Write catalog; digest - Expected SHA-256; size - Exact fixed length
#    or empty for chunked; reservation - Maximum temporary bytes; mailbox - Binary handoff;
#    controlCmd - L2B publication phase callback.
# Returns: Empty 201 for publication or empty 200 for verified reuse.
# Errors: Catalog reception and X1 cancellation propagate to mutate.
# Side effects: Receives and hashes bounded fragments inside the mutation owner.
# Execution cycle: One disposable X1 producer invocation, holding the L2B writer lock
#    until stage cleanup. The producer returns independently of the HTTP connection.
proc ::tclllama::server::administration::receive {store digest size reservation mailbox controlCmd} {
    package require Thread 2.8
    variable uploadState waiting
    try {
        set result [::tclllama::catalog::receiveBlob $store $digest $reservation \
            [list [namespace current]::readUpload $mailbox] \
            [dict create -size $size -control $controlCmd]]
        ::tclllama::execution::checkpoint
    } finally {
        unset uploadState
    }
    return [list empty [expr {[dict get $result status] eq "published" ? 201 : 200}]]
}

##########
# ::tclllama::server::administration::recipeLine
#
# Description: Render a literal for the L2A parser without introducing directives.
# Syntax: recipeLine directive value
# Arguments: directive - Fixed directive or a directive with a validated key.
#    value - String literal in the supported Modelfile representation.
# Returns: A newline followed by the complete directive.
# Errors: Unrepresentable strings fail with TCLLLAMA CATALOG MODELFILE.
# Side effects: None.
proc ::tclllama::server::administration::recipeLine {directive value} {
    if {[regexp {^[^" \t\r\n](?:[^\r\n]*[^ \t\r\n])?$} $value]} {
        return "\n$directive $value"
    }
    if {[string first {"""} $value] >= 0 || [string index $value end] eq {"}} {
        throw {TCLLLAMA CATALOG MODELFILE} "literal cannot be quoted by this recipe profile"
    }
    return [format "\n%s \"\"\"%s\"\"\"" $directive $value]
}

##########
# ::tclllama::server::administration::create
#
# Description: Map a typed local HTTP recipe to L2A and publish a named manifest.
# Syntax: create store fields controlCmd
# Arguments: store - Authorized write catalog; fields - Object members from H2/JSON;
#    controlCmd - Trusted publication phase prefix.
# Returns: Catalog receipt with status, manifest digest and verified weight reuse.
# Errors: Invalid mapping gives TCLLLAMA CATALOG MODELFILE or REFERENCE.
#    Catalog validation, publication and cancellation errors propagate.
# Side effects: Reads verified local sources and may install configuration and manifest files.
# Processing flow: P1. Select a local model or one named GGUF digest. P2. Map
#    supported configuration. P3. Delegate validation and publication to L2A.
proc ::tclllama::server::administration::create {store fields controlCmd} {
    # --- P1. Authorize the source by local identity or by digest inside the write store
    set destination [lindex [dict get $fields model] 1]
    set recipeOptions [dict create -control $controlCmd]
    if {[dict exists $fields from] == [dict exists $fields files] ||
            ([dict exists $fields stream] && [lindex [dict get $fields stream] 1])} {
        throw {TCLLLAMA CATALOG MODELFILE} "expected one source and a fixed response"
    }
    if {[dict exists $fields from]} {
        set source [lindex [dict get $fields from] 1]
        ::tclllama::catalog::normalize $source
    } else {
        set files [lindex [dict get $fields files] 1]
        if {[dict size $files] != 1} {
            throw {TCLLLAMA CATALOG MODELFILE} "expected a single GGUF digest"
        }
        dict for {name node} $files {
            lassign $node type source
            if {$type ne "string" || ![regexp {^[A-Za-z0-9_][A-Za-z0-9._-]{0,250}\.gguf$} $name] ||
                    ![regexp {^sha256:[0-9a-f]{64}$} $source]} {
                throw {TCLLLAMA CATALOG MODELFILE} "expected a GGUF basename and canonical digest"
            }
        }
        dict set recipeOptions -blob $source
    }
    set recipe "FROM $source"

    # --- P2. Preserve configuration types, order and literal data
    foreach key {template system} {
        if {[dict exists $fields $key]} {
            append recipe [recipeLine [string toupper $key] [lindex [dict get $fields $key] 1]]
        }
    }
    if {[dict exists $fields parameters]} {
        dict for {key node} [lindex [dict get $fields parameters] 1] {
            lassign $node type value
            if {$key eq "stop" && $type eq "array" && [llength $value]} {
                foreach stop $value {
                    append recipe [recipeLine {PARAMETER stop} [recipeString $stop]]
                }
            } elseif {$key ne "stop" && $type eq "number" && [regexp {^[a-z_]+$} $key]} {
                append recipe [recipeLine "PARAMETER $key" $value]
            } else {
                throw {TCLLLAMA CATALOG MODELFILE} "invalid parameter type or key"
            }
        }
    }
    if {[dict exists $fields license]} {
        foreach license [lindex [dict get $fields license] 1] {
            append recipe [recipeLine LICENSE [recipeString $license]]
        }
    }
    if {[dict exists $fields messages]} {
        set messages [lindex [dict get $fields messages] 1]
        if {![llength $messages]} {
            throw {TCLLLAMA CATALOG MODELFILE} "an empty message override is unsupported"
        }
        foreach node $messages {
            lassign $node type message
            if {$type ne "object" || [lsort [dict keys $message]] ne {content role}} {
                throw {TCLLLAMA CATALOG MODELFILE} "expected a message with role and content"
            }
            set role [recipeString [dict get $message role]]
            if {$role ni {system user assistant}} {
                throw {TCLLLAMA CATALOG MODELFILE} "unsupported message role"
            }
            append recipe [recipeLine "MESSAGE $role" [recipeString [dict get $message content]]]
        }
    }

    # --- P3. Let L2A apply its parsing, precedence, hash and publication rules
    ::tclllama::execution::checkpoint
    return [::tclllama::catalog::createModel $store $destination $recipe $recipeOptions]
}

##########
# ::tclllama::server::administration::recipeString
#
# Description: Require a JSON string inside a bounded recipe collection.
# Syntax: recipeString node
# Arguments: node - Typed JSON node.
# Returns: Original Tcl string.
# Errors: TCLLLAMA CATALOG MODELFILE for nonstring entries.
# Side effects: None.
proc ::tclllama::server::administration::recipeString {node} {
    lassign $node type value
    if {$type ne "string"} {
        throw {TCLLLAMA CATALOG MODELFILE} "expected a recipe string"
    }
    return $value
}


source [file join [file dirname [info script]] server_pull.tcl]
source [file join [file dirname [info script]] server_push.tcl]

# Register the producer only inside the disposable X1 interpreter.
if {[llength [info commands ::tclllama::execution::checkpoint]]} {
    lappend ::auto_path [file dirname $::tclllama::server::administration::SCRIPT]
    package require -exact tclllama::catalog 0.1.0
    package require -exact tclllama::json 0.1.0

    ##########
    # ::produce
    #
    # Description: Execute one authorized catalog operation and bound its response.
    # Syntax: produce request
    # Arguments: request - X1 request with the private store and validated selectors.
    # Returns: Bounded byte-encoded fixed JSON descriptor.
    # Errors: Cancellation propagates. Response quota failures become 413.
    # Side effects: Reads or mutates catalog files. Queries may open a bounded GGUF handle.
    # Processing flow: P1. Dispatch the authorized operation. P2. Bound query JSON.
    # Execution cycle: Invoked once by X1 in the disposable job interpreter.
    proc ::produce {request} {
        # --- P1. Execute the job selected by the listener
        set arguments [encoding convertfrom utf-8 [dict get $request data]]
        if {[dict get $request kind] eq "mutation"} {
            switch -- [lindex $arguments 0] {
                pull - push {
                    set operation [lindex $arguments 0]
                    return [encoding convertto utf-8 \
                        [::tclllama::server::${operation}::run {*}[lrange $arguments 1 end]]]
                }
            }
            return [encoding convertto utf-8 \
                [::tclllama::server::administration::mutate {*}$arguments]]
        }
        if {[lindex $arguments 0] eq "headBlob"} {
            set reply [::tclllama::server::administration::headBlob {*}[lrange $arguments 1 end]]
            ::tclllama::execution::checkpoint
            return [encoding convertto utf-8 $reply]
        }
        set reply [::tclllama::server::administration::query {*}$arguments]
        ::tclllama::execution::checkpoint
        # --- P2. Check the projected JSON before returning a query result
        set options $::tclllama::server::administration::RESPONSE_LIMITS
        dict set options outputBytes [dict get $options responseBytes]
        dict unset options responseBytes
        try {
            ::tclllama::json::encode [lindex $reply 2] $options
        } trap {TCLLLAMA JSON QUOTA} {} {
            set reply [::tclllama::server::administration::failure 413 quotaExceeded]
        } on error {} {
            set reply [::tclllama::server::administration::failure 500 internal]
        }
        return [encoding convertto utf-8 $reply]
    }
}
