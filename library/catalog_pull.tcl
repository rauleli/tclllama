# ========================================================================
# catalog_pull.tcl
# Project: Tcl-Llama
# Module: Verified registry pull for the local catalog
# License: MIT (repository LICENSE).
# Description: Resolve a flat remote manifest and publish its verified local snapshot.
# Public API: ::tclllama::catalog::pullModel.
# Dependencies: Catalog readers, strict mutation helpers, shared SHA-256,
#    writer locking and the scoped Tcl HTTP/TLS registry client.
# Files: A single bounded pull stage, final blobs and the publication journal.
# Lifecycle: Each pull closes its transport state and writer lock on return.
# Restrictions: One cooperating writer per store. HTTP is limited to 127.0.0.1.
# ========================================================================

##########
##########
## Namespace: ::tclllama::catalog
## Description: Pull orchestration for the local catalog.
## Public API: pullModel.
## Internal groups: Options, progress, retry and verified publication.
## State: PULLS owns event state for each active operation in this interpreter.
## Dependencies: Shared catalog, registry transport and transaction helpers.
## Lifecycle: Active event records are retired before the command returns.
## Restrictions: Callbacks run synchronously and must respect the writer lock.
namespace eval ::tclllama::catalog {
    namespace export pullModel

    variable PULL_SEQUENCE 0
    variable PULLS {}
}

##########
# ::tclllama::catalog::pullOptions
#
# Description: Validate explicit transfer and callback settings.
# Syntax: ::tclllama::catalog::pullOptions options
# Arguments: options - Tcl dictionary of documented pull options.
# Returns: Dictionary with all option defaults filled in.
# Errors: TCLLLAMA PULL OPTIONS for malformed or unsupported options.
# Side effects: None.
proc ::tclllama::catalog::pullOptions {options} {
    set defaults [dict create -destination {} -replace 0 -scheme https -progress {} \
        -retries 2 -retryDelay 200 -timeout 300000 -auth {} -cafile {} \
        -maxBytes {} -redirects 4 -checkpoint {} -control {}]
    set settings [remote::transferOptions $options $defaults PULL]
    set maximum [dict get $settings -maxBytes]
    if {($maximum ne {} && (![regexp {^(0|[1-9][0-9]{0,18})$} $maximum] ||
            $maximum > 9223372036854775807)) ||
        [dict get $settings -redirects] ni {0 1 2 3 4} ||
        [catch {llength [dict get $settings -checkpoint]}] ||
        [catch {llength [dict get $settings -control]}]} {
        throw {TCLLLAMA PULL OPTIONS} "invalid budget, redirect limit or control prefix"
    }
    return $settings
}

##########
# ::tclllama::catalog::pullLocation
#
# Description: Resolve remote and local named identities separately.
# Syntax: ::tclllama::catalog::pullLocation store reference options
# Arguments: store - Store value. reference - Named remote selector. options - Validated option dictionary.
# Returns: Dictionary with remote identity, destination identity and registry URL prefix.
# Errors: TCLLLAMA PULL REFERENCE or catalog reference errors.
# Side effects: None.
proc ::tclllama::catalog::pullLocation {store reference options} {
    set remote [normalize $reference]
    set host [dict get $remote host]
    set scheme [dict get $options -scheme]
    if {[dict get $remote canonical] eq {} ||
        ![regexp {^[A-Za-z0-9][A-Za-z0-9.-]*(:[0-9]{1,5})?$} $host] ||
        ($scheme eq {http} && ![regexp {^127\.0\.0\.1(:[0-9]{1,5})?$} $host])} {
        throw {TCLLLAMA PULL REFERENCE} "pull requires a named HTTPS registry or HTTP loopback"
    }
    set destination [dict get $options -destination]
    if {$destination eq {}} {
        set destination "[dict get $remote namespace]/[dict get $remote name]:[dict get $remote tag]"
        if {[dict get $store layout] eq {ollama}} {
            set destination "$host/$destination"
        }
    }
    set local [normalize $destination]
    set name [dict get $local canonical]
    if {$name eq {} || [dict get $local manifestDigest] ne {} ||
        [dict exists $store aliases $name]} {
        throw {TCLLLAMA PULL REFERENCE} "pull destination must be a persistent mutable name"
    }
    manifestPath $store $local
    set base "${scheme}://${host}/v2/[dict get $remote namespace]/[dict get $remote name]"
    return [dict create remote $remote local $local base $base]
}

##########
# ::tclllama::catalog::pullEvent
#
# Description: Deliver a structured pull event and interpret callback control.
# Syntax: ::tclllama::catalog::pullEvent id event fields
# Arguments: id - Active operation ID. event - Event kind. fields - Phase-specific dictionary.
# Returns: The event dictionary delivered to the callback.
# Errors: TCLLLAMA PULL CANCELLED or CALLBACK before termination.
# Side effects: Calls the supplied command prefix and may run application code.
# Execution cycle: Runs inline at each phase boundary and once at termination.
proc ::tclllama::catalog::pullEvent {id event fields} {
    variable PULLS
    set state [dict get $PULLS $id]
    set payload [dict merge [dict remove $state callback] $fields [dict create event $event]]
    set callback [dict get $state callback]
    if {$callback eq {}} {
        return $payload
    }
    set code [catch {{*}$callback $payload} answer]
    if {$event eq {terminal}} {
        return $payload
    }
    if {$code != 0 || $answer ni {{} continue cancel}} {
        throw {TCLLLAMA PULL CALLBACK} "pull progress callback failed or returned an invalid action"
    }
    if {$answer eq {cancel}} {
        throw {TCLLLAMA PULL CANCELLED} "pull cancelled by the progress callback"
    }
    return $payload
}

##########
# ::tclllama::catalog::pullChunk
#
# Description: Translate legacy transport progress into one structured blob event.
# Syntax: ::tclllama::catalog::pullChunk id digest attempt componentBytes stateId token total bytes
# Arguments: id - Pull ID. digest - Blob identity. attempt - One-based attempt number.
#    componentBytes - Declared blob bytes. stateId, token, total and bytes - Transport arguments.
# Returns: Empty string.
# Errors: Callback error or cancellation propagates to the HTTP attempt.
# Side effects: Invokes the application progress prefix.
# Execution cycle: The streaming handler invokes this after each successful binary write.
proc ::tclllama::catalog::pullChunk {id digest attempt componentBytes stateId token total bytes} {
    pullEvent $id progress [dict create resource blob digest $digest attempt $attempt \
        componentBytes $componentBytes attemptBytes $bytes]
    return {}
}

##########
# ::tclllama::catalog::pullWireChunk
#
# Description: Write and hash one successful response block and forward bounded progress.
# Syntax: ::tclllama::catalog::pullWireChunk channel provider context callbackCmd limit data bytes
# Arguments: channel - Owned stage. provider, context - Incremental digest selection and handle.
#    callbackCmd - Pull progress prefix. limit - Expected ceiling.
#    data, bytes - Binary chunk and cumulative count.
# Returns: Empty string.
# Errors: Storage or sanitized pull callback failure.
# Side effects: Writes stage bytes and invokes progress.
proc ::tclllama::catalog::pullWireChunk {channel provider context callbackCmd limit data bytes} {
    puts -nonewline $channel $data
    ::tclllamaRegistryHash::streamUpdate $provider $context $data
    if {$callbackCmd ne {} && [string length $data] > 0} {
        {*}$callbackCmd {} {} $limit $bytes
    }
    return {}
}

##########
# ::tclllama::catalog::pullWireAttempt
#
# Description: Stream a bounded response and accept only same-origin redirects.
# Syntax: ::tclllama::catalog::pullWireAttempt clientName url path policy provider callbackCmd
# Arguments: clientName - Client variable. url - Scoped URL. path - Owned stage.
#    policy - Framing and redirect limits. provider - SHA selector; callbackCmd - Progress prefix.
# Returns: Byte count and hexadecimal digest.
# Errors: Pull or shared registry errors.
# Side effects: Owns a stage channel and follows redirects within the selected limit.
proc ::tclllama::catalog::pullWireAttempt {clientName url path policy provider callbackCmd} {
    upvar 1 $clientName client
    set origin [dict get $client origin]
    set authenticated [expr {[dict get $client auth] ne {}}]
    set suffix [dict get [remote::splitUrl $url] path]
    set limit [dict get $policy limit]
    for {set redirect 0} {$redirect <= [dict get $policy redirects]} {incr redirect} {
        set channel [open $path {WRONLY CREAT TRUNC} 0600]
        set context {}
        try {
            fconfigure $channel -translation binary
            set context [::tclllamaRegistryHash::streamInit $provider]
            set sinkCmd [list ::tclllama::catalog::pullWireChunk \
                $channel $provider $context $callbackCmd $limit]
            set response [remote::request client GET $suffix [dict create limit $limit \
                headers [dict get $policy headers] sink $sinkCmd]]
            set digest [::tclllamaRegistryHash::streamFinal $provider $context]
            set context {}
        } trap {TCLLLAMA REGISTRY TRANSPORT} {} {
            throw {TCLLLAMA PULL TRANSPORT} "registry response did not complete"
        } trap {TCLLLAMA REGISTRY LENGTH} {} {
            throw {TCLLLAMA PULL LENGTH} "registry response exceeded the byte limit"
        } trap {TCLLLAMA REGISTRY FRAMING} {} {
            throw {TCLLLAMA PULL FRAMING} "registry response framing is unsupported"
        } trap {TCLLLAMA REGISTRY PULL} {message details} {
            throw [linsert [lrange [dict get $details -errorcode] 2 end] 0 TCLLLAMA] \
                "pull streaming stopped"
        } finally {
            if {$context ne {}} {
                catch {::tclllamaRegistryHash::streamFinal $provider $context}
            }
            close $channel
        }
        set status [dict get $response status]
        if {$status eq {200}} {
            set count [dict get $response bytes]
            if {[dict get $policy exact] && $count != $limit} {
                throw {TCLLLAMA PULL LENGTH} "registry response size differs from the descriptor"
            }
            return [list $count $digest]
        }
        if {$status ni {301 302 303 307 308}} {
            throw [list TCLLLAMA PULL HTTP $status] "unexpected registry HTTP response"
        }
        if {$redirect == [dict get $policy redirects] ||
            [catch {remote::sameOriginPath $origin [remote::header $response Location]} suffix] ||
            ($authenticated && ![string match "/v2/[dict get $client repository]/*" $suffix])} {
            throw {TCLLLAMA PULL REDIRECT} "registry redirect is outside the supported origin or path"
        }
    }
    throw {TCLLLAMA PULL REDIRECT} "registry redirect limit reached"
}

##########
# ::tclllama::catalog::pullRequest
#
# Description: Download one resource with bounded retries from byte zero.
# Syntax: ::tclllama::catalog::pullRequest clientName id url stage provider options resource digest limit
# Arguments: clientName - Client variable. id - Pull ID. url - Resource URL.
#    stage - Owned file. provider - SHA selection.
#    options - Validated settings. resource - manifest or blob. digest - Blob digest or empty.
#    limit - Maximum bytes for a manifest or exact bytes for a blob.
# Returns: List with transferred bytes and hexadecimal SHA-256.
# Errors: Nonretryable errors or the final retryable transport error propagate.
# Side effects: May write or discard the stage, delay retries and deliver events.
# Processing flow:
#    P1. Configure a full-response transport with an explicit byte bound.
#    P2. Retry only transient failures, truncating the stage and resetting attempt progress.
proc ::tclllama::catalog::pullRequest {clientName id url stage provider options resource digest limit} {
    # --- P1. Configure the bounded, full-response transport
    upvar 1 $clientName client
    set exact [expr {$resource eq {blob}}]
    set headers {}
    if {!$exact} {
        lappend headers Accept application/vnd.docker.distribution.manifest.v2+json
    }
    set policy [dict create limit $limit exact $exact headers $headers redirects [dict get $options -redirects]]
    set attempts [expr {1 + [dict get $options -retries]}]

    # --- P2. Retry transient failures with fresh byte counts and a clean stage
    for {set attempt 1} {$attempt <= $attempts} {incr attempt} {
        set fields [dict create resource $resource digest $digest attempt $attempt attemptBytes 0]
        if {$exact} {
            dict set fields componentBytes $limit
            pullEvent $id transfer_start $fields
        }
        set callback {}
        if {$exact} {
            set callback [list ::tclllama::catalog::pullChunk $id $digest $attempt $limit]
        }
        if {![catch {
            pullWireAttempt client $url $stage $policy $provider $callback
        } result details]} {
            return $result
        }
        set code [dict get $details -errorcode]
        set status [lindex $code 3]
        set retryable [expr {$code eq {TCLLLAMA PULL TRANSPORT} ||
            ([lrange $code 0 2] eq {TCLLLAMA PULL HTTP} &&
            [remote::transient $status])}]
        if {!$retryable || $attempt == $attempts} {
            return -options $details $result
        }
        if {[pathStat $stage file] ne {}} {
            file delete -- $stage
        }
        dict set fields reason $code
        dict set fields nextAttempt [expr {$attempt + 1}]
        pullEvent $id retry $fields
        after [dict get $options -retryDelay]
    }
}

##########
# ::tclllama::catalog::pullComponents
#
# Description: Check or download each distinct blob without replacing invalid cache entries.
# Syntax: ::tclllama::catalog::pullComponents clientName id components base stage provider options
# Arguments: clientName - Client variable. id - Pull ID. components - Dictionary by digest.
#    base - Registry URL prefix.
#    stage - Owned path. provider - SHA selection. options - Validated settings.
# Returns: Empty string.
# Errors: TCLLLAMA PULL INTEGRITY or a transport, callback or storage error.
# Side effects: Verifies and atomically publishes full blobs, leaving them eligible for reuse.
# Processing flow:
#    P1. Check the cache under the writer lock.
#    P2. Transfer and validate the stage.
#    P3. Publish the verified blob atomically and update progress.
proc ::tclllama::catalog::pullComponents {clientName id components base stage provider options} {
    upvar 1 $clientName client
    variable PULLS
    set cached {}
    dict for {digest component} $components {
        # --- P1. Verify the already published file or identify a miss
        set size [dict get $component size]
        set path [dict get $component path]
        set checked [checkBlob $component digest $provider cached]
        set status [dict get $checked verification]
        set fields [dict create digest $digest componentBytes $size verification $status]
        if {$status eq {digest}} {
            dict set PULLS $id reusedBytes [expr {[dict get $PULLS $id reusedBytes] + $size}]
            pullEvent $id component_check $fields
            continue
        }
        pullEvent $id component_check $fields
        if {$status ne {missing}} {
            throw {TCLLLAMA PULL INTEGRITY} "existing blob failed verification and was preserved: $digest"
        }

        # --- P2. Stream the full object and verify the closed stage
        lassign [pullRequest client $id "$base/blobs/$digest" $stage $provider $options blob $digest $size] \
            bytes hash
        set observed [checkStagedBlob $component $stage $provider]
        pullEvent $id verify [dict replace $fields verification $observed]
        if {$bytes != $size || "sha256:$hash" ne $digest || $observed ne {digest}} {
            throw {TCLLLAMA PULL INTEGRITY} "downloaded blob failed size or digest verification: $digest"
        }

        # --- P3. Publish only verified bytes and credit them once
        ::tclllamaStoreTxn::commitBlobStage $stage $path
        dict set PULLS $id downloadedBytes [expr {[dict get $PULLS $id downloadedBytes] + $size}]
        pullEvent $id blob_ready [dict replace $fields verification digest]
    }
    return {}
}

##########
# ::tclllama::catalog::pullLocked
#
# Description: Resolve and publish one remote snapshot while the caller owns the writer lock.
# Syntax: ::tclllama::catalog::pullLocked clientName id store location options
# Arguments: clientName - Client variable. id - Pull ID. store - Store configuration.
#    location - Remote and destination identity.
#    options - Validated command options.
# Returns: published or unchanged on success.
# Errors: Propagates storage, transport or callback errors.
# Side effects: Stages the remote manifest, installs verified blobs and may publish a named manifest.
# Preconditions: Own the shared writer lock and have no pending manifest journal.
# Processing flow:
#    P1. Resolve and validate a bounded remote manifest.
#    P2. Set the destination policy and unique component plan.
#    P3. Verify all blobs and atomically publish the manifest.
proc ::tclllama::catalog::pullLocked {clientName id store location options} {
    upvar 1 $clientName client
    variable MANIFEST_LIMIT
    variable PULLS
    set root [dict get $store root]
    set stage [::tclllamaStoreTxn::pullStage $root]
    set target [manifestPath $store [dict get $location local]]
    set remote [dict get $location remote]
    set base [dict get $location base]
    set provider [::tclllamaRegistryHash::provider]

    # --- P1. Resolve and authenticate the exact remote manifest bytes
    if {[::tclllamaStoreTxn::discardPullStage $root]} {
        pullEvent $id transfer_recovered {}
    }
    file mkdir [file dirname $stage]
    remote::openClient client
    pullEvent $id resolve_manifest {}
    lassign [pullRequest client $id "$base/manifests/[dict get $remote tag]" \
        $stage $provider $options manifest {} $MANIFEST_LIMIT] streamedBytes streamedHash
    set bytes [readBytes $stage $MANIFEST_LIMIT]
    file delete -- $stage
    set hash [::tclllamaRegistryHash::hashBytes $bytes $provider]
    if {[string length $bytes] != $streamedBytes || $hash ne $streamedHash} {
        throw {TCLLLAMA PULL INTEGRITY} "closed manifest stage does not match the registry response"
    }
    set digest "sha256:$hash"
    set pin [dict get $remote manifestDigest]
    if {$pin ne {} && $pin ne $digest} {
        throw {TCLLLAMA PULL INTEGRITY} "manifest bytes do not match the requested pin"
    }
    set manifest [strictManifest $store $bytes]

    # --- P2. Prepare the destination policy and plan unique components
    set unchanged 0
    if {[pathStat $target file] ne {}} {
        set current [manifestSnapshot $store [dict get $location local] $provider]
        set unchanged [expr {[dict get $current digest] eq $digest}]
        if {!$unchanged && ![dict get $options -replace]} {
            throw {TCLLLAMA CATALOG COLLISION} "pull destination already names another manifest"
        }
    }
    set weights 0
    set components {}
    set total 0
    foreach component [dict get $manifest descriptors] {
        set key [dict get $component digest]
        if {![dict exists $components $key]} {
            dict set components $key $component
            incr total [dict get $component size]
        }
        if {[dict get $component role] eq {weights}} {
            set weights 1
        }
    }
    if {!$weights} {
        throw {TCLLLAMA PULL INTEGRITY} "pull requires a manifest with weights"
    }
    set maximum [dict get $options -maxBytes]
    if {$maximum ne {} && $total > $maximum} {
        throw {TCLLLAMA PULL LIMIT} "pull descriptor bytes exceed the transfer budget"
    }
    dict set PULLS $id manifestDigest $digest
    dict set PULLS $id declaredBytes $total
    pullEvent $id manifest_resolved [dict create components [dict get $manifest descriptors]]

    # --- P3. Close all blob prerequisites before atomic manifest publication
    pullComponents client $id $components $base $stage $provider $options
    if {$unchanged} {
        dict set PULLS $id publication unchanged
        return unchanged
    }
    pullEvent $id publish [dict create path $target]
    dict set PULLS $id publication pending
    ::tclllamaStoreTxn::publish $root $target $bytes $provider [dict get $options -replace] \
        [dict get $manifest descriptors] [dict get $options -control]
    dict set PULLS $id publication published
    return published
}

##########
# ::tclllama::catalog::pullModel
#
# Description: Pull and verify a remote flat manifest and its content-addressed blobs.
# Syntax: ::tclllama::catalog::pullModel store reference ?options?
# Arguments: store - Store returned by openStore. reference - Named remote reference, optionally pinned.
#    options - Dictionary described in MODEL_CATALOG.md, including optional byte budget,
#        redirect ceiling, wire cancellation and manifest transaction control.
# Returns: Terminal event dictionary with status published or unchanged, identity and byte counts.
# Errors: TCLLLAMA PULL, catalog or filesystem errors propagate, followed by a terminal callback.
# Side effects: Holds the cooperating writer lock through transfers. Closes state and cleans the pull stage.
# Processing flow:
#    P1. Validate the invocation and allocate event state.
#    P2. Acquire exclusion, run the transfer and release all owned resources.
#    P3. Report the terminal outcome and retire callback state.
# Example: ::tclllama::catalog::pullModel $store team/model:stable [dict create -progress progress]
proc ::tclllama::catalog::pullModel {store reference {options {}}} {
    variable PULL_SEQUENCE
    variable PULLS

    # --- P1. Validate the invocation and allocate event state
    set settings [pullOptions $options]
    set location [pullLocation $store $reference $settings]
    set remote [dict get $location remote]
    set repository "[dict get $remote namespace]/[dict get $remote name]"
    set client [remote::settings [dict get $location base] $repository pull $settings]
    set id [incr PULL_SEQUENCE]
    dict set PULLS $id [dict create callback [dict get $settings -progress] \
        remote [dict get $location remote canonical] destination [dict get $location local canonical] \
        manifestDigest {} declaredBytes 0 downloadedBytes 0 reusedBytes 0 publication none]
    set root [dict get $store root]

    # --- P2. Hold exclusion across the complete verified operation
    try {
        set code [catch {
            set lock [::tclllamaStoreTxn::acquire $root 1 0]
            try {
                pullLocked client $id $store $location $settings
            } finally {
                try {
                    try {
                        remote::closeClient client
                    } finally {
                        ::tclllamaStoreTxn::discardPullStage $root
                    }
                } finally {
                    close $lock
                }
            }
        } result details]

        # --- P3. Retire unconsumed settings if lock acquisition failed
        unset -nocomplain client
        if {$code == 0} {
            return [pullEvent $id terminal [dict create status $result]]
        }
        set errorCode [dict get $details -errorcode]
        set status [expr {$errorCode eq {TCLLLAMA PULL CANCELLED} ? {cancelled} : {error}}]
        pullEvent $id terminal [dict create status $status errorCode $errorCode]
        return -options $details $result
    } finally {
        dict unset PULLS $id
    }
}
