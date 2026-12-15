# ========================================================================
# catalog_push.tcl
# Project: Tcl-Llama
# Module: Verified catalog publication to a remote registry
# License: MIT (repository LICENSE).
# Description: Check local integrity, publish missing blobs and confirm the remote manifest.
# Public API: ::tclllama::catalog::pushModel.
# Dependencies: Tcl 8.6, catalog, registry client, SHA-256 and writer locking.
# Files: Reads the selected local manifest and its content-addressed blobs.
# Configuration: See MODEL_CATALOG.md for destination, authentication and progress options.
# Lifecycle: One lock and transport client per call. No persistent upload sessions.
# Restrictions: Cooperating local writers must acquire the same lock. See the catalog trust model.
# ========================================================================

##########
##########
## Namespace: ::tclllama::catalog
## Description: Catalog model publication.
## Public API: pushModel.
## Internal groups: Progress, component upload and manifest readback.
## State: PUSHES holds non-secret progress state for active publication calls.
## Dependencies: Catalog readers, shared registry policy and transaction lock.
## Lifecycle: Retires progress records and owned resources before returning.
## Restrictions: Progress callbacks must respect the writer lock.
namespace eval ::tclllama::catalog {
    namespace export pushModel
    variable PUSH_SEQUENCE 0
    variable PUSHES {}
}

##########
# ::tclllama::catalog::pushEvent
#
# Description: Emit a structured event and interpret synchronous callback control.
# Syntax: ::tclllama::catalog::pushEvent id event fields
# Arguments: id - Operation ID. event - Event kind. fields - Phase-specific fields.
# Returns: Event dictionary.
# Errors: TCLLLAMA PUSH CANCELLED or CALLBACK before termination.
# Side effects: Calls the trusted event prefix. Terminal callback results are ignored.
proc ::tclllama::catalog::pushEvent {id event fields} {
    variable PUSHES
    set state [dict get $PUSHES $id]
    set payload [dict merge [dict remove $state callback callbackFailure wireBytes transmitLimit] \
        $fields [dict create event $event]]
    set callbackCmd [dict get $state callback]
    if {$callbackCmd eq {}} {
        return $payload
    }
    set code [catch {{*}$callbackCmd $payload} answer]
    if {$event eq {terminal}} {
        return $payload
    }
    if {$code != 0 || $answer ni {{} continue cancel}} {
        dict set PUSHES $id callbackFailure CALLBACK
        throw {TCLLLAMA PUSH CALLBACK} "push progress callback failed or returned an invalid action"
    }
    if {$answer eq {cancel}} {
        dict set PUSHES $id callbackFailure CANCELLED
        throw {TCLLLAMA PUSH CANCELLED} "push cancelled by the progress callback"
    }
    return $payload
}

##########
# ::tclllama::catalog::pushBodyBudget
#
# Description: Reserve room for a whole blob body before starting a session or replay.
# Syntax: pushBodyBudget id size
# Arguments: id - Operation ID. size - Verified blob length in bytes.
# Returns: Empty string when the optional remaining budget covers the body.
# Errors: TCLLLAMA PUSH LIMIT.
# Side effects: Records the public failure category for callback transport.
proc ::tclllama::catalog::pushBodyBudget {id size} {
    variable PUSHES
    set limit [dict get $PUSHES $id transmitLimit]
    if {$limit ne {} && $size > $limit - [dict get $PUSHES $id transmittedBytes]} {
        dict set PUSHES $id callbackFailure LIMIT
        throw {TCLLLAMA PUSH LIMIT} "push wire quota exceeded"
    }
    return {}
}

##########
# ::tclllama::catalog::pushProgress
#
# Description: Count bytes handed to Tcl HTTP, including replay after authentication.
# Syntax: ::tclllama::catalog::pushProgress id fields bytes
# Arguments: id - Operation ID. fields - Component metadata. bytes - Cumulative bytes for this body.
# Returns: Empty string.
# Errors: Callback failure, push wire quota or cancellation.
# Side effects: Updates progress totals and calls the progress prefix synchronously.
proc ::tclllama::catalog::pushProgress {id fields bytes} {
    variable PUSHES
    set previous [dict get $PUSHES $id wireBytes]
    if {$bytes == 0} {
        set previous 0
        pushBodyBudget $id [dict get $fields componentBytes]
    }
    dict set PUSHES $id wireBytes $bytes
    dict set PUSHES $id transmittedBytes \
        [expr {[dict get $PUSHES $id transmittedBytes] + $bytes - $previous}]
    pushEvent $id progress [dict merge $fields [dict create attemptBytes $bytes]]
    return {}
}

##########
# ::tclllama::catalog::pushHttpStatus
#
# Description: Report an unexpected sanitized component response status.
# Syntax: ::tclllama::catalog::pushHttpStatus status
# Arguments: status - HTTP status from the wire.
# Returns: Never returns normally.
# Errors: TCLLLAMA PUSH HTTP status.
# Side effects: None.
proc ::tclllama::catalog::pushHttpStatus {status} {
    throw [list TCLLLAMA PUSH HTTP $status] "unexpected registry HTTP response"
}

##########
# ::tclllama::catalog::pushBlobExists
#
# Description: Require exact remote blob identity and size when a content address exists.
# Syntax: ::tclllama::catalog::pushBlobExists clientName base digest size
# Arguments: clientName - Client variable. base - Repository path. digest, size - Expected blob.
# Returns: Boolean indicating verified remote metadata.
# Errors: Registry, status or TCLLLAMA PUSH INTEGRITY.
# Side effects: Makes a scoped HEAD request.
proc ::tclllama::catalog::pushBlobExists {clientName base digest size} {
    upvar 1 $clientName client
    set response [remote::request client HEAD "$base/blobs/$digest"]
    set status [dict get $response status]
    if {$status eq {404}} {
        return 0
    }
    if {$status ne {200}} {
        pushHttpStatus $status
    }
    if {[remote::header $response Docker-Content-Digest] ne $digest ||
        [remote::header $response Content-Length] ne $size} {
        throw {TCLLLAMA PUSH INTEGRITY} "remote blob metadata does not match its descriptor"
    }
    return 1
}

##########
# ::tclllama::catalog::pushUpload
#
# Description: Open one fresh upload session and complete it with a binary streaming PUT.
# Syntax: ::tclllama::catalog::pushUpload id clientName base component fields
# Arguments: id - Operation ID. clientName - Client variable. base - Repository path.
#    component - Verified local descriptor. fields - Progress metadata.
# Returns: Empty string after the registry accepts the digest.
# Errors: Registry, upload location, integrity, callback or file errors.
# Side effects: Creates a session and may write a verified local blob to it.
proc ::tclllama::catalog::pushUpload {id clientName base component fields} {
    upvar 1 $clientName client
    variable PUSHES
    set digest [dict get $component digest]
    pushBodyBudget $id [dict get $component size]
    set response [remote::request client POST "$base/blobs/uploads/"]
    set status [dict get $response status]
    if {$status ne {202}} {
        pushHttpStatus $status
    }
    set origin [dict get $client origin]
    set location [remote::sameOriginPath $origin [remote::header $response Location]]
    set prefix "$base/blobs/uploads/"
    set session [string range $location [string length $prefix] end]
    if {![string match "$prefix*" $location] ||
        ![regexp {^[A-Za-z0-9_-]{1,128}$} $session] ||
        [remote::header $response Range] ni {{} 0-0} ||
        [remote::header $response Content-Range] ne {}} {
        throw {TCLLLAMA PUSH LOCATION} "unsupported upload session location or starting offset"
    }

    set channel [open [dict get $component path] rb]
    try {
        if {[catch {
            remote::request client PUT "$location?digest=$digest" [dict create channel $channel \
                headers {Content-Type application/octet-stream} \
                progress [list ::tclllama::catalog::pushProgress $id $fields]]
        } response details]} {
            if {[dict get $details -errorcode] eq {TCLLLAMA REGISTRY CALLBACK}} {
                set reason [dict get $PUSHES $id callbackFailure]
                throw [list TCLLLAMA PUSH $reason] "push stopped by the progress callback"
            }
            return -options $details $response
        }
    } finally {
        close $channel
    }
    set status [dict get $response status]
    if {$status ne {201}} {
        pushHttpStatus $status
    }
    set completed [remote::header $response Location]
    if {[remote::header $response Docker-Content-Digest] ne $digest ||
        ($completed ne {} && [remote::sameOriginPath $origin $completed] ne "$base/blobs/$digest")} {
        throw {TCLLLAMA PUSH INTEGRITY} "registry did not return the uploaded blob identity"
    }
    return {}
}

##########
# ::tclllama::catalog::pushComponent
#
# Description: Confirm or upload a blob with bounded restarts and HEAD before every replay.
# Syntax: ::tclllama::catalog::pushComponent id clientName base component settings
# Arguments: id - Operation ID. clientName - Client variable. base - Repository path.
#    component - Strict verified descriptor. settings - Retry policy.
# Returns: Empty string after exactly one confirmation is credited.
# Errors: Non-transient registry errors, exhaustion, integrity or callback errors.
# Side effects: May abandon incomplete sessions and credit only confirmed remote bytes.
proc ::tclllama::catalog::pushComponent {id clientName base component settings} {
    upvar 1 $clientName client
    variable PUSHES
    set digest [dict get $component digest]
    set size [dict get $component size]
    set attempts [expr {1 + [dict get $settings -retries]}]
    set uploadStarted 0
    for {set attempt 1} {$attempt <= $attempts} {incr attempt} {
        set fields [dict create resource blob digest $digest componentBytes $size attempt $attempt]
        if {![catch {
            set exists [pushBlobExists client $base $digest $size]
            if {!$exists} {
                pushEvent $id transfer_start [dict merge $fields {attemptBytes 0}]
                set uploadStarted 1
                pushUpload $id client $base $component $fields
                if {![pushBlobExists client $base $digest $size]} {
                    throw {TCLLLAMA PUSH INTEGRITY} "uploaded blob is missing after registry acceptance"
                }
            }
        } reason details]} {
            if {!$uploadStarted} {
                dict set PUSHES $id reusedBytes [expr {[dict get $PUSHES $id reusedBytes] + $size}]
                dict set PUSHES $id reusedBlobs [expr {[dict get $PUSHES $id reusedBlobs] + 1}]
            }
            dict set PUSHES $id confirmedBytes [expr {[dict get $PUSHES $id confirmedBytes] + $size}]
            dict set PUSHES $id confirmedBlobs [expr {[dict get $PUSHES $id confirmedBlobs] + 1}]
            pushEvent $id blob_ready [dict merge $fields [dict create reused [expr {!$uploadStarted}]]]
            return {}
        }
        set code [dict get $details -errorcode]
        set retryable [expr {$code eq {TCLLLAMA REGISTRY TRANSPORT} ||
            ([lrange $code 0 2] eq {TCLLLAMA PUSH HTTP} && [remote::transient [lindex $code 3]])}]
        if {!$retryable || $attempt == $attempts} {
            return -options $details $reason
        }
        dict set PUSHES $id retries [expr {[dict get $PUSHES $id retries] + 1}]
        pushEvent $id retry [dict merge $fields [dict create reason $code nextAttempt [expr {$attempt + 1}]]]
        after [dict get $settings -retryDelay]
    }
}

##########
# ::tclllama::catalog::pushReadManifest
#
# Description: Read one bounded remote manifest and compute its identity from exact wire bytes.
# Syntax: ::tclllama::catalog::pushReadManifest clientName path provider
# Arguments: clientName - Client variable. path - Manifest request path. provider - SHA-256 selection.
# Returns: Manifest digest or empty on a definitive 404.
# Errors: Registry, unexpected HTTP status, media type or content digest mismatch.
# Side effects: Sends a scoped GET.
proc ::tclllama::catalog::pushReadManifest {clientName path provider} {
    upvar 1 $clientName client
    set mediaType application/vnd.docker.distribution.manifest.v2+json
    set response [remote::request client GET $path \
        [dict create headers [list Accept $mediaType] limit [dict get $client manifestLimit]]]
    set status [dict get $response status]
    if {$status eq {404}} {
        return {}
    }
    if {$status ne {200}} {
        pushHttpStatus $status
    }
    set actual [remote::header $response Content-Type]
    set declared [remote::header $response Docker-Content-Digest]
    set digest "sha256:[::tclllamaRegistryHash::hashBytes [dict get $response body] $provider]"
    if {$actual ne $mediaType || ($declared ne {} && $declared ne $digest)} {
        throw {TCLLLAMA PUSH INTEGRITY} "remote manifest media type or digest is invalid"
    }
    return $digest
}

##########
# ::tclllama::catalog::pushCheckPolicy
#
# Description: Apply the explicitly selected replacement rule to an observed remote name.
# Syntax: ::tclllama::catalog::pushCheckPolicy current expected replace
# Arguments: current - Observed digest or empty. expected - Local digest. replace - Policy flag.
# Returns: Empty string.
# Errors: TCLLLAMA PUSH COLLISION when a different digest occupies the name.
# Side effects: None.
proc ::tclllama::catalog::pushCheckPolicy {current expected replace} {
    if {$current ne {} && $current ne $expected && !$replace} {
        throw {TCLLLAMA PUSH COLLISION} "remote destination names a different manifest"
    }
    return {}
}

##########
# ::tclllama::catalog::pushPublish
#
# Description: Publish once, then resolve the outcome by reading the remote name.
# Syntax: ::tclllama::catalog::pushPublish id clientName path snapshot provider beginCmd
# Arguments: id - Operation ID. clientName - Client variable. path - Manifest request path.
#    snapshot - Verified local manifest bytes and digest. provider - SHA-256 selection.
#    beginCmd - Optional trusted boundary prefix before the manifest PUT.
# Returns: published after exact digest readback.
# Errors: TCLLLAMA PUSH REJECTED or UNCERTAIN, or a pre-commit callback error.
# Side effects: May change the remote tag. Never repeats an ambiguous PUT.
proc ::tclllama::catalog::pushPublish {id clientName path snapshot provider beginCmd} {
    upvar 1 $clientName client
    variable PUSHES
    pushEvent $id publish {}
    if {$beginCmd ne {}} {
        {*}$beginCmd
    }
    dict set PUSHES $id publication pending
    set code [catch {
        remote::request client PUT $path [dict create \
            headers {Content-Type application/vnd.docker.distribution.manifest.v2+json} \
            payload [dict get $snapshot bytes]]
    } response details]
    if {$code == 0} {
        set status [dict get $response status]
        if {$status >= 400 && $status < 500 && ![remote::transient $status]} {
            dict set PUSHES $id publication rejected
            throw [list TCLLLAMA PUSH REJECTED $status] "registry rejected the manifest"
        }
    } else {
        set errorCode [dict get $details -errorcode]
        if {[lrange $errorCode 0 2] eq {TCLLLAMA REGISTRY AUTH} ||
            $errorCode eq {TCLLLAMA REGISTRY TLS}} {
            dict set PUSHES $id publication rejected
            return -options $details $response
        }
    }

    if {![catch {pushReadManifest client $path $provider} observed] &&
        $observed eq [dict get $snapshot digest]} {
        dict set PUSHES $id publication confirmed
        return published
    }
    dict set PUSHES $id publication uncertain
    throw {TCLLLAMA PUSH UNCERTAIN} "remote manifest publication could not be confirmed"
}

##########
# ::tclllama::catalog::pushLocked
#
# Description: Verify the local snapshot, satisfy remote blob prerequisites and publish.
# Syntax: ::tclllama::catalog::pushLocked id store reference destination settings clientName
# Arguments: id - Operation ID. store, reference - Local selection. destination - Remote identity.
#    settings - Transfer policy. clientName - Caller-owned transport settings.
# Returns: published or unchanged.
# Errors: Catalog, policy, transport or callback failures.
# Side effects: Reads local data under exclusion and may publish remote data.
# Processing flow:
#    P1. Check the complete local snapshot before connecting.
#    P2. Inspect the remote destination and transfer missing components.
#    P3. Recheck replacement policy, then publish and confirm the remote name.
proc ::tclllama::catalog::pushLocked {id store reference destination settings clientName} {
    upvar 1 $clientName client
    variable PUSHES

    # --- P1. Verify the manifest and every declared local component
    set provider [::tclllamaRegistryHash::provider]
    set snapshot [sourceSnapshot $store $reference $provider]
    if {[string length [dict get $snapshot bytes]] > [dict get $settings -manifestBytes]} {
        throw {TCLLLAMA PUSH LIMIT} "push manifest quota exceeded"
    }
    set manifest [strictManifest $store [dict get $snapshot bytes]]
    set components {}
    set declaredBytes 0
    foreach component [dict get $manifest descriptors] {
        set digest [dict get $component digest]
        if {![dict exists $components $digest]} {
            dict set components $digest $component
            incr declaredBytes [dict get $component size]
        }
    }
    set expected [dict get $snapshot digest]
    dict set PUSHES $id manifestDigest $expected
    dict set PUSHES $id declaredBytes $declaredBytes
    if {[dict get $settings -maxBytes] ne {} && $declaredBytes > [dict get $settings -maxBytes]} {
        throw {TCLLLAMA PUSH LIMIT} "push snapshot quota exceeded"
    }
    set checkpointCmd [dict get $settings -checkpoint]
    verifyManifestBlobs $manifest $provider 1 $checkpointCmd
    pushEvent $id manifest_resolved [dict create components [dict keys $components]]

    # --- P2. Confirm the destination policy before sending any blobs
    if {$checkpointCmd ne {}} {
        {*}$checkpointCmd
    }
    set base "/v2/[dict get $client repository]"
    set path "$base/manifests/[dict get $destination tag]"
    set replace [dict get $settings -replace]
    remote::openClient client
    set current [pushReadManifest client $path $provider]
    pushCheckPolicy $current $expected $replace
    dict for {digest component} $components {
        pushComponent $id client $base $component $settings
    }

    # --- P3. Recheck the remote name and resolve publication
    set current [pushReadManifest client $path $provider]
    pushCheckPolicy $current $expected $replace
    if {$current eq $expected} {
        dict set PUSHES $id publication confirmed
        return unchanged
    }
    return [pushPublish $id client $path $snapshot $provider [dict get $settings -beginPublish]]
}

##########
# ::tclllama::catalog::pushModel
#
# Description: Publish a verified local model to an explicitly selected remote name.
# Syntax: ::tclllama::catalog::pushModel store reference destination ?options?
# Arguments: store - Explicit openStore value. reference - Local name, alias or manifest digest.
#    destination - Fully qualified registry/owner/model:tag. options - See MODEL_CATALOG.md.
# Returns: Terminal dictionary with published or unchanged status, identity and byte counts.
# Errors: TCLLLAMA PUSH, REGISTRY, catalog or file errors.
# Side effects: Holds the store writer lock until remote confirmation or failure.
# Processing flow: P1. Validate caller policy. P2. Own the transfer and report its disposition.
# Execution cycle: Invokes a terminal callback after closing the transport and releasing the lock.
# Example:
#    With store from openStore and port from the loopback fixture:
#    set target 127.0.0.1:$port/team/model:latest
#    ::tclllama::catalog::pushModel $store local/model $target {-scheme http -replace 0}
proc ::tclllama::catalog::pushModel {store reference destination {options {}}} {
    variable PUSHES
    variable PUSH_SEQUENCE
    variable MANIFEST_LIMIT
    set settings [remote::transferOptions $options [dict create -scheme https -auth {} -cafile {} \
        -replace 0 -progress {} -retries 2 -retryDelay 200 -timeout 300000 \
        -maxBytes {} -maxTransmitBytes {} -manifestBytes $MANIFEST_LIMIT -checkpoint {} \
        -beginPublish {}] PUSH]
    # --- P1. Validate optional quotas and trusted callback prefixes
    foreach key {-maxBytes -maxTransmitBytes -manifestBytes} {
        set value [dict get $settings $key]
        if {$value eq {} && $key ne "-manifestBytes"} {
            continue
        }
        if {![regexp {^(0|[1-9][0-9]{0,18})$} $value] || $value > 9223372036854775807 ||
            ($key eq "-manifestBytes" && ($value < 1 || $value > $MANIFEST_LIMIT))} {
            throw {TCLLLAMA PUSH OPTIONS} "invalid push byte budget"
        }
    }
    foreach key {-checkpoint -beginPublish} {
        if {[catch {llength [dict get $settings $key]}]} {
            throw {TCLLLAMA PUSH OPTIONS} "invalid push callback prefix"
        }
    }
    if {![regexp {^[^/]+/[^/]+/[^/:]+:[^/:]+$} $destination] ||
        [catch {normalize $destination} target] || [dict get $target manifestDigest] ne {}} {
        throw {TCLLLAMA PUSH DESTINATION} "push requires registry/owner/model:tag"
    }
    set repository "[dict get $target namespace]/[dict get $target name]"
    set base "[dict get $settings -scheme]://[dict get $target host]/v2/$repository"
    set client [remote::settings $base $repository push $settings]
    dict set client manifestLimit [dict get $settings -manifestBytes]
    set id [incr PUSH_SEQUENCE]
    dict set PUSHES $id [dict create callback [dict get $settings -progress] callbackFailure {} \
        local $reference remote [dict get $target canonical] manifestDigest {} publication none \
        declaredBytes 0 confirmedBytes 0 reusedBytes 0 reusedBlobs 0 transmittedBytes 0 \
        retries 0 authRetries 0 wireBytes 0 confirmedBlobs 0 \
        transmitLimit [dict get $settings -maxTransmitBytes]]
    # --- P2. Run one locked operation and report the witnessed result
    try {
        set code [catch {
            set lock [::tclllamaStoreTxn::acquire [dict get $store root] 0 0]
            try {
                pushLocked $id $store $reference $target $settings client
            } finally {
                try {
                    dict set PUSHES $id authRetries [dict get $client authRetries]
                    remote::closeClient client
                } finally {
                    close $lock
                }
            }
        } result details]
        unset -nocomplain client
        if {$code == 0} {
            return [pushEvent $id terminal [dict create status $result]]
        }
        set errorCode [dict get $details -errorcode]
        set status [expr {$errorCode eq {TCLLLAMA PUSH CANCELLED} ? {cancelled} : {error}}]
        pushEvent $id terminal [dict create status $status errorCode $errorCode]
        return -code error -errorcode $errorCode $result
    } finally {
        dict unset PUSHES $id
    }
}
