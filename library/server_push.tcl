# ========================================================================
# server_push.tcl
# Project: Tcl-Llama
# Module: HTTP push adapter
# License: See LICENSE.
# Description: Publish a verified local snapshot to an operator-authorized repository.
# Public API: None.
# Dependencies: Tcl 8.6, L2C, H2 application routing and X1 producer commands.
# Configuration: See SERVER.md for the push store, destination policy and budgets.
# Lifecycle: Listener authorizes the request. A disposable X1 job owns the transfer.
# Restrictions: Flat manifests and complete blob transfers. Registry credentials are private.
# ========================================================================

##########
##########
## Namespace: ::tclllama::server::push
## Description: Bind an authorized remote publication to fixed JSON or credited NDJSON.
## Public API: None.
## Internal groups: Route admission, worker and response projection.
## State: Public observations and byte sampling within one disposable interpreter.
## Dependencies: The transfer policy and JSON projection shared with the pull adapter.
## Lifecycle: Discards observations and producer state at X1 release.
## Restrictions: The request cannot supply transport, credentials or replacement policy.
namespace eval ::tclllama::server::push {
    namespace export {}
}

##########
# ::tclllama::server::push::route
#
# Description: Register the bounded push schema and HTTP delivery deadline.
# Syntax: route app service settings
# Arguments: app and service - Owning identities. settings - Validated server configuration.
# Returns: Empty string.
# Errors: Application registration errors propagate.
# Side effects: Registers POST /api/push before the listener starts.
proc ::tclllama::server::push::route {app service settings} {
    set fields {model {type string required 1} destination {type string} stream {type boolean}}
    set deadline [expr {[dict get $settings pushMs] + 1000}]
    return [::tclllama::application::route $app POST /api/push \
        [list [namespace current]::request $service] \
        [dict create body json schema [dict create fields $fields unknown reject] \
            limits $::tclllama::server::pull::RECORD_LIMITS requestValues 8 responseMs $deadline]]
}

##########
# ::tclllama::server::push::request
#
# Description: Select the configured source store and authorize the exact destination repository.
# Syntax: request service request
# Arguments: service - Owning server. request - Typed application request.
# Returns: Fixed rejection or an X1 execution descriptor.
# Errors: 400 on malformed reference, 403 on unauthorized destination or 503 on saturation.
# Side effects: Assigns one job identity on admission.
# Processing flow: P1. Validate names and destination authority. P2. Apply operator budgets and admit.
# Execution cycle: Listener callback. Disk, credential and network access occur in X1.
proc ::tclllama::server::push::request {service request} {
    upvar #0 ::tclllama::server::instances($service) instance

    # --- P1. Resolve the explicit destination or the fully qualified source name
    set body [lindex [dict get $request data] 1]
    set model [lindex [dict get $body model] 1]
    set destination $model
    if {[dict exists $body destination]} {
        set destination [lindex [dict get $body destination] 1]
    }
    if {[string length $model] > 512 || [string length $destination] > 512 ||
        [catch {::tclllama::catalog::normalize $model}] ||
        [catch {::tclllama::catalog::normalize $destination} target] ||
        [dict get $target manifestDigest] ne {}} {
        return [::tclllama::server::administration::failure 400 invalidRequest]
    }
    set key "[dict get $target host]/[dict get $target namespace]/[dict get $target name]"
    if {[llength [split $destination /]] != 3 || ![dict exists $instance pushDestinations $key]} {
        return [::tclllama::server::administration::failure 403 destinationDenied]
    }

    # --- P2. Admit one publication with private configuration
    set mode stream
    if {[dict exists $body stream] && ![lindex [dict get $body stream] 1]} {
        set mode fixed
    }
    set settings [dict get $instance settings]
    set options [dict merge [dict get $instance pushDestinations $key] [dict create \
        -maxBytes [dict get $settings pushBytes] -maxTransmitBytes [dict get $settings pushTransmitBytes] \
        -manifestBytes 131072 -timeout [dict get $settings pushRequestMs] \
        -retries [dict get $settings pushRetries] -retryDelay 100]]
    return [::tclllama::server::administration::job $service mutation [dict get $instance pushStore] \
        push [list $model [dict get $target canonical] $options $mode] \
        [dict get $settings pushMs] $mode [list [namespace current]::project]]
}

##########
# ::tclllama::server::push::progress
#
# Description: Preserve public L2C counts and emit sampled deltas through X1 credit.
# Syntax: progress mode observation
# Arguments: mode - fixed or stream. observation - Trusted L2C event.
# Returns: continue or cancel.
# Errors: Non-cancellation delivery errors propagate to L2C.
# Side effects: Updates counters; waits for credit to emit at most one pending event.
# Processing flow: P1. Capture counters and sample upload bytes. P2. Project approved fields.
# Execution cycle: Synchronous during upload. The terminal callback only records observations.
proc ::tclllama::server::push::progress {mode observation} {
    variable counters
    variable nextBytes
    variable terminal
    # --- P1. Record counts and observe cancellation
    set counters [dict filter $observation key declaredBytes transmittedBytes confirmedBytes \
        confirmedBlobs reusedBytes reusedBlobs retries authRetries]
    set event [dict get $observation event]
    if {$event eq "terminal"} {
        set terminal [dict filter $observation key publication manifestDigest]
        return continue
    }
    if {[catch {::tclllama::execution::checkpoint}]} {
        return cancel
    }
    if {$mode eq "fixed"} {
        return continue
    }

    # --- P2. Project phase transitions and progress at most once per 256 KiB plus body end
    set record [dict merge $counters [dict filter $observation key event digest attempt nextAttempt]]
    switch -- $event {
        manifest_resolved {dict set record status "verifying remote destination"}
        transfer_start {dict set record status "pushing blob"}
        progress {
            set current [dict get $observation attemptBytes]
            set total [dict get $observation componentBytes]
            if {$current == 0} {
                set nextBytes 262144
                return continue
            }
            if {$current < $nextBytes && $current != $total} {
                return continue
            }
            set nextBytes [expr {$current + 262144}]
            dict set record status "pushing blob"
        }
        blob_ready {dict set record status "blob confirmed"}
        retry {dict set record status "retrying blob"}
        publish {dict set record status "writing manifest"}
    }
    if {[dict exists $observation componentBytes]} {
        dict set record total [dict get $observation componentBytes]
    }
    if {[dict exists $observation attemptBytes]} {
        dict set record completed [dict get $observation attemptBytes]
    }
    try {
        ::tclllama::execution::emit delta [encoding convertto utf-8 $record]
    } trap {EXECUTION PRODUCER CANCEL} {} {
        return cancel
    }
    return continue
}

##########
# ::tclllama::server::push::failure
#
# Description: Classify a push terminal without exposing internal diagnostics.
# Syntax: failure code witness
# Arguments: code - Structured catalog error. witness - Public L2C publication disposition.
# Returns: HTTP status and public error code.
# Errors: None for a trusted error code.
# Side effects: None.
proc ::tclllama::server::push::failure {code witness} {
    if {$witness in {pending uncertain} || $code eq {TCLLLAMA PUSH UNCERTAIN}} {
        return {503 outcomeUnknown}
    }
    switch -- [lrange $code 0 2] {
        {TCLLLAMA PUSH LIMIT} -
        {TCLLLAMA CATALOG LIMIT} {return {413 quotaExceeded}}
        {TCLLLAMA PUSH COLLISION} {return {409 destinationExists}}
        {TCLLLAMA CATALOG NOT_FOUND} {return {404 notFound}}
        {TCLLLAMA CATALOG BUSY} {return {503 unavailable}}
        {TCLLLAMA CATALOG PENDING} {return {503 recoveryRequired}}
        {TCLLLAMA CATALOG FORMAT} -
        {TCLLLAMA CATALOG INTEGRITY} -
        {TCLLLAMA CATALOG DIGEST} -
        {TCLLLAMA CATALOG DUPLICATE_KEY} -
        {TCLLLAMA CATALOG UNSUPPORTED} {return {422 localIntegrity}}
        {TCLLLAMA REGISTRY AUTH} {return {502 registryAuthentication}}
        {TCLLLAMA PUSH INTEGRITY} {return {502 registryIntegrity}}
        {TCLLLAMA PUSH REJECTED} {return {502 publicationRejected}}
        {EXECUTION PRODUCER CANCEL} -
        {TCLLLAMA PUSH CANCELLED} {return {503 cancelled}}
    }
    return {502 pushFailed}
}

##########
# ::tclllama::server::push::run
#
# Description: Publish through L2C and classify its independent remote readback.
# Syntax: run store model destination options mode
# Arguments: store - Authorized source store. model and destination - Validated selectors.
#    options - Private operator budgets and transport policy. mode - fixed or stream.
# Returns: HTTP status and path-free terminal fields.
# Errors: X1 classifies cancellation observed before publication.
# Side effects: May upload blobs and publish one remote manifest.
# Processing flow: P1. Run with credited progress and cancellation. P2. Render the L2C witness.
# Execution cycle: Invoked once by the X1 mutation owner. Post-boundary cancellation
#    stops network activity while retaining L2C's ability to report an uncertain outcome.
proc ::tclllama::server::push::run {store model destination options mode} {
    variable counters {}
    variable terminal {publication none manifestDigest {}}
    variable nextBytes 262144

    # --- P1. Keep the effect receipt even if X1 cancels while awaiting its readback
    dict set options -progress [list [namespace current]::progress $mode]
    dict set options -checkpoint {::tclllama::execution::checkpoint 1}
    dict set options -beginPublish ::tclllama::execution::beginEffect
    set failed [catch {::tclllama::catalog::pushModel $store $model $destination $options} result details]

    # --- P2. Use observed remote state and never expose raw exception detail
    set publication [dict get $terminal publication]
    set fields [dict merge $counters [dict create publication $publication]]
    if {[dict get $terminal manifestDigest] ne {}} {
        dict set fields digest [dict get $terminal manifestDigest]
    }
    if {$failed} {
        lassign [failure [dict get $details -errorcode] $publication] status error
        return [list $status [dict merge $fields [dict create status error error $error]]]
    }
    return [list 200 [dict merge $fields [dict create status success outcome [dict get $result status]]]]
}

##########
# ::tclllama::server::push::project
#
# Description: Reuse the fixed and streamed transfer JSON projection with push counter types.
# Syntax: project event data
# Arguments: event - X1 event. data - Stored result bytes for a terminal.
# Returns: HTTP status and typed JSON object.
# Errors: Invalid producer data follows application projection policy.
# Side effects: None.
proc ::tclllama::server::push::project {event data} {
    return [::tclllama::server::pull::project $event $data \
        {transmittedBytes confirmedBytes confirmedBlobs reusedBlobs retries authRetries}]
}
