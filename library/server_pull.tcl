# ========================================================================
# server_pull.tcl
# Project: Tcl-Llama
# Module: HTTP pull adapter
# License: See LICENSE.
# Description: Authorize local HTTP requests for scoped registry acquisition.
# Public API: None.
# Dependencies: Tcl 8.6, Tcl-Llama application, catalog and X1.
# Configuration: See SERVER.md for the operator-owned source policy and budgets.
# Lifecycle: The listener admits work. A disposable interpreter owns the transfer.
# Restrictions: Exact registry and repository. Credentials belong to the operator.
# ========================================================================

##########
##########
## Namespace: ::tclllama::server::pull
## Description: Bind a scoped pull job to a fixed or credited NDJSON response.
## Public API: None.
## Internal groups: Startup policy, route admission, worker and projection.
## State: Per-job counters and progress threshold in the disposable producer only.
## Dependencies: L1C, H2 application routing and X1 producer commands.
## Lifecycle: The listener keeps policy metadata. The worker reads credentials on challenge.
## Restrictions: Operator paths and remote diagnostics remain private.
namespace eval ::tclllama::server::pull {
    namespace export {}
    variable RECORD_LIMITS {requestBytes 1024 recordBytes 1024 responseBytes 1024 values 32 depth 4}
}

##########
# ::tclllama::server::pull::configure
#
# Description: Compile exact authority and repository entries before starting the listener.
# Syntax: configure sources ?operation?
# Arguments: sources - Up to eight unique authority/repository and profile pairs.
#    operation - pull or push. The operation binds the scope and the policy origin.
# Returns: Canonical repository keys mapped to transport and authentication options.
# Errors: SERVER CONFIG for invalid routing or issuer policy.
# Side effects: Checks operator paths and trust settings. Performs no network I/O.
# Processing flow: P1. Validate source and profile. P2. Bind trust and optional issuer.
proc ::tclllama::server::pull::configure {sources {operation pull}} {
    set profiles {}
    if {[catch {dict size $sources} size] || $size > 8 || [llength $sources] != 2 * $size} {
        throw {SERVER CONFIG} "invalid $operation policy dictionary"
    }
    dict for {key input} $sources {
        # --- P1. Validate the exact authority and flat repository
        if {[catch {
            lassign [split $key /] host owner model
            if {$key ne "$host/$owner/$model" || $host ne [string tolower $host]} {
                error source
            }
            set identity [::tclllama::catalog::normalize "$key:latest"]
            if {[dict get $identity canonical] ne "$key:latest"} {
                error source
            }
            set defaults {scheme https cafile {} realm {} service {} credentials {}}
            if {$operation eq "pull"} {
                dict set defaults redirects 0
                dict set defaults storagePeers {}
            }
            set profile [::tclllama::application::schema::options $defaults $input]
            dict with profile {
                if {$scheme ni {http https} || ($scheme eq "http" &&
                    (![regexp {^127\.0\.0\.1(?::[1-9][0-9]{0,4})?$} $host] ||
                    [list $cafile $realm $service $credentials] ne {{} {} {} {}}))} {
                    error profile
                }

                # --- P2. Bind explicit trust and challenge policy
                if {$scheme eq "https" && [file pathtype $cafile] ne "absolute"} {
                    error trust
                }
                set auth {}
                if {[list $realm $service $credentials] ne {{} {} {}}} {
                    if {$scheme ne "https" || [file pathtype $credentials] ne "absolute"} {
                        error credentials
                    }
                    set auth [dict create registry $host repository "$owner/$model" operation $operation \
                         realm $realm service $service provider [list [namespace current]::credentials $credentials]]
                }
                set options [dict create -scheme $scheme -cafile $cafile -auth $auth]
                if {$operation eq "pull"} {
                    if {($redirects ne "0" && $scheme ne "https") ||
                        ($storagePeers ne {} && $redirects eq "0")} {
                        error redirects
                    }
                    dict set options -redirects $redirects
                    dict set options -storagePeers $storagePeers
                    set effective [::tclllama::catalog::pullOptions $options]
                } else {
                    set effective [dict merge $options {-timeout 15000}]
                }
                set client [::tclllama::catalog::remote::settings "$scheme://$host/v2/$owner/$model" \
                    "$owner/$model" $operation $effective]
                if {$operation eq "pull"} {
                    ::tclllama::catalog::remote::storagePeers $storagePeers [dict get $client origin]
                }
            }
        }]} {
            throw {SERVER CONFIG} "invalid $operation repository policy"
        }
        dict set profiles $key $options
    }
    return $profiles
}

##########
# ::tclllama::server::pull::credentials
#
# Description: Read the bounded Basic credential pair for a validated challenge.
# Syntax: credentials path context
# Arguments: path - Absolute operator-selected private regular file;
#    context - Challenge already matched to the authorized HTTPS issuer.
# Returns: Username and password dictionary for the scoped HTTPS exchange.
# Errors: Invalid file, permissions or format. L1C redacts provider errors.
# Side effects: Opens and closes the credential file within the producer.
# Preconditions: The operator controls the file and its containing directories.
# Execution cycle: Called synchronously by L1C on an exact challenge match.
proc ::tclllama::server::pull::credentials {path context} {
    file lstat $path metadata
    if {$metadata(type) ne "file" || ($metadata(mode) & 0077) != 0 ||
        $metadata(size) > 8192 || ![file owned $path]} {
        error "invalid pull credential file"
    }
    set bytes [::tclllama::catalog::readBytes $path 8192]
    set pair [::tclllama::catalog::utf8 $bytes]
    if {[llength $pair] != 2} {
        error "invalid pull credential pair"
    }
    lassign $pair username password
    return [dict create username $username password $password]
}

##########
# ::tclllama::server::pull::route
#
# Description: Register the bounded pull request schema and delivery deadline.
# Syntax: route app service settings
# Arguments: app and service - Original identities; settings - Validated server settings.
# Returns: Empty string.
# Errors: Application registration errors propagate.
# Side effects: Installs POST /api/pull before the listener starts.
proc ::tclllama::server::pull::route {app service settings} {
    variable RECORD_LIMITS
    set fields {model {type string required 1} stream {type boolean}}
    return [::tclllama::application::route $app POST /api/pull \
         [list [namespace current]::request $service] \
         [dict create body json schema [dict create fields $fields unknown reject] \
             limits $RECORD_LIMITS requestValues 8 responseMs [expr {[dict get $settings pullMs] + 1000}]]]
}

##########
# ::tclllama::server::pull::request
#
# Description: Match the exact configured source and admit one mutation job.
# Syntax: request service request
# Arguments: service - Owning server; request - Typed, schema-checked application request.
# Returns: A fixed rejection or an X1 execution descriptor.
# Errors: 400 for malformed references, 403 for unauthorized sources and 503 for busy.
# Side effects: Assigns a job identity for an eligible request.
# Execution cycle: Runs synchronously in the listener. Network and disk work run in X1.
proc ::tclllama::server::pull::request {service request} {
    upvar #0 ::tclllama::server::instances($service) instance
    set body [lindex [dict get $request data] 1]
    set reference [lindex [dict get $body model] 1]
    if {[string length $reference] > 512 || [catch {::tclllama::catalog::normalize $reference} identity] ||
        [dict get $identity canonical] eq {}} {
        return [::tclllama::server::administration::failure 400 invalidRequest]
    }
    set key "[dict get $identity host]/[dict get $identity namespace]/[dict get $identity name]"
    if {[llength [split $reference /]] != 3 || ![dict exists $instance pullSources $key]} {
        return [::tclllama::server::administration::failure 403 sourceDenied]
    }
    set mode stream
    if {[dict exists $body stream] && ![lindex [dict get $body stream] 1]} {
        set mode fixed
    }
    set settings [dict get $instance settings]
    set options [dict merge [dict get $instance pullSources $key] [dict create \
         -maxBytes [dict get $settings pullBytes] -timeout [dict get $settings pullRequestMs] \
         -idleTimeout [dict get $settings pullIdleMs] \
         -retries [dict get $settings pullRetries] -retryDelay 100]]
    return [::tclllama::server::administration::job $service mutation [dict get $instance writeStore] \
         pull [list $reference $options $mode] [dict get $settings pullMs] $mode \
         [list [namespace current]::project]]
}

##########
# ::tclllama::server::pull::progressState
#
# Description: Partition effective X1 capacity for one administrative pull.
# Syntax: progressState budget attempts
# Arguments: budget - X1 delta capacity. attempts - Maximum attempts per resource.
# Returns: Pull callback state with separate quotas for phases, controls and samples.
# Errors: None for validated X1 settings.
# Side effects: None.
proc ::tclllama::server::pull::progressState {budget attempts} {
    dict with budget {
        # Reserve up to four full records for operation phases, including publication.
        set phaseEvents [expr {min(4, $events / 2, $bytes / (2 * $record))}]
        set phaseBytes [expr {$phaseEvents * $record}]
        set samples [expr {($events - $phaseEvents) / 2}]
        set sampleBytes [expr {($bytes - $phaseBytes) / 2}]
        return [dict create record $record attempts $attempts counters {} stride 1 nextBytes 1 \
            phase [dict create events $phaseEvents bytes $phaseBytes] \
            sample [dict create events $samples bytes $sampleBytes] \
            control [dict create events [expr {$events - $phaseEvents - $samples}] \
                bytes [expr {$bytes - $phaseBytes - $sampleBytes}]]]
    }
}

##########
# ::tclllama::server::pull::progress
#
# Description: Observe every callback and emit only bounded administrative deltas.
# Syntax: progress stateFrame mode event
# Arguments: stateFrame - Owning run frame. mode - Fixed or stream. event - Catalog event.
# Returns: continue or cancel.
# Errors: Non-budget execution errors propagate.
# Side effects: Updates only this operation's counters and emits against X1 credit.
proc ::tclllama::server::pull::progress {stateFrame mode event} {
    upvar $stateFrame progressState state
    if {[catch {::tclllama::execution::checkpoint}]} {
        return cancel
    }
    dict set state counters [dict filter $event key declaredBytes downloadedBytes reusedBytes]
    set kind [dict get $event event]
    if {$mode eq "fixed" || $kind eq "terminal"} {
        return continue
    }

    # --- P1. Compute one stride for the whole acquisition, including possible retries.
    set group control
    switch -- $kind {
        manifest_resolved {
            set planned [expr {[dict get $event declaredBytes] * [dict get $state attempts]}]
            # Use a conservative record estimate for planning. Charge actual bytes below.
            set estimate [expr {min(512, [dict get $state record])}]
            set slots [expr {max(1, min([dict get $state sample events],
                [dict get $state sample bytes] / $estimate))}]
            dict set state stride [expr {max(1, ($planned + $slots - 1) / $slots)}]
            set group phase
        }
        transfer_recovered - resolve_manifest - publish {set group phase}
        transfer_start {dict set state nextBytes [dict get $state stride]}
        progress {
            set current [dict get $event attemptBytes]
            if {$current < [dict get $state nextBytes] && $current != [dict get $event componentBytes]} {
                return continue
            }
            dict set state nextBytes [expr {$current + [dict get $state stride]}]
            set group sample
        }
    }

    # --- P2. Emit projected events only
    set data [dict filter $event key event digest attempt nextAttempt \
        declaredBytes downloadedBytes reusedBytes verification]
    if {[dict exists $event componentBytes]} {
        dict set data total [dict get $event componentBytes]
    }
    if {[dict exists $event attemptBytes]} {
        dict set data completed [dict get $event attemptBytes]
    }
    switch -- $kind {
        resolve_manifest {dict set data status "pulling manifest"}
        transfer_start - progress {dict set data status "pulling blob"}
        verify {dict set data status "verifying sha256 digest"}
        publish {dict set data status "writing manifest"}
        default {dict set data status [string map {_ { }} $kind]}
    }
    set payload [encoding convertto utf-8 $data]
    set cost [string length $payload]
    if {![dict get $state $group events] || $cost > [dict get $state record] ||
        $cost > [dict get $state $group bytes]} {
        return continue
    }
    if {[catch {::tclllama::execution::emit delta $payload} message details]} {
        if {[dict get $details -errorcode] eq {EXECUTION PRODUCER CANCEL}} {
            return cancel
        }
        return -options $details $message
    }
    set budget [dict get $state $group]
    dict incr budget events -1
    dict incr budget bytes -$cost
    dict set state $group $budget
    return continue
}

##########
# ::tclllama::server::pull::failure
#
# Description: Classify a pull error using public status codes and the local effect receipt.
# Syntax: failure code phase digest counters
# Arguments: code - Structured error code; phase and digest - Witnessed effect;
#    counters - Last published byte counts.
# Returns: Status code and bounded public fields.
# Errors: None for validated local state.
# Side effects: None.
proc ::tclllama::server::pull::failure {code phase digest counters} {
    switch -- $phase {
        committed {return [list 200 [dict merge $counters [dict create status success \
             outcome published digest $digest cleanup pending]]]}
        rename {return {503 {status error error outcomeUnknown}}}
        prepare {return {503 {status error error recoveryRequired}}}
    }
    switch -- [lrange $code 0 2] {
        {TCLLLAMA PULL LIMIT} {return {413 {status error error quotaExceeded}}}
        {TCLLLAMA CATALOG COLLISION} {return {409 {status error error destinationExists}}}
        {TCLLLAMA CATALOG BUSY} {return {503 {status error error unavailable}}}
        {TCLLLAMA CATALOG PENDING} -
        {TCLLLAMA CATALOG RECOVERY} {return {503 {status error error recoveryRequired}}}
        {TCLLLAMA PULL REFERENCE} -
        {TCLLLAMA CATALOG REFERENCE} {return {400 {status error error invalidRequest}}}
        {TCLLLAMA REGISTRY AUTH} {return {502 {status error error registryAuthentication}}}
        {TCLLLAMA PULL LENGTH} -
        {TCLLLAMA PULL FRAMING} -
        {TCLLLAMA PULL INTEGRITY} -
        {TCLLLAMA CATALOG FORMAT} -
        {TCLLLAMA CATALOG DUPLICATE_KEY} -
        {TCLLLAMA CATALOG UNSUPPORTED} {return {502 {status error error registryIntegrity}}}
        {TCLLLAMA PULL HTTP} {
            if {[lindex $code 3] == 404} {
                return {404 {status error error notFound}}
            }
        }
    }
    return {502 {status error error pullFailed}}
}

##########
# ::tclllama::server::pull::run
#
# Description: Acquire one scoped snapshot and preserve the local publication disposition.
# Syntax: run store reference options mode
# Arguments: store - Authorized write catalog; reference - Fully qualified model and optional pin;
#    options - L1C policy and budgets; mode - fixed or stream.
# Returns: HTTP status and public terminal fields.
# Errors: X1 sticky cancellation governs the supervisor receipt before a local effect.
# Side effects: Owns one pull through result classification in the mutation interpreter.
# Processing flow: P1. Invoke L1C with checkpoint and effect hooks. P2. Classify the result.
# Execution cycle: Invoked once by the X1 producer while occupying mutation admission.
proc ::tclllama::server::pull::run {store reference options mode} {
    set progressState [dict create counters {}]
    if {$mode eq "stream"} {
        set attempts [expr {1 + [dict get [::tclllama::catalog::pullOptions $options] -retries]}]
        set progressState [progressState [::tclllama::execution::deltaBudget] $attempts]
    }
    set ::tclllama::server::administration::mutation {}
    # --- P1. Acquire and publish through the existing L1C transaction
    set options [dict merge $options [dict create \
         -progress [list [namespace current]::progress #[info level] $mode] \
         -checkpoint ::tclllama::execution::checkpoint \
         -control ::tclllama::server::administration::mutationPhase]]
    set code [catch {::tclllama::catalog::pullModel $store $reference $options} result details]

    # --- P2. Project only the verified result or the witnessed phase
    if {$code} {
        lassign $::tclllama::server::administration::mutation phase digest
        return [failure [dict get $details -errorcode] $phase $digest [dict get $progressState counters]]
    }
    return [list 200 [dict merge [dict get $progressState counters] [dict create status success \
         outcome [dict get $result status] digest [dict get $result manifestDigest]]]]
}

##########
# ::tclllama::server::pull::project
#
# Description: Convert a vetted delta or terminal response into typed JSON fields.
# Syntax: project event data ?numericFields?
# Arguments: event - X1 delta or terminal; data - Stored result bytes at terminal.
#    numericFields - Additional numerical keys from the trusted producer.
# Returns: HTTP status and typed JSON object.
# Errors: Invalid producer data follows application projection policy.
# Side effects: None.
# Execution cycle: Invoked by application delivery in the listener interpreter.
proc ::tclllama::server::pull::project {event data {numericFields {}}} {
    set status 200
    if {[dict get $event type] eq "delta"} {
        set fields [encoding convertfrom utf-8 [dict get $event data]]
    } elseif {[dict get $event outcome] eq "ok"} {
        lassign [encoding convertfrom utf-8 $data] status fields
    } else {
        set status 503
        set error [expr {[dict get $event outcome] eq "cancelled" ? "cancelled" : "outcomeUnknown"}]
        set fields [dict create status error error $error]
    }
    set node {}
    lappend numericFields declaredBytes downloadedBytes reusedBytes attempt nextAttempt completed total
    dict for {key value} $fields {
        set type string
        if {$key in $numericFields} {
            set type number
        }
        dict set node $key [list $type $value]
    }
    return [list $status [list object $node]]
}
