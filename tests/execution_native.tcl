# ========================================================================
# execution_native.tcl
# Project: Tcl-Llama
# Module: Native owner integration probe
# License: MIT
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Compare direct and Thread executions and verify terminal and release
#    under cancellation, backpressure, recoverable errors and concurrency.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Command-line probe, with a nonzero exit for any failed assertion.
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, Thread 2.8, static-common tclllama and Linux /proc.
#    The optional projector requires the static-MTMD build.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads the supplied GGUF files and process resource counters.
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh execution_native.tcl packageDir modelPath ?projectorPath?
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Samples resources before and after runs and joins all Thread owners.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use the authorized SmolVLM fixture with a single application thread
#    per native context. Trace timestamps represent the local run.
# ========================================================================

lassign $argv packageDir modelPath projectorPath
lappend auto_path [file normalize $packageDir]
package require tclllama::execution::native 0.1.0
package require tclllama::execution::thread 0.1.0

##########
##########
## Namespace: ::nativeTest
## Description: Store observations from one integration run.
## Public API: None.
## Internal groups: Assertions, traces, event loop and dispatch.
## State: Owner executor, fixtures, per-job event data and counts.
## Dependencies: Tcl 8.6 and the native and Thread execution packages.
## Lifecycle: Initialized for this process and cleared on exit.
## Restrictions: Run only in the supervising interpreter.
namespace eval ::nativeTest {
    namespace export -clear
    variable executor {}
    variable events {}
    variable results {}
    variable stages {}
    variable gate {}
    variable signals {}
    variable stream {}
    variable next 0
    variable done 0
    variable model [file normalize $::modelPath]
    variable projector $::projectorPath
}


# ---------- Assertions and traces ----------

##########
# ::nativeTest::check
#
# Description: Assert the outcome of one named probe.
# Syntax: check condition label
# Arguments: condition - Tcl boolean. label - Test case description.
# Returns: Empty.
# Errors: Raises an assertion failure.
# Side effects: Records successful assertions on stdout.
proc ::nativeTest::check {condition label} {
    if {!$condition} {
        error "FAIL $label"
    }
    puts "PASS $label"
}

##########
# ::nativeTest::resource
#
# Description: Report model mappings, descriptors and process memory in KiB.
# Syntax: resource label
# Arguments: label - Sampling point.
# Returns: Number of mappings that end in the model path.
# Errors: Propagates procfs errors.
# Side effects: Opens two procfs reports and logs a resource sample.
proc ::nativeTest::resource {label} {
    variable model
    set modelMaps 0
    set projectorMaps 0
    set fixtureFiles 0
    foreach fd [glob -nocomplain /proc/[pid]/fd/*] {
        if {![catch {file readlink $fd} target] &&
                ([string match *.gguf $target] || [string match {*.gguf (deleted)} $target])} {
            incr fixtureFiles
        }
    }
    set channel [open /proc/[pid]/maps r]
    try {
        while {[gets $channel line] >= 0} {
            if {[string match "*/[file tail $model]" $line]} {
                incr modelMaps
            }
            if {[string match {*mmproj-*.gguf} $line]} {
                incr projectorMaps
            }
        }
    } finally {
        close $channel
    }
    set memory {}
    set channel [open /proc/[pid]/smaps_rollup r]
    try {
        while {[gets $channel line] >= 0} {
            if {[regexp {^(Rss|Pss|Private_Clean|Private_Dirty):\s+([0-9]+)} $line -> key value]} {
                dict set memory $key $value
            }
        }
    } finally {
        close $channel
    }
    puts [list RESOURCE $label $memory modelMaps $modelMaps projectorMaps $projectorMaps \
        fixtureFiles $fixtureFiles descriptors [llength [glob -nocomplain /proc/[pid]/fd/*]]]
    return [expr {$modelMaps + $projectorMaps + $fixtureFiles}]
}

##########
# ::nativeTest::bridge
#
# Description: Record the signal cell timings at transport release.
# Syntax: bridge action correlation
# Arguments: action - Bridge action. correlation - Transport job identity.
# Returns: Native bridge completion.
# Errors: Propagates lifecycle failure.
# Side effects: Records the final native stamps in the supervisor.
proc ::nativeTest::bridge {action correlation} {
    variable signals
    set result [::tclllama::execution::native::signalBridge $action $correlation]
    if {$action eq "release"} {
        set id [lindex $correlation 2]
        dict set signals $id $result
        puts [list SIGNAL $id $result]
        set reuse [catch {::tclllama::execution::native::signalBridge request $correlation}]
        if {!$reuse} {
            error "released signal still accepts cancellation"
        }
    }
    return $result
}


# ---------- Supervision ----------

##########
# ::nativeTest::event
#
# Description: Record events, enforce credit and trigger the selected cancellation.
# Syntax: event frame
# Arguments: frame - A supervisor event.
# Returns: Empty.
# Errors: Injects a consumer exception for the configured case.
# Side effects: Tracks typed results, stream bytes, timelines and release.
proc ::nativeTest::event {frame} {
    variable executor
    variable events
    variable stages
    variable results
    variable gate
    variable stream
    variable done
    set id [dict get $frame id]
    set type [dict get $frame type]
    dict lappend events $id $frame
    switch -- $type {
        progress {
            set stage [dict get $frame data stage]
            dict lappend stages $id $stage
            puts [list EVENT $id $type $stage [dict get $frame at]]
            if {[dict exists $gate $id] && [dict get $gate $id] eq $stage} {
                if {$stage eq "visionEncodeEnter"} {
                    resource activeVisionEncode
                }
                ::nativeTest::cancel $id $stage
            }
        }
        delta {
            set bytes [dict get $frame data]
            if {[encoding convertto utf-8 [encoding convertfrom utf-8 $bytes]] ne $bytes} {
                error "partial or invalid UTF-8 delta"
            }
            dict append stream $id $bytes
            if {[dict exists $gate $id] && [dict get $gate $id] eq "consumerError"} {
                error "injected consumer failure"
            }
            $executor credit $id [dict get $frame seq] [string length $bytes] 1
        }
        result {
            dict set results $id [::tclllama::execution::native::unpack [dict get $frame data]]
        }
        started - cancelSeen - terminal - released {
            puts [list EVENT $id $type [dict get $frame at] \
                [dict remove $frame version epoch id seq at type]]
            if {$type eq "released"} {
                incr done
            } elseif {$type eq "terminal" && [dict get $gate $id] eq "lateTerminal"} {
                dict set gate $id [::nativeTest::cancel $id late]
            }
        }
    }
}

##########
# ::nativeTest::cancel
#
# Description: Register and timestamp cancellation from the test supervisor.
# Syntax: cancel id reason
# Arguments: id - Work identifier. reason - Test cancellation label.
# Returns: Supervisor cancellation outcome.
# Errors: Propagates supervisor failures.
# Side effects: Records the monotonic millisecond timestamp.
proc ::nativeTest::cancel {id reason} {
    variable executor
    set result [$executor cancel $id $reason]
    puts [list INTENT $id $reason [::tclllama::execution::now] $result]
    return $result
}

##########
# ::nativeTest::waitFor
#
# Description: Pump events until a trusted test condition holds.
# Syntax: waitFor condition
# Arguments: condition - Tcl expression in the test caller.
# Returns: Empty.
# Errors: Fails after the test watchdog expires.
# Side effects: May deliver timer and executor callbacks.
proc ::nativeTest::waitFor {condition} {
    set limit [expr {[clock milliseconds] + 90000}]
    while {![uplevel 1 [list expr $condition]]} {
        if {[clock milliseconds] >= $limit} {
            error "watchdog expired: $condition"
        }
        after 2
        update
    }
}

##########
# ::nativeTest::submit
#
# Description: Encode and submit one job with optional gate and credit.
# Syntax: submit kind request ?stage? ?initialEvents?
# Arguments: kind - Owner capability. request - Native request dict.
#    stage - Optional cancellation stage. initialEvents - Initial credit.
# Returns: Work ID and admission state.
# Errors: Propagates submission failure.
# Side effects: Schedules one job and arms an optional event gate.
proc ::nativeTest::submit {kind request {stage {}} {initialEvents 1}} {
    variable executor
    variable next
    variable gate
    set id [incr next]
    dict set gate $id $stage
    set bytes [::tclllama::execution::native::pack $request]
    set status [$executor submit [dict create id $id kind $kind data $bytes \
        initialEvents $initialEvents] ::nativeTest::event]
    return [list $id [dict get $status state]]
}

##########
# ::nativeTest::field
#
# Description: Read an observed event field after a job has released.
# Syntax: field id type key
# Arguments: id - Work ID. type - Event type. key - Field name.
# Returns: Matching event field, or an empty value.
# Errors: None for an admitted job.
# Side effects: None.
proc ::nativeTest::field {id type key} {
    variable events
    foreach frame [dict get $events $id] {
        if {[dict get $frame type] eq $type && [dict exists $frame $key]} {
            return [dict get $frame $key]
        }
    }
    return {}
}

##########
# ::nativeTest::run
#
# Description: Execute the fixture-backed integration campaign.
# Syntax: run
# Arguments: None.
# Returns: Empty.
# Errors: Propagates failed assertions and native diagnostics.
# Side effects: Creates, exercises and joins Thread owners.
proc ::nativeTest::run {} {
    variable executor
    variable stages
    variable results
    variable stream
    variable signals
    variable done
    variable model
    variable projector

    # --- P1. Establish a direct oracle and two independent owners
    resource before
    set base [dict create operation generate model $model text {The capital of France is} maxTokens 4]
    set oracle [::tclllama::execution::native::run $base]
    package require tclllama 0.1.0
    set rawModel [llama::model_load $model -options {n_gpu_layers 0}]
    set rawContext [llama::context_create $rawModel 512 \
        -options {n_threads 1 n_threads_batch 1 n_batch 128 n_ubatch 32}]
    try {
        set raw [llama::generate $rawContext [dict get $base text] -max_tokens 4 \
            -details true -options {temperature 0 seed 7}]
        check [expr {$raw eq [dict get $oracle result]}] directBindingEquivalence
        set child [interp create]
        try {
            interp eval $child [list set auto_path $::auto_path]
            interp eval $child {package require tclllama 0.1.0}
            set rc [catch {interp eval $child [list llama::context_create $rawModel 512]}]
            check [expr {$rc == 1 && [interp eval $child [list info commands $rawModel]] eq {}}]                 foreignHandleRejected
            set signal probe-correlation
            llama::execution_signal create $signal
            try {
                set foreign [catch {interp eval $child [list llama::execution_signal request $signal]}]
                set duplicate [catch {llama::execution_signal create $signal}]
                check [expr {$foreign && $duplicate}] signalCreatorIsolation
            } finally {
                llama::execution_signal release $signal
            }
        } finally {
            interp delete $child
        }
    } finally {
        llama::context_free $rawContext
        llama::model_free $rawModel
    }
    set owners {}
    foreach kind {first second} {
        dict set owners $kind [dict replace [::tclllama::execution::native::ownerSpec $kind] \
            bridge ::nativeTest::bridge]
    }
    set opts {requestBytes 80000}
    set executor [::tclllama::execution::thread::create $owners $opts]

    # --- P2. Verify deterministic results, credit and independent progress
    lassign [submit first $base] normal state
    set streaming [dict replace $base stream 1 maxTokens 12]
    lassign [submit second $streaming] streamed other
    waitFor {$done == 2}
    check [expr {$state eq "accepted" && $other eq "accepted" &&
        [dict get $results $normal] eq $oracle}] independentOwners
    set text [dict get $results $streamed result output]
    check [expr {[encoding convertfrom utf-8 [dict get $stream $streamed]] eq $text && $text ne {}}] \
        streamingReconstructsText
    check [expr {[field $streamed started at] <= [field $normal released at]}] overlappingOwners

    lassign [submit first $streaming {} 0] blocked
    lassign [submit first $base] queued state
    check [expr {$state eq "queued" && [cancel $queued queue] eq "removed"}] queuedCancel
    waitFor {[dict exists $stages $blocked] && "beforeDelta" in [dict get $stages $blocked]}
    waitFor {[resource activeCredit] > 0}
    after 220
    check [expr {[cancel $blocked noCredit] eq "requested"}] cancelWaitingCredit
    waitFor {$done == 4}
    check [expr {[field $queued started at] eq {} && [field $blocked terminal outcome] eq "cancelled"
        && [field $blocked result data] eq {} && [field $blocked cancelSeen at] ne {}}] cancelledBeforeResult
    check [expr {[resource afterCredit] == 0}] modelMappingsReleased

    # --- P3. Exercise phase cancellation, rollback policy and recovery
    set long [dict replace $base text [string repeat {The city is large. } 43] maxTokens 12]
    foreach {phase request} [list loadPoll [dict replace $long loadMode read] prefill $long decodeEnter $base \
            embeddingEnter [dict replace $base operation embed text [string repeat {a short sentence } 6]]] {
        set target [expr {$done + 1}]
        lassign [submit first $request $phase] id
        waitFor {$done == $target}
        check [expr {[field $id terminal outcome] eq "cancelled"}] cancel-$phase
        check [expr {[resource after-$phase] == 0}] release-$phase
        lassign [dict get $signals $id] intent graph returned load restored
        if {$phase eq "loadPoll"} {
            check [expr {$load > 0 && $restored >= $load}] inLoaderObservation
        } else {
            check [expr {$intent > 0 && $graph >= $intent && $returned >= $graph}] engine-$phase
        }
    }
    set target [expr {$done + 4}]
    lassign [submit first $streaming consumerError] consumer
    lassign [submit second [dict replace $base model ${model}.missing]] nativeError
    lassign [submit first [dict replace $base operation chat text {Say hello.}]] chat
    lassign [submit second $base] recovered
    waitFor {$done == $target}
    check [expr {[field $consumer terminal outcome] eq "cancelled"}] consumerError
    check [expr {[field $nativeError terminal outcome] eq "failed" &&
        [dict exists [field $nativeError terminal diagnostic] code]}] nativeErrorDiagnostic
    check [expr {[dict get $results $chat type] eq "text" &&
        [dict get $results $recovered] eq $oracle}] recoveryAndChat

    # --- P4. Verify copied vectors and the basic advanced-plan path
    set embedding [dict replace $base operation embed]
    set referenceModel [llama::model_load $model -options {n_gpu_layers 0 load_mode 1}]
    set referenceContext {}
    try {
        set referenceContext [llama::embedding_context_create $referenceModel 512 -options {
            n_threads 1 n_threads_batch 1 n_batch 128 n_ubatch 32 pooling_type mean
        }]
        set embedRef [llama::embed $referenceContext [dict get $embedding text] -format f32le]
    } finally {
        if {$referenceContext ne {}} {
            llama::context_free $referenceContext
        }
        llama::model_free $referenceModel
    }
    set target [expr {$done + 2}]
    lassign [submit first $embedding] vector
    lassign [submit second [dict replace $base operation plan stops {city} maxTokens 16]] plan
    waitFor {$done == $target}
    set vec [dict get $results $vector]
    set vectorBytes [binary decode base64 [dict get $vec data]]
    binary scan $vectorBytes r* components
    check [expr {[dict get $vec format] eq "f32le" && $vectorBytes eq $embedRef &&
        [llength $components] == [dict get $vec count]}] binaryEmbedding
    set planResult [dict get $results $plan result]
    check [expr {[dict get $planResult reason] eq "text_marker" &&
        [string first city [dict get $planResult message content]] < 0}] advancedPlanStop
    set utfRequest [dict replace $streaming text {中文对话：你好！今天的天气} maxTokens 10]
    set target [expr {$done + 1}]
    lassign [submit first $utfRequest] utf
    waitFor {$done == $target}
    set joined [encoding convertfrom utf-8 [dict get $stream $utf]]
    check [expr {[regexp {[^\u0000-\u007f]} $joined] &&
        $joined eq [dict get $results $utf result output]}] multibyteNativeFragmentIntegrity
    set copied [dict create text "café ☕ \u0000 東京" binary [binary encode base64 \x00\xff\x80]]
    check [expr {[::tclllama::execution::native::unpack \
        [::tclllama::execution::native::pack $copied]] eq $copied}] utf8AndBinaryEnvelope

    variable gate
    set target [expr {$done + 2}]
    lassign [submit first $long prefill] isolated
    lassign [submit second $base lateTerminal] surviving
    waitFor {$done == $target}
    check [expr {[field $isolated terminal outcome] eq "cancelled" &&
        [dict get $results $surviving] eq $oracle &&
        [dict get $gate $surviving] eq "alreadyTerminal"}] isolationAndLateCancel
    if {$projector ne {}} {
        set visual [dict replace $base operation vision projector $projector maxTokens 2 \
            text {What is the main color in this image? Answer in one word.} \
            rgb128 [binary encode base64 [binary decode hex [string repeat ff0000 16384]]]]
        set target [expr {$done + 1}]
        lassign [submit second $visual visionEncodeEnter] cancelled
        waitFor {$done == $target}
        check [expr {[field $cancelled terminal outcome] eq "cancelled" &&
            [field $cancelled cancelSeen at] ne {}}] visionCheckpoint
        check [expr {[resource afterVision] == 0}] visionRelease
    }

    # --- P5. Close active work and repeat owner and child teardown
    set target [expr {$done + 1}]
    lassign [submit first $streaming {} 0] closing
    waitFor {[dict exists $stages $closing] && "beforeDelta" in [dict get $stages $closing]}
    $executor close cancel [expr {[::tclllama::execution::now] + 10000}]
    waitFor {[dict get [$executor info] state] eq "closed" && $done == $target}
    $executor destroy
    for {set cycle 0} {$cycle < 3} {incr cycle} {
        set executor [::tclllama::execution::thread::create $owners $opts]
        set target [expr {$done + 1}]
        lassign [submit first $base] repeated
        waitFor {$done == $target}
        check [expr {[dict get $results $repeated] eq $oracle}] repeatedOwner-$cycle
        $executor close drain 0
        waitFor {[dict get [$executor info] state] eq "closed"}
        $executor destroy
    }
    check [expr {[resource final] == 0}] noFixtureResources
}

::nativeTest::run
