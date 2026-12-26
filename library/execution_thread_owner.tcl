# ========================================================================
# execution_thread_owner.tcl
# Project: Tcl-Llama
# Module: Private Thread owner runtime
# Version: Follows configure.ac.
# License: See LICENSE.
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Run one trusted producer in a disposable or resident child interpreter.
#    Use a shared latch for cancellation and one mailbox slot for data.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    The child interpreter exposes checkpoint and emit. Disposable producers
#    also have beginEffect. See EXECUTION.md for producer contracts.
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Thread 2.8 TSV and the common execution validators.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Sources the producer and, for a resident, the sibling lifecycle library.
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    One runtime per Thread. Release requires disposable child deletion or
#    confirmation of resident work cleanup before capacity is returned.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Producer files are trusted. Producer code must cooperate at checkpoints
#    and must keep resources inside its interpreter or clean them on unwind.
# ========================================================================

package require Thread 2.8

##########
##########
## Namespace: ::tclllama::execution::thread::owner
## Description: Worker-side execution and fixed-slot publication.
## Public API: None in the owner interpreter.
## Internal groups: Initialization, event publication and producer control.
## State: Owner configuration, optional persistent child and one active job.
## Dependencies: Thread TSV and common execution validators.
## Lifecycle: Initialize before first dispatch. Job state ends before release.
## Restrictions: The producer child may call only the documented owner aliases.
##########
namespace eval ::tclllama::execution::thread::owner {
    variable mailbox
    variable file
    variable context
    variable residentChild {}
    variable ownerIdentity
    variable lastUnloadSerial 0
}

##########
# ::tclllama::execution::thread::owner::initialize
#
# Description: Initialize a Thread owner and its optional persistent native child.
# Syntax: initialize channel producer identity artifact
# Arguments: channel - Private mailbox. producer - Trusted script path.
#    identity - Owner name and transport generation. artifact - Optional resident recipe.
# Returns: Unspecified after startup.
# Errors: Persistent child setup errors propagate to the factory.
# Side effects: Creates, configures and retains the optional producer interpreter.
# Processing flow: Record configuration, then attach an opted-in resident producer.
##########
proc ::tclllama::execution::thread::owner::initialize {channel producer identity artifact} {
    # --- P1. Save the configuration common to both ownership modes
    variable mailbox $channel
    variable file $producer
    variable ownerIdentity $identity
    variable residentChild
    if {$artifact eq {}} {
        return
    }

    # --- P2. Initialize the child that will keep the model
    set residentChild [interp create]
    interp eval $residentChild {namespace eval ::tclllama::execution {}}
    foreach command {checkpoint emit} {
        interp alias $residentChild ::tclllama::execution::$command {} [namespace current]::$command
    }
    interp alias $residentChild ::tclllama::execution::residentReport {} \
        [namespace current]::reportResident
    interp eval $residentChild [list source $producer]
    interp eval $residentChild [list source [file join [file dirname $producer] model_resident.tcl]]
    interp eval $residentChild [list ::tclllama::resident::configure $artifact \
        ::tclllama::execution::residentReport]
}

##########
# ::tclllama::execution::thread::owner::reportResident
#
# Description: Exchange only the current resident metadata through the Thread mailbox.
# Syntax: reportResident snapshot
# Arguments: snapshot - Copied lifecycle state, counters and lease identity.
# Returns: Empty string.
# Errors: TSV errors propagate.
# Side effects: Replaces a fixed slot. Synchronously invoked inside the producer.
##########
proc ::tclllama::execution::thread::owner::reportResident {snapshot} {
    variable mailbox
    variable ownerIdentity
    lassign $ownerIdentity name generation
    tsv::set $mailbox resident [dict merge $snapshot [dict create owner $name generation $generation]]
    return
}

##########
# ::tclllama::execution::thread::owner::unload
#
# Description: Run the explicit unload in the model's own interpreter.
# Syntax: unload
# Arguments: None.
# Returns: The newly published resident snapshot.
# Errors: A busy lease or native release failure propagates.
# Side effects: Frees weights and keeps the producer interpreter alive.
##########
proc ::tclllama::execution::thread::owner::unload {} {
    variable residentChild
    variable mailbox
    interp eval $residentChild {::tclllama::resident::unload}
    return [tsv::get $mailbox resident]
}

##########
# ::tclllama::execution::thread::owner::unloadRequest
#
# Description: Publish the generation-local result of explicitly unloading a resident.
# Syntax: unloadRequest ?token?
# Arguments: token - Optional stamped policy unload identity.
# Returns: Empty string.
# Errors: Publishes a failed receipt if weight release is uncertain.
# Side effects: Updates the separate unload receipt after the owner-local call.
# Execution cycle: One asynchronous command while the supervisor reserves this owner.
##########
proc ::tclllama::execution::thread::owner::unloadRequest {{token {}}} {
    variable mailbox
    variable lastUnloadSerial
    if {$token ne {}} {
        set current [tsv::get $mailbox resident]
        foreach key {owner generation object} {
            if {[dict get $current $key] ne [dict get $token $key]} {
                return
            }
        }
        set serial [dict get $token serial]
        if {$serial <= $lastUnloadSerial || [dict get $current state] ne "idle"} {
            return
        }
        set lastUnloadSerial $serial
    }
    set code [catch {unload} snapshot]
    if {$token eq {}} {
        set receipt [expr {$code ? "failed" : "unloaded"}]
    } else {
        if {$code} {
            set snapshot {}
        }
        set receipt [dict create token $token snapshot $snapshot]
    }
    tsv::set $mailbox unload $receipt
    return
}

##########
# ::tclllama::execution::thread::owner::shutdown
#
# Description: Unload and delete the idle persistent producer before reporting closure.
# Syntax: shutdown
# Arguments: None.
# Returns: Empty string.
# Errors: Publishes a failed receipt when cleanup cannot be confirmed.
# Side effects: Records completion for the transport to release and join this Thread.
# Execution cycle: Queued once by closing transport after every job receipt.
##########
proc ::tclllama::execution::thread::owner::shutdown {} {
    variable residentChild
    variable mailbox
    set code [catch {
        unload
        interp delete $residentChild
        set residentChild {}
    }]
    tsv::set $mailbox shutdown [expr {$code ? "failed" : "closed"}]
    return
}

##########
# ::tclllama::execution::thread::owner::frame
#
# Description: Build the next ordered frame for the active reservation.
# Syntax: frame type stamp ?fields?
# Arguments: type - Event kind. stamp - Monotonic ms. fields - Type-specific dict.
# Returns: Frame dict.
# Errors: None expected for validated input.
# Side effects: Advances the active job's wire ordinal.
##########
proc ::tclllama::execution::thread::owner::frame {type stamp {fields {}}} {
    variable context
    dict incr context seq
    dict merge [dict create version 1 id [dict get $context id] \
        epoch [dict get $context epoch] seq [dict get $context seq] \
        type $type at $stamp] $fields
}

##########
# ::tclllama::execution::thread::owner::checkpoint
#
# Description: Observe cancellation and the run deadline before a local effect.
# Syntax: checkpoint ?observeEffect?
# Arguments: observeEffect - Report cancellation or deadline during an effect without
#    making the result sticky. The caller then classifies the effect it witnessed.
# Returns: Empty string if execution may continue.
# Errors: EXECUTION PRODUCER CANCEL once cancellation is observed, then sticky.
# Side effects: Publishes at most one cancelSeen frame before beginEffect.
# Execution cycle: Synchronous alias called from the producer or its wrapper.
#    It reads shared state directly while the owner event loop is busy.
# Example: ::tclllama::execution::checkpoint
##########
proc ::tclllama::execution::thread::owner::checkpoint {{observeEffect 0}} {
    variable mailbox
    variable context
    set effect [dict exists $context effect]
    if {$effect && !$observeEffect} {
        return
    }
    set reason [dict get $context cancelled]
    if {$reason eq {}} {
        set reason [tsv::get $mailbox cancel]
        set deadline [dict get $context deadline]
        if {$reason eq {} && (!$deadline || [::tclllama::execution::now] < $deadline)} {
            return
        }
        if {$reason eq {}} {
            set reason runDeadline
        }
        if {!$effect} {
            dict set context cancelled $reason
            set event [frame cancelSeen [::tclllama::execution::now] [dict create reason $reason]]
            tsv::set $mailbox cancelSeen [list $event]
        }
    }
    throw {EXECUTION PRODUCER CANCEL} $reason
}

##########
# ::tclllama::execution::thread::owner::beginEffect
#
# Description: Close the cancellation window before an irreversible local operation.
# Syntax: beginEffect
# Arguments: None.
# Returns: Empty string.
# Errors: EXECUTION PRODUCER CANCEL if cancellation is already observable.
# Side effects: Leaves subsequent completion classification to the disposable producer.
# Execution cycle: Synchronous alias. The supervisor still enforces retirement deadlines.
proc ::tclllama::execution::thread::owner::beginEffect {} {
    variable context
    checkpoint
    dict set context effect 1
    return {}
}

##########
# ::tclllama::execution::thread::owner::deltaBudget
#
# Description: Expose the current job's remaining delta capacity to its producer.
# Syntax: deltaBudget
# Arguments: None.
# Returns: Dictionary with events, bytes and maximum record size.
# Errors: Requires an active owner context.
# Side effects: None. Credit and execution limits remain under X1 control.
proc ::tclllama::execution::thread::owner::deltaBudget {} {
    variable context
    set limits [dict get $context limits]
    return [dict create events [expr {[dict get $limits totalDeltas] - [dict get $context deltas]}] \
        bytes [expr {[dict get $limits totalDeltaBytes] - [dict get $context deltaBytes]}] \
        record [dict get $limits deltaBytes]]
}

##########
# ::tclllama::execution::thread::owner::emit
#
# Description: Offer advisory progress or publish a delta after credit is available.
# Syntax: emit type data
# Arguments:
#    type - progress or delta. data - Progress dict (256 UTF-8 bytes) or
#    a nonempty binary delta within the configured per-event and cumulative limits.
# Returns: published, or dropped for coalesced or exhausted progress.
# Errors: EXECUTION PRODUCER LIMIT, EXECUTION PRODUCER TYPE or cancellation.
# Side effects: Spends credit only when publishing a delta.
# Processing flow: Validate, try the data slot under lock, and wait outside
#    the lock for another checkpoint if a delta is still pending.
# Execution cycle: Synchronous producer alias. Delta retries wait 2 ms between
#    checkpoint attempts, without an event loop or a pending Thread send.
# Example: ::tclllama::execution::emit delta $binaryChunk
##########
proc ::tclllama::execution::thread::owner::emit {type data} {
    variable mailbox
    variable context
    set limits [dict get $context limits]

    # --- P1. Validate the offered event
    checkpoint
    switch -- $type {
        progress {
            if {[::tclllama::execution::progressSize $data] < 0} {
                throw {EXECUTION PRODUCER LIMIT} "invalid or oversized progress record"
            }
            if {[dict get $context progress] >= [dict get $limits progressEvents]} {
                return dropped
            }
            set cost 0
        }
        delta {
            set cost [::tclllama::execution::octets $data [dict get $limits deltaBytes]]
            if {$cost <= 0 || [dict get $context deltas] >= [dict get $limits totalDeltas] ||
                    [dict get $context deltaBytes] + $cost > [dict get $limits totalDeltaBytes]} {
                throw {EXECUTION PRODUCER LIMIT} "delta exceeds its payload or cumulative limit"
            }
            set data [binary format a* $data]
        }
        default {
            throw {EXECUTION PRODUCER TYPE} "expected progress or delta"
        }
    }

    while {1} {
        # --- P2. Publish to the one data slot
        set stamp [::tclllama::execution::now]
        set published 0
        tsv::lock $mailbox {
            if {![tsv::exists $mailbox data] && ($type eq "progress" ||
                    ([tsv::get $mailbox bytes] >= $cost && [tsv::get $mailbox events] > 0))} {
                if {$type eq "delta"} {
                    tsv::incr $mailbox bytes -$cost
                    tsv::incr $mailbox events -1
                    dict incr context deltaBytes $cost
                    dict incr context deltas
                } else {
                    dict incr context progress
                }
                set event [frame $type $stamp [dict create data $data]]
                tsv::set $mailbox data [list $event]
                set published 1
            }
        }
        if {$published} {
            return published
        }
        if {$type eq "progress"} {
            return dropped
        }

        # --- P3. Wait with exactly one pending delta in the producer stack
        after 2
        checkpoint
    }
}

##########
# ::tclllama::execution::thread::owner::produce
#
# Description: Load and invoke the trusted producer, then classify its return.
# Syntax: produce child request
# Arguments: child - Owned interpreter. request - Validated request dict.
# Returns: List of monotonic return time, outcome, reason, result and optional error.
# Errors: Producer failures are converted to bounded reason labels.
# Side effects: Sources the configured script and invokes its global produce command.
# Processing flow: Install the producer aliases, then run and classify completion.
##########
proc ::tclllama::execution::thread::owner::produce {child request} {
    variable file
    variable context
    variable residentChild
    variable ownerIdentity

    # --- P1. Bind the producer to this reservation
    if {$residentChild eq {}} {
        interp eval $child {namespace eval ::tclllama::execution {}}
        interp alias $child ::tclllama::execution::checkpoint {} [namespace current]::checkpoint
        interp alias $child ::tclllama::execution::emit {} [namespace current]::emit
        interp alias $child ::tclllama::execution::deltaBudget {} [namespace current]::deltaBudget
        interp alias $child ::tclllama::execution::beginEffect {} [namespace current]::beginEffect
    } else {
        lassign $ownerIdentity owner generation
        set token [dict create owner $owner generation $generation \
            epoch [dict get $context epoch] id [dict get $context id]]
        interp alias $child ::tclllama::execution::residentLease {} lindex [list $token] 0
    }
    interp alias $child ::tclllama::execution::correlation {} lindex \
        [list [dict get $context correlation]] 0

    # --- P2. Classify producer return or unwind
    set code [catch {
        checkpoint
        if {$residentChild eq {}} {
            interp eval $child [list source $file]
            checkpoint
        }
        interp eval $child [list ::produce $request]
    } result details]
    set stamp [::tclllama::execution::now]
    # A producer may catch the alias error, so test the sticky state again.
    if {[catch {checkpoint} reason]} {
        return [list $stamp cancelled $reason {}]
    }
    if {$code} {
        set reason producerError
        if {[dict exists $details -errorcode] &&
                [dict get $details -errorcode] eq {EXECUTION PRODUCER INPUT}} {
            set reason rejectedInput
        }
        if {[dict exists $details -errorcode] &&
                [dict get $details -errorcode] eq {EXECUTION PRODUCER LIMIT}} {
            set reason producerLimit
        }
        if {[dict exists $details -errorcode] &&
                [dict get $details -errorcode] eq {EXECUTION PRODUCER NATIVE} &&
                [::tclllama::execution::textSize $result 1024] >= 0} {
            return [list $stamp failed nativeError {} $result]
        }
        return [list $stamp failed $reason {}]
    }
    if {[::tclllama::execution::octets $result [dict get $context limits resultBytes]] < 0} {
        return [list $stamp failed resultBytes {}]
    }
    return [list $stamp ok {} [binary format a* $result]]
}

##########
# ::tclllama::execution::thread::owner::execute
#
# Description: Execute a reservation and prove cleanup for its ownership mode.
# Syntax: execute
# Arguments: None. The one work slot carries the validated assignment.
# Returns: List of epoch and job ID after work cleanup.
# Errors: Unexpected cleanup errors propagate and leave the reservation outstanding.
# Side effects: Publishes events and deletes the interpreter only for disposable work.
# Processing flow: Claim work, publish terminal, then verify work cleanup.
##########
proc ::tclllama::execution::thread::owner::execute {} {
    variable mailbox
    variable context
    variable residentChild

    # --- P1. Claim the reservation
    lassign [tsv::pop $mailbox work] epoch request deadline limits correlation
    set id [dict get $request id]
    set context [dict create id $id epoch $epoch deadline $deadline limits $limits \
        seq 0 cancelled {} progress 0 deltas 0 deltaBytes 0 correlation $correlation]
    tsv::set $mailbox started [list [frame started [::tclllama::execution::now]]]

    # --- P2. Run the producer and commit terminal
    set child $residentChild
    try {
        if {[catch {
            if {$child eq {}} {
                set child [interp create]
            }
            produce $child $request
        } completion]} {
            set completion [list [::tclllama::execution::now] failed ownerError {}]
        }
        lassign $completion returnedAt outcome reason data diagnostic
        set stamp [::tclllama::execution::now]
        set final {}
        if {$outcome eq "ok"} {
            lappend final [frame result $stamp [dict create data $data]]
        }
        set fields [dict create outcome $outcome reason $reason returnedAt $returnedAt]
        if {$reason eq "nativeError"} {
            dict set fields diagnostic $diagnostic
        }
        lappend final [frame terminal $stamp $fields]
        tsv::set $mailbox final $final
    } finally {
        # --- P3. Confirm that the job can no longer access owner resources
        unset context
        if {$residentChild ne {}} {
            if {[catch {interp eval $child {::tclllama::resident::settled}} settled] ||
                    !$settled} {
                tsv::set $mailbox unsafe 1
                throw {EXECUTION RESIDENT UNSAFE} "resident work cleanup was not confirmed"
            }
            foreach command {correlation residentLease} {
                interp alias $child ::tclllama::execution::$command {}
            }
        } elseif {$child ne {} && [interp exists $child]} {
            interp delete $child
        }
    }
    return [list $epoch $id]
}

##########
# ::tclllama::execution::thread::owner::run
#
# Description: Publish the release receipt after work cleanup and stack unwind.
# Syntax: run
# Arguments: None. The owner reads its pending assignment from the work slot.
# Returns: Empty string after the release write.
# Errors: Unexpected runtime errors leave the reservation outstanding.
# Side effects: Runs the job and publishes the independent release receipt.
# Execution cycle: One synchronous body per asynchronous dispatch. No competing
#    assignment runs on this owner before the receipt is published.
##########
proc ::tclllama::execution::thread::owner::run {} {
    variable mailbox
    if {[catch {execute} receipt details]} {
        if {[dict exists $details -errorcode] &&
                [dict get $details -errorcode] eq {EXECUTION RESIDENT UNSAFE}} {
            return
        }
        return -options $details $receipt
    }
    lassign $receipt epoch id
    tsv::set $mailbox release [dict create epoch $epoch id $id at [::tclllama::execution::now]]
    return
}
