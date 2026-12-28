# ========================================================================
# execution.tcl
# Project: Tcl-Llama
# Module: Asynchronous execution supervisor
# Version: Follows configure.ac.
# License: See LICENSE.
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Schedule typed jobs on specialized owners and reconcile each reservation
#    after release. Deliver versioned events in the consumer interpreter.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::tclllama::execution::create, ::tclllama::execution::now and the
#    executor methods documented in EXECUTION.md.
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6 with TclOO. The default clock uses Linux procfs.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    now reads /proc/uptime once per call and closes its private channel.
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    See the executor options and units in EXECUTION.md.
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    Load tclllama::execution before attaching an adapter. For a direct
#    Thread consumer see examples/execution_demo.tcl.
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Create an executor, run its event loop, request close and wait for
#    state closed before destroying the command. Escalation leaves physical
#    reconciliation of outstanding assignments to the host supervisor.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use trusted adapters and callbacks in the creating interpreter.
# ========================================================================

##########
##########
## Namespace: ::tclllama::execution
## Description: Common execution API and protocol validators.
## Public API: create, now.
## Internal groups: Supervisor and shared value validators.
## State: An interpreter-local epoch counter and independent executor objects.
## Dependencies: Tcl 8.6 with TclOO.
## Lifecycle: Load on demand. Each executor owns one optional poll timer.
## Restrictions: Use each object in its creating interpreter.
##########
namespace eval ::tclllama::execution {
    variable generation 0
}

##########
# ::tclllama::execution::now
#
# Description: Read the Linux monotonic boot clock, including time suspended.
# Syntax: ::tclllama::execution::now
# Arguments: None.
# Returns: Integer milliseconds since boot, with procfs resolution.
# Errors: Propagates channel errors or EXECUTION CLOCK for malformed data.
# Side effects: Opens, reads and closes a private channel.
##########
proc ::tclllama::execution::now {} {
    set channel [open /proc/uptime r]
    try {
        set line [read $channel 128]
    } finally {
        close $channel
    }
    if {![regexp {^([0-9]+)\.([0-9]{2}) } $line -> seconds hundredths]} {
        throw {EXECUTION CLOCK} "invalid monotonic clock reading"
    }
    scan $seconds %lld seconds
    scan $hundredths %d hundredths
    expr {1000 * $seconds + 10 * $hundredths}
}

##########
# ::tclllama::execution::uint
#
# Description: Recognize a bounded canonical decimal integer.
# Syntax: ::tclllama::execution::uint value ?maximum?
# Arguments: value - Tcl value. maximum - Inclusive upper bound (wide max).
# Returns: Boolean.
# Errors: None expected.
# Side effects: None.
##########
proc ::tclllama::execution::uint {value {maximum 9223372036854775807}} {
    expr {[string length $value] <= 19 &&
        [regexp {^(0|[1-9][0-9]*)$} $value] && $value <= $maximum}
}

##########
# ::tclllama::execution::octets
#
# Description: Check a byte payload before copying it or crossing an adapter.
# Syntax: ::tclllama::execution::octets value maximum
# Arguments: value - Byte array or byte-valued string. maximum - Byte limit.
# Returns: Payload size in octets, or -1 for an invalid or oversized value.
# Errors: None expected.
# Side effects: None.
##########
proc ::tclllama::execution::octets {value maximum} {
    set size [string length $value]
    if {$size > $maximum || [regexp {[^\u0000-\u00ff]} $value]} {
        return -1
    }
    return $size
}

##########
# ::tclllama::execution::textSize
#
# Description: Bound the standard UTF-8 representation of metadata.
# Syntax: ::tclllama::execution::textSize value maximum
# Arguments: value - Tcl string. maximum - Inclusive UTF-8 byte limit.
# Returns: Byte count, or -1 if the representation exceeds the limit.
# Errors: None expected.
# Side effects: None.
##########
proc ::tclllama::execution::textSize {value maximum} {
    if {[string length $value] > $maximum} {
        return -1
    }
    set size [string length [encoding convertto utf-8 $value]]
    expr {$size <= $maximum ? $size : -1}
}

##########
# ::tclllama::execution::progressSize
#
# Description: Validate a bounded progress record with a stage and optional count and unit.
# Syntax: ::tclllama::execution::progressSize value
# Arguments: value - Tcl dict with stage and optionally both count and unit.
# Returns: UTF-8 byte count, or -1 for an invalid progress record.
# Errors: None expected.
# Side effects: None.
##########
proc ::tclllama::execution::progressSize {value} {
    set size [textSize $value 256]
    if {$size < 0 || [catch {dict size $value} count] ||
            ![dict exists $value stage] || [dict get $value stage] eq {}} {
        return -1
    }
    if {$count != 1 && ($count != 3 || ![dict exists $value count] ||
            ![dict exists $value unit] || [dict get $value unit] eq {} ||
            ![uint [dict get $value count]])} {
        return -1
    }
    return $size
}

##########
# ::tclllama::execution::create
#
# Description: Create a supervisor with an adapter and a capability map.
# Syntax: ::tclllama::execution::create adapter ownerKinds ?options?
# Arguments:
#    adapter - Trusted adapter command prefix.
#    ownerKinds - Dict of owner names to lists of supported job kinds.
#    options - Dict of limits and clock settings from EXECUTION.md.
# Returns: An executor command owned by the current interpreter.
# Errors: EXECUTION CONFIG for invalid settings.
# Side effects: Allocates the command. Adapter custody transfers on success.
# Example: set executor [::tclllama::execution::create $adapter {io {copy}}]
##########
proc ::tclllama::execution::create {adapter ownerKinds {options {}}} {
    ::tclllama::execution::Supervisor new $adapter $ownerKinds $options
}

##########
##########
## Namespace: ::tclllama::execution::Supervisor
## Description: TclOO supervisor class and state of its executor instances.
## Public API: submit, credit, cancel, status, info, ownerControl, close, integrityFailure, destroy.
## Internal groups: Admission, dispatch, protocol, recovery, escalation and delivery.
## State: Queued jobs, active reservations, owner generations, tombstones and one timer.
## Dependencies: Execution validators and a trusted adapter command prefix.
## Lifecycle: Poll jobs and monitored owners until close or escalation.
## Restrictions: Direct command deletion and renaming are outside the API.
##########
oo::class create ::tclllama::execution::Supervisor {
    variable adapter owners settings epoch jobs fifo pending finished tombs lastId
    variable queueCount queueBytes peaks timer pumping state closeMode closeDeadline expired
    variable escalation maintenance resourcePolicy stopping

    ##########
    # ::tclllama::execution::Supervisor constructor
    #
    # Description: Validate configuration and initialize scheduling state.
    # Syntax: Supervisor new transport ownerKinds options
    # Arguments: transport, ownerKinds, options - See execution::create.
    # Returns: Establishes an idle executor accepting submissions.
    # Errors: EXECUTION CONFIG or a clock error.
    # Side effects: Creates an epoch and schedules monitoring for opted-in adapters.
    # Processing flow: Validate configuration, then initialize state.
    ##########
    constructor {transport ownerKinds options} {
        # --- P1. Validate configuration
        if {[catch {llength $transport} count] || !$count ||
                [catch {dict size $ownerKinds} count] || !$count ||
                [catch {dict size $options}]} {
            throw {EXECUTION CONFIG} "expected an adapter, owners and options"
        }
        set settings [dict create requestBytes 16384 resultBytes 16384 deltaBytes 2048 \
            creditBytes 2048 creditEvents 1 queueCount 16 queueBytes 262144 \
            totalDeltaBytes 1048576 totalDeltas 4096 progressEvents 1024 \
            tombstones 64 pollMilliseconds 2 pollEvents 8 clock ::tclllama::execution::now \
            monitorOwners 0 ownerControls 0 progressMilliseconds 0 cancelMilliseconds 0 \
            releaseMilliseconds 0 recoveryMilliseconds 0 ownerRestarts 1 ownerBackoff 0]
        set resourceConfig {}
        if {[dict exists $options resourcePolicy]} {
            set resourceConfig [dict get $options resourcePolicy]
            dict unset options resourcePolicy
        }
        dict for {key value} $options {
            if {![dict exists $settings $key] || ($key ne "clock" &&
                    ![::tclllama::execution::uint $value 2147483647])} {
                throw {EXECUTION CONFIG} "invalid executor option"
            }
            dict set settings $key $value
        }
        foreach key {monitorOwners ownerControls} {
            if {[dict get $settings $key] ni {0 1}} {
                throw {EXECUTION CONFIG} "owner monitoring options must be boolean"
            }
        }
        if {[dict get $settings ownerControls] && ![dict get $settings monitorOwners]} {
            throw {EXECUTION CONFIG} "owner administration requires monitoring"
        }
        foreach key {pollMilliseconds pollEvents requestBytes resultBytes deltaBytes} {
            if {![dict get $settings $key]} {
                throw {EXECUTION CONFIG} "$key must be positive"
            }
        }
        dict for {owner kinds} $ownerKinds {
            if {![regexp {^[A-Za-z0-9_.-]{1,64}$} $owner] ||
                    [catch {llength $kinds} count] || !$count} {
                throw {EXECUTION CONFIG} "invalid owner capabilities"
            }
            foreach kind $kinds {
                if {![regexp {^[A-Za-z0-9_.-]{1,64}$} $kind]} {
                    throw {EXECUTION CONFIG} "invalid job kind"
                }
            }
        }
        set stamp [my Now]

        # --- P2. Initialize state
        set epoch "$stamp.[pid].[incr ::tclllama::execution::generation]"
        set adapter $transport
        set owners {}
        dict for {owner kinds} $ownerKinds {
            dict set owners $owner [dict create kinds $kinds id {} fault 0 generation 1 \
                retiredAt {} recoverAt {} restarts 0]
        }
        set jobs {}
        set fifo {}
        set pending {}
        set finished {}
        set tombs {}
        set lastId 0
        set queueBytes 0
        set queueCount 0
        set peaks [dict create queueBytes 0 queueCount 0 owners 0 batchEvents 0 \
            batchPayloadBytes 0 unackedBytes 0 unackedEvents 0 callbackFailures 0 protocolFaults 0]
        set timer {}
        set pumping 0
        set state open
        set escalation {}
        set maintenance {}
        set closeMode {}
        set stopping 0
        set closeDeadline 0
        set expired 0
        set resourcePolicy {}
        if {$resourceConfig ne {}} {
            if {![dict get $settings ownerControls]} {
                throw {EXECUTION CONFIG} "resident resource policy requires owner administration"
            }
            set resourcePolicy [::tclllama::execution::ResidentPolicy new \
                $resourceConfig $ownerKinds]
        }
        my Schedule
    }

    ##########
    # ::tclllama::execution::Supervisor destructor
    #
    # Description: Cancel the pending timer on normal close or factory rollback.
    # Syntax: Invoked by TclOO during object deletion.
    # Arguments: None.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Cancels the scheduled supervisor turn if one exists.
    ##########
    destructor {
        if {[info exists timer] && $timer ne {}} {
            after cancel $timer
        }
        if {[info exists resourcePolicy] && $resourcePolicy ne {}} {
            $resourcePolicy destroy
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Now
    #
    # Description: Invoke the configured monotonic clock.
    # Syntax: my Now
    # Arguments: None.
    # Returns: Nonnegative integer milliseconds.
    # Errors: EXECUTION CLOCK for an invalid reading. Clock errors propagate.
    # Side effects: Depends on the configured clock prefix.
    ##########
    method Now {} {
        set stamp [{*}[dict get $settings clock]]
        if {![::tclllama::execution::uint $stamp]} {
            throw {EXECUTION CLOCK} "clock must return monotonic integer milliseconds"
        }
        return $stamp
    }

    ##########
    # ::tclllama::execution::Supervisor::submit
    #
    # Description: Reserve a specialized owner or a place in the bounded FIFO.
    # Syntax: executor submit request eventCmd
    # Arguments: request - Job dict. eventCmd - Trusted consumer command prefix.
    # Returns: Admission dict with state, epoch, and either id or code.
    # Errors: Invalid submissions return rejected. Clock errors propagate.
    # Side effects: May enqueue a deferred assignment. Never invokes eventCmd inline.
    # Processing flow: Validate a bounded envelope, then reserve and schedule.
    # Example: $executor submit {id 1 kind copy data sample} [list consume]
    ##########
    method submit {request eventCmd} {
        # --- P1. Validate a bounded envelope
        set reject [dict create state rejected epoch $epoch]
        if {$state ne "open"} {
            return [dict merge $reject {code closed}]
        }
        if {[catch {dict size $request} count] || $count < 3 || $count > 11 ||
                [catch {llength $eventCmd} count] || !$count ||
                [::tclllama::execution::textSize $eventCmd 1024] < 0} {
            return [dict merge $reject {code invalidRequest}]
        }
        set metadata [dict create queueDeadline 0 runTimeout 0 \
            initialBytes [dict get $settings creditBytes] \
            initialEvents [dict get $settings creditEvents]]
        dict for {key value} $request {
            switch -- $key {
                data {}
                id - kind - queueDeadline - runTimeout - initialBytes - initialEvents -
                cancelMilliseconds - releaseMilliseconds - residentTtl - workContext {
                    dict set metadata $key $value
                }
                default {return [dict merge $reject {code invalidRequest}]}
            }
        }
        if {![dict exists $request data] || ![dict exists $metadata kind] ||
                ![dict exists $metadata id]} {
            return [dict merge $reject {code invalidRequest}]
        }
        set id [dict get $metadata id]
        set kind [dict get $metadata kind]
        foreach {key limit} [list id 9223372036854775807 queueDeadline 9223372036854775807 \
                runTimeout 2147483647 cancelMilliseconds 2147483647 \
                releaseMilliseconds 2147483647 initialBytes [dict get $settings creditBytes] \
                initialEvents [dict get $settings creditEvents]] {
            if {[dict exists $metadata $key] &&
                    ![::tclllama::execution::uint [dict get $metadata $key] $limit]} {
                return [dict merge $reject {code invalidRequest}]
            }
        }
        if {$id <= $lastId} {
            return [dict merge $reject {code staleId}]
        }
        if {![regexp {^[A-Za-z0-9_.-]{1,64}$} $kind]} {
            return [dict merge $reject {code invalidRequest}]
        }
        set stamp [my Now]
        set deadline [dict get $metadata queueDeadline]
        if {$deadline && $deadline <= $stamp} {
            return [dict merge $reject {code queueDeadline}]
        }
        set managed {}
        if {$resourcePolicy ne {}} {
            set managed [$resourcePolicy ownerFor $kind]
        }
        set ttl {}
        if {[dict exists $metadata residentTtl]} {
            set ttl [dict get $metadata residentTtl]
            if {$managed eq {} || ($ttl ne "forever" &&
                    ![::tclllama::execution::uint $ttl 2147483647])} {
                return [dict merge $reject {code invalidRequest}]
            }
        }
        set workContext 0
        if {[dict exists $metadata workContext]} {
            set workContext [dict get $metadata workContext]
            if {$managed eq {} || ![::tclllama::execution::uint $workContext 32768] ||
                    $workContext < 512 || $workContext % 256} {
                return [dict merge $reject {code invalidRequest}]
            }
        }
        if {$managed ne {}} {
            if {[$resourcePolicy impossible $managed $workContext]} {
                $resourcePolicy reject budget
                return [dict merge $reject {code budget}]
            }
            set waitDeadline [expr {$stamp + [$resourcePolicy waitLimit]}]
            if {!$deadline || $waitDeadline < $deadline} {
                set deadline $waitDeadline
                dict set metadata queueDeadline $deadline
            }
        }
        set limit [dict get $settings requestBytes]
        set size [::tclllama::execution::octets [dict get $request data] $limit]
        set metadataSize [::tclllama::execution::textSize $metadata $limit]
        if {$size < 0 || $metadataSize < 0 || $size + $metadataSize > $limit} {
            return [dict merge $reject {code requestBytes}]
        }
        incr size $metadataSize

        # --- P2. Reserve and schedule
        lassign [my Locate $kind] supported idle
        if {!$supported} {
            return [dict merge $reject {code unsupportedKind}]
        }
        set waitReason {}
        if {$managed ne {}} {
            if {[$resourcePolicy pressured]} {
                set waitReason pressure
            } elseif {$idle ne {} && ![llength $fifo]} {
                if {$idle in [$resourcePolicy expired $stamp]} {
                    set waitReason budget
                } else {
                    set verdict [lindex [$resourcePolicy plan $idle $workContext] 0]
                    if {$verdict ne "ready"} {
                        set waitReason $verdict
                    }
                }
            }
        }
        if {$idle eq {} || [llength $fifo] || $waitReason ne {}} {
            if {$queueCount >= [dict get $settings queueCount] ||
                    $queueBytes + $size > [dict get $settings queueBytes]} {
                if {$waitReason ne {}} {
                    $resourcePolicy reject $waitReason
                    return [dict merge $reject [dict create code $waitReason]]
                }
                return [dict merge $reject {code queueFull}]
            }
            set admission queued
            set idle {}
            lappend fifo $id
            incr queueCount
            incr queueBytes $size
            my Peak queueCount $queueCount
            my Peak queueBytes $queueBytes
        } else {
            set admission accepted
        }

        set lastId $id
        set policy [dict merge $settings $metadata]
        dict unset metadata residentTtl
        dict unset metadata workContext
        dict set metadata data [binary format a* [dict get $request data]]
        dict set jobs $id [dict create id $id kind $kind epoch $epoch admission $admission \
            owner $idle request $metadata size $size consumer $eventCmd acceptedAt $stamp \
            queueDeadline $deadline runTimeout [dict get $metadata runTimeout] residentTtl $ttl \
            workContext $workContext \
            cancelMilliseconds [dict get $policy cancelMilliseconds] \
            releaseMilliseconds [dict get $policy releaseMilliseconds] \
            generation {} lastProgressAt {} lastStage {} lossAt {} lossReason {} \
            runDeadline 0 assignedAt {} startedAt {} cancelAt {} cancelSeenAt {} \
            returnedAt {} terminalAt {} releasedAt {} reason {} outcome {} fault 0 \
            lastWire 0 lastWireAt {} delivered 0 acked 0 lastData 0 ledger {} result 0 progress 0 \
            deltaBytes 0 deltas 0 unackedBytes 0 unackedEvents 0 \
            creditBytes [dict get $metadata initialBytes] \
            creditEvents [dict get $metadata initialEvents]]
        if {$idle ne {}} {
            my Reserve $id $idle
        }
        my Schedule
        return [dict create state $admission id $id epoch $epoch]
    }

    ##########
    # ::tclllama::execution::Supervisor::credit
    #
    # Description: Confirm delivered events once and grant their delta credit.
    # Syntax: executor credit id throughSeq bytes events
    # Arguments: id - Job integer. throughSeq - Delivered ordinal. bytes, events - Grant counts.
    # Returns: granted, ignored or unknown.
    # Errors: EXECUTION CREDIT for invalid ranges or a grant exceeding the consumed cost.
    # Side effects: May resume the producer via the adapter.
    # Processing flow: Validate ordinal and costs, then update both ledgers.
    ##########
    method credit {id throughSeq bytes events} {
        # --- P1. Validate the acknowledgement
        foreach value [list $id $throughSeq $bytes $events] {
            if {![::tclllama::execution::uint $value]} {
                throw {EXECUTION CREDIT} "expected nonnegative integer ACK fields"
            }
        }
        if {![dict exists $jobs $id]} {
            return [expr {[dict exists $tombs $id] ? "ignored" : "unknown"}]
        }
        set job [dict get $jobs $id]
        if {$state eq "escalated" || [dict get $job outcome] ne {} ||
                [dict get $job cancelAt] ne {} || $throughSeq <= [dict get $job acked]} {
            return ignored
        }
        if {$throughSeq > [dict get $job delivered]} {
            throw {EXECUTION CREDIT} "ACK exceeds delivered sequence"
        }
        set spentBytes 0
        set spentEvents 0
        set ledger [dict get $job ledger]
        dict for {seq size} $ledger {
            if {$seq <= $throughSeq} {
                dict unset ledger $seq
                incr spentBytes $size
                incr spentEvents
            }
        }
        if {$bytes > $spentBytes || $events > $spentEvents} {
            throw {EXECUTION CREDIT} "ACK exceeds confirmed delta cost"
        }

        # --- P2. Apply credit once
        if {$bytes || $events} {
            set owner [dict get $job owner]
            if {[catch {{*}$adapter credit $owner $bytes $events}]} {
                my Escalate controlFailure $owner 1
                return ignored
            }
        }
        dict set job ledger $ledger
        dict set job acked $throughSeq
        dict incr job creditBytes $bytes
        dict incr job creditEvents $events
        dict incr job unackedBytes -$spentBytes
        dict incr job unackedEvents -$spentEvents
        dict set jobs $id $job
        return granted
    }

    ##########
    # ::tclllama::execution::Supervisor::cancel
    #
    # Description: Record the first cancellation intent and signal the owner.
    # Syntax: executor cancel id reason
    # Arguments: id - Job integer. reason - Nonempty label of at most 128 UTF-8 bytes.
    # Returns: removed, requested, alreadyTerminal or unknown.
    # Errors: EXECUTION CANCEL for invalid arguments.
    # Side effects: Removes a FIFO entry or sets the independent cancellation latch.
    ##########
    method cancel {id reason} {
        if {![::tclllama::execution::uint $id] || $reason eq {} ||
                [::tclllama::execution::textSize $reason 128] < 0} {
            throw {EXECUTION CANCEL} "invalid cancellation identity or reason"
        }
        if {![dict exists $jobs $id]} {
            return [expr {[dict exists $tombs $id] ? "alreadyTerminal" : "unknown"}]
        }
        if {$state eq "escalated" || [dict get $jobs $id outcome] ne {}} {
            return alreadyTerminal
        }
        set owner [dict get $jobs $id owner]
        if {[dict get $jobs $id cancelAt] eq {}} {
            dict set jobs $id cancelAt [my Now]
            dict set jobs $id reason $reason
            if {$owner eq {}} {
                set index [lsearch -exact $fifo $id]
                set fifo [lreplace $fifo $index $index]
                lappend finished $id
            } elseif {[dict get $jobs $id assignedAt] ne {}} {
                if {[catch {{*}$adapter cancel $owner $reason}]} {
                    my Escalate controlFailure $owner 1
                }
            }
        }
        my Schedule
        return [expr {$owner eq {} ? "removed" : "requested"}]
    }

    ##########
    # ::tclllama::execution::Supervisor::status
    #
    # Description: Snapshot a job or its bounded tombstone.
    # Syntax: executor status id
    # Arguments: id - Canonical nonnegative integer.
    # Returns: Dict of lifecycle, counters and timings, or an empty dict.
    # Errors: EXECUTION ID for malformed input.
    # Side effects: None.
    ##########
    method status {id} {
        if {![::tclllama::execution::uint $id]} {
            throw {EXECUTION ID} "invalid request ID"
        }
        if {[dict exists $jobs $id]} {
            return [my Snapshot $id]
        }
        if {[dict exists $tombs $id]} {
            return [dict get $tombs $id]
        }
        return {}
    }

    ##########
    # ::tclllama::execution::Supervisor::info
    #
    # Description: Snapshot executor state, capacities and observed maxima.
    # Syntax: executor info
    # Arguments: None.
    # Returns: Dict described in EXECUTION.md.
    # Errors: None expected.
    # Side effects: None.
    ##########
    method info {} {
        return [dict create epoch $epoch state $state escalation $escalation closeMode $closeMode \
            closeDeadline $closeDeadline timedOut $expired queueCount $queueCount \
            queueBytes $queueBytes jobs [dict size $jobs] owners $owners \
            maintenance $maintenance tombstones [dict size $tombs] \
            limits [dict remove $settings clock] peaks $peaks]
    }

    ##########
    # ::tclllama::execution::Supervisor::ownerControl
    #
    # Description: Observe or administer an opted-in adapter owner.
    # Syntax: executor ownerControl owner action ?deadline?
    # Arguments: owner - Configured slot. action - status or unload.
    #    deadline - Absolute monotonic milliseconds for unloading, or 0.
    # Returns: Copied owner state. Unload returns state unloading until reconciled.
    # Errors: EXECUTION OWNER or EXECUTION OWNER BUSY for invalid or occupied owners.
    # Side effects: Excludes an unloading owner from assignment until its receipt.
    # Processing flow: Validate supervision state, then read or reserve the owner.
    ##########
    method ownerControl {owner action {deadline 0}} {
        # --- P1. Validate the operation and require an idle owner for unloading
        if {![dict exists $owners $owner] || $state eq "closed" ||
                ![dict get $settings ownerControls] || $action ni {status unload} ||
                ![::tclllama::execution::uint $deadline] || ($deadline && $action ne "unload")} {
            throw {EXECUTION OWNER} "owner operation is unavailable"
        }
        set slot [dict get $owners $owner]
        if {$action eq "unload"} {
            if {$state ne "open" || [dict get $slot fault] || [dict get $slot id] ne {} ||
                    [dict exists $maintenance $owner]} {
                throw {EXECUTION OWNER BUSY} "owner is not available for unload"
            }
            foreach id $fifo {
                if {[dict get $jobs $id kind] in [dict get $slot kinds]} {
                    throw {EXECUTION OWNER BUSY} "owner has queued work"
                }
            }
        }

        # --- P2. Queue the unload or obtain the latest metadata
        if {$action eq "unload" && $deadline && $deadline <= [my Now]} {
            throw {EXECUTION OWNER} "unload deadline has already passed"
        }
        set snapshot [{*}$adapter ownerControl $owner status]
        if {$action eq "unload"} {
            dict set maintenance $owner $deadline
            if {$resourcePolicy ne {} && [$resourcePolicy manages $owner]} {
                if {![$resourcePolicy charged $owner]} {
                    dict unset maintenance $owner
                    return $snapshot
                }
                if {[catch {my RequestUnload $owner explicit [my Now] $deadline} message details]} {
                    my Escalate ownerControlFailure $owner 0
                    return -options $details $message
                }
            } elseif {[catch {{*}$adapter ownerControl $owner unload} message details]} {
                my Escalate ownerControlFailure $owner 0
                return -options $details $message
            }
        }
        if {[dict exists $maintenance $owner] && [dict get $snapshot state] ne "lost"} {
            dict set snapshot state unloading
        }
        return $snapshot
    }

    ##########
    # ::tclllama::execution::Supervisor::resources
    #
    # Description: Read ledger estimates and owner observations as copied Tcl values.
    # Syntax: executor resources
    # Arguments: None.
    # Returns: Resource accounting dict or empty when the policy is disabled.
    # Errors: Configured clock errors propagate.
    # Side effects: Reads status without scheduling loads or making policy decisions.
    method resources {} {
        if {$resourcePolicy eq {}} {
            return {}
        }
        set snapshot [$resourcePolicy snapshot [my Now]]
        set native {}
        if {$state in {open closing}} {
            dict for {owner entry} [dict get $snapshot residents] {
                if {![catch {{*}$adapter ownerControl $owner status} metadata] &&
                        [dict exists $metadata generation] &&
                        [dict get $metadata generation] eq [dict get $entry generation]} {
                    dict set native $owner [dict filter $metadata key state lease lastLease object \
                        modelCreates modelFrees contextCreates contextFrees generation signal]
                }
            }
        }
        dict set snapshot native $native
        return $snapshot
    }

    ##########
    # ::tclllama::execution::Supervisor::observeResources
    #
    # Description: Update the caller-supplied memory observation used for admission.
    # Syntax: executor observeResources sample
    # Arguments: sample - Copied dict with rssBytes, pssBytes and privateBytes.
    # Returns: Accepted sample with its monotonic timestamp.
    # Errors: EXECUTION RESOURCE for invalid samples or an unavailable policy.
    # Side effects: Affects future admissions without modifying resident ownership.
    method observeResources {sample} {
        if {$resourcePolicy eq {} || $state ni {open closing}} {
            throw {EXECUTION RESOURCE} "resource observations are unavailable"
        }
        return [$resourcePolicy observe $sample [my Now]]
    }

    ##########
    # ::tclllama::execution::Supervisor::RequestUnload
    #
    # Description: Post a stamped policy unload while retaining the owner's charges.
    # Syntax: my RequestUnload owner cause stamp ?deadline?
    # Arguments: owner - Idle slot. cause - Eviction reason. stamp, deadline - Monotonic ms.
    # Returns: Unspecified.
    # Errors: Adapter errors propagate to the supervisor's escalation path.
    # Side effects: Holds the owner in maintenance until the matching receipt.
    method RequestUnload {owner cause stamp {deadline 0}} {
        set token [$resourcePolicy beginUnload $owner $epoch $cause $stamp $deadline]
        dict set maintenance $owner [$resourcePolicy unloadDeadline $owner]
        {*}$adapter ownerControl $owner unload $token
    }

    ##########
    # ::tclllama::execution::Supervisor::close
    #
    # Description: Stop admission and request asynchronous drain or cancellation.
    # Syntax: executor close mode deadline
    # Arguments: mode - drain or cancel. deadline - Absolute monotonic ms, or 0.
    # Returns: Current executor info dict.
    # Errors: EXECUTION CLOSE for malformed arguments.
    # Side effects: May strengthen an existing close and shorten its deadline.
    # Execution cycle: The supervisor timer cancels or drains and stops idle owners.
    ##########
    method close {mode deadline} {
        if {$mode ni {drain cancel} || ![::tclllama::execution::uint $deadline]} {
            throw {EXECUTION CLOSE} "expected drain or cancel and a monotonic deadline"
        }
        if {$state in {closed escalated}} {
            return [my info]
        }
        if {$closeMode ne "cancel"} {
            set closeMode $mode
        }
        if {$deadline && (!$closeDeadline || $deadline < $closeDeadline)} {
            set closeDeadline $deadline
        }
        set state closing
        my Schedule
        return [my info]
    }

    ##########
    # ::tclllama::execution::Supervisor::integrityFailure
    #
    # Description: Retire the instance on a trusted report of unsafe native state.
    # Syntax: executor integrityFailure
    # Arguments: None.
    # Returns: Current executor info.
    # Errors: None expected.
    # Side effects: Stops admission immediately and defers loss notifications.
    ##########
    method integrityFailure {} {
        if {$state ne "closed"} {
            my Escalate integrityFailure {} 0
        }
        return [my info]
    }

    ##########
    # ::tclllama::execution::Supervisor::destroy
    #
    # Description: Delete an executor after its close is confirmed.
    # Syntax: executor destroy
    # Arguments: None.
    # Returns: Empty string.
    # Errors: EXECUTION OPEN while work or shutdown remains.
    # Side effects: Deletes the command and its tombstones.
    ##########
    method destroy {} {
        if {$state ne "closed" || $pumping} {
            throw {EXECUTION OPEN} "wait for executor state closed before destruction"
        }
        next
    }

    ##########
    # ::tclllama::execution::Supervisor::Locate
    #
    # Description: Find whether a kind is supported and its first idle owner.
    # Syntax: my Locate kind
    # Arguments: kind - Validated job kind.
    # Returns: List of a boolean and an owner name or empty string.
    # Errors: None expected.
    # Side effects: None.
    ##########
    method Locate {kind} {
        set supported 0
        dict for {owner slot} $owners {
            if {$kind in [dict get $slot kinds] &&
                    (![dict get $slot fault] || [dict get $settings monitorOwners])} {
                set supported 1
                if {[dict get $slot id] eq {} && ![dict get $slot fault] &&
                        ![dict exists $maintenance $owner]} {
                    return [list 1 $owner]
                }
            }
        }
        return [list $supported {}]
    }

    ##########
    # ::tclllama::execution::Supervisor::Peak
    #
    # Description: Record the highest observation for one counter.
    # Syntax: my Peak key value
    # Arguments: key - Existing peak. value - Nonnegative observed value.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Updates the corresponding maximum.
    ##########
    method Peak {key value} {
        if {$value > [dict get $peaks $key]} {
            dict set peaks $key $value
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Reserve
    #
    # Description: Assign an idle owner to an admitted job before any dispatch.
    # Syntax: my Reserve id owner
    # Arguments: id - Admitted ID. owner - Idle compatible owner name.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Sets the owner and job reservation and updates occupancy.
    ##########
    method Reserve {id owner} {
        dict set jobs $id owner $owner
        dict set jobs $id generation [dict get $owners $owner generation]
        if {$resourcePolicy ne {} && [$resourcePolicy manages $owner] && [catch {
            set snapshot [{*}$adapter ownerControl $owner status]
            set generation [dict get $snapshot generation]
            if {![::tclllama::execution::uint $generation] || !$generation ||
                    [dict get $snapshot owner] ne $owner ||
                    [dict get $snapshot state] ni {idle unloaded}} {
                throw {EXECUTION RESIDENT UNSAFE} "resident owner is unavailable for reservation"
            }
            $resourcePolicy reserve $owner [dict create owner $owner generation $generation \
                epoch $epoch id $id] [dict get $jobs $id workContext]
        }]} {
            my Escalate ownerControlFailure $owner 0
            return
        }
        dict set owners $owner id $id
        lappend pending $id
        set active 0
        dict for {name slot} $owners {
            if {[dict get $slot id] ne {}} {
                incr active
            }
        }
        my Peak owners $active
    }

    ##########
    # ::tclllama::execution::Supervisor::Schedule
    #
    # Description: Keep one timer for jobs, close, owner monitoring or loss delivery.
    # Syntax: my Schedule
    # Arguments: None.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: May create the poll timer.
    # Execution cycle: Public methods and Tick arm a single deferred turn.
    ##########
    method Schedule {} {
        if {!$pumping && $timer eq {} &&
                (($state in {open closing} && ([dict size $jobs] || $state eq "closing" ||
                    [dict get $settings monitorOwners])) ||
                 ($state eq "escalated" && ![dict get $escalation notified]))} {
            set timer [after [dict get $settings pollMilliseconds] [namespace code {my Tick}]]
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Snapshot
    #
    # Description: Export public job state without callback or payload storage.
    # Syntax: my Snapshot id
    # Arguments: id - Active job ID.
    # Returns: Public job dict.
    # Errors: None expected.
    # Side effects: None.
    ##########
    method Snapshot {id} {
        set job [dict get $jobs $id]
        set lastActivity [dict get $job lastProgressAt]
        if {$lastActivity eq {}} {
            set lastActivity [dict get $job assignedAt]
        }
        set interval [dict get $settings progressMilliseconds]
        dict set job progressQuiet [expr {$interval && $lastActivity ne {} &&
            [dict get $job returnedAt] eq {} && [dict get $job outcome] eq {} &&
            [my Now] - $lastActivity >= $interval}]
        dict remove $job request consumer ledger lastWire lastWireAt result
    }

    ##########
    # ::tclllama::execution::Supervisor::Tick
    #
    # Description: Advance deadlines, notifications, dispatch and owner polls.
    # Syntax: my Tick
    # Arguments: None.
    # Returns: Unspecified.
    # Errors: Lifecycle adapter failures latch escalation.
    # Side effects: Calls consumers, updates reservations and advances close.
    # Processing flow: Poll and check work, reconcile owners and dispatch,
    #    then publish loss or complete shutdown.
    # Execution cycle: One supervisor timer. A callback running a nested event
    #    loop cannot recursively tick this executor.
    ##########
    method Tick {} {
        set timer {}
        set pumping 1
        try {
            # --- P1. Poll committed work before evaluating watchdogs
            foreach owner [dict keys $owners] {
                if {$state eq "escalated"} {
                    break
                }
                set id [dict get $owners $owner id]
                if {$id ne {}} {
                    my Poll $owner $id
                    if {$state ne "escalated" && [dict exists $jobs $id]} {
                        my Watch $id [my Now]
                    }
                }
            }

            # --- P2. Reconcile owner state before admitting or dispatching more work
            set stamp [my Now]
            if {$state ne "escalated" && !$stopping && [dict get $settings monitorOwners]} {
                my Recover $stamp
            }
            if {$state ne "escalated"} {
                my Deadlines $stamp
                while {$state ne "escalated" && [llength $finished]} {
                    set id [lindex $finished 0]
                    set finished [lrange $finished 1 end]
                    my Terminal $id $stamp cancelled [dict get $jobs $id reason]
                    my Release $id $stamp
                }
                if {$resourcePolicy ne {} && ($state eq "open" ||
                        ($state eq "closing" && $closeMode eq "drain" && [llength $fifo]))} {
                    foreach owner [$resourcePolicy expired $stamp] {
                        if {[catch {my RequestUnload $owner ttl $stamp}]} {
                            my Escalate ownerControlFailure $owner 0
                            break
                        }
                    }
                }
                if {$state ne "escalated"} {
                    my Dispatch
                }
            }

            # --- P3. Publish loss or finish a normal close
            if {$state eq "escalated"} {
                my NotifyLoss
            } elseif {$state eq "closing" && ![dict size $jobs] && ![dict size $maintenance]} {
                set stopping 1
                set stopOptions {}
                if {[dict get $settings ownerControls]} {
                    lappend stopOptions [dict get $settings releaseMilliseconds]
                }
                if {[catch {{*}$adapter stop {*}$stopOptions} stopped]} {
                    my Escalate recoveryFailure {} 1
                } elseif {$stopped} {
                    if {$resourcePolicy ne {}} {
                        $resourcePolicy closed
                    }
                    set state closed
                }
            }
        } finally {
            set pumping 0
            my Schedule
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Escalate
    #
    # Description: Latch loss of this executor instance for its host supervisor.
    # Syntax: my Escalate reason owner safe
    # Arguments: reason - Loss label. owner - Affected slot, if any.
    #    safe - Whether best-effort cooperative cancellation is safe.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Freezes admission and defers terminal callbacks to Tick.
    ##########
    method Escalate {reason owner safe} {
        if {$state eq "escalated"} {
            if {!$safe} {
                dict set escalation cooperative 0
            }
            return
        }
        set state escalated
        if {$resourcePolicy ne {}} {
            $resourcePolicy retain
        }
        set escalation [dict create reason $reason owner $owner at [my Now] \
            cooperative $safe notified 0]
        dict for {name slot} $owners {
            dict set owners $name fault 1
        }
        my Schedule
    }

    ##########
    # ::tclllama::execution::Supervisor::NotifyLoss
    #
    # Description: Reconcile local work and commit loss for outstanding requests.
    # Syntax: my NotifyLoss
    # Arguments: None.
    # Returns: Unspecified.
    # Errors: None expected. Cancellation failures remain escalated.
    # Side effects: May set cooperative latches and notify surviving consumers.
    #    Dispatched reservations stay charged until external process collection.
    # Execution cycle: Once per escalation, within Tick.
    ##########
    method NotifyLoss {} {
        if {[dict get $escalation notified]} {
            return
        }
        dict set escalation notified 1
        set stamp [dict get $escalation at]
        set reason [dict get $escalation reason]
        set fifo {}
        set pending {}
        set finished {}
        dict for {id job} $jobs {
            set dispatched [expr {[dict get $job assignedAt] ne {}}]
            if {$dispatched && [dict get $escalation cooperative] &&
                    [dict get $job returnedAt] eq {} && [dict get $job cancelAt] eq {}} {
                dict set jobs $id cancelAt [my Now]
                dict set jobs $id reason instanceLost
                catch {{*}$adapter cancel [dict get $job owner] instanceLost}
            }
            dict set jobs $id lossAt $stamp
            dict set jobs $id lossReason $reason
            if {[dict get $job outcome] eq {}} {
                my Terminal $id $stamp lost $reason {source supervisor}
            }
            if {!$dispatched} {
                my Release $id $stamp
            }
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Watch
    #
    # Description: Escalate expired cancellation or release waits.
    # Syntax: my Watch id stamp
    # Arguments: id - Assigned job. stamp - Current monotonic milliseconds.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: May retire the executor.
    ##########
    method Watch {id stamp} {
        set job [dict get $jobs $id]
        set owner [dict get $job owner]
        set returned [dict get $job returnedAt]
        set cancelled [dict get $job cancelAt]
        if {$returned ne {}} {
            set limit [dict get $job releaseMilliseconds]
            if {$limit && $stamp - $returned >= $limit} {
                my Escalate missingRelease $owner 1
            }
        } elseif {$cancelled ne {}} {
            set limit [dict get $job cancelMilliseconds]
            if {$limit && $stamp - $cancelled >= $limit} {
                my Escalate missingReturn $owner 1
            }
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Recover
    #
    # Description: Retire and replenish slots with no unresolved assignment.
    # Syntax: my Recover stamp
    # Arguments: stamp - Current monotonic milliseconds.
    # Returns: Unspecified.
    # Errors: Adapter failure escalates the instance.
    # Side effects: Confirms maintenance receipts and updates recovery budgets.
    # Processing flow: Reconcile controls, then check idle owner generations.
    # Execution cycle: Once per Tick before dispatch, including idle turns.
    ##########
    method Recover {stamp} {
        # --- P1. Keep an unloading owner reserved until its receipt
        dict for {owner deadline} $maintenance {
            if {[catch {
                set complete [{*}$adapter ownerControl $owner reconcile]
                if {$resourcePolicy ne {} && [$resourcePolicy manages $owner]} {
                    set complete [$resourcePolicy reconcile $owner $complete]
                }
            }]} {
                my Escalate ownerControlFailure $owner 0
                return
            }
            if {$complete} {
                dict unset maintenance $owner
            } elseif {($deadline && $stamp >= $deadline) ||
                    ($closeDeadline && $stamp >= $closeDeadline)} {
                my Escalate ownerControlDeadline $owner 0
                return
            }
        }

        # --- P2. Reconcile the generation after an idle loss
        dict for {owner slot} $owners {
            if {[dict get $slot id] ne {} || [dict exists $maintenance $owner]} {
                continue
            }
            if {[catch {{*}$adapter alive $owner} alive]} {
                my Escalate recoveryFailure $owner 1
                return
            }
            if {![dict get $slot fault] && $alive} {
                continue
            }
            if {!$alive && $resourcePolicy ne {} && [$resourcePolicy charged $owner]} {
                my Escalate ownerLost $owner 1
                return
            }
            if {[dict get $slot retiredAt] eq {}} {
                dict set owners $owner fault 1
                dict set owners $owner retiredAt $stamp
                dict set owners $owner recoverAt [expr {$stamp + [dict get $settings ownerBackoff]}]
            }
            if {$state eq "closing"} {
                continue
            }
            set limit [dict get $settings recoveryMilliseconds]
            if {[dict get $slot restarts] >= [dict get $settings ownerRestarts] ||
                    ($limit && $stamp - [dict get $owners $owner retiredAt] >= $limit)} {
                my Escalate recoveryBudget $owner 1
                return
            }
            if {$stamp < [dict get $owners $owner recoverAt]} {
                continue
            }
            if {[catch {{*}$adapter replace $owner} replaced]} {
                my Escalate recoveryFailure $owner 1
                return
            }
            if {$replaced} {
                dict set slot fault 0
                dict set slot retiredAt {}
                dict set slot recoverAt {}
                dict incr slot generation
                dict incr slot restarts
                dict set owners $owner $slot
            }
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Deadlines
    #
    # Description: Apply close, queue and execution deadlines in that order.
    # Syntax: my Deadlines stamp
    # Arguments: stamp - Current monotonic milliseconds.
    # Returns: Unspecified.
    # Errors: Clock or adapter failures propagate.
    # Side effects: Records intent or removes queued work.
    ##########
    method Deadlines {stamp} {
        if {$state eq "closing" && $closeDeadline && $stamp >= $closeDeadline} {
            set expired 1
            set closeMode cancel
        }
        dict for {id job} $jobs {
            if {$state eq "escalated"} {
                break
            }
            set queueDeadline [dict get $job queueDeadline]
            set runDeadline [dict get $job runDeadline]
            if {$closeMode eq "cancel"} {
                my cancel $id [expr {$expired ? "drainDeadline" : "executorClose"}]
            } elseif {[dict get $job assignedAt] eq {} && $queueDeadline && $stamp >= $queueDeadline} {
                my cancel $id queueDeadline
            } elseif {$runDeadline && $stamp >= $runDeadline} {
                my cancel $id runDeadline
            }
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Dispatch
    #
    # Description: Reserve the head of the FIFO and send pending assignments.
    # Syntax: my Dispatch
    # Arguments: None.
    # Returns: Unspecified.
    # Errors: Ordinary assign errors require rollback. An unsafe assignment
    #    error escalates and leaves the reservation charged.
    # Side effects: Transfers queue ownership and sets execution deadlines.
    # Processing flow: Reserve compatible owners in FIFO order, then assign.
    ##########
    method Dispatch {} {
        # --- P1. Reserve in FIFO order
        while {$state ne "escalated" && [llength $fifo]} {
            set id [lindex $fifo 0]
            lassign [my Locate [dict get $jobs $id kind]] supported owner
            if {!$supported} {
                my cancel $id ownerUnavailable
                continue
            }
            if {$owner eq {}} {
                break
            }
            if {$resourcePolicy ne {} && [$resourcePolicy manages $owner]} {
                set plan [$resourcePolicy plan $owner [dict get $jobs $id workContext]]
                set verdict [lindex $plan 0]
                if {$verdict ne "ready"} {
                    foreach victim [lrange $plan 1 end] {
                        if {[catch {my RequestUnload $victim pressure [my Now]}]} {
                            my Escalate ownerControlFailure $victim 0
                            break
                        }
                    }
                    break
                }
            }
            set fifo [lrange $fifo 1 end]
            incr queueCount -1
            incr queueBytes -[dict get $jobs $id size]
            my Reserve $id $owner
        }

        # --- P2. Dispatch reserved work
        set ready $pending
        set pending {}
        foreach id $ready {
            if {$state eq "escalated"} {
                break
            }
            set owner [dict get $jobs $id owner]
            set stamp [my Now]
            set queueDeadline [dict get $jobs $id queueDeadline]
            if {$closeMode eq "cancel"} {
                my cancel $id executorClose
            } elseif {$queueDeadline && $stamp >= $queueDeadline} {
                my cancel $id queueDeadline
            }
            set job [dict get $jobs $id]
            if {[dict get $job cancelAt] ne {}} {
                my Terminal $id $stamp cancelled [dict get $job reason]
                my Release $id $stamp
                continue
            }
            set timeout [dict get $job runTimeout]
            set deadline [expr {$timeout ? $stamp + $timeout : 0}]
            if {[catch {{*}$adapter assign $owner $epoch [dict get $job request] \
                    $deadline $settings} message details]} {
                if {[dict exists $details -errorcode] &&
                        [dict get $details -errorcode] eq {EXECUTION RESIDENT PROTECTION}} {
                    my Terminal $id $stamp failed artifactUnavailable
                    my Release $id $stamp
                    continue
                }
                dict set owners $owner fault 1
                if {[dict exists $details -errorcode] &&
                        [dict get $details -errorcode] eq {EXECUTION TRANSPORT UNSAFE}} {
                    dict set jobs $id assignedAt $stamp
                    my Escalate assignmentUncertain $owner 0
                    break
                }
                my Terminal $id $stamp failed assignment
                my Release $id $stamp
                continue
            }
            dict set jobs $id assignedAt $stamp
            dict set jobs $id runDeadline $deadline
            dict set jobs $id request {}
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Poll
    #
    # Description: Consume one bounded adapter batch, then reconcile its release proof.
    # Syntax: my Poll owner id
    # Arguments: owner - Reserved owner. id - Active request ID.
    # Returns: Unspecified.
    # Errors: Trusted adapter failures propagate.
    # Side effects: Delivers events and may return the reservation.
    # Processing flow: Process frames in order, then verify release identity.
    # Execution cycle: Called once per reserved owner per supervisor tick.
    ##########
    method Poll {owner id} {
        if {[dict get $jobs $id assignedAt] eq {}} {
            return
        }
        if {[catch {{*}$adapter poll $owner} batch details]} {
            if {[dict exists $details -errorcode] &&
                    [dict get $details -errorcode] eq {EXECUTION RESIDENT UNSAFE}} {
                my Escalate releaseFailure $owner 0
            } else {
                my Escalate pollFailure $owner 1
            }
            return
        }
        set frames [dict get $batch frames]
        set proof [dict get $batch release]

        # --- P1. Process data and control frames
        set count [llength $frames]
        if {$count > [dict get $settings pollEvents]} {
            my Fault $id
        } else {
            my Peak batchEvents $count
            set payloadBytes 0
            foreach frame $frames {
                incr payloadBytes [my Frame $id $frame]
                if {$state eq "escalated"} {
                    return
                }
            }
            my Peak batchPayloadBytes $payloadBytes
        }

        # --- P2. Check the independent release receipt
        if {$state eq "escalated"} {
            return
        }
        set gone [expr {[dict exists $batch gone] && [dict get $batch gone]}]
        if {$gone} {
            dict set owners $owner fault 1
        }
        if {$gone && ($proof eq {} || [catch {dict get $proof epoch} proofEpoch] ||
                $proofEpoch ne $epoch || ![dict exists $proof id] ||
                [dict get $proof id] ne $id)} {
            my Escalate ownerLost $owner 1
            return
        }
        if {$proof eq {}} {
            if {$resourcePolicy ne {} && [$resourcePolicy manages $owner] &&
                    [catch {
                        $resourcePolicy active $owner [{*}$adapter ownerControl $owner status]
                    }]} {
                my Escalate releaseFailure $owner 0
            }
            return
        }
        if {[catch {dict get $proof epoch} proofEpoch] || ![dict exists $proof id]} {
            my Fault $id
            return
        }
        if {$proofEpoch ne $epoch || [dict get $proof id] ne $id} {
            return
        }
        set lastWireAt [dict get $jobs $id lastWireAt]
        if {![dict exists $proof at] ||
                ![::tclllama::execution::uint [set stamp [dict get $proof at]]] ||
                ($lastWireAt ne {} && $stamp < $lastWireAt)} {
            my Fault $id
            if {$gone} {
                my Escalate ownerLost $owner 1
            }
            return
        }
        if {[dict get $jobs $id outcome] eq {}} {
            my Fault $id
        }
        if {$state eq "escalated"} {
            return
        }
        if {[dict get $settings monitorOwners] && [catch {{*}$adapter confirm $owner}]} {
            my Escalate releaseFailure $owner 1
            return
        }
        if {$resourcePolicy ne {} && [$resourcePolicy manages $owner]} {
            if {$gone} {
                my Escalate ownerLost $owner 1
                return
            }
            if {[catch {
                set ttl {}
                if {[dict get $jobs $id outcome] eq "ok"} {
                    set ttl [dict get $jobs $id residentTtl]
                }
                $resourcePolicy release $owner [my Now] 1 \
                    [{*}$adapter ownerControl $owner status] $ttl
            }]} {
                my Escalate releaseFailure $owner 0
                return
            }
        }
        my Release $id $stamp
    }

    ##########
    # ::tclllama::execution::Supervisor::Frame
    #
    # Description: Apply one current, admissible wire event to a job.
    # Syntax: my Frame id frame
    # Arguments: id - Current reservation. frame - Adapter event dict.
    # Returns: Accepted payload size in bytes, or zero for control or discard.
    # Errors: Invalid current events fail the job. Old and duplicate frames are discarded.
    # Side effects: Advances phase and delivery counters and calls the consumer.
    # Processing flow: Filter identity and ordinals, validate payload, then deliver.
    ##########
    method Frame {id frame} {
        # --- P1. Check envelope and ordering
        if {[catch {dict size $frame}]} {
            my Fault $id
            return 0
        }
        foreach key {epoch id} {
            if {![dict exists $frame $key]} {
                my Fault $id
                return 0
            }
        }
        if {[dict get $frame epoch] ne $epoch || [dict get $frame id] ne $id ||
                [dict get $jobs $id fault]} {
            return 0
        }
        foreach key {version seq type at} {
            if {![dict exists $frame $key]} {
                my Fault $id
                return 0
            }
        }
        set job [dict get $jobs $id]
        set seq [dict get $frame seq]
        set type [dict get $frame type]
        set stamp [dict get $frame at]
        if {![::tclllama::execution::uint $seq] || !$seq} {
            my Fault $id
            return 0
        }
        if {$seq <= [dict get $job lastWire]} {
            return 0
        }
        if {[dict get $frame version] ne "1" || $seq != [dict get $job lastWire] + 1 ||
                ![::tclllama::execution::uint $stamp] || [dict get $job outcome] ne {} ||
                ([dict get $job lastWireAt] ne {} && $stamp < [dict get $job lastWireAt]) ||
                ([dict get $job result] && $type ne "terminal") ||
                ([dict get $job cancelSeenAt] ne {} && $type ne "terminal") ||
                ([dict get $job startedAt] eq {} && $type ne "started")} {
            my Fault $id
            return 0
        }

        # --- P2. Validate and apply payload
        if {![my Payload job $frame $type $stamp $seq]} {
            my Fault $id
            return 0
        }
        dict set job lastWire $seq
        dict set job lastWireAt $stamp
        dict set jobs $id $job

        # --- P3. Deliver in the supervisor loop
        if {$type eq "terminal"} {
            dict set jobs $id returnedAt [dict get $frame returnedAt]
            set fields {}
            if {[dict exists $frame diagnostic]} {
                dict set fields diagnostic [dict get $frame diagnostic]
            }
            my Terminal $id $stamp [dict get $frame outcome] [dict get $frame reason] $fields
        } else {
            my Deliver $id $frame
        }
        switch -- $type {
            delta - result {return [string length [dict get $frame data]]}
            progress {return [::tclllama::execution::progressSize [dict get $frame data]]}
        }
        return 0
    }

    ##########
    # ::tclllama::execution::Supervisor::Payload
    #
    # Description: Validate event shape, phase and quotas against a job copy.
    # Syntax: my Payload jobVar frame type stamp seq
    # Arguments: jobVar - Local dict variable. frame, type, stamp, seq - Validated envelope.
    # Returns: Boolean.
    # Errors: None expected for untrusted payload fields in a valid envelope.
    # Side effects: Updates the caller's local job copy and selected peaks.
    ##########
    method Payload {jobVar frame type stamp seq} {
        upvar 1 $jobVar job
        switch -- $type {
            started {
                if {[dict size $frame] != 6 || [dict get $job startedAt] ne {}} {
                    return 0
                }
                dict set job startedAt $stamp
            }
            progress {
                if {[dict size $frame] != 7 || ![dict exists $frame data] ||
                        [::tclllama::execution::progressSize [dict get $frame data]] < 0 ||
                        [dict get $job progress] >= [dict get $settings progressEvents]} {
                    return 0
                }
                dict incr job progress
                dict set job lastProgressAt $stamp
                dict set job lastStage [dict get $frame data stage]
            }
            delta {
                if {[dict size $frame] != 7 || ![dict exists $frame data]} {
                    return 0
                }
                set cost [::tclllama::execution::octets [dict get $frame data] \
                    [dict get $settings deltaBytes]]
                if {$cost <= 0 || $cost > [dict get $job creditBytes] ||
                        ![dict get $job creditEvents] ||
                        [dict get $job deltas] >= [dict get $settings totalDeltas] ||
                        [dict get $job deltaBytes] + $cost > [dict get $settings totalDeltaBytes]} {
                    return 0
                }
                dict incr job creditBytes -$cost
                dict incr job creditEvents -1
                dict incr job deltaBytes $cost
                dict incr job deltas
                dict incr job unackedBytes $cost
                dict incr job unackedEvents
                dict set job ledger $seq $cost
                dict set job lastData $seq
                my Peak unackedBytes [dict get $job unackedBytes]
                my Peak unackedEvents [dict get $job unackedEvents]
            }
            result {
                if {[dict size $frame] != 7 || ![dict exists $frame data] ||
                        [::tclllama::execution::octets [dict get $frame data] \
                            [dict get $settings resultBytes]] < 0} {
                    return 0
                }
                dict set job result 1
                dict set job lastData $seq
            }
            cancelSeen {
                if {[dict size $frame] != 7 || ![dict exists $frame reason] ||
                        [dict get $frame reason] eq {} ||
                        [::tclllama::execution::textSize [dict get $frame reason] 128] < 0} {
                    return 0
                }
                dict set job cancelSeenAt $stamp
            }
            terminal {
                set size [dict size $frame]
                if {$size ni {9 10} || ![dict exists $frame outcome] ||
                        ![dict exists $frame reason] || ![dict exists $frame returnedAt] ||
                        ![::tclllama::execution::uint [dict get $frame returnedAt]] ||
                        [dict get $frame returnedAt] > $stamp ||
                        [::tclllama::execution::textSize [dict get $frame reason] 128] < 0} {
                    return 0
                }
                set outcome [dict get $frame outcome]
                set hasDiagnostic [dict exists $frame diagnostic]
                if {$size != 9 + $hasDiagnostic || ($hasDiagnostic &&
                        ($outcome ne "failed" || [dict get $frame reason] ne "nativeError" ||
                        [::tclllama::execution::textSize [dict get $frame diagnostic] 1024] < 0))} {
                    return 0
                }
                if {[dict get $job result]} {
                    return [expr {$outcome eq "ok" && [dict get $frame reason] eq {}}]
                }
                return [expr {[dict get $frame reason] ne {} &&
                    (($outcome eq "cancelled" && [dict get $job cancelSeenAt] ne {}) ||
                    ($outcome eq "failed" && [dict get $job cancelSeenAt] eq {}))}]
            }
            default {return 0}
        }
        return 1
    }

    ##########
    # ::tclllama::execution::Supervisor::Fault
    #
    # Description: Quarantine invalid wire events until independent release.
    # Syntax: my Fault id
    # Arguments: id - Reservation with a protocol violation.
    # Returns: Unspecified.
    # Errors: Adapter control failures propagate.
    # Side effects: Signals cancellation and delivers at most one failed terminal.
    ##########
    method Fault {id} {
        if {[dict get $jobs $id fault]} {
            return
        }
        dict set jobs $id fault 1
        if {[dict get $settings monitorOwners]} {
            dict set owners [dict get $jobs $id owner] fault 1
        }
        dict incr peaks protocolFaults
        if {[dict get $jobs $id outcome] eq {}} {
            my cancel $id protocol
            if {$state ne "escalated"} {
                my Terminal $id [my Now] failed protocol
            }
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Terminal
    #
    # Description: Commit and deliver the job's sole terminal event.
    # Syntax: my Terminal id stamp outcome reason ?fields?
    # Arguments: id - Job. stamp - Monotonic ms. outcome, reason - Terminal labels.
    #    fields - Validated optional diagnostic fields.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Closes ACK accounting and sends terminal to the consumer.
    ##########
    method Terminal {id stamp outcome reason {fields {}}} {
        dict set jobs $id outcome $outcome
        dict set jobs $id terminalAt $stamp
        dict set jobs $id terminalReason $reason
        dict set jobs $id ledger {}
        dict set jobs $id unackedBytes 0
        dict set jobs $id unackedEvents 0
        set seq [expr {[dict get $jobs $id delivered] + 1}]
        my Deliver $id [dict create version 1 id $id epoch $epoch seq $seq type terminal \
            at $stamp outcome $outcome reason $reason returnedAt [dict get $jobs $id returnedAt] \
            lastCommitted [dict get $jobs $id lastData] {*}$fields]
    }

    ##########
    # ::tclllama::execution::Supervisor::Release
    #
    # Description: Return the reservation after local removal or owner release proof.
    # Syntax: my Release id stamp
    # Arguments: id - Terminal job. stamp - Monotonic ms at release.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Reconciles capacity, saves a bounded tombstone and calls the consumer.
    # Processing flow: Reconcile capacity, store the tombstone, then deliver release.
    ##########
    method Release {id stamp} {
        # --- P1. Reconcile capacity
        set job [dict get $jobs $id]
        set owner [dict get $job owner]
        if {$owner eq {}} {
            incr queueCount -1
            incr queueBytes -[dict get $job size]
        } else {
            if {$resourcePolicy ne {} && [$resourcePolicy charged $owner] &&
                    [dict get $job assignedAt] eq {}} {
                $resourcePolicy release $owner $stamp 0 {}
            }
            dict set owners $owner id {}
        }

        # --- P2. Retain a bounded tombstone
        set seq [expr {[dict get $job delivered] + 1}]
        dict set jobs $id releasedAt $stamp
        dict set jobs $id delivered $seq
        dict set tombs $id [my Snapshot $id]
        dict unset jobs $id
        while {[dict size $tombs] > [dict get $settings tombstones]} {
            dict unset tombs [lindex [dict keys $tombs] 0]
        }

        # --- P3. Deliver release with reconciled state
        my Notify [dict get $job consumer] [dict create version 1 id $id epoch $epoch \
            seq $seq type released at $stamp]
    }

    ##########
    # ::tclllama::execution::Supervisor::Deliver
    #
    # Description: Advance delivery before invoking the consumer.
    # Syntax: my Deliver id frame
    # Arguments: id - Active job. frame - Validated consumer event.
    # Returns: Unspecified.
    # Errors: Consumer failures request cancellation.
    # Side effects: Sets the ACK frontier and may signal cancellation.
    # Execution cycle: Called in the supervisor tick, outside the producer.
    ##########
    method Deliver {id frame} {
        dict set jobs $id delivered [dict get $frame seq]
        if {![my Notify [dict get $jobs $id consumer] $frame]} {
            my cancel $id consumerError
        }
    }

    ##########
    # ::tclllama::execution::Supervisor::Notify
    #
    # Description: Run a registered prefix at global scope with one event.
    # Syntax: my Notify consumer frame
    # Arguments: consumer - Trusted prefix. frame - Copied event dict.
    # Returns: Boolean success.
    # Errors: Non-OK callback completions count as consumer failures.
    # Side effects: Runs caller code and updates the failure counter.
    # Execution cycle: Deferred by the supervisor tick; no nested tick for this executor.
    ##########
    method Notify {consumer frame} {
        if {[catch {uplevel #0 [list {*}$consumer $frame]}]} {
            dict incr peaks callbackFailures
            return 0
        }
        return 1
    }
}
