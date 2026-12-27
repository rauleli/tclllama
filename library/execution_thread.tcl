# ========================================================================
# execution_thread.tcl
# Project: Tcl-Llama
# Module: Thread transport for the asynchronous execution supervisor
# Version: Follows configure.ac.
# License: See LICENSE.
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Attach specialized Thread owners with fixed-size shared mailboxes.
#    Transport is polled by the supervisor with one asynchronous dispatch
#    message per reservation.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::tclllama::execution::thread::create
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tclllama::execution, Thread 2.8 and Linux procfs.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Owners source the sibling execution scripts and caller-selected
#    producer scripts.
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    See EXECUTION.md and examples/execution_demo.tcl.
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Start joinable owners at creation. Collect retired owners before replacement
#    and the remaining owners at executor close. Park catalog descriptors
#    until native cleanup is proven or the process terminates.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Producer scripts are trusted and must return or unwind cooperatively.
# ========================================================================

package require Thread 2.8

##########
##########
## Namespace: ::tclllama::execution::thread
## Description: Entry point and script paths for the Thread transport.
## Public API: create.
## Internal groups: Transport class and owner runtime in execution_thread_owner.tcl.
## State: Module location used to initialize each owner.
## Dependencies: Tcl 8.6, Thread 2.8 and the installed execution scripts.
## Lifecycle: Load explicitly. Each transport lives as long as its supervisor.
## Restrictions: Configuration and control belong to the requesting interpreter.
##########
namespace eval ::tclllama::execution::thread {
    variable directory [file dirname [file normalize [info script]]]
}

##########
# ::tclllama::execution::thread::create
#
# Description: Start specialized owners and create their common supervisor.
# Syntax: ::tclllama::execution::thread::create owners ?options?
# Arguments:
#    owners - Dict of owner names to dicts with kinds and a producer file.
#        An optional bridge is a trusted create/request/release command prefix.
#        The resident field binds the installed native producer to an immutable recipe.
#        Each resident capability must be unique within this executor.
#    options - Common options. Thread uses the default monotonic clock.
# Returns: Executor command in the caller's interpreter.
# Errors: EXECUTION CONFIG for invalid owner specifications or an alternate clock.
#    File, startup and executor configuration errors propagate.
# Side effects: Starts joinable threads with complete rollback on startup failure.
# Processing flow: Validate owner specifications, then build and attach the transport.
# Example:
#    set executor [::tclllama::execution::thread::create \
#        [dict create copy [dict create kinds {copy} file $producerFile]]]
##########
proc ::tclllama::execution::thread::create {owners {options {}}} {
    variable directory

    # --- P1. Validate and normalize owner specifications
    if {[catch {dict size $owners} size] || !$size ||
            [catch {dict size $options}] || [dict exists $options clock]} {
        throw {EXECUTION CONFIG} "expected owners and Thread options using the default clock"
    }
    set capabilities {}
    set files {}
    set residentKinds {}
    set resourceEstimates {}
    if {[dict exists $options resourcePolicy]} {
        set policy [dict get $options resourcePolicy]
        if {![dict exists $policy profiles]} {
            throw {EXECUTION CONFIG} "resource policy needs estimates for every resident owner"
        }
        set resourceEstimates [dict get $policy profiles]
        set policyProfiles {}
    }
    set allKinds {}
    dict for {name spec} $owners {
        if {[catch {dict size $spec}] ||
                ![dict exists $spec kinds] || ![dict exists $spec file] ||
                [dict size [dict remove $spec kinds file bridge resident]]} {
            throw {EXECUTION CONFIG} "each owner requires kinds and a producer file"
        }
        set file [file normalize [dict get $spec file]]
        if {![file isfile $file] || ![file readable $file]} {
            throw {EXECUTION CONFIG} "owner producer file is unavailable"
        }
        set bridge {}
        if {[dict exists $spec bridge]} {
            set bridge [dict get $spec bridge]
            if {[catch {llength $bridge} length] || !$length} {
                throw {EXECUTION CONFIG} "owner bridge must be a nonempty command prefix"
            }
        }
        set kinds [dict get $spec kinds]
        lappend allKinds {*}$kinds
        set artifact {}
        if {[dict exists $spec resident]} {
            set artifact [dict get $spec resident]
            if {$file ne [file join $directory execution_native.tcl] ||
                    $bridge ne "::tclllama::execution::native::signalBridge" ||
                    [dict size [dict remove $artifact path identity store projector options]] ||
                    ([dict exists $artifact projector] && ![dict exists $artifact store]) ||
                    ![dict exists $artifact path] || ![dict exists $artifact identity] ||
                    [llength $kinds] != 1} {
                throw {EXECUTION CONFIG} "expected a resident ownerSpec with one capability"
            }
            package require -exact tclllama::resident 0.1.0
            lassign [dict get $artifact identity] profile digest size recipeOptions
            set mode [expr {[dict get $recipeOptions load_mode] == 1 ? "mapped" : "read"}]
            set resolved {}
            if {[dict exists $artifact options]} {
                set resolved [dict get $artifact options]
            }
            if {[dict exists $artifact store]} {
                set store [dict get $artifact store]
                if {[dict remove $artifact projector] ne
                        [::tclllama::resident::catalogRecipe $store $digest $size $mode $resolved]} {
                    throw {EXECUTION CONFIG} "expected an exact catalog recipe"
                }
                if {[dict exists $artifact projector]} {
                    set projector [dict get $artifact projector]
                    lassign [dict get $projector identity] profile projectorDigest projectorSize
                    if {$projector ne [::tclllama::resident::catalogRecipe \
                            $store $projectorDigest $projectorSize]} {
                        throw {EXECUTION CONFIG} "expected an exact catalog projector recipe"
                    }
                }
            }
            if {![dict exists $artifact store] && [dict exists $artifact options] &&
                    $artifact ne [::tclllama::resident::artifactRecipe \
                        [dict get $artifact path] $digest $size $mode $resolved]} {
                throw {EXECUTION CONFIG} "expected an exact local resident recipe"
            }
            lappend residentKinds [lindex $kinds 0]
            if {[info exists policy]} {
                if {![dict exists $resourceEstimates $name]} {
                    throw {EXECUTION CONFIG} "missing resource estimates for $name"
                }
                set estimate [dict merge {shareMapped 0} [dict get $resourceEstimates $name]]
                set shareMapped [dict get $estimate shareMapped]
                set identity [dict get $artifact identity]
                if {$shareMapped ni {0 1} || [dict exists $estimate mapping] ||
                        [dict exists $estimate identity]} {
                    throw {EXECUTION CONFIG} "invalid mapped sharing configuration"
                }
                set mapping {}
                if {$shareMapped} {
                    if {[lindex $identity 0] ne "linux-cpu-gguf-v1" ||
                            [dict get [lindex $identity 3] load_mode] != 1} {
                        throw {EXECUTION CONFIG} "mapped sharing requires the historical CPU mapping"
                    }
                    set path [dict get $artifact path]
                    if {[dict exists $artifact store]} {
                        if {![catch {::tclllama::resident::fileStamp $path} stamp]} {
                            set mapping $stamp
                        }
                    } else {
                        set mapping [::tclllama::resident::fileStamp $path]
                    }
                    if {$mapping ne {}} {
                        dict set artifact mappingStamp $mapping
                    }
                }
                dict set policyProfiles $name [dict merge [dict remove $estimate shareMapped] \
                    [dict create identity $identity mapping $mapping]]
            }
        }
        dict set files $name [list $file $bridge $artifact]
        dict set capabilities $name $kinds
    }
    foreach kind $residentKinds {
        if {[llength [lsearch -all -exact $allKinds $kind]] != 1} {
            throw {EXECUTION CONFIG} "resident capabilities must route to exactly one owner"
        }
    }

    if {[info exists policy]} {
        if {[dict size $policyProfiles] != [dict size $resourceEstimates]} {
            throw {EXECUTION CONFIG} "resource estimates must name only resident owners"
        }
        dict set policy profiles $policyProfiles
        dict set options resourcePolicy $policy
    }

    # --- P2. Attach and start
    if {[dict exists $options pollEvents] &&
            (![::tclllama::execution::uint [dict get $options pollEvents] 2147483647] ||
            [dict get $options pollEvents] < 4)} {
        throw {EXECUTION CONFIG} "Thread requires a pollEvents limit of at least four"
    }
    dict set options monitorOwners 1
    dict set options ownerControls [expr {[llength $residentKinds] > 0}]
    set transport [Transport new]
    try {
        set executor [::tclllama::execution::create $transport $capabilities $options]
    } on error {message details} {
        $transport destroy
        return -options $details $message
    }
    try {
        $transport start $directory $files
    } on error {message details} {
        $transport destroy
        # The object has never been exposed and owns no work.
        rename $executor {}
        return -options $details $message
    }
    return $executor
}

##########
##########
## Namespace: ::tclllama::execution::thread::Transport
## Description: Dispatch once and exchange bounded slot values with each owner.
## Public API: None. Implements the common adapter interface.
## Internal groups: Startup, mailbox exchange, replacement and shutdown.
## State: Thread IDs, generation-local mailboxes, retirement and parked file channels.
## Dependencies: Thread 2.8 TSV and joinable thread commands.
## Lifecycle: Start synchronously and poll retirement once job cleanup is proven.
## Restrictions: A reservation owns the mailbox until the supervisor polls its receipt.
##########
oo::class create ::tclllama::execution::thread::Transport {
    variable slots stopping ownerDirectory setups serial retiring shutdownAt
    variable protections protectionUnloads controlSerial

    ##########
    # ::tclllama::execution::thread::Transport constructor
    #
    # Description: Initialize a transport before attaching owners.
    # Syntax: Transport new
    # Arguments: None.
    # Returns: Establishes an empty transport.
    # Errors: None expected.
    # Side effects: None beyond transport creation.
    ##########
    constructor {} {
        set slots {}
        set stopping 0
        set serial 0
        set retiring {}
        set protections {}
        set protectionUnloads {}
        set controlSerial 0
    }

    ##########
    # ::tclllama::execution::thread::Transport destructor
    #
    # Description: Clean up a transport whose startup failed before admission.
    # Syntax: transport destroy
    # Arguments: None.
    # Returns: Releases and joins any owners initialized during startup.
    # Errors: Cleanup errors propagate.
    # Side effects: Deletes owned threads and shared arrays.
    ##########
    destructor {
        dict for {name slot} $slots {
            lassign $slot tid mailbox
            if {[thread::exists $tid]} {
                thread::release $tid
            }
            thread::join $tid
            tsv::unset $mailbox
        }
    }

    ##########
    # ::tclllama::execution::thread::Transport::start
    #
    # Description: Start one idle interpreter per configured specialization.
    # Syntax: transport start directory files
    # Arguments: directory - Installed module directory. files - Dict of trusted
    #    producer files, optional cancellation bridges and resident recipes.
    # Returns: Unspecified after owner setup.
    # Errors: Thread or source errors propagate.
    # Side effects: Registers one joinable thread and a shared array per owner.
    ##########
    method start {directory files} {
        set ownerDirectory $directory
        set setups $files
        foreach name [dict keys $files] {
            my StartOwner $name
        }
    }

    ##########
    # ::tclllama::execution::thread::Transport::StartOwner
    #
    # Description: Initialize a new joinable interpreter with a fresh mailbox.
    # Syntax: my StartOwner owner
    # Arguments: owner - Configured slot name.
    # Returns: Unspecified.
    # Errors: Thread initialization errors propagate.
    # Side effects: Registers the thread before loading its trusted modules.
    ##########
    method StartOwner {owner} {
        lassign [dict get $setups $owner] file bridge artifact
        set tid [thread::create -joinable]
        set mailbox [list tclllamaExecution [self] $tid [incr serial]]
        dict set slots $owner [list $tid $mailbox $bridge {}]
        tsv::set $mailbox cancel {}
        thread::send $tid [list source [file join $ownerDirectory execution.tcl]]
        thread::send $tid [list source [file join $ownerDirectory execution_thread_owner.tcl]]
        thread::send $tid [list ::tclllama::execution::thread::owner::initialize \
            $mailbox $file [list $owner $serial] $artifact]
    }

    ##########
    # ::tclllama::execution::thread::Transport::alive
    #
    # Description: Observe Thread registry membership independently of producer progress.
    # Syntax: transport alive owner
    # Arguments: owner - Configured slot name.
    # Returns: Boolean registry membership.
    # Errors: None expected.
    # Side effects: None.
    ##########
    method alive {owner} {
        expr {[dict exists $slots $owner] && [thread::exists [lindex [dict get $slots $owner] 0]]}
    }

    ##########
    # ::tclllama::execution::thread::Transport::replace
    #
    # Description: Request exit, collect the retired idle owner, and initialize its replacement.
    # Syntax: transport replace owner
    # Arguments: owner - Retired slot with no unresolved assignment.
    # Returns: Boolean completion.
    # Errors: Thread teardown or initialization errors propagate. A lost resident
    #    requires host reconciliation.
    # Side effects: Joins the old thread and deletes its shared array before replacement.
    # Execution cycle: Polled by the supervisor during recovery.
    ##########
    method replace {owner} {
        if {[lindex [dict get $setups $owner] 2] ne {}} {
            throw {EXECUTION RESIDENT LOST} "resident owner requires host reconciliation"
        }
        lassign [dict get $slots $owner] tid mailbox
        if {[my alive $owner]} {
            if {![dict exists $retiring $owner]} {
                dict set retiring $owner 1
                thread::release $tid
            }
            return 0
        }
        thread::join $tid
        dict unset slots $owner
        dict unset retiring $owner
        tsv::unset $mailbox
        my StartOwner $owner
        return 1
    }

    ##########
    # ::tclllama::execution::thread::Transport::protect
    #
    # Description: Park a shared blob descriptor independently of interpreter lifespan.
    # Syntax: my protect owner
    # Arguments: owner - Configured owner slot.
    # Returns: 1 for a new protection or 0 when no acquisition is needed.
    # Errors: EXECUTION RESIDENT PROTECTION when the catalog cannot protect the blob.
    #    Thread detach errors propagate after closing the unattached protection.
    # Side effects: Records the private parked channel and protection acquisition time.
    # Dependencies: Catalog writer protocol and Thread detach/attach.
    # Preconditions: No owner Thread has access to the protection channel.
    method protect {owner} {
        set recipe [lindex [dict get $setups $owner] 2]
        if {![dict exists $recipe store] || [dict exists $protections $owner]} {
            return 0
        }
        set began [clock clicks -microseconds]
        set digest [lindex [dict get $recipe identity] 1]
        if {[catch {
            ::tclllama::catalog::protectBlob [dict get $recipe store] $digest
        } channel]} {
            throw {EXECUTION RESIDENT PROTECTION} $channel
        }
        try {
            thread::detach $channel
        } on error {message options} {
            close $channel
            return -options $options $message
        }
        dict set protections $owner [dict create channel $channel cold 1 \
            microseconds [expr {[clock clicks -microseconds] - $began}]]
        return 1
    }

    ##########
    # ::tclllama::execution::thread::Transport::unprotect
    #
    # Description: Close the parked protection after a checked cleanup or safe rollback.
    # Syntax: my unprotect owner
    # Arguments: owner - Slot whose resource use is proven to be over.
    # Returns: Empty string.
    # Errors: Channel attachment or close errors propagate for host escalation.
    # Side effects: Drops this replica's lock and deletes its private ownership record.
    # Preconditions: Only the transport can attach the private channel.
    method unprotect {owner} {
        if {[dict exists $protections $owner]} {
            set channel [dict get $protections $owner channel]
            thread::attach $channel
            close $channel
            dict unset protections $owner
        }
        return
    }

    ##########
    # ::tclllama::execution::thread::Transport::checkUnloaded
    #
    # Description: Check that a snapshot attests to completed native cleanup.
    # Syntax: my checkUnloaded snapshot
    # Arguments: snapshot - Trusted generation-local resident snapshot.
    # Returns: Empty string on confirmed unload.
    # Errors: EXECUTION RESIDENT UNSAFE on an incompatible cleanup state.
    # Side effects: None.
    method checkUnloaded {snapshot} {
        if {[dict get $snapshot state] ne "unloaded" ||
                [dict get $snapshot lease] ne {} || [dict get $snapshot object] ne {} ||
                [dict get $snapshot contextCreates] != [dict get $snapshot contextFrees] ||
                [dict get $snapshot modelCreates] != [dict get $snapshot modelFrees]} {
            throw {EXECUTION RESIDENT UNSAFE} "resident cleanup was not confirmed"
        }
    }

    ##########
    # ::tclllama::execution::thread::Transport::assign
    #
    # Description: Copy a reservation into an idle owner's mailbox and wake it once.
    # Syntax: transport assign owner epoch request deadline limits
    # Arguments: owner, epoch, request, deadline, limits - Validated common assignment.
    # Returns: Unspecified.
    # Errors: A failed send rolls back the unpublished assignment. An unconfirmed
    #    rollback raises EXECUTION TRANSPORT UNSAFE.
    # Side effects: Protects a cold catalog blob, then sends one asynchronous event.
    #    A proven send rollback closes only a newly acquired protection.
    ##########
    method assign {owner epoch request deadline limits} {
        lassign [dict get $slots $owner] tid mailbox bridge
        set newProtection [my protect $owner]
        set correlation {}
        try {
            if {$bridge ne {}} {
                set key [list $mailbox $epoch [dict get $request id]]
                {*}$bridge create $key
                set correlation $key
            }
            tsv::lock $mailbox {
                tsv::set $mailbox work [list $epoch $request $deadline \
                    [dict remove $limits clock] $correlation]
                tsv::set $mailbox cancel {}
                tsv::set $mailbox bytes [dict get $request initialBytes]
                tsv::set $mailbox events [dict get $request initialEvents]
            }
            dict set slots $owner [list $tid $mailbox $bridge $correlation]
            thread::send -async $tid {::tclllama::execution::thread::owner::run}
        } on error {message details} {
            if {[catch {
                if {[tsv::exists $mailbox work]} {
                    tsv::unset $mailbox work
                }
                if {$correlation ne {}} {
                    {*}$bridge release $correlation
                }
                if {$newProtection} {
                    if {![my alive $owner]} {
                        throw {EXECUTION RESIDENT UNSAFE} "owner disappeared during dispatch"
                    }
                    my unprotect $owner
                }
            }]} {
                throw {EXECUTION TRANSPORT UNSAFE} "assignment rollback could not be confirmed"
            }
            dict set slots $owner [list $tid $mailbox $bridge {}]
            return -options $details $message
        }
    }

    ##########
    # ::tclllama::execution::thread::Transport::credit
    #
    # Description: Add supervisor-validated credit to the same reservation.
    # Syntax: transport credit owner bytes events
    # Arguments: owner - Assigned owner. bytes, events - Nonnegative grant counts.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Updates independent credit counters atomically.
    ##########
    method credit {owner bytes events} {
        lassign [dict get $slots $owner] tid mailbox
        tsv::lock $mailbox {
            tsv::incr $mailbox bytes $bytes
            tsv::incr $mailbox events $events
        }
    }

    ##########
    # ::tclllama::execution::thread::Transport::cancel
    #
    # Description: Register the first pending cancellation in a shared latch.
    # Syntax: transport cancel owner reason
    # Arguments: owner - Assigned owner. reason - Bounded cancellation label.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Writes one control slot and signals an opted-in bridge.
    #    Does not send a Thread message.
    ##########
    method cancel {owner reason} {
        lassign [dict get $slots $owner] tid mailbox bridge correlation
        tsv::lock $mailbox {
            if {[tsv::get $mailbox cancel] eq {}} {
                tsv::set $mailbox cancel $reason
            }
        }
        if {$correlation ne {}} {
            {*}$bridge request $correlation
        }
    }

    ##########
    # ::tclllama::execution::thread::Transport::poll
    #
    # Description: Take a consistent snapshot of bounded publication slots.
    # Syntax: transport poll owner
    # Arguments: owner - Assigned owner name.
    # Returns: Dict with ordered frames, an optional release receipt and whether
    #    the Thread had already left the registry when the snapshot began.
    #    A resident invariant failure raises EXECUTION RESIDENT UNSAFE.
    # Errors: None expected.
    # Side effects: Takes present slots exactly once and frees the data slot.
    # Execution cycle: At most once per owner in each supervisor tick.
    ##########
    method poll {owner} {
        lassign [dict get $slots $owner] tid mailbox
        set frames {}
        set release {}
        set gone [expr {![thread::exists $tid]}]
        tsv::lock $mailbox {
            if {[tsv::exists $mailbox unsafe]} {
                throw {EXECUTION RESIDENT UNSAFE} "resident work cleanup could not be reconciled"
            }
            foreach key {started data cancelSeen final} {
                if {[tsv::exists $mailbox $key]} {
                    lappend frames {*}[tsv::pop $mailbox $key]
                }
            }
            if {[tsv::exists $mailbox release]} {
                set release [tsv::pop $mailbox release]
            }
        }
        return [dict create frames $frames release $release gone $gone]
    }

    ##########
    # ::tclllama::execution::thread::Transport::confirm
    #
    # Description: Retire the native signal after the supervisor validates the receipt.
    # Syntax: transport confirm owner
    # Arguments: owner - Slot with an independently validated release.
    # Returns: Unspecified.
    # Errors: Bridge cleanup errors propagate for host escalation.
    # Side effects: Removes the correlation before the next assignment. A confirmed
    #    failed cold load returns its protection. An idle model keeps it.
    ##########
    method confirm {owner} {
        lassign [dict get $slots $owner] tid mailbox bridge correlation
        if {$correlation ne {}} {
            set times [{*}$bridge release $correlation]
            if {[lindex [dict get $setups $owner] 2] ne {}} {
                lassign $times requested observed returned loadObserved loadReturned
                tsv::set $mailbox residentSignal [dict create id [lindex $correlation 2] \
                    requested $requested graphObserved $observed graphReturned $returned \
                    loadObserved $loadObserved loadReturned $loadReturned]
            }
            dict set slots $owner [list $tid $mailbox $bridge {}]
        }
        if {[dict exists $protections $owner] && [my alive $owner]} {
            set snapshot [tsv::get $mailbox resident]
            if {[dict get $snapshot state] eq "unloaded"} {
                if {![dict get $protections $owner cold]} {
                    throw {EXECUTION RESIDENT UNSAFE} "resident disappeared without an unload"
                }
                my checkUnloaded $snapshot
                my unprotect $owner
            } elseif {[dict get $snapshot state] eq "idle" &&
                    [dict get $snapshot lease] eq {} &&
                    [dict get $snapshot contextCreates] == [dict get $snapshot contextFrees]} {
                dict set protections $owner cold 0
            } else {
                throw {EXECUTION RESIDENT UNSAFE} "resident work settlement was not confirmed"
            }
        }
    }

    ##########
    # ::tclllama::execution::thread::Transport::ownerControl
    #
    # Description: Observe, enqueue or reconcile an idle resident unload.
    # Syntax: transport ownerControl owner action ?token?
    # Arguments: owner - Configured slot. action - status, unload or reconcile.
    #    token - Optional stamped policy unload identity.
    # Returns: Copied status, empty enqueue result, or unload receipt.
    # Errors: EXECUTION CONFIG for disposable owners. Uncertain cleanup is unsafe.
    # Side effects: Schedules one unload and consumes its matching mailbox receipt.
    # Processing flow: Observe status, or route the separate unload control and receipt.
    ##########
    method ownerControl {owner action {token {}}} {
        # --- P1. Return copied metadata independently of worker activity
        lassign [dict get $slots $owner] tid mailbox
        if {![tsv::exists $mailbox resident]} {
            throw {EXECUTION CONFIG} "owner has no resident recipe"
        }
        if {$action eq "status"} {
            set state [tsv::get $mailbox resident]
            if {![thread::exists $tid]} {
                dict set state state lost
            }
            if {[tsv::exists $mailbox residentSignal]} {
                dict set state signal [tsv::get $mailbox residentSignal]
            }
            if {[dict exists $protections $owner]} {
                dict set state protectionUs [dict get $protections $owner microseconds]
            }
            return $state
        }

        # --- P2. Use a generation-local slot that is empty before each enqueue
        if {![thread::exists $tid]} {
            throw {EXECUTION RESIDENT UNSAFE} "resident owner is unavailable"
        }
        if {$action eq "unload"} {
            if {[dict exists $protections $owner]} {
                set stamped [expr {$token ne {}}]
                if {!$stamped} {
                    set snapshot [tsv::get $mailbox resident]
                    set token [dict create epoch {} owner $owner \
                        generation [dict get $snapshot generation] \
                        object [dict get $snapshot object] serial [incr controlSerial]]
                }
                dict set protectionUnloads $owner [list $token $stamped]
            }
            thread::send -async $tid \
                [list ::tclllama::execution::thread::owner::unloadRequest $token]
            return
        }
        if {![tsv::exists $mailbox unload]} {
            return 0
        }
        set receipt [tsv::pop $mailbox unload]
        if {[dict exists $protectionUnloads $owner]} {
            lassign [dict get $protectionUnloads $owner] expected stamped
            if {![dict exists $receipt token] || [dict get $receipt token] ne $expected} {
                return 0
            }
            set snapshot [dict get $receipt snapshot]
            my checkUnloaded $snapshot
            if {[dict get $snapshot owner] ne $owner ||
                    [dict get $snapshot generation] ne [dict get $expected generation] ||
                    [dict get $snapshot modelCreates] ne [dict get $expected object]} {
                throw {EXECUTION RESIDENT UNSAFE} "resident unload proof does not match"
            }
            my unprotect $owner
            dict unset protectionUnloads $owner
            if {!$stamped} {
                return 1
            }
        }
        if {$receipt eq "failed"} {
            throw {EXECUTION RESIDENT UNSAFE} "resident unload was not confirmed"
        }
        if {$receipt eq "unloaded"} {
            return 1
        }
        return $receipt
    }

    ##########
    # ::tclllama::execution::thread::Transport::stop
    #
    # Description: Unload idle residents, then release and collect each Thread.
    # Syntax: transport stop ?watchdog?
    # Arguments: watchdog - Resident shutdown proof timeout in milliseconds or zero.
    # Returns: Boolean completion. On true the transport command deletes itself.
    # Errors: Unconfirmed resident cleanup and Thread teardown errors propagate.
    # Side effects: Releases, joins and removes associated shared arrays.
    # Processing flow: Request shutdown once, then reconcile each owner.
    # Execution cycle: Called by the supervisor timer only after all jobs release.
    ##########
    method stop {{watchdog 0}} {
        # --- P1. Request shutdown once
        if {!$stopping} {
            set stopping 1
            set shutdownAt [::tclllama::execution::now]
            dict for {name slot} $slots {
                if {![dict exists $retiring $name] && [my alive $name]} {
                    set tid [lindex $slot 0]
                    if {[lindex [dict get $setups $name] 2] eq {}} {
                        thread::release $tid
                    } else {
                        thread::send -async $tid {::tclllama::execution::thread::owner::shutdown}
                    }
                }
            }
        }

        # --- P2. Require explicit resident cleanup before releasing and joining
        dict for {name slot} $slots {
            lassign $slot tid mailbox
            set alive [thread::exists $tid]
            if {[lindex [dict get $setups $name] 2] ne {} &&
                    ![dict exists $retiring $name]} {
                set receipt {}
                if {[tsv::exists $mailbox shutdown]} {
                    set receipt [tsv::get $mailbox shutdown]
                }
                if {$receipt eq "closed"} {
                    my unprotect $name
                    if {$alive} {
                        thread::release $tid
                    }
                    dict set retiring $name 1
                } elseif {!$alive || $receipt ne {} ||
                        ($watchdog && [::tclllama::execution::now] - $shutdownAt >= $watchdog)} {
                    throw {EXECUTION RESIDENT UNSAFE} "resident shutdown was not confirmed"
                }
            }
            if {!$alive} {
                thread::join $tid
                tsv::unset $mailbox
                dict unset slots $name
            }
        }
        if {[dict size $slots]} {
            return 0
        }
        my destroy
        return 1
    }

    unexport protect unprotect checkUnloaded
}
