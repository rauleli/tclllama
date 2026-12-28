# ========================================================================
# resident_policy.tcl
# Project: Tcl-Llama
# Module: Resident resource policy
# Description: Account for bounded resident work, weight objects and unloads.
# Public API: None. Internal policy object for execution supervisors.
# Dependencies: Tcl 8.6 and tclllama::execution.
# Configuration: Trusted estimates, quotas, lease TTL and optional memory samples.
# Lifecycle: One ledger per supervisor interpreter, from creation to closure.
# Restrictions: Copied values only. The supervisor serializes all transitions.
# ========================================================================

package require Tcl 8.6


##########
##########
## Namespace: ::tclllama::execution
## Description: Resident admission and eviction policy for the supervisor.
## Public API: None.
## Internal groups: Configuration, ledger, admission, reconciliation and reporting.
## State: Fixed recipes and owner-local resource entries.
## Dependencies: Core Tcl commands and execution value validation.
## Lifecycle: The supervisor owns one optional ResidentPolicy instance.
## Restrictions: Budget estimates are application accounting, in bytes and counts.
oo::class create ::tclllama::execution::ResidentPolicy {
    variable profiles limits defaultTtl waitMilliseconds unloadMilliseconds
    variable entries kinds counters peaks observed uncertain unloadSerial

    ##########
    # ::tclllama::execution::ResidentPolicy constructor
    #
    # Description: Validate trusted configuration and bind profiles to disjoint owners.
    # Syntax: ResidentPolicy new configuration ownerKinds
    # Arguments: configuration - Policy options. ownerKinds - Supervisor routing table.
    # Returns: An empty ledger with immutable estimates.
    # Errors: EXECUTION CONFIG or Tcl dict errors.
    # Side effects: None outside the new object.
    constructor {configuration ownerKinds} {
        set defaults [dict create limits {} profiles {} ttl forever waitMilliseconds 5000 \
            unloadMilliseconds 5000]
        if {[dict size [dict remove $configuration {*}[dict keys $defaults]]]} {
            throw {EXECUTION CONFIG} "unknown resource policy option"
        }
        set config [dict merge $defaults $configuration]
        set defaultTtl [dict get $config ttl]
        if {![my validTtl $defaultTtl]} {
            throw {EXECUTION CONFIG} "invalid default resident TTL"
        }
        foreach key {waitMilliseconds unloadMilliseconds} {
            set $key [dict get $config $key]
            if {![::tclllama::execution::uint [set $key] 2147483647] || ![set $key]} {
                throw {EXECUTION CONFIG} "invalid resource policy timeout"
            }
        }
        set limits [dict merge {marginBytes 0 deviceBytes unlimited pssBytes unlimited observedPrivateBytes unlimited} \
            [dict get $config limits]]
        set limitKeys {memoryBytes deviceBytes threads residents acquisitions marginBytes pssBytes
            observedPrivateBytes}
        if {[dict size [dict remove $limits {*}$limitKeys]]} {
            throw {EXECUTION CONFIG} "unknown resource limit"
        }
        foreach key $limitKeys {
            if {![dict exists $limits $key]} {
                throw {EXECUTION CONFIG} "missing resource limit $key"
            }
            set value [dict get $limits $key]
            if {![::tclllama::execution::uint $value] &&
                    !($key in {deviceBytes pssBytes observedPrivateBytes} && $value eq "unlimited")} {
                throw {EXECUTION CONFIG} "invalid resource limit $key"
            }
        }
        set entries {}
        set profiles {}
        set kinds {}
        dict for {owner profile} [dict get $config profiles] {
            if {![dict exists $ownerKinds $owner] || [llength [dict get $ownerKinds $owner]] != 1} {
                throw {EXECUTION CONFIG} "resident profile requires one configured owner capability"
            }
            set kind [lindex [dict get $ownerKinds $owner] 0]
            dict for {candidate capabilities} $ownerKinds {
                if {$candidate ne $owner && $kind in $capabilities} {
                    throw {EXECUTION CONFIG} "resident policy requires unambiguous routing"
                }
            }
            dict set kinds $kind $owner
            dict set profiles $owner [my normalizeProfile $profile]
        }
        if {![dict size $profiles]} {
            throw {EXECUTION CONFIG} "resource policy requires resident profiles"
        }
        set counters {budgetRejected 0 pressureRejected 0 reuses 0 loads 0 ttlEvictions 0
            pressureEvictions 0 explicitEvictions 0}
        set peaks [my totals {}]
        set observed {}
        set uncertain 0
        set unloadSerial 0
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::validTtl
    #
    # Description: Validate the configured lifetime.
    # Syntax: my validTtl ttl
    # Arguments: ttl - Milliseconds or forever.
    # Returns: Boolean.
    # Errors: None expected.
    # Side effects: None.
    method validTtl {ttl} {
        expr {$ttl eq "forever" || [::tclllama::execution::uint $ttl 2147483647]}
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::normalizeProfile
    #
    # Description: Separate verified recipe information from resource estimates.
    # Syntax: my normalizeProfile profile
    # Arguments: profile - Immutable identity, optional mapping group and costs.
    # Returns: Validated profile dict.
    # Errors: EXECUTION CONFIG for invalid profiles.
    # Side effects: None.
    method normalizeProfile {profile} {
        set costs {privateBytes contextBytes kvBytes scratchBytes acquireBytes threads deviceBytes}
        set profile [dict merge [dict create ttl $defaultTtl mapping {} deviceBytes 0] $profile]
        if {[dict size [dict remove $profile identity ttl mapping textContextCosts {*}$costs]] ||
                ![dict exists $profile identity] || ![my validTtl [dict get $profile ttl]]} {
            throw {EXECUTION CONFIG} "invalid resident resource profile"
        }
        lassign [dict get $profile identity] profileName digest size options
        if {[llength [dict get $profile identity]] != 4 ||
                ![::tclllama::execution::uint $size] || !$size ||
                ![dict exists $options load_mode] || [dict get $options load_mode] ni {0 1} ||
                (![dict get $options load_mode] && [dict get $profile mapping] ne {})} {
            throw {EXECUTION CONFIG} "invalid resource recipe"
        }
        foreach key $costs {
            if {![dict exists $profile $key] ||
                    ![::tclllama::execution::uint [dict get $profile $key]]} {
                throw {EXECUTION CONFIG} "missing or invalid estimate $key"
            }
        }
        if {![dict get $profile threads]} {
            throw {EXECUTION CONFIG} "resident work commits at least one CPU thread"
        }
        if {[dict exists $profile textContextCosts]} {
            set geometry [dict get $profile textContextCosts]
            if {[llength $geometry] != 4} {
                throw {EXECUTION CONFIG} "invalid text context costs"
            }
            foreach cost $geometry {
                if {![::tclllama::execution::uint $cost]} {
                    throw {EXECUTION CONFIG} "invalid text context costs"
                }
            }
        }
        return $profile
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::ownerFor
    #
    # Description: Identify the fixed owner of a managed capability.
    # Syntax: policy ownerFor kind
    # Arguments: kind - Request capability.
    # Returns: Owner name or empty for unmanaged work.
    # Errors: None expected.
    # Side effects: None.
    method ownerFor {kind} {
        if {[dict exists $kinds $kind]} {
            return [dict get $kinds $kind]
        }
        return {}
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::manages
    #
    # Description: Determine whether an owner is governed by this ledger.
    # Syntax: policy manages owner
    # Arguments: owner - Configured slot name.
    # Returns: Boolean.
    # Errors: None expected.
    # Side effects: None.
    method manages {owner} {
        return [dict exists $profiles $owner]
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::waitLimit
    #
    # Description: Return the maximum residence-policy queue wait.
    # Syntax: policy waitLimit
    # Arguments: None.
    # Returns: Positive integer milliseconds.
    # Errors: None expected.
    # Side effects: None.
    method waitLimit {} {
        return $waitMilliseconds
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::proposal
    #
    # Description: Build the projected entry for a reserved assignment.
    # Syntax: my proposal ledger owner
    # Arguments: ledger - Entries. owner - Idle or unloaded managed slot.
    # Returns: Copied projected entry.
    # Errors: None expected for configured idle slots.
    # Side effects: None.
    method proposal {ledger owner context} {
        if {[dict exists $ledger $owner]} {
            set entry [dict get $ledger $owner]
        } else {
            set entry [dict create generation {} object {} idleAt {} acquisition 1 unload {}]
        }
        dict set entry work 1
        dict set entry workContext $context
        return $entry
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::totals
    #
    # Description: Sum exclusive charges and each justified mapped group once.
    # Syntax: my totals ledger
    # Arguments: ledger - Current or hypothetical entries keyed by owner.
    # Returns: Accounting categories in bytes, threads and object counts.
    # Errors: None expected for validated profiles.
    # Side effects: None.
    method totals {ledger} {
        set sums [dict create mappedBytes 0 readBytes 0 privateBytes 0 contextBytes 0 kvBytes 0 deviceBytes 0 \
            scratchBytes 0 acquireBytes 0 threads 0 residents 0 acquisitions 0 replicas 0 \
            marginBytes [dict get $limits marginBytes]]
        set mappings {}
        set identities {}
        dict for {owner entry} $ledger {
            set profile [dict get $profiles $owner]
            set identity [dict get $profile identity]
            lassign $identity profileName digest size options
            if {[dict exists $identities $identity]} {
                dict incr sums replicas
            }
            dict set identities $identity 1
            set group [dict get $profile mapping]
            if {![dict get $options load_mode]} {
                dict incr sums readBytes $size
            } elseif {$group eq {} || ![dict exists $mappings [list $identity $group]]} {
                dict incr sums mappedBytes $size
                dict set mappings [list $identity $group] 1
            }
            dict incr sums residents
            dict incr sums privateBytes [dict get $profile privateBytes]
            dict incr sums deviceBytes [dict get $profile deviceBytes]
            if {[dict get $entry acquisition]} {
                dict incr sums acquisitions
                dict incr sums acquireBytes [dict get $profile acquireBytes]
            }
            if {[dict get $entry work] ne {}} {
                if {[dict exists $profile textContextCosts] && [dict exists $entry workContext]} {
                    lassign [dict get $profile textContextCosts] capacity perToken kvFloor contextFloor
                    set context [dict get $entry workContext]
                    if {$context && $context <= $capacity} {
                        dict set profile kvBytes [expr {max($kvFloor, $perToken * $context)}]
                        dict set profile contextBytes \
                            [expr {max($contextFloor, 16777216 + 4096 * ($context - 512))}]
                    }
                }
                foreach key {contextBytes kvBytes scratchBytes threads} {
                    dict incr sums $key [dict get $profile $key]
                }
            }
        }
        dict set sums memoryBytes 0
        foreach key {mappedBytes readBytes privateBytes contextBytes kvBytes scratchBytes
                acquireBytes marginBytes} {
            dict incr sums memoryBytes [dict get $sums $key]
        }
        return $sums
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::fits
    #
    # Description: Compare the projected ledger against estimated resource quotas.
    # Syntax: my fits ledger
    # Arguments: ledger - Projected entries.
    # Returns: Boolean.
    # Errors: None expected.
    # Side effects: None.
    method fits {ledger} {
        set sums [my totals $ledger]
        foreach key {memoryBytes deviceBytes threads residents acquisitions} {
            if {[dict get $sums $key] > [dict get $limits $key]} {
                return 0
            }
        }
        return 1
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::impossible
    #
    # Description: Test whether a cold request fits even with all charges removed.
    # Syntax: policy impossible owner
    # Arguments: owner - Managed slot.
    # Returns: Boolean.
    # Errors: None expected.
    # Side effects: None.
    method impossible {owner {context 0}} {
        return [expr {![my fits [dict create $owner [my proposal {} $owner $context]]]}]
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::pressured
    #
    # Description: Apply observed PSS and private-memory gates independently of estimates.
    # Syntax: policy pressured
    # Arguments: None.
    # Returns: Boolean. A configured gate waits for its first sample.
    # Errors: None expected.
    # Side effects: None.
    method pressured {} {
        foreach {limitKey sampleKey} {pssBytes pssBytes observedPrivateBytes privateBytes} {
            set limit [dict get $limits $limitKey]
            if {$limit ne "unlimited" && (![dict exists $observed $sampleKey] ||
                    [dict get $observed $sampleKey] > $limit)} {
                return 1
            }
        }
        return 0
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::victims
    #
    # Description: Order eligible residents by release time and then by owner name.
    # Syntax: my victims stamp ttlOnly except
    # Arguments: stamp - Monotonic ms. ttlOnly - Select expired entries. except - Kept owner.
    # Returns: Owner names in stable LRU order.
    # Errors: None expected.
    # Side effects: None.
    method victims {stamp ttlOnly except} {
        set eligible {}
        foreach owner [lsort -ascii [dict keys $entries]] {
            set entry [dict get $entries $owner]
            set idleAt [dict get $entry idleAt]
            if {$uncertain || $owner eq $except || $idleAt eq {} ||
                    [dict get $entry work] ne {} || [dict get $entry unload] ne {} ||
                    [dict get $entry acquisition]} {
                continue
            }
            set ttl [dict get $profiles $owner ttl]
            if {[dict exists $entries $owner ttl]} {
                set ttl [dict get $entries $owner ttl]
            }
            if {!$ttlOnly || ($ttl ne "forever" && $stamp >= $idleAt + $ttl)} {
                lappend eligible [list $idleAt $owner]
            }
        }
        set result {}
        foreach item [lsort -integer -index 0 $eligible] {
            lappend result [lindex $item 1]
        }
        return $result
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::expired
    #
    # Description: Select idle owners whose TTL has elapsed, including the boundary.
    # Syntax: policy expired stamp
    # Arguments: stamp - Monotonic milliseconds.
    # Returns: Ordered owner names.
    # Errors: None expected.
    # Side effects: None.
    method expired {stamp} {
        return [my victims $stamp 1 {}]
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::plan
    #
    # Description: Admit when affordable or find a sufficient idle LRU prefix.
    # Syntax: policy plan owner
    # Arguments: owner - Available owner for the head of the FIFO or a direct arrival.
    # Returns: Verdict ready, budget or pressure, followed by optional victim names.
    # Errors: None expected.
    # Side effects: None.
    method plan {owner {context 0}} {
        if {[my pressured]} {
            return {pressure}
        }
        set projected $entries
        dict set projected $owner [my proposal $entries $owner $context]
        if {[my fits $projected]} {
            return {ready}
        }
        # --- Account for releases already requested before selecting more victims
        dict for {name entry} $entries {
            if {[dict get $entry unload] ne {}} {
                dict unset projected $name
            }
        }
        if {[my fits $projected]} {
            return {budget}
        }
        set victims {}
        foreach name [my victims 0 0 $owner] {
            lappend victims $name
            dict unset projected $name
            if {[my fits $projected]} {
                return [list budget {*}$victims]
            }
        }
        return {budget}
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::reject
    #
    # Description: Count a resource-related admission rejection.
    # Syntax: policy reject reason
    # Arguments: reason - budget or pressure.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Updates the corresponding lifetime counter.
    method reject {reason} {
        dict incr counters ${reason}Rejected
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::reserve
    #
    # Description: Charge a full work allocation before assignment.
    # Syntax: policy reserve owner token
    # Arguments: owner - Selected owner. token - Owner, generation, epoch and job.
    # Returns: Unspecified.
    # Errors: None expected after a ready plan on the same supervisor turn.
    # Side effects: Updates current and peak accounting.
    method reserve {owner token {context 0}} {
        set entry [my proposal $entries $owner $context]
        set generation [dict get $token generation]
        if {[dict get $entry generation] ni [list {} $generation]} {
            throw {EXECUTION RESIDENT UNSAFE} "charged owner generation changed"
        }
        dict set entry generation $generation
        dict set entry work $token
        dict set entries $owner $entry
        dict for {key amount} [my totals $entries] {
            if {$amount > [dict get $peaks $key]} {
                dict set peaks $key $amount
            }
        }
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::matches
    #
    # Description: Match copied metadata to the configured owner and current generation.
    # Syntax: my matches owner generation snapshot
    # Arguments: owner, generation - Slot stamp. snapshot - Adapter metadata.
    # Returns: Boolean, including for malformed or stale metadata.
    # Errors: None expected.
    # Side effects: None.
    method matches {owner generation snapshot} {
        expr {![catch {
            expr {[dict get $snapshot owner] eq $owner &&
                [dict get $snapshot generation] eq $generation &&
                [dict get $snapshot identity] eq [dict get $profiles $owner identity]}
        } matches] && $matches}
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::active
    #
    # Description: Confirm availability of a cold model from its exact current lease.
    # Syntax: policy active owner snapshot
    # Arguments: owner - Assigned slot. snapshot - Owner status after a poll.
    # Returns: Unspecified. Stale snapshots have no effect.
    # Errors: Malformed matching adapter metadata may propagate.
    # Side effects: Returns the acquisition peak reserve once availability is proven.
    method active {owner snapshot} {
        set entry [dict get $entries $owner]
        if {[dict get $entry acquisition] &&
                [my matches $owner [dict get $entry generation] $snapshot] &&
                [dict get $snapshot state] eq "active" &&
                [dict get $snapshot lease] eq [dict get $entry work] &&
                [dict get $snapshot object] ne {}} {
            dict set entries $owner acquisition 0
            dict set entries $owner object [dict get $snapshot object]
            dict incr counters loads
        }
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::release
    #
    # Description: Return work charges after acknowledged cleanup or local cancellation.
    # Syntax: policy release owner stamp dispatched snapshot ?ttl?
    # Arguments: owner - Assigned slot. stamp - Supervisor milliseconds.
    #    dispatched - Whether the work reached the adapter. snapshot - Settled owner status.
    #    ttl - Empty to preserve the effective TTL, or the validated new lifetime.
    # Returns: Unspecified.
    # Errors: EXECUTION RESIDENT UNSAFE when the job and resource proof disagree.
    # Side effects: Renews lifetime only on an exact lease, or rolls back a cold reservation.
    method release {owner stamp dispatched snapshot {ttl {}}} {
        set entry [dict get $entries $owner]
        if {!$dispatched} {
            if {[dict get $entry work] eq {}} {
                return
            }
            if {[dict get $entry object] eq {}} {
                dict unset entries $owner
            } else {
                dict set entries $owner work {}
            }
            return
        }
        if {![my matches $owner [dict get $entry generation] $snapshot] ||
                [dict get $snapshot state] ni {idle unloaded} ||
                [dict get $snapshot lease] ne {} ||
                [dict get $snapshot contextCreates] != [dict get $snapshot contextFrees]} {
            throw {EXECUTION RESIDENT UNSAFE} "resident job settlement was not confirmed"
        }
        set object [dict get $snapshot object]
        set previous [dict get $entry object]
        set leaseReturned [expr {[dict get $snapshot lastLease] eq [dict get $entry work]}]
        if {[dict get $snapshot state] eq "unloaded" && $previous eq {} && $object eq {} &&
                [dict get $snapshot modelCreates] == [dict get $snapshot modelFrees]} {
            dict unset entries $owner
            return
        }
        if {[dict get $snapshot state] ne "idle" || $object eq {} ||
                [dict get $snapshot modelCreates] != $object ||
                [dict get $snapshot modelFrees] + 1 != $object ||
                ($previous eq {} && !$leaseReturned) || ($previous ne {} && $object ne $previous)} {
            throw {EXECUTION RESIDENT UNSAFE} "resident object changed without proof"
        }
        if {$leaseReturned} {
            if {[dict get $entry acquisition]} {
                dict incr counters loads
            } elseif {[dict get $entry idleAt] ne {}} {
                dict incr counters reuses
            }
            dict set entries $owner idleAt $stamp
            if {$ttl ne {}} {
                dict set entries $owner ttl $ttl
            }
        }
        dict set entries $owner acquisition 0
        dict set entries $owner object $object
        dict set entries $owner work {}
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::beginUnload
    #
    # Description: Stamp a pending unload while retaining all weight charges.
    # Syntax: policy beginUnload owner epoch cause stamp deadline
    # Arguments: owner - Idle slot. epoch - Supervisor identity. cause - Eviction reason.
    #    stamp, deadline - Monotonic milliseconds, with zero deadline using the policy timeout.
    # Returns: Unique unload token, or empty for an already unloaded owner.
    # Errors: EXECUTION OWNER BUSY for an ineligible entry.
    # Side effects: Reserves the owner for one maintenance operation.
    method beginUnload {owner epoch cause stamp deadline} {
        if {![dict exists $entries $owner]} {
            return {}
        }
        set entry [dict get $entries $owner]
        if {$uncertain || [dict get $entry work] ne {} || [dict get $entry unload] ne {} ||
                [dict get $entry idleAt] eq {}} {
            throw {EXECUTION OWNER BUSY} "resident is not eligible for unload"
        }
        set token [dict create epoch $epoch owner $owner generation [dict get $entry generation] \
            object [dict get $entry object] serial [incr unloadSerial]]
        if {!$deadline} {
            set deadline [expr {$stamp + $unloadMilliseconds}]
        }
        dict set entries $owner unload [dict create token $token deadline $deadline cause $cause]
        return $token
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::reconcile
    #
    # Description: Accept only a matching unload receipt with proven resource cleanup.
    # Syntax: policy reconcile owner receipt
    # Arguments: owner - Pending slot. receipt - Copied adapter proof.
    # Returns: Boolean. Stale and duplicate receipts are ignored.
    # Errors: EXECUTION RESIDENT UNSAFE for incompatible current proof.
    # Side effects: Returns all charges for the confirmed model.
    method reconcile {owner receipt} {
        if {![dict exists $entries $owner] || [dict get $entries $owner unload] eq {} ||
                $receipt in {{} 0}} {
            return 0
        }
        set pending [dict get $entries $owner unload]
        if {[dict get $receipt token] ne [dict get $pending token]} {
            return 0
        }
        set snapshot [dict get $receipt snapshot]
        if {![my matches $owner [dict get $entries $owner generation] $snapshot] ||
                [dict get $snapshot state] ne "unloaded" ||
                [dict get $snapshot lease] ne {} || [dict get $snapshot object] ne {} ||
                [dict get $snapshot modelCreates] != [dict get $pending token object] ||
                [dict get $snapshot modelCreates] != [dict get $snapshot modelFrees] ||
                [dict get $snapshot contextCreates] != [dict get $snapshot contextFrees]} {
            throw {EXECUTION RESIDENT UNSAFE} "resident unload receipt is incompatible"
        }
        dict unset entries $owner
        dict incr counters [dict get $pending cause]Evictions
        return 1
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::unloadDeadline
    #
    # Description: Read the pending unload deadline.
    # Syntax: policy unloadDeadline owner
    # Arguments: owner - Slot awaiting unload proof.
    # Returns: Absolute milliseconds.
    # Errors: Tcl dict error if no unload is pending.
    # Side effects: None.
    method unloadDeadline {owner} {
        return [dict get $entries $owner unload deadline]
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::charged
    #
    # Description: Test if an owner still has ledger charges.
    # Syntax: policy charged owner
    # Arguments: owner - Slot name.
    # Returns: Boolean.
    # Errors: None expected.
    # Side effects: None.
    method charged {owner} {
        return [dict exists $entries $owner]
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::retain
    #
    # Description: Mark charges retained during instance escalation.
    # Syntax: policy retain
    # Arguments: None.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Records uncertainty for all remaining open entries.
    method retain {} {
        set uncertain 1
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::closed
    #
    # Description: Clear resident charges after proven adapter shutdown.
    # Syntax: policy closed
    # Arguments: None.
    # Returns: Unspecified.
    # Errors: None expected.
    # Side effects: Clears current weight charges and keeps lifetime statistics.
    method closed {} {
        set entries {}
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::observe
    #
    # Description: Store independent memory telemetry from the trusted caller.
    # Syntax: policy observe sample stamp
    # Arguments: sample - RSS, PSS and private bytes. stamp - Monotonic ms.
    # Returns: Copied sample with observation time.
    # Errors: EXECUTION RESOURCE for invalid readings.
    # Side effects: Replaces the current observation used for future admission.
    method observe {sample stamp} {
        if {[catch {dict size $sample} count] || $count != 3} {
            throw {EXECUTION RESOURCE} "expected RSS, PSS and private bytes"
        }
        foreach key {rssBytes pssBytes privateBytes} {
            if {![dict exists $sample $key] ||
                    ![::tclllama::execution::uint [dict get $sample $key]]} {
                throw {EXECUTION RESOURCE} "invalid observed memory sample"
            }
        }
        set observed [dict merge $sample [dict create at $stamp]]
        return $observed
    }

    ##########
    # ::tclllama::execution::ResidentPolicy::snapshot
    #
    # Description: Export ledger values and lifetime metadata without side effects.
    # Syntax: policy snapshot stamp
    # Arguments: stamp - Monotonic ms used to compute idle age.
    # Returns: Copied accounting, estimates, observations, counters and owner entries.
    # Errors: None expected.
    # Side effects: None.
    method snapshot {stamp} {
        set details {}
        dict for {owner entry} $entries {
            set idleAt [dict get $entry idleAt]
            set ttl [dict get $profiles $owner ttl]
            if {[dict exists $entry ttl]} {
                set ttl [dict get $entry ttl]
            }
            set age {}
            set expiresAt {}
            if {$uncertain} {
                set state uncertain
            } elseif {[dict get $entry unload] ne {}} {
                set state unloading
            } elseif {[dict get $entry work] ne {}} {
                set state reserved
            } else {
                set state idle
                set age [expr {$stamp - $idleAt}]
                if {$ttl ne "forever"} {
                    set expiresAt [expr {$idleAt + $ttl}]
                }
            }
            dict set details $owner [dict merge $entry \
                [dict create state $state idleAgeMilliseconds $age expiresAt $expiresAt]]
        }
        set estimates {}
        dict for {owner profile} $profiles {
            dict set estimates $owner [dict remove $profile mapping]
            dict set estimates $owner shareMapped [expr {[dict get $profile mapping] ne {}}]
        }
        return [dict create limits $limits ttl $defaultTtl waitMilliseconds $waitMilliseconds \
            unloadMilliseconds $unloadMilliseconds estimates $estimates charges [my totals $entries] \
            peaks $peaks observed $observed pressure [my pressured] counters $counters \
            uncertain $uncertain residents $details]
    }

    unexport validTtl normalizeProfile proposal totals fits victims matches
}
