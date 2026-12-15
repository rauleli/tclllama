# ========================================================================
# catalog_mutations.tcl
# Project: Tcl-Llama
# Module: Local catalog copy, deletion and recovery
# License: MIT (repository LICENSE).
# Description: Mutate named manifests under the shared store writer lock and
#    collect only verified blobs whose complete reference set is known.
# Public API: ::tclllama::catalog::copyModel, deleteModel, referenceCounts, recover, collectDeferred.
# Dependencies: Tcl 8.6, rl_json 0.15.7 or compatible 0.x, registry_transaction.tcl,
#    and the catalog's storage and hashing helpers.
# Files: The configured store's manifests, blobs and reserved transaction state.
# Lifecycle: Every writer owns a transient lock channel in its Tcl interpreter.
# Restrictions: Cooperating writers, trusted filesystem and flat manifests.
#    Explicit protected digests must cover active external consumers when collecting.
# ========================================================================

##########
##########
## Namespace: ::tclllama::catalog
## Description: Mutation group for the catalog defined in model_catalog.tcl.
## Public API: copyModel, deleteModel, referenceCounts, recover, collectDeferred.
## Internal groups: Strict manifest validation, reference scan and recovery.
## State: None beyond caller values and the shared on-disk journal.
## Dependencies: Catalog readers, rl_json, registry transaction and hashing helpers.
## Lifecycle: Loaded with the catalog and owns channels only during each operation.
## Restrictions: The shared writer lock is required for each filesystem change.
namespace eval ::tclllama::catalog {
    namespace export copyModel deleteModel referenceCounts recover collectDeferred
}

# ---------- Strict manifest validation ----------

##########
# ::tclllama::catalog::rejectDuplicateKeys
#
# Description: Check decoded key uniqueness in each JSON object.
# Syntax: ::tclllama::catalog::rejectDuplicateKeys json
# Arguments: json - UTF-8 decoded text already accepted by strict JSON validation.
# Returns: Empty string.
# Errors: TCLLLAMA CATALOG DUPLICATE_KEY for a repeated decoded key.
# Side effects: None.
# Dependencies: rl_json for decoding quoted keys, including Unicode escapes.
# Processing flow:
#    P1. Walk structural tokens in the validated document.
#    P2. Compare decoded keys within each containing object.
proc ::tclllama::catalog::rejectDuplicateKeys {json} {
    # --- P1. Walk structural tokens in the validated document
    set depth 0
    set frames {}
    set offset 0
    set pattern {"(?:[^"\\]|\\.)*"|[{}\[\]:]}
    while {[regexp -indices -start $offset -- $pattern $json range]} {
        lassign $range first last
        set offset [expr {$last + 1}]
        scan [string index $json $first] %c token
        switch -exact -- $token {
            123 {
                incr depth
                dict set frames $depth {}
            }
            91 {
                incr depth
            }
            125 {
                dict unset frames $depth
                incr depth -1
            }
            93 {
                incr depth -1
            }
            34 {
                set quoted [string range $json $first $last]
            }
            58 {
                # --- P2. Compare decoded keys only within their containing object
                set key [::rl_json::json get $quoted]
                if {[dict exists $frames $depth $key]} {
                    throw {TCLLLAMA CATALOG DUPLICATE_KEY} "duplicate decoded manifest key"
                }
                dict set frames $depth $key 1
            }
        }
    }
    return {}
}

##########
# ::tclllama::catalog::strictManifest
#
# Description: Read only flat manifests with a complete, unambiguous reference set.
# Syntax: ::tclllama::catalog::strictManifest store bytes
# Arguments: store - Store configuration. bytes - Manifest byte array.
# Returns: Decoded manifest dictionary with its ordered descriptors.
# Errors: TCLLLAMA CATALOG DUPLICATE_KEY, FORMAT or UNSUPPORTED, or decoder errors.
# Side effects: None.
# Processing flow:
#    P1. Validate syntax and decoded key uniqueness.
#    P2. Require recognized fields, roles and consistent descriptor sizes.
proc ::tclllama::catalog::strictManifest {store bytes} {
    # --- P1. Validate syntax and uniqueness before constructing Tcl dictionaries
    set json [utf8 $bytes]
    if {![::rl_json::json valid -extensions {} $json]} {
        throw {TCLLLAMA CATALOG FORMAT} "invalid manifest JSON"
    }
    rejectDuplicateKeys $json
    set decoded [decodeManifest $store $bytes]

    # --- P2. Accept only envelopes and descriptors whose reference fields are understood
    foreach key [::rl_json::json keys $json] {
        if {$key ni {schemaVersion mediaType config layers runner format recipe}} {
            throw {TCLLLAMA CATALOG UNSUPPORTED} "unrecognized manifest member"
        }
    }
    set seen {}
    foreach component [dict get $decoded descriptors] {
        set position [dict get $component position]
        if {[dict get $component role] eq {unknown}} {
            throw {TCLLLAMA CATALOG UNSUPPORTED} "unrecognized manifest component role"
        }
        if {$position eq {config}} {
            set descriptor [::rl_json::json extract $json config]
        } else {
            set descriptor [::rl_json::json extract $json layers $position]
        }
        foreach key [::rl_json::json keys $descriptor] {
            if {$key ni {mediaType digest size from name}} {
                throw {TCLLLAMA CATALOG UNSUPPORTED} "unrecognized descriptor member"
            }
        }
        set digest [dict get $component digest]
        set size [dict get $component size]
        if {[dict exists $seen $digest] && [dict get $seen $digest] != $size} {
            throw {TCLLLAMA CATALOG FORMAT} "inconsistent sizes for one blob digest"
        }
        dict set seen $digest $size
    }
    return $decoded
}

##########
# ::tclllama::catalog::strictTree
#
# Description: Enumerate every entry in the configured manifest tree.
# Syntax: ::tclllama::catalog::strictTree directory depth parts excluded budgetName
# Arguments: directory - Absolute path. depth - Remaining levels. parts - Relative components so far.
#    excluded - Exact journal tombstone path to omit, or empty.
#    budgetName - Caller variable with remaining entries, or -1 for unlimited.
# Returns: List of relative manifest path lists.
# Errors: TCLLLAMA CATALOG LIMIT, PATH or filesystem errors.
# Side effects: Performs lstat and directory enumeration.
proc ::tclllama::catalog::strictTree {directory depth parts excluded budgetName} {
    upvar 1 $budgetName remaining
    if {![file readable $directory] || ![file executable $directory]} {
        throw {TCLLLAMA CATALOG PATH} "cannot enumerate manifest directory: $directory"
    }
    set entries {}
    foreach leaf [glob -nocomplain -tails -directory $directory -- * .*] {
        if {$leaf in {. ..}} {
            continue
        }
        if {$remaining == 0} {
            throw {TCLLLAMA CATALOG LIMIT} "mutation entry quota exceeded"
        }
        if {$remaining > 0} {
            incr remaining -1
        }
        set path "$directory/$leaf"
        if {$path eq $excluded} {
            continue
        }
        set next [linsert $parts end $leaf]
        if {$depth == 1} {
            pathStat $path file
            lappend entries $next
        } else {
            pathStat $path directory
            lappend entries {*}[strictTree $path [expr {$depth - 1}] $next $excluded remaining]
        }
    }
    return $entries
}

##########
# ::tclllama::catalog::targetForParts
#
# Description: Validate journal or scan path parts against the configured layout.
# Syntax: ::tclllama::catalog::targetForParts store parts
# Arguments: store - Store configuration. parts - Relative name components.
# Returns: Normalized identity whose manifest path uses exactly the supplied parts.
# Errors: TCLLLAMA CATALOG PATH or REFERENCE for a wrong or ambiguous path.
# Side effects: None.
proc ::tclllama::catalog::targetForParts {store parts} {
    set depth [expr {[dict get $store layout] eq {registry} ? 3 : 4}]
    if {[llength $parts] != $depth} {
        throw {TCLLLAMA CATALOG PATH} "manifest path has the wrong depth for this layout"
    }
    set reference "[join [lrange $parts 0 end-1] /]:[lindex $parts end]"
    set identity [normalize $reference]
    set root [dict get $store root]
    if {[dict get $identity canonical] eq {} || [dict get $identity manifestDigest] ne {} ||
        [::tclllamaStoreTxn::relativeTarget $root [manifestPath $store $identity]] ne $parts} {
        throw {TCLLLAMA CATALOG PATH} "unrecognized manifest path"
    }
    return $identity
}

##########
# ::tclllama::catalog::strictIdentities
#
# Description: Enumerate complete named identities or fail closed.
# Syntax: ::tclllama::catalog::strictIdentities store excluded
# Arguments: store - Store configuration. excluded - Exact owned tombstone path or empty.
# Returns: List of normalized identities.
# Errors: TCLLLAMA CATALOG LIMIT, UNSUPPORTED for an alternate manifest tree, or path errors.
# Side effects: Reads directory entries only.
proc ::tclllama::catalog::strictIdentities {store excluded} {
    set root [dict get $store root]
    if {[pathStat [file join $root manifests-v2] directory] ne {}} {
        throw {TCLLLAMA CATALOG UNSUPPORTED} "manifests-v2 may contain additional references"
    }
    set directory [file join $root manifests]
    if {[pathStat $directory directory] eq {}} {
        return {}
    }
    set depth [expr {[dict get $store layout] eq {registry} ? 3 : 4}]
    set identities {}
    set entryBudget -1
    if {[dict exists $store limits]} {
        set entryBudget [dict get $store limits entries]
    }
    set paths [strictTree $directory $depth {} $excluded entryBudget]
    if {[dict exists $store limits] && [llength $paths] > [dict get $store limits rows]} {
        throw {TCLLLAMA CATALOG LIMIT} "mutation manifest count exceeded"
    }
    foreach parts $paths {
        lappend identities [targetForParts $store $parts]
    }
    return $identities
}

##########
# ::tclllama::catalog::scanReferences
#
# Description: Count references once per distinct digest and named manifest.
# Syntax: ::tclllama::catalog::scanReferences store provider excluded
# Arguments: store - Store configuration. provider - SHA-256 flag.
#    excluded - Exact owned tombstone path or empty.
# Returns: Dictionary keyed by digest, with count, names and size.
# Errors: Propagates ambiguity, parsing, format and filesystem errors.
# Side effects: Reads manifests without hashing their weight blobs.
proc ::tclllama::catalog::scanReferences {store provider excluded} {
    set result {}
    foreach identity [strictIdentities $store $excluded] {
        set snapshot [manifestSnapshot $store $identity $provider]
        set manifest [strictManifest $store [dict get $snapshot bytes]]
        set name [dict get $identity canonical]
        foreach component [dict get $manifest descriptors] {
            set digest [dict get $component digest]
            set size [dict get $component size]
            if {[dict exists $result $digest]} {
                set entry [dict get $result $digest]
                if {[dict get $entry size] != $size} {
                    throw {TCLLLAMA CATALOG FORMAT} "references disagree on blob size"
                }
                if {$name ni [dict get $entry names]} {
                    dict lappend entry names $name
                    dict set result $digest $entry
                }
            } else {
                dict set result $digest [dict create size $size names [list $name]]
            }
        }
    }
    dict for {digest entry} $result {
        set names [lsort -ascii [dict get $entry names]]
        dict set result $digest names $names
        dict set result $digest count [llength $names]
    }
    return $result
}

##########
# ::tclllama::catalog::sourceSnapshot
#
# Description: Resolve and verify the source identity under the writer lock.
# Syntax: ::tclllama::catalog::sourceSnapshot store reference provider
# Arguments: store - Store configuration. reference - Name, alias or manifest digest. provider - SHA flag.
# Returns: Resolved manifest snapshot, including raw bytes and digest.
# Errors: TCLLLAMA CATALOG NOT_FOUND, AMBIGUOUS or DIGEST, or a path error.
# Side effects: Reads named manifest files.
proc ::tclllama::catalog::sourceSnapshot {store reference provider} {
    set selection [resolve $store [normalize $reference]]
    set identity [dict get $selection identity]
    set pin [dict get $identity manifestDigest]
    if {[dict get $identity canonical] ne {}} {
        set snapshot [manifestSnapshot $store $identity $provider]
        if {$pin ne {} && [dict get $snapshot digest] ne $pin} {
            throw {TCLLLAMA CATALOG DIGEST} "named manifest does not match its digest pin"
        }
        return $snapshot
    }
    set match {}
    foreach candidate [strictIdentities $store {}] {
        set snapshot [manifestSnapshot $store $candidate $provider]
        if {[dict get $snapshot digest] eq $pin} {
            if {$match ne {}} {
                throw {TCLLLAMA CATALOG AMBIGUOUS} "multiple named manifests match the digest"
            }
            set match $snapshot
        }
    }
    if {$match eq {}} {
        throw {TCLLLAMA CATALOG NOT_FOUND} "no named manifest for $pin"
    }
    return $match
}

##########
# ::tclllama::catalog::protectedList
#
# Description: Validate and deduplicate an explicit set of active blob digests.
# Syntax: ::tclllama::catalog::protectedList digests
# Arguments: digests - Tcl list of canonical sha256 digests.
# Returns: Sorted digest list.
# Errors: TCLLLAMA CATALOG PROTECTION for invalid values.
# Side effects: None.
proc ::tclllama::catalog::protectedList {digests} {
    if {[catch {llength $digests}]} {
        throw {TCLLLAMA CATALOG PROTECTION} "protected digests must be a Tcl list"
    }
    foreach digest $digests {
        if {![regexp {^sha256:[0-9a-f]{64}$} $digest]} {
            throw {TCLLLAMA CATALOG PROTECTION} "invalid protected blob digest"
        }
    }
    return [lsort -unique -ascii $digests]
}


# ---------- Public operations and recovery ----------

##########
# ::tclllama::catalog::checkMutationHashBudget
#
# Description: Bound the maximum bytes a mutation may hash before touching blob contents.
# Syntax: checkMutationHashBudget store components
# Arguments: store - Catalog store. components - Candidate descriptors.
# Returns: Empty string.
# Errors: TCLLLAMA CATALOG LIMIT if the unique candidate sizes exceed the policy.
# Side effects: None.
proc ::tclllama::catalog::checkMutationHashBudget {store components} {
    if {![dict exists $store limits hashBytes]} {
        return
    }
    set remaining [dict get $store limits hashBytes]
    set seen {}
    foreach component $components {
        set digest [dict get $component digest]
        if {![dict exists $seen $digest]} {
            dict set seen $digest 1
            incr remaining -[dict get $component size]
            if {$remaining < 0} {
                throw {TCLLLAMA CATALOG LIMIT} "mutation blob verification quota exceeded"
            }
        }
    }
}

##########
# ::tclllama::catalog::verifyManifestBlobs
#
# Description: Verify the size and digest of all referenced blobs before publication.
# Syntax: ::tclllama::catalog::verifyManifestBlobs manifest provider requireWeights ?checkpointCmd?
# Arguments: manifest - Strict decoded manifest. provider - SHA-256 flag.
#    requireWeights - Boolean requiring a recognized weight descriptor.
#    checkpointCmd - Optional trusted prefix checked before each descriptor.
# Returns: Empty string.
# Errors: TCLLLAMA CATALOG INTEGRITY when a blob or required weight is invalid.
#    Checkpoint errors propagate.
# Side effects: Reads referenced blob bytes with a call-local digest cache.
proc ::tclllama::catalog::verifyManifestBlobs {manifest provider requireWeights {checkpointCmd {}}} {
    set cache {}
    set weights 0
    foreach component [dict get $manifest descriptors] {
        if {$checkpointCmd ne {}} {
            {*}$checkpointCmd
        }
        set checked [checkBlob $component digest $provider cache]
        if {[dict get $checked verification] ne {digest}} {
            throw {TCLLLAMA CATALOG INTEGRITY} "cannot publish an unverified blob"
        }
        if {[dict get $checked role] eq {weights}} {
            set weights 1
        }
    }
    if {$requireWeights && !$weights} {
        throw {TCLLLAMA CATALOG INTEGRITY} "cannot publish a manifest without weights"
    }
    return {}
}

##########
# ::tclllama::catalog::checkStagedBlob
#
# Description: Verify a closed blob stage using a descriptor with an expected size and digest.
# Syntax: ::tclllama::catalog::checkStagedBlob component stage provider
# Arguments: component - Resolved descriptor. stage - Stage path. provider - SHA selector.
# Returns: Verification status in the catalog checkBlob vocabulary.
# Errors: For valid arguments, checkBlob reports filesystem and digest failures as statuses.
# Side effects: Reads staged bytes in bounded memory.
# Preconditions: Caller owns the writer lock and has closed the stage's writer.
proc ::tclllama::catalog::checkStagedBlob {component stage provider} {
    set cache {}
    set checked [checkBlob         [dict replace $component path $stage] digest $provider cache]
    return [dict get $checked verification]
}

##########
# ::tclllama::catalog::copyModel
#
# Description: Publish a new named snapshot with shared verified blobs.
# Syntax: ::tclllama::catalog::copyModel store source destination ?controlCmd?
# Arguments: store - Store configuration. source - Name, alias or digest.
#    destination - New mutable name. controlCmd - Optional trusted transaction phase callback.
# Returns: Dictionary with status published, path and digest.
# Errors: TCLLLAMA CATALOG COLLISION, REFERENCE, INTEGRITY, LIMIT, BUSY, PENDING,
#    or storage and callback errors.
# Side effects: Holds the writer lock. Publishes exact bytes and reuses every referenced blob.
# Processing flow:
#    P1. Resolve the source and check destination availability under lock.
#    P2. Verify the strict manifest and every referenced blob.
#    P3. Stage and commit the exact source bytes.
# Example: ::tclllama::catalog::copyModel $store team/model:stable team/model:backup
proc ::tclllama::catalog::copyModel {store source destination {controlCmd {}}} {
    # --- P1. Resolve source and destination under the shared lock
    set targetId [normalize $destination]
    set canonical [dict get $targetId canonical]
    if {$canonical eq {} || [dict get $targetId manifestDigest] ne {}} {
        throw {TCLLLAMA CATALOG REFERENCE} "copy destination must be a mutable named reference"
    }
    set target [manifestPath $store $targetId]
    set root [dict get $store root]
    set lock [::tclllamaStoreTxn::acquire $root 0 0]
    try {
        if {[dict exists $store aliases $canonical] || [pathStat $target file] ne {}} {
            throw {TCLLLAMA CATALOG COLLISION} "copy destination already exists"
        }
        set provider [::tclllamaRegistryHash::provider]
        set sourceFile [sourceSnapshot $store $source $provider]
        set bytes [dict get $sourceFile bytes]
        set manifest [strictManifest $store $bytes]

        # --- P2. Verify all descriptors before intent or publication
        checkMutationHashBudget $store [dict get $manifest descriptors]
        verifyManifestBlobs $manifest $provider 1

        # --- P3. Stage and commit the exact source bytes
        set published [::tclllamaStoreTxn::publish $root $target $bytes $provider 0 \
            [dict get $manifest descriptors] $controlCmd]
        return [dict merge [dict create status published] $published]
    } finally {
        close $lock
    }
}

##########
# ::tclllama::catalog::referenceCounts
#
# Description: Read a complete reference snapshot under the shared writer lock.
# Syntax: ::tclllama::catalog::referenceCounts store
# Arguments: store - Store configuration.
# Returns: Dictionary keyed by digest with count, names and size in bytes.
# Errors: TCLLLAMA CATALOG BUSY, PENDING or errors that prevent proving completeness.
# Side effects: May create lock bookkeeping in an existing store. Does not read blob payloads.
proc ::tclllama::catalog::referenceCounts {store} {
    set root [dict get $store root]
    if {[pathStat $root directory] eq {}} {
        return {}
    }
    set lock [::tclllamaStoreTxn::acquire $root 0 0]
    try {
        return [scanReferences $store [::tclllamaRegistryHash::provider] {}]
    } finally {
        close $lock
    }
}

##########
# ::tclllama::catalog::collectDeleted
#
# Description: Collect eligible components of the deleted manifest.
# Syntax: ::tclllama::catalog::collectDeleted store tombstone manifest provider protected
# Arguments: store - Store configuration. tombstone - Exact owned path excluded from the scan.
#    manifest - Decoded strict manifest. provider - SHA flag. protected - Digest list.
# Returns: Dictionary with cleanup, removed and retained, plus a diagnostic if blocked.
# Errors: Unexpected blob deletion and injected errors propagate with the journal in place.
# Side effects: Scans all other manifests and unlinks only verified, unreferenced candidate blobs.
# Preconditions: Caller owns the shared store lock and has authenticated the tombstone.
# Processing flow:
#    P1. Establish the complete reference set.
#    P2. Verify and unlink only eligible candidates.
proc ::tclllama::catalog::collectDeleted {store tombstone manifest provider protected} {
    # --- P1. Establish the complete reference set before touching any blob
    ::tclllamaStoreTxn::checkpoint before_collect
    if {[catch {scanReferences $store $provider $tombstone} references options]} {
        set diagnostic [dict create code [dict get $options -errorcode] message $references]
        return [dict create cleanup blocked removed {} retained {} diagnostic $diagnostic]
    }

    # --- P2. Check ownership, reference count and contents of each candidate
    set candidates {}
    set unreferenced {}
    foreach component [dict get $manifest descriptors] {
        set digest [dict get $component digest]
        dict set candidates $digest $component
        if {![dict exists $references $digest] && $digest ni $protected} {
            lappend unreferenced $component
        }
    }
    try {
        checkMutationHashBudget $store $unreferenced
    } trap {TCLLLAMA CATALOG LIMIT} {message options} {
        set diagnostic [dict create code [dict get $options -errorcode] message $message]
        return [dict create cleanup blocked removed {} retained {} diagnostic $diagnostic]
    }
    set cache {}
    set removed {}
    set retained {}
    foreach digest [lsort -ascii [dict keys $candidates]] {
        if {[dict exists $references $digest]} {
            dict set retained $digest referenced
        } elseif {$digest in $protected} {
            dict set retained $digest protected
        } else {
            set component [checkBlob [dict get $candidates $digest] digest $provider cache]
            set status [dict get $component verification]
            if {$status ne {digest}} {
                dict set retained $digest $status
                continue
            }
            set status [unlinkBlob $component]
            if {$status eq "protected"} {
                set marker [::tclllamaStoreTxn::deferredPath [dict get $store root] $digest]
                if {[pathStat $marker file] eq {}} {
                    file mkdir [file dirname $marker]
                    close [open $marker {WRONLY CREAT EXCL} 0600]
                }
                dict set retained $digest protected
            } else {
                lappend removed $digest
            }
        }
    }
    return [dict create cleanup complete removed $removed retained $retained]
}

##########
# ::tclllama::catalog::unlinkBlob
#
# Description: Remove one authenticated candidate under exclusive blob protection.
# Syntax: ::tclllama::catalog::unlinkBlob component
# Arguments: component - Verified digest and path of an unreferenced blob.
# Returns: removed or protected (a shared lock is live).
# Errors: Storage, flock or test checkpoint errors propagate.
# Side effects: Holds an exclusive flock through unlink and closes it on exit.
# Preconditions: The writer lock remains held from verification through this call.
proc ::tclllama::catalog::unlinkBlob {component} {
    set path [dict get $component path]
    set channel [open $path rb]
    try {
        if {![::tclllamaStoreTxn::tryFlock $channel -x]} {
            return protected
        }
        ::tclllamaStoreTxn::checkpoint before_blob
        file delete -- $path
        ::tclllamaStoreTxn::checkpoint after_blob
    } finally {
        close $channel
    }
    return removed
}

##########
# ::tclllama::catalog::collectDeferred
#
# Description: Retry only the verified candidates deferred by a live blob lock.
# Syntax: ::tclllama::catalog::collectDeferred store ?protectedDigests?
# Arguments: store - Value from openStore. protectedDigests - Additional active digest list.
# Returns: Dict with cleanup (complete or blocked), removed list and retained dict.
#    A blocked reference scan includes a diagnostic and removes nothing.
# Errors: Writer lock and storage errors propagate.
# Side effects: Rechecks reference completeness and bytes before exclusive unlink.
#    Retires markers for missing, re-referenced or successfully removed files.
# Preconditions: Caller has authorized collection in this trusted local store.
# Processing flow:
#    P1. Validate the retry directory and take a complete reference snapshot.
#    P2. Verify and retry reserved candidates while holding the writer lock.
# Example: set result [::tclllama::catalog::collectDeferred $store]
proc ::tclllama::catalog::collectDeferred {store {protectedDigests {}}} {
    # --- P1. Take the writer lock and establish the reference set
    set protected [protectedList $protectedDigests]
    set root [dict get $store root]
    set writer [::tclllamaStoreTxn::acquire $root 0 0]
    try {
        set directory [file join $root .tclllama-catalog deferred]
        set result [dict create cleanup complete removed {} retained {}]
        if {[pathStat $directory directory] eq {}} {
            return $result
        }
        set provider [::tclllamaRegistryHash::provider]
        if {[catch {scanReferences $store $provider {}} references options]} {
            dict set result cleanup blocked
            dict set result diagnostic [dict create code [dict get $options -errorcode] \
                message $references]
            return $result
        }

        # --- P2. Retry only reserved markers from a completed candidate check
        set cache {}
        foreach name [lsort -ascii [glob -nocomplain -tails -directory $directory sha256-*]] {
            if {![regexp {^sha256-([0-9a-f]{64})$} $name -> hex]} {
                continue
            }
            set marker [file join $directory $name]
            if {[dict get [pathStat $marker file] size] != 0} {
                continue
            }
            set digest sha256:$hex
            if {[dict exists $references $digest]} {
                file delete -- $marker
                dict set result retained $digest referenced
                continue
            }
            if {$digest in $protected} {
                dict set result retained $digest protected
                continue
            }
            set component [checkBlob [blobComponent $store $digest {}] digest $provider cache]
            set status [dict get $component verification]
            if {$status eq "digest"} {
                set status [unlinkBlob $component]
            }
            if {$status in {removed missing}} {
                file delete -- $marker
            }
            if {$status eq "removed"} {
                dict lappend result removed $digest
            } else {
                dict set result retained $digest $status
            }
        }
        return $result
    } finally {
        close $writer
    }
}


##########
# ::tclllama::catalog::finishDelete
#
# Description: Finish a committed deletion after authenticating its saved manifest.
# Syntax: ::tclllama::catalog::finishDelete store tombstone journal intent provider protected
# Arguments: store - Store configuration. tombstone and journal - Reserved absolute paths.
#    intent - Validated operation. provider - SHA flag. protected - Additional active digests.
# Returns: Cleanup dictionary with status deleted, cleanup, removed and retained.
# Errors: TCLLLAMA CATALOG RECOVERY for unexpected bytes, or I/O and injected errors.
# Side effects: Optionally collects blobs, retires the tombstone, then removes the journal.
# Preconditions: Caller owns the lock and checked the tombstone path with lstat.
# Processing flow:
#    P1. Authenticate the saved manifest.
#    P2. Collect with current and recorded protection when requested.
#    P3. Retire the tombstone and journal in that order.
proc ::tclllama::catalog::finishDelete {store tombstone journal intent provider protected} {
    # --- P1. Read and authenticate the still-owned tombstone
    variable MANIFEST_LIMIT
    set limit $MANIFEST_LIMIT
    if {[dict exists $store limits]} {
        set limit [dict get $store limits manifest]
    }
    set bytes [readBytes $tombstone $limit]
    set actual "sha256:[::tclllamaRegistryHash::hashBytes $bytes $provider]"
    if {$actual ne [dict get $intent digest]} {
        throw {TCLLLAMA CATALOG RECOVERY} "delete tombstone digest does not match its journal"
    }
    set manifest [strictManifest $store $bytes]

    # --- P2. Collect with unioned protection or retain all components
    set result [dict create status deleted cleanup skipped removed {} retained {}]
    if {[dict get $intent mode] eq {collect}} {
        set protected [protectedList [concat [dict get $intent protected] $protected]]
        set result [dict merge $result [collectDeleted $store $tombstone $manifest $provider $protected]]
    }

    # --- P3. Retire recoverable state only after cleanup reaches a terminal outcome
    file delete -- $tombstone
    ::tclllamaStoreTxn::checkpoint after_tombstone
    file delete -- $journal
    return $result
}

##########
# ::tclllama::catalog::deleteModel
#
# Description: Remove one persisted name and optionally collect unreferenced components.
# Syntax: ::tclllama::catalog::deleteModel store reference ?mode? ?protectedDigests? ?controlCmd?
# Arguments: store - Store configuration. reference - Direct name, optionally pinned.
#    mode - retain (default) or collect. protectedDigests - Active digest list, default empty.
#    controlCmd - Optional trusted synchronous phase prefix as for registry transaction publish.
# Returns: Dictionary with status, digest, cleanup, removed and retained.
# Errors: TCLLLAMA CATALOG REFERENCE, ALIAS, DIGEST, PROTECTION, BUSY, PENDING,
#    or storage and callback errors.
# Side effects: Atomically hides the name under the shared lock, with journaled cleanup.
# Processing flow:
#    P1. Validate selector, policy and manifest.
#    P2. Journal intent and atomically remove the visible name.
#    P3. Apply the cleanup policy and retire the intent.
# Example: ::tclllama::catalog::deleteModel $store team/model:backup collect $activeDigests
proc ::tclllama::catalog::deleteModel {
    store reference {mode retain} {protectedDigests {}} {controlCmd {}}
} {
    # --- P1. Validate selector, policy, and target before committing any name change
    if {$mode ni {retain collect}} {
        throw {TCLLLAMA CATALOG PROTECTION} "expected retain or collect"
    }
    set protected [protectedList $protectedDigests]
    set identity [normalize $reference]
    set canonical [dict get $identity canonical]
    if {$canonical eq {}} {
        throw {TCLLLAMA CATALOG REFERENCE} "delete requires a persisted name"
    }
    if {[dict exists $store aliases $canonical]} {
        throw {TCLLLAMA CATALOG ALIAS} "remove application aliases in the store configuration"
    }
    set root [dict get $store root]
    set lock [::tclllamaStoreTxn::acquire $root 0 0]
    try {
        set provider [::tclllamaRegistryHash::provider]
        set snapshot [manifestSnapshot $store $identity $provider]
        set digest [dict get $snapshot digest]
        set pin [dict get $identity manifestDigest]
        if {$pin ne {} && $pin ne $digest} {
            throw {TCLLLAMA CATALOG DIGEST} "named manifest does not match its digest pin"
        }
        strictManifest $store [dict get $snapshot bytes]
        set target [dict get $snapshot path]
        set tombstone [file join [file dirname $target] .tclllama-delete]
        if {[pathStat $tombstone file] ne {}} {
            throw {TCLLLAMA CATALOG RECOVERY} "unowned delete tombstone"
        }

        # --- P2. Journal the intent, then atomically remove the visible name
        set parts [::tclllamaStoreTxn::relativeTarget $root $target]
        set intent [dict create version 1 operation delete parts $parts digest $digest \
            mode $mode protected $protected]
        if {$controlCmd ne {}} {
            {*}$controlCmd prepare $digest
        }
        set journal [::tclllamaStoreTxn::start $root $intent]
        ::tclllamaStoreTxn::checkpoint before_delete
        if {$controlCmd ne {}} {
            {*}$controlCmd rename $digest
        }
        file rename -- $target $tombstone
        if {$controlCmd ne {}} {
            {*}$controlCmd committed $digest
        }
        ::tclllamaStoreTxn::checkpoint after_delete

        # --- P3. Apply the cleanup policy and retire the intent
        set result [finishDelete $store $tombstone $journal $intent $provider {}]
        return [dict merge $result [dict create digest $digest]]
    } finally {
        close $lock
    }
}

##########
# ::tclllama::catalog::readIntent
#
# Description: Read and validate a bounded, versioned Tcl dictionary intent.
# Syntax: ::tclllama::catalog::readIntent journal
# Arguments: journal - Checked absolute file path.
# Returns: Validated intent dictionary.
# Errors: TCLLLAMA CATALOG RECOVERY or file errors.
# Side effects: Reads a reserved state file. Treats its Tcl text as data.
proc ::tclllama::catalog::readIntent {journal} {
    set intent [utf8 [readBytes $journal 4194304]]
    if {[catch {dict size $intent} size] || [llength $intent] != 2 * $size ||
        ![dict exists $intent operation] || ![dict exists $intent version] ||
        [dict get $intent version] ne {1}} {
        throw {TCLLLAMA CATALOG RECOVERY} "invalid store journal"
    }
    set operation [dict get $intent operation]
    set keys [lsort -ascii [dict keys $intent]]
    if {$operation eq {publish} && $keys eq {digest operation parts previous version}} {
        set previous [dict get $intent previous]
        if {$previous ne {} && ![regexp {^sha256:[0-9a-f]{64}$} $previous]} {
            throw {TCLLLAMA CATALOG RECOVERY} "invalid previous manifest digest"
        }
    } elseif {$operation eq {delete} && $keys eq {digest mode operation parts protected version}} {
        if {[dict get $intent mode] ni {retain collect}} {
            throw {TCLLLAMA CATALOG RECOVERY} "invalid delete cleanup policy"
        }
        protectedList [dict get $intent protected]
    } else {
        throw {TCLLLAMA CATALOG RECOVERY} "unrecognized store journal"
    }
    if {![regexp {^sha256:[0-9a-f]{64}$} [dict get $intent digest]]} {
        throw {TCLLLAMA CATALOG RECOVERY} "invalid journal digest"
    }
    return $intent
}

##########
# ::tclllama::catalog::recoverPublication
#
# Description: Reconcile a committed or abandoned publication.
# Syntax: ::tclllama::catalog::recoverPublication target journal intent provider
# Arguments: target and journal - Checked paths. intent - Validated publish record. provider - SHA flag.
# Returns: Dictionary with status published or aborted and the attempted manifest digest.
# Errors: TCLLLAMA CATALOG RECOVERY for inconsistent state, or provider and file errors.
# Side effects: May retire a partial stage, then removes the journal.
proc ::tclllama::catalog::recoverPublication {target journal intent provider} {
    set previous [dict get $intent previous]
    set expected [dict get $intent digest]
    set stage [file join [file dirname $target] .tclllama-publish]
    set staged [pathStat $stage file]
    set current {}
    if {[pathStat $target file] ne {}} {
        set current "sha256:[::tclllamaRegistryHash::hashFile $target $provider]"
    }
    if {$current eq $expected && $staged eq {}} {
        set status published
    } elseif {$current eq $previous} {
        if {$staged ne {}} {
            file delete -- $stage
        }
        set status aborted
    } else {
        throw {TCLLLAMA CATALOG RECOVERY} "publication state does not match its journal"
    }
    file delete -- $journal
    return [dict create status $status digest $expected]
}

##########
# ::tclllama::catalog::recoverDeletion
#
# Description: Reconcile the visible name and tombstone for an interrupted deletion.
# Syntax: ::tclllama::catalog::recoverDeletion store target journal intent provider protected
# Arguments: store - Store configuration. target and journal - Checked paths.
#    intent - Validated delete record. provider - SHA flag. protected - Active digests.
# Returns: Dictionary with status aborted or deleted and the observed cleanup result.
# Errors: TCLLLAMA CATALOG RECOVERY for inconsistent state, or file and verification errors.
# Side effects: May continue cleanup, then retires the journal.
proc ::tclllama::catalog::recoverDeletion {store target journal intent provider protected} {
    set tombstone [file join [file dirname $target] .tclllama-delete]
    set saved [pathStat $tombstone file]
    set visible [pathStat $target file]
    set expected [dict get $intent digest]
    if {$visible ne {}} {
        set actual "sha256:[::tclllamaRegistryHash::hashFile $target $provider]"
        if {$saved ne {} || $actual ne $expected} {
            throw {TCLLLAMA CATALOG RECOVERY} "delete state does not match its journal"
        }
        set result [dict create status aborted cleanup skipped removed {} retained {}]
    } elseif {$saved ne {}} {
        set result [finishDelete $store $tombstone $journal $intent $provider $protected]
        return [dict merge $result [dict create digest $expected]]
    } else {
        set result [dict create status deleted cleanup retired removed {} retained {}]
    }
    file delete -- $journal
    return [dict merge $result [dict create digest $expected]]
}

##########
# ::tclllama::catalog::recover
#
# Description: Recover one interrupted cooperating writer operation, if any.
# Syntax: ::tclllama::catalog::recover store ?protectedDigests?
# Arguments: store - Store configuration. protectedDigests - Current active digest list, default empty.
# Returns: Dictionary with status idle, aborted, published or deleted and cleanup details when applicable.
# Errors: TCLLLAMA CATALOG BUSY, RECOVERY or file errors. An invalid journal is retained.
# Side effects: Acquires the lock, discards reserved stages and reconciles the journal.
# Processing flow:
#    P1. Exclude writers and check reserved filesystem nodes.
#    P2. Discard an unpublished journal stage.
#    P3. Validate the written intent and dispatch reconciliation.
# Example: ::tclllama::catalog::recover $store $activeDigests
proc ::tclllama::catalog::recover {store {protectedDigests {}}} {
    # --- P1. Exclude other writers and validate reserved paths
    set protected [protectedList $protectedDigests]
    set root [dict get $store root]
    if {[pathStat $root directory] eq {}} {
        return [dict create status idle]
    }
    set lock [::tclllamaStoreTxn::acquire $root 0 1]
    try {
        set state [file join $root .tclllama-catalog]
        set journal [file join $state journal]
        set staging [file join $state journal.tmp]
        set hasJournal [pathStat $journal file]
        set hasStaging [pathStat $staging file]
        ::tclllamaStoreTxn::checkpoint recover
        set transfer {}
        if {[::tclllamaStoreTxn::discardPullStage $root]} {
            set transfer [dict create transferDiscarded 1]
        }

        if {[::tclllamaStoreTxn::discardImportStage $root]} {
            dict set transfer importDiscarded 1
        }
        set receiveStage [::tclllamaStoreTxn::receiveStage $root]
        if {[::tclllamaStoreTxn::discardBlobStage $receiveStage]} {
            dict set transfer receiveDiscarded 1
        }

        # --- P2. An unpublished journal cannot authorize a manifest change
        if {$hasJournal eq {}} {
            if {$hasStaging eq {}} {
                set status [expr {$transfer eq {} ? {idle} : {aborted}}]
                return [dict merge [dict create status $status] $transfer]
            }
            file delete -- $staging
            return [dict merge [dict create status aborted] $transfer]
        }
        if {$hasStaging ne {}} {
            throw {TCLLLAMA CATALOG RECOVERY} "both live and staged journals are present"
        }

        # --- P3. Validate the intent and dispatch reconciliation
        set intent [readIntent $journal]
        set identity [targetForParts $store [dict get $intent parts]]
        set target [manifestPath $store $identity]
        set provider [::tclllamaRegistryHash::provider]
        if {[dict get $intent operation] eq {publish}} {
            set result [recoverPublication $target $journal $intent $provider]
        } else {
            set result [recoverDeletion $store $target $journal $intent $provider $protected]
        }
        return [dict merge $result $transfer]
    } finally {
        close $lock
    }
}
