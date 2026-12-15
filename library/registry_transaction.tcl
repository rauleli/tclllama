# ========================================================================
# registry_transaction.tcl
# Project: Tcl-Llama
# Module: Shared store writer coordination and manifest publication
# License: MIT (repository LICENSE).
# Description: Hold a filesystem lock and journal a single manifest mutation.
# Dependencies: Tcl 8.6, util-linux flock and registry_sha256.tcl.
# Files: .tclllama-catalog/lock, journal, journal.tmp and deferred collection markers.
#    Both layouts also lock the content-addressed blob inode.
#    A publish stage or delete tombstone lives beside the manifest.
# Lifecycle: Close the lock channel on every exit. Leave a published intent
#    for catalog recovery when a mutation fails after journaling.
# Restrictions: Trusted local filesystem with flock and atomic same-directory
#    rename. Writer operations require the shared lock. No fsync guarantee.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllamaStoreTxn
## Description: Shared writer protocol for the catalog and legacy registry.
## Public API: None.
## Internal groups: Path validation, exclusion, journal and binary publication.
## State: Kernel lock state is tied to an open file description.
## Dependencies: Tcl core, util-linux flock and shared SHA-256.
## Lifecycle: Lock channels are transient. The lock inode remains allocated.
## Restrictions: Internal callers hold the lock for every journaled mutation.
namespace eval ::tclllamaStoreTxn {}

##########
# ::tclllamaStoreTxn::pathStat
#
# Description: Check each path node without following symbolic links.
# Syntax: ::tclllamaStoreTxn::pathStat path kind
# Arguments: path - Validated absolute lexical path. kind - file or directory.
# Returns: Dictionary with size and mtime for the leaf, or empty if missing.
# Errors: TCLLLAMA CATALOG PATH for links and wrong node types. Other POSIX errors propagate.
# Side effects: Performs lstat on the path chain.
# Preconditions: The caller serializes writes and has authority over the filesystem.
proc ::tclllamaStoreTxn::pathStat {path kind} {
    set prefix {}
    set parts [file split $path]
    foreach part $parts {
        set prefix [file join $prefix $part]
        set expected [expr {$prefix eq $path ? $kind : {directory}}]
        try {
            file lstat $prefix stat
        } trap {POSIX ENOENT} {} {
            return {}
        }
        if {$stat(type) ne $expected} {
            throw {TCLLLAMA CATALOG PATH} "expected $expected without links: $prefix"
        }
    }
    return [dict create size $stat(size) mtime $stat(mtime)]
}

##########
# ::tclllamaStoreTxn::absoluteRoot
#
# Description: Capture a lexical, link-checked absolute store root.
# Syntax: ::tclllamaStoreTxn::absoluteRoot root
# Arguments: root - Absolute or working-directory-relative filesystem path.
# Returns: Absolute lexical store path, including when absent.
# Errors: TCLLLAMA CATALOG PATH or a filesystem error.
# Side effects: Stats existing path nodes.
proc ::tclllamaStoreTxn::absoluteRoot {root} {
    if {$root eq {} || [string first \x00 $root] >= 0 ||
        [string match ~* $root] || [file pathtype $root] eq {volumerelative}} {
        throw {TCLLLAMA CATALOG PATH} "invalid store root"
    }
    set parts [file split $root]
    if {[lsearch -exact $parts ..] >= 0} {
        throw {TCLLLAMA CATALOG PATH} "store root contains a parent component"
    }
    if {[file pathtype $root] eq {relative}} {
        set parts [concat [file split [pwd]] $parts]
    }
    set path [file join {*}[lsearch -all -inline -not -exact $parts .]]
    pathStat $path directory
    return $path
}

##########
# ::tclllamaStoreTxn::tryFlock
#
# Description: Apply a nonblocking flock to a Tcl channel's open file description.
# Syntax: ::tclllamaStoreTxn::tryFlock channel mode
# Arguments: channel - Open regular file channel. mode - -s (shared) or -x (exclusive).
# Returns: 1 on success or 0 on lock conflict.
# Errors: TCLLLAMA CATALOG LOCK on tool absence or failure.
# Side effects: Passes the descriptor to a short-lived flock command via stdin.
# Dependencies: Linux and util-linux flock on PATH.
proc ::tclllamaStoreTxn::tryFlock {channel mode} {
    set flock [auto_execok flock]
    if {$flock eq {}} {
        throw {TCLLLAMA CATALOG LOCK} "store coordination requires util-linux flock"
    }
    if {[catch {exec {*}$flock $mode -n -E 75 0 <@ $channel} message options]} {
        set code [dict get $options -errorcode]
        if {[lindex $code 0] eq {CHILDSTATUS} && [lindex $code 2] eq {75}} {
            return 0
        }
        throw {TCLLLAMA CATALOG LOCK} "could not acquire file lock: $message"
    }
    return 1
}


##########
# ::tclllamaStoreTxn::acquire
#
# Description: Acquire the shared nonblocking writer lock.
# Syntax: ::tclllamaStoreTxn::acquire root create allowPending
# Arguments: root - Checked absolute path. create - Boolean permitting root creation.
#    allowPending - Boolean permitting entry for recovery.
# Returns: Open lock channel owned by the caller.
# Errors: TCLLLAMA CATALOG BUSY, PENDING, NOT_FOUND or LOCK, or path and I/O errors.
# Side effects: May create the store and lock inode. Retains the flock on the returned channel.
# Dependencies: util-linux flock, with an inherited descriptor on local Linux.
# Processing flow:
#    P1. Prepare and validate stable lock paths.
#    P2. Lock the Tcl channel's open file description.
#    P3. Check pending recovery state while locked.
proc ::tclllamaStoreTxn::acquire {root create allowPending} {
    # --- P1. Prepare and validate stable lock paths
    if {[pathStat $root directory] eq {}} {
        if {!$create} {
            throw {TCLLLAMA CATALOG NOT_FOUND} "no such store: $root"
        }
        file mkdir $root
    }
    set state [file join $root .tclllama-catalog]
    if {[pathStat $state directory] eq {}} {
        file mkdir $state
    }
    set lock [file join $state lock]
    pathStat $lock file

    # --- P2. Lock the Tcl channel's open file description through an inherited fd
    set channel [open $lock {RDWR CREAT} 0600]
    try {
        if {![tryFlock $channel -x]} {
            throw {TCLLLAMA CATALOG BUSY} "store already has a writer: $root"
        }

        # --- P3. Refuse new work while an intent or incomplete journal remains
        set journal [pathStat [file join $state journal] file]
        set staging [pathStat [file join $state journal.tmp] file]
        if {!$allowPending && ($journal ne {} || $staging ne {})} {
            throw {TCLLLAMA CATALOG PENDING} "recover the pending store operation first"
        }
    } on error {message options} {
        catch {close $channel}
        return -options $options $message
    }
    return $channel
}

##########
# ::tclllamaStoreTxn::checkpoint
#
# Description: Expose a named boundary for directed failure tests.
# Syntax: ::tclllamaStoreTxn::checkpoint phase
# Arguments: phase - Internal operation phase name.
# Returns: Empty string.
# Errors: None from the default implementation.
# Side effects: None.
proc ::tclllamaStoreTxn::checkpoint {phase} {
    return {}
}

##########
# ::tclllamaStoreTxn::writeStage
#
# Description: Write and close a reserved stage without replacing an entry.
# Syntax: ::tclllamaStoreTxn::writeStage path bytes phase
# Arguments: path - Validated absolute staging path. bytes - Byte array.
#    phase - Checkpoint name used after writing the first half.
# Returns: Empty string.
# Errors: Exclusive open, write, close or injected errors.
# Side effects: Creates a stage. An interrupted write can leave partial bytes for recovery.
proc ::tclllamaStoreTxn::writeStage {path bytes phase} {
    set channel [open $path {WRONLY CREAT EXCL} 0600]
    try {
        fconfigure $channel -translation binary
        set midpoint [expr {[string length $bytes] / 2}]
        puts -nonewline $channel [string range $bytes 0 [expr {$midpoint - 1}]]
        flush $channel
        checkpoint $phase
        puts -nonewline $channel [string range $bytes $midpoint end]
    } finally {
        close $channel
    }
}

##########
# ::tclllamaStoreTxn::start
#
# Description: Write an intent before changing a named manifest.
# Syntax: ::tclllamaStoreTxn::start root intent
# Arguments: root - Locked absolute store root. intent - Validated operation dictionary.
# Returns: Absolute journal path.
# Errors: I/O or injected staging errors.
# Side effects: Creates and closes a temporary journal and renames it into place.
# Preconditions: The caller owns the store lock and no previous intent exists.
proc ::tclllamaStoreTxn::start {root intent} {
    set state [file join $root .tclllama-catalog]
    set stage [file join $state journal.tmp]
    set journal [file join $state journal]
    set bytes [encoding convertto utf-8 $intent]
    if {[string length $bytes] > 4194304} {
        throw {TCLLLAMA CATALOG LIMIT} "store journal exceeds its recovery limit"
    }
    writeStage $stage $bytes journal_write
    file rename -- $stage $journal
    return $journal
}

##########
# ::tclllamaStoreTxn::relativeTarget
#
# Description: Derive a journal path list from an authorized manifest path.
# Syntax: ::tclllamaStoreTxn::relativeTarget root target
# Arguments: root - Locked absolute root. target - Absolute path built from a validated name.
# Returns: List of components below manifests.
# Errors: TCLLLAMA CATALOG PATH for an inconsistent target.
# Side effects: None.
proc ::tclllamaStoreTxn::relativeTarget {root target} {
    set prefix [file split [file join $root manifests]]
    set parts [file split $target]
    set depth [llength $prefix]
    if {[lrange $parts 0 [expr {$depth - 1}]] ne $prefix ||
        [llength $parts] - $depth ni {3 4}} {
        throw {TCLLLAMA CATALOG PATH} "manifest target is outside the configured layout"
    }
    return [lrange $parts $depth end]
}

##########
# ::tclllamaStoreTxn::publish
#
# Description: Publish an exact manifest snapshot under the lock.
# Syntax: ::tclllamaStoreTxn::publish root target bytes provider replace components ?controlCmd?
# Arguments: root - Locked absolute root. target - Validated absolute manifest path.
#    bytes - Verified manifest bytes. provider - SHA-256 flag. replace - Boolean.
#    components - The verified manifest descriptor sequence.
#    controlCmd - Optional trusted synchronous prefix receiving a phase and the manifest digest.
# Returns: Dictionary with path and SHA-256 digest of the published bytes.
# Errors: TCLLLAMA CATALOG COLLISION or RECOVERY, provider, callback or I/O errors.
# Side effects: Stages and atomically renames the manifest. Revokes deferred collection
#    for its components before rename. Keeps the intent on interruption.
# Execution cycle: Calls controlCmd with prepare before journaling, rename just before
#    publication, and committed immediately after rename. The writer lock remains held.
#    The callback must not reenter the store. Its return value is ignored.
# Dependencies: Shared SHA-256 and same-directory rename.
# Preconditions: Caller owns the store lock and has verified all referenced bytes.
# Processing flow:
#    P1. Check the destination and prepare the publication intent.
#    P2. Close the staged bytes and atomically publish the name.
#    P3. Retire the committed intent.
proc ::tclllamaStoreTxn::publish {root target bytes provider replace components {controlCmd {}}} {
    # --- P1. Check the destination and prepare the publication intent
    set parts [relativeTarget $root $target]
    set before {}
    if {[pathStat $target file] ne {}} {
        if {!$replace} {
            throw {TCLLLAMA CATALOG COLLISION} "manifest already exists: $target"
        }
        set before "sha256:[::tclllamaRegistryHash::hashFile $target $provider]"
    }
    set parent [file dirname $target]
    set stage [file join $parent .tclllama-publish]
    if {[pathStat $stage file] ne {}} {
        throw {TCLLLAMA CATALOG RECOVERY} "unowned publication stage: $stage"
    }
    set digest "sha256:[::tclllamaRegistryHash::hashBytes $bytes $provider]"
    set intent [dict create version 1 operation publish parts $parts digest $digest previous $before]
    if {$controlCmd ne {}} {
        {*}$controlCmd prepare $digest
    }
    set journal [start $root $intent]

    # --- P2. Close the staged bytes and atomically publish the name
    file mkdir $parent
    writeStage $stage $bytes publish_write
    checkpoint before_publish
    foreach component $components {
        set marker [deferredPath $root [dict get $component digest]]
        revokeDeferred $marker
    }
    if {$controlCmd ne {}} {
        {*}$controlCmd rename $digest
    }
    if {$replace} {
        file rename -force -- $stage $target
    } else {
        file rename -- $stage $target
    }
    if {$controlCmd ne {}} {
        {*}$controlCmd committed $digest
    }
    checkpoint after_publish

    # --- P3. Retire the committed intent
    file delete -- $journal
    return [dict create path $target digest $digest]
}


##########
# ::tclllamaStoreTxn::deferredPath
#
# Description: Derive the reserved retry marker path for a verified component.
# Syntax: ::tclllamaStoreTxn::deferredPath root digest
# Arguments: root - Store root. digest - Canonical SHA-256 blob digest.
# Returns: Absolute path in the reserved deferred directory.
# Errors: Invalid digest errors propagate.
# Side effects: None.
proc ::tclllamaStoreTxn::deferredPath {root digest} {
    set filename [::tclllamaRegistryHash::blobFilename $digest]
    return [file join $root .tclllama-catalog deferred $filename]
}


##########
# ::tclllamaStoreTxn::revokeDeferred
#
# Description: Revoke collection authorization for one publication candidate.
# Syntax: ::tclllamaStoreTxn::revokeDeferred marker
# Arguments: marker - Path returned by deferredPath.
# Returns: Empty string.
# Errors: Path or filesystem errors propagate.
# Side effects: Removes a reserved regular zero-byte marker if present.
# Preconditions: The caller holds the store writer lock.
proc ::tclllamaStoreTxn::revokeDeferred {marker} {
    set stat [pathStat $marker file]
    if {$stat ne {} && [dict get $stat size] == 0} {
        file delete -- $marker
    }
}


##########
# ::tclllamaStoreTxn::pullStage
#
# Description: Resolve the reserved stage shared by pull and recovery.
# Syntax: ::tclllamaStoreTxn::pullStage root
# Arguments: root - Checked absolute store root.
# Returns: Absolute stage path in the blob directory.
# Errors: None for a checked root.
# Side effects: None.
proc ::tclllamaStoreTxn::pullStage {root} {
    return [file join $root blobs .tclllama-pull.part]
}

##########
# ::tclllamaStoreTxn::discardPullStage
#
# Description: Retire the one reserved regular pull stage.
# Syntax: ::tclllamaStoreTxn::discardPullStage root
# Arguments: root - Locked absolute store root.
# Returns: 1 when a stage was discarded, 0 when no stage exists.
# Errors: TCLLLAMA CATALOG PATH or a filesystem error.
# Side effects: Unlinks only the checked stage. Published content is untouched.
# Preconditions: Caller owns the writer lock.
proc ::tclllamaStoreTxn::discardPullStage {root} {
    return [discardBlobStage [pullStage $root]]
}

# ---------- Local blob staging ----------

##########
# ::tclllamaStoreTxn::importStage
#
# Description: Resolve the reserved stage for local binary ingestion.
# Syntax: ::tclllamaStoreTxn::importStage root
# Arguments: root - Checked absolute store root.
# Returns: Absolute stage path in the blob directory.
# Errors: None for a checked root.
# Side effects: None.
proc ::tclllamaStoreTxn::importStage {root} {
    return [file join $root blobs .tclllama-import.part]
}

##########
# ::tclllamaStoreTxn::discardImportStage
#
# Description: Retire a regular stage reserved for local ingestion.
# Syntax: ::tclllamaStoreTxn::discardImportStage root
# Arguments: root - Locked absolute store root.
# Returns: 1 when a stage was discarded; otherwise 0.
# Errors: TCLLLAMA CATALOG PATH or filesystem errors.
# Side effects: Unlinks only the checked stage.
# Preconditions: Caller owns the writer lock.
proc ::tclllamaStoreTxn::discardImportStage {root} {
    return [discardBlobStage [importStage $root]]
}

##########
# ::tclllamaStoreTxn::receiveStage
#
# Description: Resolve the reserved incoming-blob stage.
# Syntax: ::tclllamaStoreTxn::receiveStage root
# Arguments: root - Checked absolute store root.
# Returns: Absolute stage path alongside published blobs.
# Errors: None for a checked root.
# Side effects: None.
proc ::tclllamaStoreTxn::receiveStage {root} {
    return [file join $root blobs .tclllama-receive.part]
}

##########
# ::tclllamaStoreTxn::discardBlobStage
#
# Description: Remove a protocol-owned regular stage if present.
# Syntax: ::tclllamaStoreTxn::discardBlobStage stage
# Arguments: stage - Checked absolute path reserved by a writer.
# Returns: 1 if removed, otherwise 0.
# Errors: TCLLLAMA CATALOG PATH or filesystem errors.
# Side effects: Unlinks only the specified regular stage.
# Preconditions: Caller holds the writer lock and supplies a reserved stage path.
proc ::tclllamaStoreTxn::discardBlobStage {stage} {
    if {[pathStat $stage file] eq {}} {
        return 0
    }
    file delete -- $stage
    return 1
}

##########
# ::tclllamaStoreTxn::commitBlobStage
#
# Description: Atomically install a verified closed blob without overwriting a destination.
# Syntax: ::tclllamaStoreTxn::commitBlobStage stage target
# Arguments: stage and target - Absolute paths in the same blob directory.
# Returns: Empty string on success.
# Errors: TCLLLAMA CATALOG PATH, COLLISION or a filesystem error.
# Side effects: Revokes a retry marker for an earlier incarnation, then renames the
#    stage into its digest-addressed location.
# Preconditions: Caller holds the writer lock and has verified the stage's size and digest.
proc ::tclllamaStoreTxn::commitBlobStage {stage target} {
    if {[file dirname $stage] ne [file dirname $target] || [pathStat $stage file] eq {}} {
        throw {TCLLLAMA CATALOG PATH} "blob stage is absent or outside the destination directory"
    }
    if {[pathStat $target file] ne {}} {
        throw {TCLLLAMA CATALOG COLLISION} "blob destination appeared before commit"
    }
    set root [file dirname [file dirname $target]]
    set marker [file join $root .tclllama-catalog deferred [file tail $target]]
    revokeDeferred $marker
    file rename -- $stage $target
}
