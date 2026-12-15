# ========================================================================
# catalog_blobs.tcl
# Project: Tcl-Llama
# Module: Digest-addressed blob lookup and reception
# License: MIT (repository LICENSE).
# Description: Inspect local blob bytes and receive bounded binary streams.
# Public API: ::tclllama::catalog::inspectBlob, protectBlob and receiveBlob.
# Dependencies: Tcl 8.6, catalog verification, registry SHA-256 and store transactions.
# Files: Uses the selected store's blobs directory and reserved incoming stage.
# Lifecycle: Each reception owns one writer lock, stage channel and digest context.
# Restrictions: Trusted store and Tcl callbacks. Transport and input channels are caller-owned.
# ========================================================================

##########
##########
## Namespace: ::tclllama::catalog
## Description: Blob operations for the catalog defined in model_catalog.tcl.
## Public API: inspectBlob, protectBlob, receiveBlob.
## Internal groups: Digest selection, callbacks and bounded reception.
## State: None retained between calls.
## Dependencies: Catalog verification, SHA-256 and the shared writer protocol.
## Lifecycle: Synchronous calls. Recover can retire a stage abandoned by a terminated writer.
## Restrictions: Cooperating writers use the same lock. No transport or manifest side effects.
namespace eval ::tclllama::catalog {
    namespace export inspectBlob protectBlob receiveBlob
}

# ---------- Digest selection ----------

##########
# ::tclllama::catalog::blobComponent
#
# Description: Resolve a canonical digest to a descriptor for local byte verification.
# Syntax: ::tclllama::catalog::blobComponent store digest size
# Arguments: store - Value from openStore. digest - Canonical SHA-256. size - Bytes or empty.
# Returns: Descriptor with digest, path and size.
# Errors: TCLLLAMA BLOB DIGEST for a noncanonical selector.
# Side effects: None.
proc ::tclllama::catalog::blobComponent {store digest size} {
    if {![regexp {^sha256:[0-9a-f]{64}$} $digest]} {
        throw {TCLLLAMA BLOB DIGEST} "expected a canonical SHA-256 blob digest"
    }
    set name [::tclllamaRegistryHash::blobFilename $digest]
    return [dict create digest $digest path [file join [dict get $store root] blobs $name] size $size]
}

##########
# ::tclllama::catalog::blobByteCount
#
# Description: Validate a byte limit or an optional expected byte count.
# Syntax: ::tclllama::catalog::blobByteCount value allowEmpty
# Arguments: value - Decimal count. allowEmpty - Boolean allowing an absent expectation.
# Returns: The unchanged canonical count, or empty when permitted.
# Errors: TCLLLAMA BLOB OPTION for a malformed or out-of-range count.
# Side effects: None.
proc ::tclllama::catalog::blobByteCount {value allowEmpty} {
    if {$allowEmpty && $value eq {}} {
        return {}
    }
    if {![regexp {^(0|[1-9][0-9]{0,18})$} $value] || $value > 9223372036854775807} {
        throw {TCLLLAMA BLOB OPTION} "expected a nonnegative signed 64-bit decimal byte count"
    }
    return $value
}

##########
# ::tclllama::catalog::inspectBlob
#
# Description:
#    Check the digest-addressed file at the requested verification level.
#
# Syntax:
#    ::tclllama::catalog::inspectBlob store digest ?check? ?expectedSize?
#
# Arguments:
#    store - Value from openStore. digest - Canonical sha256:<64 lowercase hex digits>.
#    check - existence (default), size or digest. expectedSize - Optional byte count.
#
# Returns:
#    Dict with digest, path, check, expectedSize and verification. Includes actualSize
#    for a regular file, actualDigest if hashed and diagnostic for a path or read error.
#    Verification is missing, invalid_type, unreadable, present, size, size_mismatch,
#    digest or digest_mismatch.
#
# Errors:
#    TCLLLAMA BLOB DIGEST or OPTION for invalid input. Check failures appear in the dict.
#
# Side effects:
#    Reads path metadata and, only at the digest level after the size check, file bytes.
#
# Preconditions:
#    For a stable result the caller coordinates concurrent deletion and file changes.
proc ::tclllama::catalog::inspectBlob {store digest {check existence} {expectedSize {}}} {
    if {$check ni {existence size digest}} {
        throw {TCLLLAMA BLOB OPTION} "unknown blob verification level"
    }
    set component [blobComponent $store $digest [blobByteCount $expectedSize 1]]
    set cache {}
    set checked [checkBlob $component $check {} cache 1]
    return [dict merge [dict remove $checked size] \
        [dict create check $check expectedSize $expectedSize]]
}

##########
# ::tclllama::catalog::protectBlob
#
# Description: Acquire shared protection before authenticating or using a local blob.
# Syntax: ::tclllama::catalog::protectBlob store digest
# Arguments: store - Value from openStore. digest - Canonical SHA-256 blob digest.
# Returns: Open binary read channel holding shared protection. The caller owns it.
# Errors: TCLLLAMA CATALOG NOT_FOUND, BUSY, PENDING, LOCK or storage errors.
# Side effects: Briefly acquires the writer lock and retains only the blob lock on return.
# Dependencies: Linux, util-linux flock and the trusted local store.
# Preconditions: Verify the bytes after protection is acquired. Keep the channel open
#    until verified cleanup of every use. Never unlock a duplicated description.
# Processing flow:
#    P1. Resolve the blob and exclude concurrent writers.
#    P2. Open and lock the blob, then return the channel after releasing the writer.
# Example: set protection [::tclllama::catalog::protectBlob $store $digest]
proc ::tclllama::catalog::protectBlob {store digest} {
    # --- P1. Exclude writers through the open and flock
    set component [blobComponent $store $digest {}]
    set path [dict get $component path]
    set writer [::tclllamaStoreTxn::acquire [dict get $store root] 0 0]

    # --- P2. Keep only a shared lock on the verified path type
    set channel {}
    try {
        try {
            if {[pathStat $path file] eq {}} {
                throw {TCLLLAMA CATALOG NOT_FOUND} "protected blob is missing"
            }
            set channel [open $path rb]
            if {![::tclllamaStoreTxn::tryFlock $channel -s]} {
                throw {TCLLLAMA CATALOG BUSY} "blob is exclusively locked"
            }
        } finally {
            close $writer
        }
    } on error {message options} {
        if {$channel ne {}} {
            close $channel
        }
        return -options $options $message
    }
    return $channel
}


# ---------- Binary reception ----------

##########
# ::tclllama::catalog::blobCallback
#
# Description: Invoke a source or progress prefix without exposing caller control flow.
# Syntax: ::tclllama::catalog::blobCallback callbackCmd argument
# Arguments: callbackCmd - Nonempty Tcl command prefix. argument - One appended value.
# Returns: The callback's normal result.
# Errors: Original TCL_ERROR options propagate. Other non-OK returns give TCLLLAMA BLOB CALLBACK.
# Side effects: Runs caller code synchronously with the writer lock held.
# Execution cycle: receiveBlob invokes the prefix at each requested source or progress event.
proc ::tclllama::catalog::blobCallback {callbackCmd argument} {
    set code [catch {{*}$callbackCmd $argument} result options]
    if {$code == 1} {
        return -options $options $result
    }
    if {$code != 0} {
        throw {TCLLLAMA BLOB CALLBACK} "blob callback returned a nonstandard Tcl completion code"
    }
    return $result
}

##########
# ::tclllama::catalog::blobProgress
#
# Description: Report received byte counts and honor a progress callback's decision.
# Syntax: ::tclllama::catalog::blobProgress progressCmd event fields
# Arguments: progressCmd - Optional callback prefix. event - start, progress or verify.
#    fields - Event data with digest, receivedBytes, chunkBytes, expectedSize and maxBytes.
# Returns: Empty string.
# Errors: TCLLLAMA BLOB CANCELLED or CALLBACK, or the caller's callback error.
# Side effects: Calls the progress prefix synchronously if provided.
# Execution cycle: Emits start before reading, progress after each nonempty staged chunk, and
#    verify after checking the closed stage and target. Cancellation is possible at each event.
proc ::tclllama::catalog::blobProgress {progressCmd event fields} {
    if {$progressCmd eq {}} {
        return
    }
    set action [blobCallback $progressCmd [dict replace $fields event $event]]
    if {$action eq {cancel}} {
        throw {TCLLLAMA BLOB CANCELLED} "blob reception was cancelled"
    }
    if {$action ni {{} continue}} {
        throw {TCLLLAMA BLOB CALLBACK} "progress callback must return continue, empty or cancel"
    }
}

##########
# ::tclllama::catalog::readBlobStage
#
# Description:
#    Copy explicit binary fragments to a reserved stage while computing SHA-256.
#
# Syntax:
#    ::tclllama::catalog::readBlobStage stage provider readCmd progressCmd fields
#
# Arguments:
#    stage - Absent reserved path. provider - SHA-256 selection. readCmd - Source prefix.
#    progressCmd - Optional progress prefix. fields - Initial event and transfer limits.
#
# Returns:
#    Two-element list with updated progress fields and canonical stream digest.
#
# Errors:
#    TCLLLAMA BLOB SOURCE, LIMIT or SIZE for invalid source results or byte bounds.
#    Callback, provider and channel errors propagate. Output close errors take precedence.
#
# Side effects:
#    Owns the stage output channel and hash for this call. Invokes the source and optional
#    progress callbacks synchronously. Leaves the closed stage for verification or cleanup.
#
# Preconditions:
#    Caller owns the writer lock and retires the stage on failure.
#
# Processing flow:
#    P1. Allocate the hash and stage.
#    P2. Consume bounded fragments until the explicit end marker.
#    P3. Close the output and finalize or discard the hash.
proc ::tclllama::catalog::readBlobStage {stage provider readCmd progressCmd fields} {
    set maxBytes [dict get $fields maxBytes]
    set expectedSize [dict get $fields expectedSize]
    set received 0
    set emptyChunks 0
    set bound $maxBytes
    if {$expectedSize ne {}} {
        set bound $expectedSize
    }

    # --- P1. Allocate the hash and stage
    set context [::tclllamaRegistryHash::streamInit $provider]
    try {
        set output [open $stage {WRONLY CREAT EXCL} 0600]
        try {
            fconfigure $output -translation binary

            # --- P2. Consume bounded fragments until explicit EOF
            while {1} {
                set requested [expr {min(65536, $bound - $received + 1)}]
                set response [blobCallback $readCmd $requested]
                if {[catch {llength $response} count]} {
                    throw {TCLLLAMA BLOB SOURCE} "source result must be a list"
                }
                set kind [lindex $response 0]
                if {$count == 1 && $kind eq {eof}} {
                    break
                }
                if {$count != 2 || $kind ne {chunk}} {
                    throw {TCLLLAMA BLOB SOURCE} "expected a chunk or the explicit eof marker"
                }
                set bytes [lindex $response 1]
                set length [string length $bytes]
                if {$length > $requested || [regexp {[^\u0000-\u00ff]} $bytes]} {
                    throw {TCLLLAMA BLOB SOURCE} "source exceeded the fragment limit or returned text"
                }
                if {$length == 0} {
                    if {[incr emptyChunks] > 64} {
                        throw {TCLLLAMA BLOB SOURCE} "source returned too many empty fragments"
                    }
                    continue
                }
                set emptyChunks 0
                incr received $length
                if {$received > $maxBytes} {
                    throw {TCLLLAMA BLOB LIMIT} "source exceeded the authorized byte limit"
                }
                if {$expectedSize ne {} && $received > $expectedSize} {
                    throw {TCLLLAMA BLOB SIZE} "source exceeded the expected byte count"
                }
                set bytes [binary format a* $bytes]
                puts -nonewline $output $bytes
                ::tclllamaRegistryHash::streamUpdate $provider $context $bytes
                set fields [dict replace $fields receivedBytes $received chunkBytes $length]
                ::tclllamaStoreTxn::checkpoint receive_write
                blobProgress $progressCmd progress $fields
            }
        } finally {
            # --- P3. Close the output before consuming the digest
            close $output
        }
        if {$expectedSize ne {} && $received != $expectedSize} {
            throw {TCLLLAMA BLOB SIZE} "source ended before the expected byte count"
        }
    } on error {message options} {
        catch {::tclllamaRegistryHash::streamFinal $provider $context}
        return -options $options $message
    }
    set hash [::tclllamaRegistryHash::streamFinal $provider $context]
    return [list $fields sha256:$hash]
}

##########
# ::tclllama::catalog::receiveBlob
#
# Description:
#    Receive one bounded blob, verify the closed stage and atomically install it.
#
# Syntax:
#    ::tclllama::catalog::receiveBlob store digest maxBytes readCmd ?options?
#
# Arguments:
#    store - Value from openStore. digest - Expected canonical SHA-256. maxBytes -
#        Required nonnegative signed 64-bit byte limit, including for an empty blob.
#    readCmd - Nonempty Tcl command prefix receiving a maximum fragment size.
#    options - Dict with optional -size (exact bytes), -progress (callback prefix)
#        and -control (trusted prefix receiving rename or committed and the digest).
#
# Returns:
#    Dict with status published or reused, path, digest and size in bytes.
#
# Errors:
#    TCLLLAMA BLOB DIGEST, OPTION, SIZE, LIMIT, SOURCE, CALLBACK, CANCELLED or INTEGRITY
#    (STREAM, STAGE or EXISTING). Lock, filesystem and callback errors propagate.
#    A commit-phase failure can follow a successful rename. Cleanup can supersede an error.
#
# Side effects:
#    May create the store, invokes callbacks on the caller interpreter, verifies bytes and
#    installs a blob without changing manifests. Never consumes ownership of input resources.
#
# Preconditions:
#    The source provides bounded binary fragments and explicit eof. Callbacks must leave
#    store files and interpreter-owned transfer state alone.
#
# Processing flow:
#    P1. Validate input, reserve the store lock and prepare the stage.
#    P2. Receive, then verify the stream, closed stage and any occupied destination.
#    P3. Publish atomically or reuse the verified destination, and retire resources.
#
# Execution cycle:
#    The caller owns the source prefix. Each callback runs synchronously under the
#    store lock. Control runs only for a new publication, before and after rename.
#
# Example:
#    ::tclllama::catalog::receiveBlob $store $expectedDigest 1048576 [list readChunk $input]
proc ::tclllama::catalog::receiveBlob {store digest maxBytes readCmd {options {}}} {
    # --- P1. Validate input and reserve the store
    set maxBytes [blobByteCount $maxBytes 0]
    if {[catch {dict size $options}] || [catch {llength $readCmd} length] || $length == 0} {
        throw {TCLLLAMA BLOB OPTION} "expected a source prefix and an options dictionary"
    }
    set settings [dict create -size {} -progress {} -control {}]
    dict for {key value} $options {
        if {![dict exists $settings $key]} {
            throw {TCLLLAMA BLOB OPTION} "unknown blob reception option"
        }
        dict set settings $key $value
    }
    set expectedSize [blobByteCount [dict get $settings -size] 1]
    set progressCmd [dict get $settings -progress]
    set controlCmd [dict get $settings -control]
    if {[catch {llength $controlCmd}] || ($expectedSize ne {} && $expectedSize > $maxBytes) ||
        [catch {llength $progressCmd} progressLength]} {
        throw {TCLLLAMA BLOB OPTION} "invalid expected size or progress prefix"
    }
    if {$progressLength == 0} {
        set progressCmd {}
    }
    set component [blobComponent $store $digest $expectedSize]
    set target [dict get $component path]
    set root [dict get $store root]
    set stage [::tclllamaStoreTxn::receiveStage $root]
    set lock [::tclllamaStoreTxn::acquire $root 1 0]
    try {
        ::tclllamaStoreTxn::discardBlobStage $stage
        file mkdir [file dirname $stage]
        set provider [::tclllamaRegistryHash::provider]
        try {
            # --- P2. Receive the stream and verify both files
            set fields [dict create digest $digest maxBytes $maxBytes expectedSize $expectedSize \
                receivedBytes 0 chunkBytes 0]
            blobProgress $progressCmd start $fields
            lassign [readBlobStage $stage $provider $readCmd $progressCmd $fields] fields streamDigest
            if {$streamDigest ne $digest} {
                throw {TCLLLAMA BLOB INTEGRITY STREAM} "received stream does not match its digest"
            }
            set size [dict get $fields receivedBytes]
            dict set component size $size
            if {[checkStagedBlob $component $stage $provider] ne {digest}} {
                throw {TCLLLAMA BLOB INTEGRITY STAGE} "closed stage failed size or digest verification"
            }
            set cache {}
            set existing [dict get [checkBlob $component digest $provider cache] verification]
            if {$existing ni {missing digest}} {
                throw {TCLLLAMA BLOB INTEGRITY EXISTING} "existing blob failed verification and was preserved"
            }
            blobProgress $progressCmd verify [dict replace $fields chunkBytes 0]

            # --- P3. Publish once, or retain verified existing bytes
            set status reused
            if {$existing eq {missing}} {
                ::tclllamaStoreTxn::checkpoint before_receive_blob
                if {$controlCmd ne {}} {
                    {*}$controlCmd rename $digest
                }
                ::tclllamaStoreTxn::commitBlobStage $stage $target
                if {$controlCmd ne {}} {
                    {*}$controlCmd committed $digest
                }
                ::tclllamaStoreTxn::checkpoint after_receive_blob
                set status published
            }
            return [dict create status $status digest $digest path $target size $size]
        } finally {
            ::tclllamaStoreTxn::discardBlobStage $stage
        }
    } finally {
        close $lock
    }
}
