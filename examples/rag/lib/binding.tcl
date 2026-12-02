# ========================================================================
# binding.tcl
# Project: Tcl-Llama
# Module: RAG binding identity
# Description: Identify and hash the loaded tclllama module before using a persisted corpus.
# Public API: ::rag::binding::verify.
# Dependencies: Tcl 8.6 and Tcllib sha256 1.x. Verification requires a loaded tclllama shared module.
# Files: Reads the on-disk module identified by info loaded.
# Usage: Source the library and call verify with the embedding or ingestion configuration
#    dictionary.
# Lifecycle: Defines the verifier on source. Each invocation discovers the module again and
#    leaves no retained file handle.
# Restrictions: Requires a unique visible Tclllama module entry backed by a regular file.
# ========================================================================

package require Tcl 8.6
package require sha256 1


##########
##########
## Namespace: ::rag::binding
## Description: Verify identity of the loaded native binding.
## Public API: verify, called by qualified name.
## Internal groups: None.
## State: None.
## Dependencies: Tcl loader and file commands plus Tcllib sha256 1.x.
## Lifecycle: The caller loads and owns the module. The verifier reads it by path.
## Restrictions: The digest describes the on-disk file at verification time.
namespace eval ::rag::binding {}

##########
# ::rag::binding::verify
#
# Description:
#    Find the unique loaded Tclllama module and compare its file digest with an optional
#        configured digest.
#
# Syntax:
#    ::rag::binding::verify config
#
# Arguments:
#    config - Tcl dictionary with optional binding_sha256, compared as an exact string.
#
# Returns:
#    Hexadecimal SHA-256 of the module file, even when no expected digest is supplied.
#
# Errors:
#    Rejects absent, ambiguous or non-file module entries and mismatched digests. File hashing
#        and malformed-dictionary errors propagate.
#
# Side effects:
#    Reads the module file via sha256. Leaves the module loaded.
#
# Processing flow:
#    P1. Find and validate the Tclllama loader entry.
#    P2. Hash the file and compare the configured digest if present.
proc ::rag::binding::verify {config} {
    # --- P1. Find and validate the Tclllama loader entry
    set found {}
    foreach item [info loaded] {
        lassign $item path name
        if {[string equal -nocase $name Tclllama]} {
            lappend found $path
        }
    }
    if {[llength $found] != 1 || ![file isfile [lindex $found 0]]} {
        error "cannot identify loaded tclllama module"
    }
    # --- P2. Hash the file and compare the configured digest if present
    set hash [::sha2::sha256 -hex -filename [lindex $found 0]]
    if {[dict exists $config binding_sha256] && [dict get $config binding_sha256] ne $hash} {
        error "loaded binding hash mismatch"
    }
    return $hash
}
