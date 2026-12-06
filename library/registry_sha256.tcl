# ========================================================================
# registry_sha256.tcl
# Project: Tcl-Llama
# Module: Shared registry SHA-256 provider and readers
# License: MIT (repository LICENSE).
# Description: Select a provider, hash inputs and map digests to blob filenames.
# Dependencies: Tcl 8.6, native SHA-256 2.0 or Tcllib SHA-256 1.x.
# Files: Opens binary inputs and can load the sibling native provider.
# Lifecycle: Loaded by registry and catalog scripts. No owned persistent state
#    except the location of the installed native provider.
# Restrictions: File paths must already be authorized by the caller.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllamaRegistryHash
## Description: Internal SHA-256 operations shared by the registry and catalog.
## Public API: None.
## Internal groups: Provider selection, file hashing, byte hashing and blob naming.
## State: DIRECTORY records the location of this script.
## Dependencies: Native SHA-256 2.0 or Tcllib SHA-256 1.x.
## Lifecycle: Initialized on source. No persistent channels or hash contexts.
## Restrictions: Internal interface. Callers govern filesystem access.
namespace eval ::tclllamaRegistryHash {
    variable DIRECTORY [file dirname [file normalize [info script]]]
}

##########
# ::tclllamaRegistryHash::provider
#
# Description: Select the SHA-256 provider using the registry's original policy.
# Syntax: ::tclllamaRegistryHash::provider
# Arguments: None.
# Returns: 1 for native SHA-256 2.0, 0 for Tcllib SHA-256 1.x.
# Errors: SHA256 PROVIDER when neither supported command set is available.
# Side effects: May load a package or the sibling native module.
# Dependencies: Native SHA-256 2.0 or Tcllib SHA-256 1.x.
# Processing flow:
#    P1. Discover the native provider if no version is loaded.
#    P2. Verify the native command set.
#    P3. Verify the Tcllib fallback.
proc ::tclllamaRegistryHash::provider {} {
    variable DIRECTORY

    # --- P1. Discover the native package if the interpreter has no provider
    if {[package provide sha256] eq {}} {
        set sibling [file join $DIRECTORY sha256[info sharedlibextension]]
        if {[file isfile $sibling]} {
            catch {load $sibling Sha256}
        }
        if {[package provide sha256] eq {}} {
            catch {package require -exact sha256 2.0}
        }
    }

    # --- P2. Honor an available native provider, including a provider preloaded from elsewhere
    if {[package provide sha256] eq "2.0" &&
        [namespace which -command ::sha256::init] ne {} &&
        [namespace which -command ::sha256::update] ne {} &&
        [namespace which -command ::sha256::final] ne {} &&
        [namespace which -command ::sha256::file] ne {}} {
        return 1
    }

    # --- P3. Require the Tcllib API before selecting fallback
    if {![catch {package require sha256 1} diagnostic] &&
        [namespace which -command ::sha2::SHA256Init] ne {} &&
        [namespace which -command ::sha2::SHA256Update] ne {} &&
        [namespace which -command ::sha2::SHA256Final] ne {}} {
        return 0
    }
    return -code error -errorcode {SHA256 PROVIDER} \
        "No usable SHA-256 provider (native 2.0 or Tcllib 1.x): $diagnostic"
}

##########
# ::tclllamaRegistryHash::hashFile
#
# Description: Compute the SHA-256 digest of a file.
# Syntax: ::tclllamaRegistryHash::hashFile filepath useFastSha256
# Arguments:
#    filepath - Readable binary file path.
#    useFastSha256 - Boolean provider selection from provider.
# Returns: Lowercase hexadecimal digest string.
# Errors: Propagates provider or channel errors, preferring the read failure.
# Side effects: Opens, reads and closes the file in binary mode.
# Dependencies: The selected SHA-256 provider.
# Processing flow:
#    P1. Delegate to the native file command when selected.
#    P2. Feed bounded chunks to the Tcllib provider otherwise.
#    P3. Close and finalize, propagate errors and encode the digest.
proc ::tclllamaRegistryHash::hashFile {filepath useFastSha256} {
    # --- P1. Delegate to the native provider when selected
    if {$useFastSha256} {
        return [::sha256::file $filepath]
    }

    # --- P2. Open binary input and update the Tcllib digest in 65536-byte reads
    set fd [open $filepath r]
    set ctx ""
    set readCode [catch {
        fconfigure $fd -translation binary
        set ctx [::sha2::SHA256Init]
        while {![eof $fd]} {
            set chunk [read $fd 65536]
            ::sha2::SHA256Update $ctx $chunk
        }
    } result options]
    set closeCode [catch {close $fd} closeResult closeOptions]
    set digestCode 0
    if {$ctx ne ""} {
        set digestCode [catch {::sha2::SHA256Final $ctx} hash digestOptions]
    }
    # --- P3. Encode the finalized digest as hex after closing input
    if {$readCode != 0} {
        return -options $options $result
    }
    if {$closeCode != 0} {
        return -options $closeOptions $closeResult
    }
    if {$digestCode != 0} {
        return -options $digestOptions $hash
    }
    return [binary encode hex $hash]
}

# ---------- Incremental contexts ----------

##########
# ::tclllamaRegistryHash::streamInit
#
# Description: Start a digest using the selected registry provider.
# Syntax: ::tclllamaRegistryHash::streamInit provider
# Arguments: provider - Boolean SHA-256 provider selection.
# Returns: Provider-specific context owned by the caller.
# Errors: Provider errors propagate.
# Side effects: Allocates digest state.
proc ::tclllamaRegistryHash::streamInit {provider} {
    if {$provider} {
        return [::sha256::init]
    }
    return [::sha2::SHA256Init]
}

##########
# ::tclllamaRegistryHash::streamUpdate
#
# Description: Add one binary chunk to a live digest context.
# Syntax: ::tclllamaRegistryHash::streamUpdate provider context bytes
# Arguments: provider - Original provider selection. context - Live digest. bytes - Byte array.
# Returns: Provider update result, unused by registry and catalog callers.
# Errors: Provider errors propagate.
# Side effects: Updates digest state.
proc ::tclllamaRegistryHash::streamUpdate {provider context bytes} {
    if {$provider} {
        return [::sha256::update $context $bytes]
    }
    return [::sha2::SHA256Update $context $bytes]
}

##########
# ::tclllamaRegistryHash::streamFinal
#
# Description: Consume a digest context and encode its SHA-256.
# Syntax: ::tclllamaRegistryHash::streamFinal provider context
# Arguments: provider - Original provider selection. context - Live digest.
# Returns: Lowercase hexadecimal SHA-256.
# Errors: Provider errors propagate. Callers must retire the context even on failure.
# Side effects: Finalizes provider state.
proc ::tclllamaRegistryHash::streamFinal {provider context} {
    if {$provider} {
        return [::sha256::final $context]
    }
    return [binary encode hex [::sha2::SHA256Final $context]]
}

##########
# ::tclllamaRegistryHash::hashBytes
#
# Description: Compute the SHA-256 digest of bytes already read by a caller.
# Syntax: ::tclllamaRegistryHash::hashBytes bytes useFastSha256
# Arguments: bytes - Tcl byte array. useFastSha256 - Boolean provider selection.
# Returns: Lowercase hexadecimal digest string.
# Errors: Propagates provider errors.
# Side effects: Allocates and finalizes a transient hashing context if required.
# Dependencies: The selected SHA-256 provider.
proc ::tclllamaRegistryHash::hashBytes {bytes useFastSha256} {
    if {$useFastSha256} {
        set context [::sha256::init]
        try {
            ::sha256::update $context $bytes
        } on error {message options} {
            catch {::sha256::final $context}
            return -options $options $message
        }
        return [::sha256::final $context]
    }
    set context [::sha2::SHA256Init]
    try {
        ::sha2::SHA256Update $context $bytes
    } finally {
        set hash [::sha2::SHA256Final $context]
    }
    return [binary encode hex $hash]
}


##########
# ::tclllamaRegistryHash::blobFilename
#
# Description: Map a registry digest to the existing blob filename spelling.
# Syntax: ::tclllamaRegistryHash::blobFilename digest
# Arguments: digest - Digest string already validated to the caller's contract.
# Returns: String with each colon replaced by a hyphen.
# Errors: None expected.
# Side effects: None.
proc ::tclllamaRegistryHash::blobFilename {digest} {
    return [string map {: -} $digest]
}
