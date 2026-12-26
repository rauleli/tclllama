# ========================================================================
# registry_tls.tcl
# Project: Tcl-Llama
# Module: Registry TLS trust and endpoint identity
# License: MIT (repository LICENSE).
# Description: Enforce certificate chain and server-name validation for registry sockets.
# Public API: Internal to catalog and legacy registry HTTP clients.
# Dependencies: Tcl TLS 1.7.22 and OpenSSL CLI.
# Files: Reads a selected or system PEM trust bundle.
# Lifecycle: The calling HTTP client owns the socket.
# Restrictions: TLS 1.2 and 1.3. There is no verification override.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllamaRegistryTls
## Description: Internal TLS configuration and verification callbacks.
## Public API: None.
## Internal groups: Trust file selection, TLS socket factory and leaf validation.
## State: Verification failure flag for the owning HTTP interpreter.
## Dependencies: Tcl TLS and OpenSSL.
## Lifecycle: The owning HTTP client controls configuration and sockets.
## Restrictions: Certificate errors abort the handshake.
namespace eval ::tclllamaRegistryTls {
    namespace export {}
    variable failed 0
}

##########
# ::tclllamaRegistryTls::trustBundle
#
# Description: Select and check the caller's bundle or a supported system bundle.
# Syntax: ::tclllamaRegistryTls::trustBundle caFile
# Arguments: caFile - Explicit path or empty for system selection.
# Returns: Normalized readable PEM bundle path.
# Errors: TCLLLAMA REGISTRY TLS CONFIG.
# Side effects: Checks file metadata.
proc ::tclllamaRegistryTls::trustBundle {caFile} {
    if {$caFile eq {}} {
        foreach candidate {/etc/pki/tls/certs/ca-bundle.crt /etc/ssl/certs/ca-certificates.crt} {
            if {[file isfile $candidate] && [file readable $candidate]} {
                set caFile $candidate
                break
            }
        }
    }
    if {![file isfile $caFile] || ![file readable $caFile]} {
        throw {TCLLLAMA REGISTRY TLS CONFIG} "HTTPS requires a readable CA bundle"
    }
    return [file normalize $caFile]
}

##########
# ::tclllamaRegistryTls::verify
#
# Description: Require valid chains, then check the actual leaf's server identity.
# Syntax: ::tclllamaRegistryTls::verify host kind ?arg ...?
# Arguments: host - Expected DNS name or IPv4 address. kind, args - Tcl TLS callback data.
# Returns: OpenSSL verification decision, with leaf identity checked independently of SNI.
# Errors: Verification failures cause handshake rejection.
# Side effects: Records a non-sensitive failure indicator.
proc ::tclllamaRegistryTls::verify {host kind args} {
    variable failed
    if {$kind eq {error}} {
        set failed 1
    }
    if {$kind ne {verify}} {
        return 1
    }

    lassign $args channel depth certificate valid
    if {!$valid} {
        set failed 1
        return 0
    }
    if {$depth != 0} {
        return 1
    }
    set flag -checkhost
    set identity Hostname
    if {[regexp {^[0-9.]+$} $host]} {
        set flag -checkip
        set identity IP
    }
    # OpenSSL x509 may report a mismatch with a successful process exit.
    if {[catch {
        exec openssl x509 -noout $flag $host << [dict get $certificate certificate]
    } answer] || $answer ne "$identity $host does match certificate"} {
        set failed 1
        return 0
    }
    return 1
}

##########
# ::tclllamaRegistryTls::secureSocket
#
# Description: Dial with mandatory peer trust and identity verification.
# Syntax: ::tclllamaRegistryTls::secureSocket caFile ?-peer binding? ?socketOption ...? host port
# Arguments: caFile - Trusted bundle path or empty for the system bundle.
#    args - Optional checked {host port IPv4} binding, then Tcl HTTP socket arguments.
#    The TLS identity and SNI always use the requested host, never its pinned address.
# Returns: TLS channel for the requested authority.
# Errors: Missing TLS support or socket construction errors.
# Side effects: Opens a socket with DNS SNI and TLS 1.2 or TLS 1.3.
proc ::tclllamaRegistryTls::secureSocket {caFile args} {
    if {$caFile eq {}} {
        set caFile [trustBundle {}]
    }
    set host [lindex $args end-1]
    if {[lindex $args 0] eq {-peer}} {
        lassign [lindex $args 1] expected port address
        if {$host ne $expected || [lindex $args end] ne $port} {
            throw {TCLLLAMA REGISTRY TLS PEER} "unexpected storage authority"
        }
        set args [lreplace [lrange $args 2 end] end-1 end-1 $address]
    }
    set options [list -request 1 -require 1 -cafile $caFile \
        -ssl2 0 -ssl3 0 -tls1 0 -tls1.1 0 -tls1.2 1 -tls1.3 1 \
        -command [list ::tclllamaRegistryTls::verify $host]]
    if {![regexp {^[0-9.]+$} $host]} {
        lappend options -servername $host
    }
    return [::tls::socket {*}$options {*}$args]
}
