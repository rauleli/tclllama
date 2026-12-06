# ========================================================================
# registry_wire.tcl
# Project: Tcl-Llama
# Module: Isolated registry HTTP transport
# License: MIT (repository LICENSE).
# Description: Run bounded, direct registry requests in an operation-owned interpreter.
# Public API: None.
# Dependencies: Tcl 8.6, Tcl HTTP 2.9.8, Tcl TLS 1.7.22 and OpenSSL CLI (HTTPS).
# Files: HTTPS reads the selected CA bundle. Requests can read a shared binary channel.
# Configuration: See MODEL_CATALOG.md for the catalog TLS trust options.
# Lifecycle: The catalog owns this interpreter, its HTTP tokens and sockets.
# Restrictions: Direct connections only. HTTP bodies use identity framing.
# ========================================================================

package require Tcl 8.6
package require http 2.9.8
source [file join [file dirname [info script]] registry_tls.tcl]

##########
##########
## Namespace: ::registryWire
## Description: Private HTTP setup, TLS verification and request handlers.
## Public API: None.
## Internal groups: TLS and bounded HTTP IO.
## State: One active request per interpreter.
## Dependencies: Tcl HTTP, Tcl TLS and OpenSSL.
## Lifecycle: Destroyed on operation exit.
## Restrictions: Do not expose raw HTTP or TLS diagnostics in caller results.
namespace eval ::registryWire {
    namespace export {}
    variable failure {}
    variable bytes 0
    variable body {}
    variable framing {}
    variable idleTimer {}
}

# No HTTP proxy state, cookies, debugging or connection pool is inherited.
::http::config -proxyfilter {apply {{host} {return {}}}} -zip 0

##########
# ::registryWire::https
#
# Description: Configure HTTPS only in this interpreter.
# Syntax: ::registryWire::https trustPath
# Arguments: trustPath - Explicit readable CA bundle.
# Returns: Empty string.
# Errors: Missing TLS support.
# Side effects: Registers the secure HTTP socket constructor.
proc ::registryWire::https {trustPath} {
    package require tls 1.7.22
    ::http::register https 443 [list ::tclllamaRegistryTls::secureSocket $trustPath]
    return {}
}

##########
# ::registryWire::validateFraming
#
# Description: Get the announced byte count and refuse ambiguous or encoded bodies.
# Syntax: ::registryWire::validateFraming headers limit required
# Arguments: headers - HTTP header pairs. limit - Maximum bytes. required - Require Content-Length.
# Returns: Announced bytes or empty when permitted.
# Errors: FRAMING or LENGTH.
# Side effects: None.
proc ::registryWire::validateFraming {headers limit required} {
    set length {}
    foreach {name value} $headers {
        switch -exact -- [string tolower $name] {
            content-length {
                if {$length ne {} || ![regexp {^(0|[1-9][0-9]{0,18})$} $value]} {
                    error FRAMING
                }
                set length $value
            }
            content-encoding {
                if {![string equal -nocase $value identity]} {
                    error FRAMING
                }
            }
            content-range -
            transfer-encoding {
                error FRAMING
            }
        }
    }
    if {$required && $length eq {}} {
        error FRAMING
    }
    if {$length ne {} && $length > $limit} {
        error LENGTH
    }
    return $length
}

##########
# ::registryWire::receive
#
# Description: Consume at most one bounded block, streaming successful GET bytes when requested.
# Syntax: ::registryWire::receive method limit stream idleTimeout socket token
# Arguments: method, limit - Request method and success byte limit. stream - Stream GET body flag.
#    idleTimeout - Read idle bound. socket, token - Tcl HTTP callback data.
# Returns: Bytes consumed.
# Errors: Aborts the active request for framing, length or sink failure.
# Side effects: Writes to the registered sink or the bounded response buffer.
proc ::registryWire::receive {method limit stream idleTimeout socket token} {
    variable failure
    variable bytes
    variable body
    variable framing
    variable idleTimer
    set successfulGet [expr {$method eq {GET} && [::http::ncode $token] eq {200}}]
    if {!$successfulGet} {
        set limit 65536
    }
    if {$successfulGet && $framing eq {}} {
        if {[catch {
            validateFraming [::http::meta $token] $limit 1
        } length]} {
            set failure $length
            error "invalid registry response body"
        }
        set framing [list $length]
    }
    set data [read $socket [expr {min(65536, $limit - $bytes + 1)}]]
    set length [string length $data]
    incr bytes $length
    if {$bytes > $limit} {
        set failure LENGTH
        error "registry response exceeds its limit"
    }
    if {$successfulGet && $stream && $length > 0} {
        after cancel $idleTimer
        set idleTimer [after $idleTimeout [list ::http::reset $token timeout]]
        if {[catch {::registrySink $data $bytes} message details]} {
            set code [dict get $details -errorcode]
            if {$code in {{TCLLLAMA PULL CALLBACK} {TCLLLAMA PULL CANCELLED}}} {
                set failure [lrange $code 1 end]
            } else {
                set failure {PULL STORAGE}
            }
            error "registry response sink stopped"
        }
    } elseif {$successfulGet} {
        append body $data
    }
    return $length
}

##########
# ::registryWire::uploadProgress
#
# Description: Forward upload counts while shielding the event loop from callback errors.
# Syntax: ::registryWire::uploadProgress token total current
# Arguments: token, total, current - Tcl HTTP upload progress arguments.
# Returns: Empty string.
# Errors: Callback failure resets the request and is reported to the caller.
# Side effects: Calls the parent interpreter's progress alias.
proc ::registryWire::uploadProgress {token total current} {
    variable failure
    if {[catch {::registryProgress $current}]} {
        set failure CALLBACK
        ::http::reset $token error
    }
    return {}
}

##########
# ::registryWire::uploadStart
#
# Description: Start a new wire-body count before writing request headers.
# Syntax: ::registryWire::uploadStart
# Arguments: None.
# Returns: Empty string.
# Errors: Reports a redacted callback failure.
# Side effects: Invokes the progress alias with zero bytes.
proc ::registryWire::uploadStart {} {
    variable failure
    if {[catch {::registryProgress 0}]} {
        set failure CALLBACK
        error "registry upload stopped"
    }
    return {}
}

##########
# ::registryWire::request
#
# Description: Send one request, returning only structured responses or fixed failure symbols.
# Syntax: ::registryWire::request method url headers channel payload timeout limit stream
# Arguments: method, url, headers - Validated request. channel - Shared upload channel or empty.
#    payload - Small binary request body. timeout, limit - Deadline in milliseconds and body limit.
#    stream - Stream the GET body through an alias.
# Returns: An error symbol or a dictionary containing status, headers, body and byte count.
# Errors: No raw exception details leave the transport.
# Side effects: Owns and cleans a Tcl HTTP token. Rewinds the shared upload channel.
proc ::registryWire::request {method url headers channel payload timeout limit stream} {
    set ::tclllamaRegistryTls::failed 0
    variable failure {}
    variable bytes 0
    variable body {}
    variable framing {}
    variable idleTimer {}

    set token {}
    try {
        set flags {}
        if {$channel ne {}} {
            uploadStart
            seek $channel 0 start
            lappend flags -querychannel $channel -queryblocksize 65536 \
                -queryprogress ::registryWire::uploadProgress
        } elseif {$payload ne {}} {
            lappend flags -query $payload
        } elseif {$method eq {POST}} {
            lappend headers Content-Length 0
        }
        set token [::http::geturl $url -method $method -validate [expr {$method eq {HEAD}}] \
            -keepalive 0 -binary 1 \
            -timeout $timeout -headers [linsert $headers 0 Accept-Encoding identity] \
            -handler [list ::registryWire::receive $method $limit $stream \
                [expr {min($timeout, 30000)}]] {*}$flags]
        if {$failure ne {}} {
            return [list $failure]
        }
        if {[::http::status $token] ne {ok} || [::http::ncode $token] eq {}} {
            return [list [expr {$::tclllamaRegistryTls::failed ? {TLS} : {TRANSPORT}}]]
        }
        set status [::http::ncode $token]
        set meta [::http::meta $token]
        if {$method eq {GET} && $status eq {200}} {
            if {[catch {validateFraming $meta $limit 1} length]} {
                return [list $length]
            }
            if {$length != $bytes} {
                return {TRANSPORT}
            }
        }
        return [list OK [dict create status $status headers $meta body $body bytes $bytes]]
    } on error {} {
        if {$failure ne {}} {
            return [list $failure]
        }
        return [list [expr {$::tclllamaRegistryTls::failed ? {TLS} : {TRANSPORT}}]]
    } finally {
        after cancel $idleTimer
        if {$token ne {}} {
            catch {::http::cleanup $token}
        }
        set body {}
    }
}
