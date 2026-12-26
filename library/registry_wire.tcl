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
    variable checkpointTimer {}
    variable tlsCmd {}
    variable readLimits {idle 30000 block 65536}
    variable responseHeads {}
}

# No HTTP proxy state, cookies, debugging or connection pool is inherited.
::http::config -proxyfilter {apply {{host} {return {}}}} -zip 0

##########
# ::registryWire::https
#
# Description: Configure HTTPS only in this interpreter.
# Syntax: ::registryWire::https trustPath ?peer?
# Arguments: trustPath - Explicit readable CA bundle. peer - Optional storage dial binding.
# Returns: Empty string.
# Errors: Missing TLS support.
# Side effects: Registers the secure HTTP socket constructor.
proc ::registryWire::https {trustPath {peer {}}} {
    package require tls 1.7.22
    variable tlsCmd [list ::tclllamaRegistryTls::secureSocket $trustPath]
    if {$peer ne {}} {
        lappend tlsCmd -peer $peer
    }
    ::http::register https 443 $tlsCmd
    return {}
}

##########
# ::registryWire::boundedDial
#
# Description: Install a response-head guard above a connected TCP or TLS driver.
# Syntax: boundedDial dialCmd ?socketOption ...? host port
# Arguments: dialCmd - Original trusted socket prefix; args - Tcl HTTP socket arguments.
# Returns: Configured channel, owned by the HTTP token after return.
# Errors: Propagates dial and transform errors after closing any unclaimed channel.
# Side effects: Opens a socket and installs one read transform.
# Execution cycle: Called by Tcl HTTP once per direct checked connection.
proc ::registryWire::boundedDial {dialCmd args} {
    set channel [{*}$dialCmd {*}$args]
    try {
        chan push $channel ::registryWire::headGuard
    } on error {message details} {
        close $channel
        return -options $details $message
    }
    return $channel
}

##########
# ::registryWire::headGuard
#
# Description: Admit one canonical final HTTP head before passing body bytes through.
# Syntax: headGuard method handle ?data?
# Arguments: method, handle - Tcl reflected transform operation and identity;
#    args - Initialization mode or a binary read fragment.
# Returns: Supported operations on initialization, binary bytes on read or write, empty on finalization.
# Errors: Records LENGTH or FRAMING and stops the transport before exposing an invalid head.
# Side effects: Retains up to 32768 head octets in the operation-owned interpreter.
# Processing flow: P1. Own the transform state. P2. Bound and validate the head once.
# Execution cycle: Tcl invokes this above the socket or TLS channel. After admission all
#    subsequent reads pass through directly. Closing the channel retires partial state.
proc ::registryWire::headGuard {method handle args} {
    variable responseHeads
    variable failure

    # --- P1. Maintain one entry only while the head is incomplete
    switch -- $method {
        initialize {
            dict set responseHeads $handle {}
            return {initialize finalize read write}
        }
        finalize {
            dict unset responseHeads $handle
            return {}
        }
        write {return [lindex $args 0]}
    }

    # --- P2. Validate the complete head before passing it to Tcl HTTP
    set data [lindex $args 0]
    if {![dict exists $responseHeads $handle]} {
        return $data
    }
    set partial [dict get $responseHeads $handle]
    set previous [string length $partial]
    append partial $data
    set boundary [string first "\r\n\r\n" $partial [expr {max(0, $previous - 3)}]]
    if {$boundary + 4 > 32768 || ($boundary < 0 && [string length $partial] >= 32768)} {
        set failure LENGTH
        error "registry response head exceeds its limit"
    }
    if {$boundary < 0} {
        dict set responseHeads $handle $partial
        return {}
    }
    set head [string range $partial 0 [expr {$boundary - 1}]]
    if {![regexp {^HTTP/1\.[01] [2-5][0-9]{2}( |\r\n|$)} $head] ||
        [regexp {[\r\n]} [string map [list \r\n {}] $head]]} {
        set failure FRAMING
        error "invalid registry response head"
    }
    dict unset responseHeads $handle
    return [binary format a* $partial]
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
    variable readLimits
    set data [read $socket [expr {min([dict get $readLimits block], $limit - $bytes + 1)}]]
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
# ::registryWire::pollCancellation
#
# Description: Cancel one asynchronous HTTP request when the caller revokes work.
# Syntax: pollCancellation token
# Arguments: token - Active private Tcl HTTP token.
# Returns: Empty string.
# Errors: A checkpoint error maps to the fixed PULL CANCELLED disposition.
# Side effects: Resets the token or schedules its next checkpoint.
# Execution cycle: Every 25 ms while the wire event loop is waiting. Request cleanup
#    cancels the one outstanding timer before deleting the token.
proc ::registryWire::pollCancellation {token} {
    variable checkpointTimer {}
    variable failure
    if {[catch {::registryCheckpoint}]} {
        set failure {PULL CANCELLED}
        ::http::reset $token cancelled
    } else {
        set checkpointTimer [after 25 [list ::registryWire::pollCancellation $token]]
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
# Side effects: Owns and cleans a Tcl HTTP token and any checkpoint timer.
#    Rewinds the shared upload channel when supplied.
proc ::registryWire::request {method url headers channel payload timeout limit stream} {
    set ::tclllamaRegistryTls::failed 0
    variable failure {}
    variable bytes 0
    variable body {}
    variable framing {}
    variable idleTimer {}
    variable checkpointTimer {}
    variable tlsCmd
    variable readLimits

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
        set polling [expr {[namespace which ::registryCheckpoint] ne {}}]
        set initial [expr {$method eq "GET" && $stream && [dict exists $readLimits initial]}]
        set idle [expr {min($timeout, [dict get $readLimits idle])}]
        if {$polling || $initial} {
            ::http::register http 80 [list ::registryWire::boundedDial ::socket]
            if {$tlsCmd ne {}} {
                ::http::register https 443 [list ::registryWire::boundedDial $tlsCmd]
            }
            lappend flags -command ::list
        }
        set token [::http::geturl $url -method $method -validate [expr {$method eq {HEAD}}] \
            -keepalive 0 -binary 1 \
            -timeout $timeout -headers [linsert $headers 0 Accept-Encoding identity] \
            -handler [list ::registryWire::receive $method $limit $stream $idle] {*}$flags]
        if {$polling || $initial} {
            # An explicit idle budget also covers waiting for the first GET body block.
            if {$initial && $idleTimer eq {}} {
                set idleTimer [after $idle [list ::http::reset $token timeout]]
            }
            if {$polling} {
                pollCancellation $token
            }
            ::http::wait $token
        }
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
        after cancel $checkpointTimer
        if {$token ne {}} {
            catch {::http::cleanup $token}
        }
        set body {}
    }
}
