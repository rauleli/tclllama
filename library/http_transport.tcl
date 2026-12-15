# ========================================================================
# http_transport.tcl
# Project: Tcl-Llama
# Module: Event-driven HTTP/1.1 transport
# Version: 0.1.0
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Serve successive bounded HTTP requests on IPv4 loopback connections.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::tclllama::http::{listen, info, stop, forget, respond, beginStream,
#        send, finish, onCredit, abort}.
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6 core. The private HTTP socket module enables timed abort on Linux.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Loads http_wire.tcl, http_chunked.tcl and the socket module, when present,
#    from this package directory.
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    See DEFAULTS and HTTP_TRANSPORT.md for listener options and units.
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    package require tclllama::http 0.1.0
#    set listener [::tclllama::http::listen ::app::handle]
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Listen, stop admission, wait for confirmed releases, then forget.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    One interpreter per listener. Channels are private to the transport.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllama::http
## Description: Own listener instances, peer lifecycles and output credit.
## Public API: listen, info, stop, forget, respond, beginStream, send, finish, onCredit, abort.
## Internal groups: Listener management, timers, ingress, output and retirement.
## State: One dictionary per listener, with distinct listener, connection and request identifiers.
## Dependencies: Tcl core and the internal wire grammar and chunked decoder.
## Lifecycle: Stopping revokes production. Forget removes an empty stopped listener.
## Restrictions: Trusted callbacks only; no external operations on private channels.
namespace eval ::tclllama::http {
    namespace export listen info stop forget respond beginStream send finish onCredit abort
    variable listeners
    variable listenerSerial 0
    variable connectionSerial 0
    variable requestSerial 0
    variable timerSerial 0
    variable CREDIT_PREFIX_BYTES 4096
    variable DEFAULTS {
        port 0 eventCmd {} blobIngress {} peers 16 read 2048 header 4096 fields 24 line 1024 body 8192
        requestChunk 8192 chunkLine 1024 chunkCount 1024 chunkFraming 32768
        trailerLine 1024 trailerFields 16 trailerBytes 4096
        responseHeader 2048 responseFields 16 responseBody 8192 chunk 4096 output 12288
        headMs 900 bodyMs 900 responseMs 5000 streamMs 12000 stallMs 1000
        drainMs 1000 lingerMs 180 idleMs 5000 maxRequests 100 readAhead 8192
    }
}

source [file join [file dirname [::info script]] http_wire.tcl]
source [file join [file dirname [::info script]] http_chunked.tcl]
apply {{path} {
    if {[file exists $path]} {
        load $path Tclllamahttpsocket
    }
}} [file join [file dirname [::info script]] tclllama_http_socket[::info sharedlibextension]]


# ---------- Listeners and accounting ----------

##########
# ::tclllama::http::listen
#
# Description: Open one independent IPv4 loopback listener.
# Syntax: ::tclllama::http::listen handlerCmd ?options?
# Arguments: handlerCmd - Nonempty trusted request prefix; options - Dict of overrides.
# Returns: Listener ID; use info to obtain the actual port.
# Errors: Invalid limits or socket errors.
# Side effects: Allocates a server socket and registers its accept callback.
proc ::tclllama::http::listen {handlerCmd {options {}}} {
    variable DEFAULTS
    variable listeners
    variable listenerSerial
    if {![llength $handlerCmd]} {
        error "request callback must be a nonempty command prefix"
    }
    dict for {key value} $options {
        if {![dict exists $DEFAULTS $key]} {
            error "unknown listener option $key"
        }
        if {$key eq "blobIngress"} {
            if {$value eq {}} {
                continue
            }
            if {[lsort [dict keys $value]] ne {bodyMs bytes idleMs openCmd responseMs}
                || ![llength [dict get $value openCmd]]} {
                error "invalid binary ingress profile"
            }
            foreach {field maximum} {bytes 67108864 bodyMs 600000 idleMs 60000 responseMs 121000} {
                set number [dict get $value $field]
                if {![regexp {^[1-9][0-9]{0,8}$} $number] || $number > $maximum} {
                    error "invalid binary ingress limit $field"
                }
            }
        } elseif {$key eq "eventCmd"} {
            llength $value
        } elseif {![regexp {^(0|[1-9][0-9]{0,9})$} $value]
            || $value > 1073741824
            || ($value == 0 && $key ni {port body responseBody requestChunk chunkCount trailerFields})} {
            error "invalid limit $key"
        }
    }
    set limits [dict merge $DEFAULTS $options]
    if {[dict get $limits port] > 65535 || [dict get $limits peers] > 4096
        || [dict get $limits readAhead] > 1048576
        || [dict get $limits read] > 65536 || [dict get $limits header] > 1048576
        || [dict get $limits output] > 16777216 || [dict get $limits body] > 16777216
        || [dict get $limits requestChunk] > 16777216 || [dict get $limits chunkCount] > 65536
        || [dict get $limits chunkLine] > 8192 || [dict get $limits trailerLine] > 8192
        || [dict get $limits chunkFraming] > 1048576
        || [dict get $limits trailerFields] > 65536 || [dict get $limits trailerBytes] > 65536
        || [dict get $limits responseHeader] < 128
        || [dict get $limits read] < 16
        || [dict get $limits responseHeader]
            + max([dict get $limits responseBody], [dict get $limits chunk] + 16)
            > [dict get $limits output]} {
        error "inconsistent listener limits"
    }
    set listener [incr listenerSerial]
    set server [socket -server [list ::tclllama::http::accept $listener] \
        -myaddr 127.0.0.1 [dict get $limits port]]
    try {
        set port [lindex [chan configure $server -sockname] end]
        set listeners($listener) [dict create server $server port $port limits $limits \
            handlerCmd $handlerCmd peers {} accepted 0 requests 0 completed 0]
    } on error {message opts} {
        close $server
        return -options $opts $message
    }
    return $listener
}

##########
# ::tclllama::http::info
#
# Description: Snapshot listener occupancy and its per-peer measurements.
# Syntax: ::tclllama::http::info listener
# Arguments: listener - Listener ID.
# Returns: Dict with state, port, limits, occupancy and connection measurements,
#    including chunked ingress counters while a decoder is active.
# Errors: Unknown listener.
# Side effects: Collects current Tcl channel counts without exposing channel names.
proc ::tclllama::http::info {listener} {
    variable listeners
    set state $listeners($listener)
    set connections {}
    dict for {id peer} [dict get $state peers] {
        set decoder [dict get $peer decoder]
        set ingress [dict create decoded 0 partialFraming 0 framing 0 chunkState {}]
        if {$decoder ne {}} {
            set ingress [dict create decoded [dict get $decoder decoded] \
                partialFraming [string length [dict get $decoder line]] \
                framing [dict get $decoder framing] chunkState [dict get $decoder stage]]
        }
        set ahead [string length [dict get $peer ahead]]
        set retained [expr {$ahead + [string length [dict get $peer buffer]]
            + [string length [dict get $peer staged]] + [dict get $peer headSize]
            + [dict get $ingress partialFraming]}]
        set phase [dict get $peer phase]
        set input 0
        set output [dict get $peer pending]
        if {$phase ne "unconfirmed"} {
            set channel [dict get $peer channel]
            set input [chan pending input $channel]
            set output [expr {max(0, [chan pending output $channel])}]
        }
        set active [expr {$phase ni {idle between retired closing unconfirmed} ? $id : {}}]
        dict set connections [dict get $peer connection] [dict create phase $phase \
            request $active requests [dict get $peer requests] ahead $ahead \
            readPaused [dict get $peer readPaused] readEof [dict get $peer readEof] \
            retained $retained creditPrefixBytes [string bytelength [dict get $peer creditCmd]] \
            pending $output pendingInput $input \
            peak [dict get $peer peak] blocked [dict get $peer blocked] \
            drainExpired [dict get $peer drainExpired] \
            timers [dict size [dict get $peer timers]] ingress $ingress]
    }
    set occupied [dict size $connections]
    set phase listening
    if {[dict get $state server] eq {}} {
        set phase [expr {$occupied ? "stopping" : "stopped"}]
    }
    return [dict create state $phase address 127.0.0.1 port [dict get $state port] \
        limits [dict remove [dict get $state limits] eventCmd blobIngress] \
        occupied $occupied connections $connections accepted [dict get $state accepted] \
        requests [dict get $state requests] completed [dict get $state completed]]
}

##########
# ::tclllama::http::stop
#
# Description: Stop accepting and retire any current application relationships.
# Syntax: ::tclllama::http::stop listener
# Arguments: listener - Listener ID.
# Returns: Number of connections still occupying slots.
# Errors: Listener close errors.
# Side effects: Revokes output credit and initiates peer retirement.
proc ::tclllama::http::stop {listener} {
    variable listeners
    if {![::info exists listeners($listener)]} {
        return 0
    }
    set server [dict get $listeners($listener) server]
    if {$server ne {}} {
        close $server
        dict set listeners($listener) server {}
    }
    foreach id [dict keys [dict get $listeners($listener) peers]] {
        endPeer $listener $id stopped
    }
    if {![::info exists listeners($listener)]} {
        return 0
    }
    return [dict size [dict get $listeners($listener) peers]]
}

##########
# ::tclllama::http::forget
#
# Description: Discard a stopped listener whose slots have all been released.
# Syntax: ::tclllama::http::forget listener
# Arguments: listener - Listener ID.
# Returns: Empty string.
# Errors: Running or occupied listener.
# Side effects: Removes its configuration and callbacks.
proc ::tclllama::http::forget {listener} {
    variable listeners
    if {[::info exists listeners($listener)]} {
        if {[dict get $listeners($listener) server] ne {}
            || [dict size [dict get $listeners($listener) peers]]} {
            error "listener is still running or occupied"
        }
        unset listeners($listener)
    }
    return {}
}

##########
# ::tclllama::http::emit
#
# Description: Report a state transition with the current state already recorded.
# Syntax: ::tclllama::http::emit listener event id detail
# Arguments: listener - Listener ID; event - Event name; id - Request or connection ID;
#    detail - Event-specific value.
# Returns: Empty string.
# Errors: Observer errors are contained.
# Side effects: Calls the trusted observer synchronously and allows reentrant public calls.
# Execution cycle: The calling operation resumes after the observer; nested notifier loops are
#    unsupported.
proc ::tclllama::http::emit {listener event id detail} {
    variable listeners
    set eventCmd [dict get $listeners($listener) limits eventCmd]
    if {[llength $eventCmd]} {
        catch {{*}$eventCmd $listener $event $id $detail}
    }
    return {}
}

##########
# ::tclllama::http::accept
#
# Description: Admit a private binary channel when a listener slot is available.
# Syntax: ::tclllama::http::accept listener channel address remotePort
# Arguments: listener - Listener ID; channel - Socket; address and remotePort - Peer endpoint.
# Returns: Empty string.
# Errors: Configuration failures close the rejected channel.
# Side effects: Registers one readable callback and the head deadline.
# Execution cycle: The Tcl socket notifier calls this once per accepted socket.
proc ::tclllama::http::accept {listener channel address remotePort} {
    variable listeners
    variable connectionSerial
    variable requestSerial
    if {![::info exists listeners($listener)] || [dict get $listeners($listener) server] eq {}} {
        close $channel
        return {}
    }
    set limits [dict get $listeners($listener) limits]
    if {$address ne "127.0.0.1"
        || [dict size [dict get $listeners($listener) peers]] >= [dict get $limits peers]} {
        close $channel
        emit $listener refused 0 capacity
        return {}
    }
    if {[catch {chan configure $channel -translation binary -blocking 0 -buffering none \
        -buffersize [dict get $limits read]}]} {
        close $channel
        emit $listener refused 0 configuration
        return {}
    }
    set connection c[incr connectionSerial]
    set id r[incr requestSerial]
    dict set listeners($listener) peers $id [dict create channel $channel connection $connection \
        phase head buffer {} request {} decoder {} headSize 0 method {} staged {} timers {} \
        pending 0 peak 0 blocked 0 creditCmd {} drainExpired 0 requests 0 ahead {} \
        readEof 0 readPaused 0 closeReason {} streamOverride {}]
    dict incr listeners($listener) accepted
    chan event $channel readable [list ::tclllama::http::readable $listener $id]
    arm $listener $id phase headMs
    emit $listener accepted $connection [dict size [dict get $listeners($listener) peers]]
    return {}
}

##########
# ::tclllama::http::phaseOf
#
# Description: Look up an identity in its original listener.
# Syntax: ::tclllama::http::phaseOf listener id
# Arguments: listener and id - Listener and current request generation.
# Returns: Phase or empty string for stale or foreign IDs.
# Errors: None expected.
# Side effects: None.
proc ::tclllama::http::phaseOf {listener id} {
    variable listeners
    if {[::info exists listeners($listener)] && [dict exists $listeners($listener) peers $id]} {
        return [dict get $listeners($listener) peers $id phase]
    }
    return {}
}


# ---------- Deadlines and retirement ----------

##########
# ::tclllama::http::cancelTimer
#
# Description: Cancel one scheduled action and remove its token.
# Syntax: ::tclllama::http::cancelTimer listener id key
# Arguments: listener and id - Live record; key - Timer kind.
# Returns: Empty string.
# Errors: Internal record must exist.
# Side effects: Cancels a Tcl timer if present.
proc ::tclllama::http::cancelTimer {listener id key} {
    variable listeners
    if {[dict exists $listeners($listener) peers $id timers $key]} {
        after cancel [lindex [dict get $listeners($listener) peers $id timers $key] 1]
        dict unset listeners($listener) peers $id timers $key
    }
    return {}
}

##########
# ::tclllama::http::arm
#
# Description: Replace a named deadline using the configured interval.
# Syntax: ::tclllama::http::arm listener id key limit ?milliseconds?
# Arguments: listener and id - Live generation; key - Timer kind; limit - Interval key
#    or empty for the next notifier turn; milliseconds - Optional explicit delay override.
# Returns: Empty string.
# Errors: Internal keys must exist.
# Side effects: Schedules a one-shot Tcl timer.
proc ::tclllama::http::arm {listener id key limit {milliseconds {}}} {
    variable listeners
    variable timerSerial
    cancelTimer $listener $id $key
    if {$milliseconds eq {}} {
        set milliseconds [expr {$limit eq {} ? 0 : [dict get $listeners($listener) limits $limit]}]
    }
    set receipt [incr timerSerial]
    set token [after $milliseconds [list ::tclllama::http::expire $listener $id $key $receipt]]
    dict set listeners($listener) peers $id timers $key [list $receipt $token]
    return {}
}

##########
# ::tclllama::http::expire
#
# Description: Execute a scheduled action only for its original timer receipt.
# Syntax: ::tclllama::http::expire listener id key receipt
# Arguments: listener and id - Scheduled generation; key - Timer kind; receipt - Schedule ID.
# Returns: Empty string.
# Errors: Stale identities are ignored.
# Side effects: Advances reuse, notifies credit or handles a phase deadline. May abort TCP
#    after the retired drain deadline.
# Execution cycle: The notifier invokes this once; no rescheduling occurs here.
proc ::tclllama::http::expire {listener id key receipt} {
    variable listeners
    set phase [phaseOf $listener $id]
    if {$phase eq {} || ![dict exists $listeners($listener) peers $id timers $key]
        || $receipt != [lindex [dict get $listeners($listener) peers $id timers $key] 0]} {
        return {}
    }
    dict unset listeners($listener) peers $id timers $key
    switch -- $key {
        next {nextRequest $listener $id}
        credit {notifyCredit $listener $id}
        ingressCredit {resumeIngress $listener $id}
        ingressIdle {failRequest $listener $id 408}
        linger {
            release $listener $id
        }
        retire {
            dict set listeners($listener) peers $id drainExpired 1
            set peer [dict get $listeners($listener) peers $id]
            emit $listener drainExpired [dict get $peer connection] [dict get $peer pending]
            if {[namespace which ::tclllama::http::abortSocket] ne {}} {
                release $listener $id 1
            }
        }
        stall {
            endPeer $listener $id writeTimeout
        }
        phase {
            switch -- $phase {
                idle {endPeer $listener $id idleTimeout}
                head - body {failRequest $listener $id 408}
                response - prepared {failRequest $listener $id 503}
                stream {endPeer $listener $id streamTimeout}
                drain {endPeer $listener $id drainTimeout}
            }
        }
    }
    return {}
}

##########
# ::tclllama::http::release
#
# Description: Close synchronously after drain or abort a retired TCP peer at its deadline.
# Syntax: ::tclllama::http::release listener id ?abortive?
# Arguments: listener and id - Retired or closing connection.
#    abortive - 1 to use the native abort for a retired connection, default 0.
# Returns: Empty string.
# Errors: Failed confirmation leaves the slot occupied.
# Side effects: Cancels events and frees the slot only after confirmed close.
proc ::tclllama::http::release {listener id {abortive 0}} {
    variable listeners
    set phase [phaseOf $listener $id]
    if {$phase ni {retired closing} || ($abortive && $phase ne "retired")} {
        return {}
    }
    set channel [dict get $listeners($listener) peers $id channel]
    if {!$abortive && ([catch {chan pending output $channel} pending]
        || ($pending != 0 && !($phase eq "closing" && $pending == -1)))} {
        return {}
    }
    chan event $channel readable {}
    if {$phase ne "closing"} {
        chan event $channel writable {}
    }
    cancelTimers $listener $id
    set connection [dict get $listeners($listener) peers $id connection]
    if {[catch {
        if {$abortive} {
            ::tclllama::http::abortSocket $channel
        } else {
            # A drained write half reports -1. Blocking mode cancels background flush.
            chan configure $channel -blocking 1
            close $channel
        }
    }]} {
        dict set listeners($listener) peers $id phase unconfirmed
        emit $listener unconfirmed $connection close
        return {}
    }
    dict unset listeners($listener) peers $id
    emit $listener released $connection [dict size [dict get $listeners($listener) peers]]
    return {}
}

##########
# ::tclllama::http::cancelTimers
#
# Description: Invalidate all scheduled actions for a live generation.
# Syntax: ::tclllama::http::cancelTimers listener id
# Arguments: listener and id - Live generation.
# Returns: Empty string.
# Errors: Internal generation must exist.
# Side effects: Cancels Tcl timers and discards their receipts.
proc ::tclllama::http::cancelTimers {listener id} {
    variable listeners
    foreach entry [dict values [dict get $listeners($listener) peers $id timers]] {
        after cancel [lindex $entry 1]
    }
    dict set listeners($listener) peers $id timers {}
    return {}
}

##########
# ::tclllama::http::endRequest
#
# Description: Revoke response authority and notify the consumer once.
# Syntax: ::tclllama::http::endRequest listener id phase reason pending
# Arguments: listener and id - Current generation; phase - between or retired;
#    reason - End observation; pending - Current Tcl output octets.
# Returns: Empty string.
# Errors: Internal generation must exist; observer errors are contained.
# Side effects: Cancels events, drops request and credit state, and may invoke the observer.
proc ::tclllama::http::endRequest {listener id phase reason pending} {
    variable listeners
    closeIngress $listener $id
    set peer [dict get $listeners($listener) peers $id]
    set channel [dict get $peer channel]
    chan event $channel readable {}
    chan event $channel writable {}
    cancelTimers $listener $id
    dict set listeners($listener) peers $id [dict replace $peer phase $phase pending $pending \
        timers {} request {} decoder {} buffer {} staged {} headSize 0 creditCmd {} readPaused 0 streamOverride {}]
    if {[dict get $peer phase] ni {idle between}} {
        emit $listener ended $id [list $reason [dict get $peer peak] [dict get $peer blocked] \
            $pending [dict get $peer connection]]
    }
    return {}
}

##########
# ::tclllama::http::endPeer
#
# Description: Permanently retire the physical connection, preserving unconfirmed output.
# Syntax: ::tclllama::http::endPeer listener id reason
# Arguments: listener and id - Current generation; reason - Request or connection end observation.
# Returns: Empty string.
# Errors: Stale and already retired generations are ignored.
# Side effects: Revokes request state, then reports retirement before any physical release.
# Processing flow: P1. Revoke request authority. P2. Select the physical close path.
proc ::tclllama::http::endPeer {listener id reason} {
    variable listeners
    if {[phaseOf $listener $id] in {{} retired closing unconfirmed}} {
        return {}
    }
    # --- P1. Revoke authority before any observer can reenter
    set peer [dict get $listeners($listener) peers $id]
    set channel [dict get $peer channel]
    set pending [chan pending output $channel]
    set retirement $reason
    if {$reason eq "complete"} {
        set retirement [dict get $peer closeReason]
        if {$retirement eq {}} {
            set retirement peerEof
        }
    }
    dict set listeners($listener) peers $id ahead {}
    endRequest $listener $id retired $reason $pending
    emit $listener retired [dict get $peer connection] [list $pending $retirement]

    # --- P2. Recover the slot only when the driver permits a confirmed close
    if {$pending} {
        arm $listener $id retire drainMs
        chan event $channel writable [list ::tclllama::http::writable $listener $id]
        if {![chan eof $channel]} {
            chan event $channel readable [list ::tclllama::http::readable $listener $id]
        }
    } elseif {$reason in {complete rejected} && ![chan eof $channel]
        && ![catch {chan close $channel write}]} {
        dict set listeners($listener) peers $id phase closing
        chan event $channel readable [list ::tclllama::http::readable $listener $id]
        arm $listener $id linger lingerMs
    } else {
        release $listener $id
    }
    return {}
}

##########
# ::tclllama::http::wantsClose
#
# Description: Check whether current response commitment should advertise closure.
# Syntax: ::tclllama::http::wantsClose listener id
# Arguments: listener and id - Current generation.
# Returns: Boolean.
# Errors: Internal generation must exist.
# Side effects: None.
proc ::tclllama::http::wantsClose {listener id} {
    variable listeners
    set peer [dict get $listeners($listener) peers $id]
    return [expr {[dict get $peer closeReason] ne {} || [dict get $listeners($listener) server] eq {}
        || ([dict get $peer readEof] && [dict get $peer ahead] eq {})}]
}

##########
# ::tclllama::http::completeResponse
#
# Description: Retire a fully framed response after Tcl output drains.
# Syntax: ::tclllama::http::completeResponse listener id
# Arguments: listener and id - Drained response generation.
# Returns: Empty string.
# Errors: Internal generation must exist.
# Side effects: Ends the request and defers admission or permanently retires the connection.
proc ::tclllama::http::completeResponse {listener id} {
    variable listeners
    dict incr listeners($listener) completed
    if {[wantsClose $listener $id]} {
        set reason [dict get $listeners($listener) peers $id closeReason]
        endPeer $listener $id [expr {$reason eq "rejected" ? "rejected" : "complete"}]
    } else {
        endRequest $listener $id between complete 0
        if {[phaseOf $listener $id] eq "between"} {
            arm $listener $id next {}
        }
    }
    return {}
}

##########
# ::tclllama::http::nextRequest
#
# Description: Transfer the same channel to a new, independent request generation.
# Syntax: ::tclllama::http::nextRequest listener id
# Arguments: listener and id - Completed generation awaiting turnover.
# Returns: Empty string.
# Errors: Stale or stopped generations cannot admit work.
# Side effects: Checks pending socket errors, then replaces the internal generation without
#    releasing the physical slot.
# Execution cycle: Deferred until the previous response and end observer have returned.
proc ::tclllama::http::nextRequest {listener id} {
    variable listeners
    variable requestSerial
    if {[phaseOf $listener $id] ne "between"} {
        return {}
    }
    set peer [dict get $listeners($listener) peers $id]
    set ahead [dict get $peer ahead]
    set atEof [dict get $peer readEof]
    set channel [dict get $peer channel]
    if {[catch {chan configure $channel -error} problem] || $problem ne {}} {
        endPeer $listener $id ioError
        return {}
    }
    set next r[incr requestSerial]
    dict unset listeners($listener) peers $id
    dict set listeners($listener) peers $next [dict replace $peer phase idle ahead {} \
        method {} peak 0 blocked 0]
    if {!$atEof} {
        chan event $channel readable [list ::tclllama::http::readable $listener $next]
    }
    if {$ahead eq {}} {
        arm $listener $next phase idleMs
    } else {
        startHead $listener $next $ahead $atEof
    }
    return {}
}


# ---------- Incremental input and dispatch ----------

##########
# ::tclllama::http::readable
#
# Description: Read a bounded block, preserving an exact and capped unparsed suffix.
# Syntax: ::tclllama::http::readable listener id
# Arguments: listener and id - Registered generation.
# Returns: Empty string.
# Errors: Socket errors retire delivery; malformed ingress is rejected.
# Side effects: Advances input, observes half-close or suspends read interest.
# Processing flow: P1. Limit the read. P2. Observe the channel. P3. Route the input.
# Execution cycle: The notifier calls this while readable; full lookahead suspends the callback
#    until turnover. Closing and retired connections discard input while observing EOF.
proc ::tclllama::http::readable {listener id} {
    variable listeners
    set phase [phaseOf $listener $id]
    if {$phase in {{} between unconfirmed}} {
        return {}
    }

    # --- P1. Limit suffix retained by the current generation
    set peer [dict get $listeners($listener) peers $id]
    set channel [dict get $peer channel]
    set limits [dict get $listeners($listener) limits]
    set limit [dict get $limits read]
    if {$phase eq "body" && [dict exists $peer sink]} {
        set limit [expr {min(8192, [dict get $limits readAhead])}]
    } elseif {$phase in {head idle} && [dict get $limits blobIngress] ne {}} {
        set limit [expr {min(8192, $limit)}]
    }
    set legacy [expr {[dict get $limits maxRequests] == 1}]
    set producing [expr {$phase in {response prepared stream drain}}]
    set retain [expr {$producing && [dict get $peer closeReason] eq {}}]
    set emptyHead [expr {$phase eq "head" && [dict get $peer buffer] eq {}}]
    unset peer
    if {$retain || (!$legacy && $phase in {idle head body})} {
        set ahead [string length [dict get $listeners($listener) peers $id ahead]]
        set room [expr {[dict get $limits readAhead] - $ahead}]
        set limit [expr {min($limit, $room)}]
    }
    if {!$limit} {
        return {}
    }

    # --- P2. Observe read failure and FIN independently of data
    if {[catch {chan configure $channel -error} problem] || $problem ne {}
        || [catch {read $channel $limit} bytes]} {
        chan event $channel readable {}
        if {$phase eq "closing"} {
            release $listener $id
        } elseif {$phase eq "retired"} {
            writable $listener $id
        } else {
            endPeer $listener $id ioError
        }
        return {}
    }
    set atEof [chan eof $channel]
    if {$atEof} {
        chan event $channel readable {}
        dict set listeners($listener) peers $id readEof 1
    }

    # --- P3. Feed only the active parser or retain raw lookahead
    switch -- $phase {
        closing {
            if {$atEof} {
                release $listener $id
            }
        }
        retired {
            if {$atEof} {
                writable $listener $id
            }
        }
        idle {startHead $listener $id $bytes $atEof}
        head - body {
            if {!$legacy && $atEof && $emptyHead && $bytes eq {}} {
                endPeer $listener $id peerEof
            } else {
                appendInput $listener $id $bytes $atEof
            }
        }
        default {
            if {$legacy && ($atEof || $bytes ne {})} {
                endPeer $listener $id [expr {$atEof ? "peerEof" : "extraInput"}]
            } elseif {$retain} {
                saveAhead $listener $id $bytes
            }
        }
    }
    return {}
}

##########
# ::tclllama::http::startHead
#
# Description: Start the next head deadline on the first admitted octet.
# Syntax: ::tclllama::http::startHead listener id bytes atEof
# Arguments: listener and id - Waiting generation; bytes - Raw input; atEof - FIN observed.
# Returns: Empty string.
# Errors: Input failures are handled by the active parser.
# Side effects: Replaces the idle deadline or retires on an empty FIN.
proc ::tclllama::http::startHead {listener id bytes atEof} {
    variable listeners
    if {$bytes ne {}} {
        dict set listeners($listener) peers $id phase head
        arm $listener $id phase headMs
        appendInput $listener $id $bytes $atEof
    } elseif {$atEof} {
        endPeer $listener $id peerEof
    }
    return {}
}

##########
# ::tclllama::http::saveAhead
#
# Description: Retain raw surplus within the read-ahead budget.
# Syntax: ::tclllama::http::saveAhead listener id bytes
# Arguments: listener and id - Current generation; bytes - At most the remaining read budget.
# Returns: Empty string.
# Errors: The caller must enforce the read budget.
# Side effects: Suspends read interest at capacity until the next request is admitted.
proc ::tclllama::http::saveAhead {listener id bytes} {
    variable listeners
    if {$bytes eq {}} {
        return {}
    }
    set ahead [dict get $listeners($listener) peers $id ahead]
    dict set listeners($listener) peers $id ahead {}
    append ahead $bytes
    dict set listeners($listener) peers $id ahead $ahead
    if {[string length $ahead] == [dict get $listeners($listener) limits readAhead]
        && ![dict get $listeners($listener) peers $id readEof]} {
        set channel [dict get $listeners($listener) peers $id channel]
        chan event $channel readable {}
        dict set listeners($listener) peers $id readPaused 1
    }
    return {}
}

##########
# ::tclllama::http::openIngress
#
# Description: Admit a trusted binary sink after validating the HTTP head.
# Syntax: openIngress listener id request profile
# Arguments: listener and id - Active peer. request - Framing metadata.
#    profile - Validated binary ingress limits and admission prefix.
# Returns: 1 for admission, 0 if the callback responded or failed.
# Errors: Admission exceptions are mapped to HTTP 500.
# Side effects: Arms independent absolute and inactivity deadlines.
# Execution cycle: Invoked once per eligible head. The admission prefix may send
#    a fixed error synchronously, or return one sink prefix without reentering Tcl.
proc ::tclllama::http::openIngress {listener id request profile} {
    variable listeners
    dict set listeners($listener) peers $id sink {}
    dict set listeners($listener) peers $id received 0
    set request [dict merge $request [dict create listener $listener id $id         connection [dict get $listeners($listener) peers $id connection]]]
    if {[catch {
        set sink [{*}[dict get $profile openCmd] $request $profile]
        set hasSink [llength $sink]
    }]} {
        failRequest $listener $id 500
        return 0
    }
    if {[phaseOf $listener $id] ne "body"} {
        return 0
    }
    if {!$hasSink} {
        failRequest $listener $id 500
        return 0
    }
    dict set listeners($listener) peers $id sink $sink
    arm $listener $id phase {} [dict get $profile bodyMs]
    arm $listener $id ingressIdle {} [dict get $profile idleMs]
    return 1
}

##########
# ::tclllama::http::offerIngress
#
# Description: Offer up to one decoded read and suspend socket reads until acknowledgment.
# Syntax: offerIngress listener id bytes complete delta
# Arguments: listener and id - Request generation; bytes - Bounded fragment;
#    complete - H2 accepted the exact final delimiter; delta - Raw read for idle accounting.
# Returns: 1 if accepted, 0 after failure.
# Errors: Sink failures reject with HTTP 500.
# Side effects: Resets inactivity on input, publishes data or EOF, and removes read interest.
# Execution cycle: Runs at most once per H2 parser turn. Framing-only reads require no credit.
proc ::tclllama::http::offerIngress {listener id bytes complete delta} {
    variable listeners
    if {$delta ne {}} {
        arm $listener $id ingressIdle {} [dict get $listeners($listener) limits blobIngress idleMs]
    }
    if {$bytes eq {} && !$complete} {
        return 1
    }
    set sink [dict get $listeners($listener) peers $id sink]
    if {[catch {{*}$sink offer [binary format a* $bytes] $complete}]} {
        failRequest $listener $id 500
        return 0
    }
    if {!$complete} {
        chan event [dict get $listeners($listener) peers $id channel] readable {}
        dict set listeners($listener) peers $id readPaused 1
        arm $listener $id ingressCredit {} 2
    }
    return 1
}

##########
# ::tclllama::http::resumeIngress
#
# Description: Restore read interest only after the sink releases the previous credit.
# Syntax: resumeIngress listener id
# Arguments: listener and id - Original request generation.
# Returns: Empty string.
# Errors: Sink failures reject with HTTP 500. Stale callbacks are ignored.
# Side effects: Restores readability or schedules another credit check.
# Execution cycle: One 2 ms timer at a time while backpressured. Closing the
#    ingress cancels the timer and invalidates its generation.
proc ::tclllama::http::resumeIngress {listener id} {
    variable listeners
    if {[phaseOf $listener $id] ne "body" || ![dict exists $listeners($listener) peers $id sink]} {
        return {}
    }
    set sink [dict get $listeners($listener) peers $id sink]
    if {[catch {{*}$sink credit} ready]} {
        failRequest $listener $id 500
    } elseif {$ready} {
        set channel [dict get $listeners($listener) peers $id channel]
        dict set listeners($listener) peers $id readPaused 0
        chan event $channel readable [list ::tclllama::http::readable $listener $id]
    } else {
        arm $listener $id ingressCredit {} 2
    }
    return {}
}

##########
# ::tclllama::http::closeIngress
#
# Description: Revoke a request's binary handoff and discard any unconsumed offer.
# Syntax: closeIngress listener id
# Arguments: listener and id - Active request generation.
# Returns: Empty string.
# Errors: Sink cleanup errors are contained.
# Side effects: Removes the sink and cancels its timers before invoking its cleanup.
# Execution cycle: Called by rejection, early response or retirement. Idempotent.
proc ::tclllama::http::closeIngress {listener id} {
    variable listeners
    if {[dict exists $listeners($listener) peers $id sink]} {
        set sink [dict get $listeners($listener) peers $id sink]
        dict unset listeners($listener) peers $id sink
        dict unset listeners($listener) peers $id received
        cancelTimer $listener $id ingressCredit
        cancelTimer $listener $id ingressIdle
        if {$sink ne {}} {
            catch {{*}$sink close}
        }
    }
    return {}
}

##########
# ::tclllama::http::appendInput
#
# Description: Parse one ingress fragment and confirm only a validated body boundary.
# Syntax: ::tclllama::http::appendInput listener id delta atEof
# Arguments: listener and id - Ingress identity; delta - Binary read; atEof - End-of-input flag.
# Returns: Empty string.
# Errors: Parser errors become HTTP responses.
# Side effects: Bounds retained input, optionally opens a sink, and completes ingress once.
# Processing flow: P1. Validate the head and select the ingress policy.
#    P2. Advance the selected framing. P3. Save surplus and deliver data or completion.
proc ::tclllama::http::appendInput {listener id delta atEof} {
    variable listeners
    set limits [dict get $listeners($listener) limits]

    # --- P1. Recognize and validate the complete head
    if {[phaseOf $listener $id] eq "head"} {
        set bytes [dict get $listeners($listener) peers $id buffer]
        set previous [string length $bytes]
        append bytes $delta
        set boundary [string first "\r\n\r\n" $bytes [expr {max(0, $previous - 3)}]]
        set maximum [dict get $limits header]
        if {$boundary + 4 > $maximum || ($boundary < 0 && [string length $bytes] >= $maximum)} {
            failRequest $listener $id 431
            return {}
        }
        if {$boundary < 0} {
            set newHead [string range $bytes [expr {max(0, $previous - 1)}] end]
            if {$atEof || [string index $bytes 0] eq "\n" || [regexp {[^\r]\n|\r[^\n]} $newHead]} {
                failRequest $listener $id 400
            } else {
                dict set listeners($listener) peers $id buffer $bytes
            }
            return {}
        }
        set port [dict get $listeners($listener) port]
        set head [string range $bytes 0 [expr {$boundary - 1}]]
        if {[catch {wire::parseHead $head $port $limits} request opts]} {
            set code [dict get $opts -errorcode]
            set status 500
            if {[lrange $code 0 1] eq {TCLLLAMA_HTTP REQUEST}} {
                set status [lindex $code 2]
            }
            failRequest $listener $id $status
            return {}
        }
        set delta [string range $bytes [expr {$boundary + 4}] end]
        unset bytes
        dict set listeners($listener) peers $id buffer {}
        set maximum [dict get $limits maxRequests]
        set sequence [expr {[dict get $listeners($listener) peers $id requests] + 1}]
        if {[dict get $request closeAfter]} {
            dict set listeners($listener) peers $id closeReason requestClose
        } elseif {$sequence == $maximum} {
            set reason [expr {$maximum == 1 ? "singleRequest" : "requestLimit"}]
            dict set listeners($listener) peers $id closeReason $reason
        }
        dict unset request closeAfter
        dict set listeners($listener) peers $id headSize [expr {$boundary + 4}]
        dict set listeners($listener) peers $id phase body
        arm $listener $id phase bodyMs
        set profile [dict get $limits blobIngress]
        if {$profile ne {} && [wire::blobPost [dict get $request method] [dict get $request target]]} {
            if {![openIngress $listener $id $request $profile]} {
                return {}
            }
            dict set limits body [dict get $profile bytes]
            if {[dict get $limits body] > 8192} {
                dict set limits requestChunk 1048576
                dict set limits chunkCount 4096
            }
        }
        if {[dict get $request framing] eq "chunked"} {
            set decoder [chunked::initialize $limits [dict get $request connectionFields]]
            dict set listeners($listener) peers $id decoder $decoder
        }
        dict unset request connectionFields
        dict set listeners($listener) peers $id request $request
    }

    # --- P2. Advance the selected framing
    set request [dict get $listeners($listener) peers $id request]
    set bytes [dict get $listeners($listener) peers $id buffer]
    dict set listeners($listener) peers $id buffer {}
    set streaming [dict exists $listeners($listener) peers $id sink]
    if {[dict get $request framing] eq "chunked"} {
        set consumed [receiveChunked $listener $id $delta $atEof bytes]
        if {$consumed == -2} {
            return {}
        }
        set complete [expr {$consumed >= 0}]
        if {$complete && !$streaming} {
            dict set request length [string length $bytes]
        }
    } else {
        set received [string length $bytes]
        if {$streaming} {
            set received [dict get $listeners($listener) peers $id received]
        }
        set remaining [expr {[dict get $request length] - $received}]
        set consumed [expr {min($remaining, [string length $delta])}]
        set complete [expr {$consumed == $remaining}]
        if {$atEof && !$complete} {
            failRequest $listener $id 400
            return {}
        }
        append bytes [string range $delta 0 [expr {$consumed - 1}]]
        if {$streaming} {
            dict set listeners($listener) peers $id received [expr {$received + $consumed}]
        }
    }

    # --- P3. Validate the boundary before signaling completion to a handler or sink
    set legacy [expr {[dict get $limits maxRequests] == 1}]
    if {$complete} {
        set surplus [string range $delta $consumed end]
        if {$legacy && $surplus ne {}} {
            failRequest $listener $id 400
            return {}
        }
        if {[dict get $listeners($listener) peers $id closeReason] eq {}} {
            saveAhead $listener $id $surplus
        }
    }
    if {$streaming} {
        if {![offerIngress $listener $id $bytes $complete $delta]} {
            return {}
        }
        if {$complete} {
            dispatch $listener $id $request 0
        }
    } elseif {$complete} {
        dict unset request framing
        dict set request body [binary format a* $bytes]
        dict set request listener $listener
        dict set request id $id
        dict set request connection [dict get $listeners($listener) peers $id connection]
        dispatch $listener $id $request
    } else {
        dict set listeners($listener) peers $id buffer $bytes
    }
    if {$legacy && $atEof && [phaseOf $listener $id] in {response prepared stream}} {
        endPeer $listener $id peerEof
    }
    return {}
}

##########
# ::tclllama::http::receiveChunked
#
# Description: Decode the current read and return its exact body boundary.
# Syntax: ::tclllama::http::receiveChunked listener id delta atEof bytesName
# Arguments: listener and id - Active peer; delta - Binary read; atEof - Input closure;
#    bytesName - Caller-owned body accumulator detached from the peer buffer.
# Returns: Count consumed on completion, -1 for incomplete, or -2 after rejection.
# Errors: Protocol failures are sent as HTTP errors; unexpected parser errors yield 500.
# Side effects: Updates the caller's accumulator and retains decoder state while incomplete.
proc ::tclllama::http::receiveChunked {listener id delta atEof bytesName} {
    variable listeners
    upvar 1 $bytesName decodedBody
    set decoder [dict get $listeners($listener) peers $id decoder]
    dict set listeners($listener) peers $id decoder {}
    try {
        set consumed [chunked::feed decoder decodedBody $delta $atEof]
    } trap {TCLLLAMA_HTTP REQUEST} {message opts} {
        failRequest $listener $id [lindex [dict get $opts -errorcode] 2]
        return -2
    } on error {message opts} {
        failRequest $listener $id 500
        return -2
    }
    if {[dict get $decoder stage] eq "complete"} {
        return $consumed
    }
    dict set listeners($listener) peers $id decoder $decoder
    return -1
}

##########
# ::tclllama::http::failRequest
#
# Description: Send an empty error response while headers remain uncommitted.
# Syntax: ::tclllama::http::failRequest listener id status
# Arguments: listener and id - Uncommitted peer; status - Final HTTP error code.
# Returns: Empty string.
# Errors: Write failures end delivery.
# Side effects: Discards partial ingress and staged headers, then reports rejection.
proc ::tclllama::http::failRequest {listener id status} {
    variable listeners
    if {[phaseOf $listener $id] ni {head body response prepared}} {
        return {}
    }
    closeIngress $listener $id
    dict set listeners($listener) peers $id phase response
    dict set listeners($listener) peers $id closeReason rejected
    dict set listeners($listener) peers $id ahead {}
    dict set listeners($listener) peers $id buffer {}
    dict set listeners($listener) peers $id request {}
    dict set listeners($listener) peers $id decoder {}
    dict set listeners($listener) peers $id headSize 0
    dict set listeners($listener) peers $id staged {}
    emit $listener rejected $id $status
    if {[phaseOf $listener $id] eq "response"
        && [catch {respond $listener $id $status {} {}}]} {
        endPeer $listener $id ioError
    }
    return {}
}

##########
# ::tclllama::http::responseDeadline
#
# Description: Set the route-specific precommit and subsequent stream deadline.
# Syntax: responseDeadline listener id milliseconds
# Arguments: listener and id - Request generation; milliseconds - Positive trusted delay.
# Returns: Empty string.
# Errors: Stale or already committed generations are ignored.
# Side effects: Replaces the precommit timer and records the stream interval for this request.
proc ::tclllama::http::responseDeadline {listener id milliseconds} {
    variable listeners
    if {[phaseOf $listener $id] eq "response"} {
        dict set listeners($listener) peers $id streamOverride $milliseconds
        arm $listener $id phase {} $milliseconds
    }
    return {}
}

##########
# ::tclllama::http::dispatch
#
# Description: Hand a copied request dictionary to the configured prefix.
# Syntax: ::tclllama::http::dispatch listener id request ?invoke?
# Arguments: listener and id - Request generation; request - Validated values.
#    invoke - Boolean, default 1, to call the buffered handler. For a sink, enter response only.
# Returns: Empty string.
# Errors: Handler failure yields 500 before commit or retirement after commit.
# Side effects: Arms the response deadline and relinquishes framing state.
# Execution cycle: Invoked synchronously on completion. The buffered handler may use public
#    calls or return before responding. An incremental sink already owns its delivery.
proc ::tclllama::http::dispatch {listener id request {invoke 1}} {
    variable listeners
    set method [dict get $request method]
    if {$method ni {GET HEAD POST PUT DELETE OPTIONS TRACE PATCH}} {
        failRequest $listener $id 501
        return {}
    }
    dict set listeners($listener) peers $id method $method
    set peer [dict get $listeners($listener) peers $id]
    dict incr peer requests
    dict set listeners($listener) peers $id $peer
    dict incr listeners($listener) requests
    dict set listeners($listener) peers $id phase response
    dict set listeners($listener) peers $id buffer {}
    dict set listeners($listener) peers $id request {}
    dict set listeners($listener) peers $id decoder {}
    dict set listeners($listener) peers $id headSize 0
    if {$invoke} {
        arm $listener $id phase responseMs
    } else {
        cancelTimer $listener $id ingressIdle
        responseDeadline $listener $id [dict get $listeners($listener) limits blobIngress responseMs]
    }
    set handlerCmd [dict get $listeners($listener) handlerCmd]
    emit $listener dispatched $id [list $method [dict get $request target]]
    if {!$invoke || [phaseOf $listener $id] ne "response"} {
        return {}
    }
    if {[catch {{*}$handlerCmd $request}]} {
        abort $listener $id
    }
    return {}
}


# ---------- Output, response state and credit ----------

##########
# ::tclllama::http::octetLength
#
# Description: Measure a binary-boundary value before framing it.
# Syntax: ::tclllama::http::octetLength bytes maximum
# Arguments: bytes - ByteArray or a string containing only octet-valued characters; maximum - Octet
#    limit.
# Returns: Length in octets.
# Errors: Oversize or non-octet values.
# Side effects: May inspect the string representation of the Tcl value.
proc ::tclllama::http::octetLength {bytes maximum} {
    set length [string length $bytes]
    if {$length > $maximum || [regexp {[^\u0000-\u00ff]} $bytes]} {
        error "expected bounded octets"
    }
    return $length
}

##########
# ::tclllama::http::respond
#
# Description: Validate and commit one final fixed response.
# Syntax: ::tclllama::http::respond listener id status headers body
# Arguments: listener and id - Uncommitted peer; status - Final code; headers - Flat field list;
#    body - Octets.
# Returns: accepted or closed.
# Errors: Invalid status, fields, body size or body prohibited by status.
# Side effects: Writes one frame and begins drain. Replaces any staged stream before commit.
proc ::tclllama::http::respond {listener id status headers body} {
    variable listeners
    set phase [phaseOf $listener $id]
    if {$phase ni {response prepared} &&
        !($phase eq "body" && $status >= 400 && [dict exists $listeners($listener) peers $id sink])} {
        return closed
    }
    set limits [dict get $listeners($listener) limits]
    set length [octetLength $body [dict get $limits responseBody]]
    set framing "Content-Length: $length"
    if {$status in {204 205 304} && $length} {
        error "status forbids response content"
    }
    if {$status in {204 304}} {
        set framing {}
    }
    set head [wire::responseHead $status $headers $framing $limits]
    if {$phase eq "body"} {
        closeIngress $listener $id
        dict set listeners($listener) peers $id closeReason rejected
    }
    set head [selectHead $listener $id $head]
    if {[dict get $listeners($listener) peers $id method] eq "HEAD"} {
        set body {}
    }
    dict set listeners($listener) peers $id phase drain
    dict set listeners($listener) peers $id staged {}
    dict set listeners($listener) peers $id creditCmd {}
    cancelTimer $listener $id credit
    arm $listener $id phase drainMs
    set result [writeFrame $listener $id [binary format a*a* $head $body]]
    if {$result eq "accepted" && ![dict get $listeners($listener) peers $id pending]} {
        completeResponse $listener $id
    }
    return $result
}

##########
# ::tclllama::http::beginStream
#
# Description: Select a final status and stage the chunked response head.
# Syntax: ::tclllama::http::beginStream listener id status headers
# Arguments: listener and id - Uncommitted peer; status - Final code; headers - Flat field list.
# Returns: accepted or closed.
# Errors: Invalid fields, final code or body-prohibited response.
# Side effects: Retains a capped ASCII head until the first send or finish.
proc ::tclllama::http::beginStream {listener id status headers} {
    variable listeners
    if {[phaseOf $listener $id] ne "response"} {
        return closed
    }
    if {$status in {204 205 304} || [dict get $listeners($listener) peers $id method] eq "HEAD"} {
        error "response does not support streaming content"
    }
    set limits [dict get $listeners($listener) limits]
    set head [wire::responseHead $status $headers "Transfer-Encoding: chunked" $limits]
    dict set listeners($listener) peers $id staged $head
    dict set listeners($listener) peers $id phase prepared
    return accepted
}

##########
# ::tclllama::http::selectHead
#
# Description: Select the Connection field at commitment, using a head sized for closure.
# Syntax: ::tclllama::http::selectHead listener id head
# Arguments: listener and id - Response generation; head - Generated ASCII head or empty.
# Returns: ASCII head with Connection: close only when closing; empty if already committed.
# Errors: Internal generation must exist.
# Side effects: None.
proc ::tclllama::http::selectHead {listener id head} {
    if {![wantsClose $listener $id]} {
        set head [string map [list "\r\nConnection: close\r\n" "\r\n"] $head]
    }
    return $head
}

##########
# ::tclllama::http::abort
#
# Description: Fail an application response at its current commitment point.
# Syntax: ::tclllama::http::abort listener id
# Arguments: listener and id - Request generation.
# Returns: Empty string.
# Errors: No action for stale, ingress or ended identities.
# Side effects: Sends 500 before commitment or stops a committed producer without writing a
#    terminator.
proc ::tclllama::http::abort {listener id} {
    switch -- [phaseOf $listener $id] {
        response - prepared {failRequest $listener $id 500}
        stream - drain {endPeer $listener $id handlerError}
    }
    return {}
}

##########
# ::tclllama::http::hasCredit
#
# Description: Check whether one new output frame can be admitted.
# Syntax: ::tclllama::http::hasCredit listener id
# Arguments: listener and id - Current producer.
# Returns: Boolean; records a blocked attempt and reports the first one.
# Errors: Channel must be owned by this transport.
# Side effects: May synchronously call the diagnostic observer.
proc ::tclllama::http::hasCredit {listener id} {
    variable listeners
    set channel [dict get $listeners($listener) peers $id channel]
    set pending [chan pending output $channel]
    if {!$pending} {
        return 1
    }
    set blocked [expr {[dict get $listeners($listener) peers $id blocked] + 1}]
    dict set listeners($listener) peers $id blocked $blocked
    if {$blocked == 1} {
        emit $listener backpressure $id $pending
    }
    return 0
}

##########
# ::tclllama::http::send
#
# Description: Offer a nonempty payload as one HTTP chunk.
# Syntax: ::tclllama::http::send listener id bytes
# Arguments: listener and id - Prepared or committed stream; bytes - Caller-owned octets.
# Returns: accepted, blocked or closed.
# Errors: Invalid size or non-octet value while open.
# Side effects: Admits a single bounded write when there is credit, committing headers on first
#    acceptance.
proc ::tclllama::http::send {listener id bytes} {
    variable listeners
    set phase [phaseOf $listener $id]
    if {$phase ni {prepared stream}} {
        return closed
    }
    set size [octetLength $bytes [dict get $listeners($listener) limits chunk]]
    if {!$size} {
        error "an application chunk must be nonempty"
    }
    if {![hasCredit $listener $id]} {
        return [expr {[phaseOf $listener $id] eq "stream" ? "blocked" : "closed"}]
    }
    set head [selectHead $listener $id [dict get $listeners($listener) peers $id staged]]
    if {$phase eq "prepared"} {
        dict set listeners($listener) peers $id staged {}
        dict set listeners($listener) peers $id phase stream
        arm $listener $id phase streamMs [dict get $listeners($listener) peers $id streamOverride]
    }
    set prefix "$head[format %x $size]\r\n"
    return [writeFrame $listener $id [binary format a*a*a* $prefix $bytes "\r\n"]]
}

##########
# ::tclllama::http::finish
#
# Description: Offer the terminal chunk, with headers if still staged.
# Syntax: ::tclllama::http::finish listener id
# Arguments: listener and id - Prepared or committed stream.
# Returns: accepted, blocked or closed.
# Errors: No error expected for a valid identity.
# Side effects: After acceptance, revokes credit and starts drain. A blocked finish may be retried.
proc ::tclllama::http::finish {listener id} {
    variable listeners
    if {[phaseOf $listener $id] ni {prepared stream}} {
        return closed
    }
    if {![hasCredit $listener $id]} {
        return [expr {[phaseOf $listener $id] eq "stream" ? "blocked" : "closed"}]
    }
    set head [selectHead $listener $id [dict get $listeners($listener) peers $id staged]]
    dict set listeners($listener) peers $id staged {}
    dict set listeners($listener) peers $id phase drain
    dict set listeners($listener) peers $id creditCmd {}
    cancelTimer $listener $id credit
    arm $listener $id phase drainMs
    set result [writeFrame $listener $id [binary format a* "${head}0\r\n\r\n"]]
    if {$result eq "accepted" && ![dict get $listeners($listener) peers $id pending]} {
        completeResponse $listener $id
    }
    return $result
}

##########
# ::tclllama::http::writeFrame
#
# Description: Submit one frame after confirming the Tcl buffer can accept it.
# Syntax: ::tclllama::http::writeFrame listener id bytes
# Arguments: listener and id - Output phase; bytes - Fully framed octets.
# Returns: accepted or closed.
# Errors: I/O failure ends delivery; budget violations are internal errors.
# Side effects: Updates pending counts and watches writable events when needed.
proc ::tclllama::http::writeFrame {listener id bytes} {
    variable listeners
    set channel [dict get $listeners($listener) peers $id channel]
    if {[string length $bytes] > [dict get $listeners($listener) limits output]
        || [chan pending output $channel]} {
        error "invalid write budget"
    }
    if {[catch {
        puts -nonewline $channel $bytes
        flush $channel
    }]} {
        endPeer $listener $id ioError
        return closed
    }
    set pending [chan pending output $channel]
    set peak [dict get $listeners($listener) peers $id peak]
    dict set listeners($listener) peers $id pending $pending
    dict set listeners($listener) peers $id peak [expr {max($peak, $pending)}]
    if {$pending} {
        chan event $channel writable [list ::tclllama::http::writable $listener $id]
        arm $listener $id stall stallMs
    }
    return accepted
}

##########
# ::tclllama::http::writable
#
# Description: Observe progress or release a retired peer after output drains.
# Syntax: ::tclllama::http::writable listener id
# Arguments: listener and id - Registered generation.
# Returns: Empty string.
# Errors: I/O failures retire the peer or retain an unconfirmed slot.
# Side effects: Refreshes stall timing on progress and schedules credit after a drain.
# Processing flow: P1. Refresh pending counts. P2. Handle write faults. P3. Process drain or
#    progress.
# Execution cycle: The notifier invokes this while registered; readable may invoke it on EOF or read
#    failure.
proc ::tclllama::http::writable {listener id} {
    variable listeners
    set phase [phaseOf $listener $id]
    if {$phase in {{} unconfirmed}} {
        return {}
    }

    # --- P1. Refresh channel accounting after any background write
    set channel [dict get $listeners($listener) peers $id channel]
    set failed [expr {[catch {flush $channel}] || [chan configure $channel -error] ne {}}]
    set pending [chan pending output $channel]
    set previous [dict get $listeners($listener) peers $id pending]
    dict set listeners($listener) peers $id pending $pending

    # --- P2. Retire failed writes without assuming the channel was closed
    if {$failed} {
        if {$phase ni {retired closing}} {
            endPeer $listener $id ioError
        }
        if {[phaseOf $listener $id] in {retired closing}} {
            if {$pending} {
                chan event $channel writable {}
            } else {
                release $listener $id
            }
        }
        return {}
    }

    # --- P3. Reopen credit on drain or complete the pending close
    if {!$pending} {
        chan event $channel writable {}
        cancelTimer $listener $id stall
        switch -- $phase {
            retired - closing {release $listener $id}
            drain {completeResponse $listener $id}
            stream {scheduleCredit $listener $id}
        }
    } elseif {$phase eq "stream" && $pending < $previous} {
        arm $listener $id stall stallMs
    }
    return {}
}

##########
# ::tclllama::http::onCredit
#
# Description: Register one deferred callback for the next available write credit.
# Syntax: ::tclllama::http::onCredit listener id creditCmd
# Arguments: listener and id - Prepared or committed stream; creditCmd - Trusted nonempty prefix.
# Returns: accepted or closed.
# Errors: Invalid or oversized prefix, or an existing registration.
# Side effects: Keeps the callback only until notification or retirement.
proc ::tclllama::http::onCredit {listener id creditCmd} {
    variable listeners
    variable CREDIT_PREFIX_BYTES
    if {[phaseOf $listener $id] ni {prepared stream}} {
        return closed
    }
    if {[string bytelength $creditCmd] > $CREDIT_PREFIX_BYTES || ![llength $creditCmd]
        || [dict get $listeners($listener) peers $id creditCmd] ne {}} {
        error "invalid, oversized or already registered credit callback"
    }
    dict set listeners($listener) peers $id creditCmd $creditCmd
    scheduleCredit $listener $id
    return accepted
}

##########
# ::tclllama::http::scheduleCredit
#
# Description: Defer a ready notification without reserving bytes.
# Syntax: ::tclllama::http::scheduleCredit listener id
# Arguments: listener and id - Current producer.
# Returns: Empty string.
# Errors: Internal identity must exist.
# Side effects: Registers one zero-delay timer if credit is ready.
proc ::tclllama::http::scheduleCredit {listener id} {
    variable listeners
    set peer [dict get $listeners($listener) peers $id]
    if {[dict get $peer creditCmd] ne {} && ![dict exists $peer timers credit]
        && ![chan pending output [dict get $peer channel]]} {
        arm $listener $id credit {}
    }
    return {}
}

##########
# ::tclllama::http::notifyCredit
#
# Description: Deliver one ready callback after rechecking identity and pending bytes.
# Syntax: ::tclllama::http::notifyCredit listener id
# Arguments: listener and id - Producer identity.
# Returns: Empty string.
# Errors: Callback failures follow abort semantics.
# Side effects: Consumes the registration before callback invocation, allowing re-registration.
# Execution cycle: A one-shot timer invokes this in the owning interpreter; a later drain may
#    reschedule.
proc ::tclllama::http::notifyCredit {listener id} {
    variable listeners
    if {[phaseOf $listener $id] ni {prepared stream}} {
        return {}
    }
    set channel [dict get $listeners($listener) peers $id channel]
    if {[chan pending output $channel]} {
        return {}
    }
    set creditCmd [dict get $listeners($listener) peers $id creditCmd]
    dict set listeners($listener) peers $id creditCmd {}
    if {[catch {{*}$creditCmd $listener $id}]} {
        abort $listener $id
    }
    return {}
}

package provide tclllama::http 0.1.0
