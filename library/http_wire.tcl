# ========================================================================
# http_wire.tcl
# Project: Tcl-Llama
# Module: HTTP/1.1 wire grammar and response framing
# Description: Validate bounded request heads and construct bounded response heads.
# Public API: None. Internal to tclllama::http.
# Dependencies: Tcl 8.6.
# Lifecycle: Loaded by http_transport.tcl before any listener is opened.
# Restrictions: Complete head required; body octets are handled separately.
# References: RFC 9110 and RFC 9112.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllama::http::wire
## Description: Stateless HTTP head processing.
## Public API: None.
## Internal groups: Request validation and response serialization.
## State: Token grammar and reason phrase constants.
## Dependencies: Tcl 8.6.
## Lifecycle: Loaded once with the transport.
## Restrictions: No channel or listener access.
namespace eval ::tclllama::http::wire {
    namespace export
    variable TOKEN {[!#$%&'*+.^_\x60|~0-9A-Za-z-]+}
    variable STATUS_TEXT {
        200 OK 201 Created 202 Accepted 204 {No Content} 205 {Reset Content}
        304 {Not Modified} 400 {Bad Request} 403 Forbidden 404 {Not Found} 405 {Method Not Allowed}
        408 {Request Timeout} 411 {Length Required} 413 {Content Too Large}
        414 {URI Too Long} 417 {Expectation Failed} 431 {Request Header Fields Too Large}
        500 {Internal Server Error} 501 {Not Implemented} 502 {Bad Gateway} 503 {Service Unavailable}
        505 {HTTP Version Not Supported}
    }
}


# ---------- Request framing ----------

##########
# ::tclllama::http::wire::reject
#
# Description: Signal an HTTP parsing rejection.
# Syntax: ::tclllama::http::wire::reject status
# Arguments: status - Selected HTTP error number.
# Returns: Never returns normally.
# Errors: {TCLLLAMA_HTTP REQUEST status}.
# Side effects: None.
proc ::tclllama::http::wire::reject {status} {
    return -code error -errorcode [list TCLLLAMA_HTTP REQUEST $status] "request rejected"
}

##########
# ::tclllama::http::wire::parseHead
#
# Description: Validate the complete request head and select its framing.
# Syntax: ::tclllama::http::wire::parseHead bytes port limits
# Arguments: bytes - Binary head without its final CRLF CRLF; port - Listener port;
#    limits - Validated size limits.
# Returns: Request metadata with framing, length, closure preference and Connection nominations.
#    Chunked length is provisional until decoding finishes.
# Errors: {TCLLLAMA_HTTP REQUEST status}.
# Side effects: None.
# Preconditions: Caller bounded the aggregate head.
# Processing flow: P1 validate start line; P2 parse fields; P3 resolve framing and Connection.
proc ::tclllama::http::wire::parseHead {bytes port limits} {
    variable TOKEN

    # --- P1. Check the line grammar and restricted origin form
    if {[regexp {[\r\n]} [string map [list \r\n {}] $bytes]]} {
        reject 400
    }
    set lines [split [string map [list \r\n \n] $bytes] \n]
    set start [lindex $lines 0]
    if {[string length $start] > [dict get $limits line]} {
        reject 414
    }
    set pattern [format {^(%s) (/[^ ]*) HTTP/([0-9]\.[0-9])$} $TOKEN]
    if {![regexp $pattern $start -> method path version]} {
        reject 400
    }
    if {$version ne "1.1"} {
        reject 505
    }
    if {![regexp {^/(?:[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*)?$} $path]
        && ![regexp {^/api/blobs/sha256:[0-9a-f]{64}$} $path]} {
        reject 400
    }

    if {$method eq "CONNECT"} {
        reject 400
    }

    # --- P2. Preserve duplicate fields, including framing fields
    if {[llength $lines] - 1 > [dict get $limits fields]} {
        reject 431
    }
    set fields {}
    set occurrences {}
    set pattern [format {^(%s):([\x09\x20-\x7e]*)$} $TOKEN]
    foreach line [lrange $lines 1 end] {
        if {[string length $line] > [dict get $limits line]} {
            reject 431
        }
        if {![regexp $pattern $line -> name value]} {
            reject 400
        }
        set value [string trim $value " \t"]
        lappend occurrences [list $name $value]
        dict lappend fields [string tolower $name] $value
    }

    # --- P3. Enforce authority and select exactly one request delimiter
    if {![dict exists $fields host] || [llength [dict get $fields host]] != 1} {
        reject 400
    }
    set host [string tolower [lindex [dict get $fields host] 0]]
    if {$host ni [list localhost 127.0.0.1 localhost:$port 127.0.0.1:$port]} {
        reject 400
    }
    set framing length
    if {[dict exists $fields transfer-encoding]} {
        if {[dict exists $fields content-length]
            || [llength [dict get $fields transfer-encoding]] != 1} {
            reject 400
        }
        set codings {}
        set pattern [format {^%s$} $TOKEN]
        foreach item [split [lindex [dict get $fields transfer-encoding] 0] ,] {
            set coding [string tolower [string trim $item " \t"]]
            if {![regexp $pattern $coding]} {
                reject 400
            }
            lappend codings $coding
        }
        if {$codings eq {chunked}} {
            set framing chunked
        } elseif {[lindex $codings end] eq "chunked"
            && "chunked" ni [lrange $codings 0 end-1]} {
            reject 501
        } else {
            reject 400
        }
    }
    if {[dict exists $fields expect]} {
        reject 417
    }
    set length 0
    if {[dict exists $fields content-length]} {
        set values [dict get $fields content-length]
        set value [lindex $values 0]
        if {[llength $values] != 1 || ![regexp {^[0-9]+$} $value]} {
            reject 400
        }
        set digits [string trimleft $value 0]
        set maximum [dict get $limits body]
        if {[dict exists $limits blobIngress] && [dict get $limits blobIngress] ne {} &&
            [blobPost $method $path]} {
            set maximum [dict get $limits blobIngress bytes]
        }
        if {[string length $digits] > [string length $maximum]
            || ($digits ne {} && $digits > $maximum)} {
            reject 413
        }
        if {$digits ne {}} {
            set length $digits
        }
    }
    set options {}
    if {[dict exists $fields connection]} {
        set options [connectionOptions [dict get $fields connection]]
    }
    set headers {}
    foreach occurrence $occurrences {
        set name [string tolower [lindex $occurrence 0]]
        if {$name ne "connection" && ![dict exists $options $name]} {
            lappend headers $occurrence
        }
    }
    return [dict create method $method target $path version $version headers $headers \
        framing $framing length $length connectionFields [dict keys $options] \
        closeAfter [dict exists $options close]]
}

##########
# ::tclllama::http::wire::blobPost
#
# Description: Select the exact request eligible for the binary ingress profile.
# Syntax: blobPost method target
# Arguments: method - Validated HTTP method. target - Validated origin-form target.
# Returns: Boolean.
# Errors: None.
# Side effects: None.
proc ::tclllama::http::wire::blobPost {method target} {
    return [expr {$method eq "POST" && [regexp {^/api/blobs/sha256:[0-9a-f]{64}$} $target]}]
}

##########
# ::tclllama::http::wire::connectionOptions
#
# Description: Parse bounded Connection lists and protect fields used for request semantics.
# Syntax: ::tclllama::http::wire::connectionOptions values
# Arguments: values - In-order list of Connection field values from a validated head.
# Returns: Dict keyed by lowercase tokens, with empty list elements ignored.
# Errors: {TCLLLAMA_HTTP REQUEST 400} for invalid tokens or protected nominations.
# Side effects: None.
proc ::tclllama::http::wire::connectionOptions {values} {
    variable TOKEN
    set pattern [format {^%s$} $TOKEN]
    set options {}
    foreach value $values {
        foreach item [split $value ,] {
            set token [string tolower [string trim $item " \t"]]
            if {$token eq {}} {
                continue
            }
            if {![regexp $pattern $token]
                || $token in {host content-length transfer-encoding expect trailer connection}
                || [string match content-* $token]} {
                reject 400
            }
            dict set options $token 1
        }
    }
    return $options
}


# ---------- Response framing ----------

##########
# ::tclllama::http::wire::responseHead
#
# Description: Validate response metadata before formatting any wire bytes.
# Syntax: ::tclllama::http::wire::responseHead status headers frameHeader limits
# Arguments: status - Three-digit final status; headers - Name/value list;
#            frameHeader - Transport-owned ASCII framing header or empty;
#            limits - Validated size limits.
# Returns: ASCII head including the final CRLF CRLF.
# Errors: Invalid status, field, duplicate, reserved header or limit.
# Side effects: None.
proc ::tclllama::http::wire::responseHead {status headers frameHeader limits} {
    variable STATUS_TEXT
    variable TOKEN
    if {![regexp {^[2-5][0-9][0-9]$} $status] || [llength $headers] % 2
        || [llength $headers] / 2 > [dict get $limits responseFields]} {
        error "invalid response metadata"
    }
    set date [clock format [clock seconds] -gmt 1 -locale C -format {%a, %d %b %Y %H:%M:%S GMT}]
    set reason {}
    if {[dict exists $STATUS_TEXT $status]} {
        set reason [dict get $STATUS_TEXT $status]
    }
    set head "HTTP/1.1 $status $reason\r\nDate: $date\r\nConnection: close\r\n"
    set seen {date connection content-length transfer-encoding trailer upgrade}
    set pattern [format {^%s$} $TOKEN]
    foreach {name value} $headers {
        set folded [string tolower $name]
        if {![regexp $pattern $name] || ![regexp {^[\x20-\x7e]*$} $value]
            || $folded in $seen} {
            error "invalid or reserved response field"
        }
        lappend seen $folded
        if {[string length $head] + [string length $name] + [string length $value] + 4
            > [dict get $limits responseHeader]} {
            error "response head too large"
        }
        append head "$name: $value\r\n"
    }
    if {$frameHeader ne {}} {
        append head "$frameHeader\r\n"
    }
    append head \r\n
    if {[string length $head] > [dict get $limits responseHeader]} {
        error "response head too large"
    }
    return $head
}
