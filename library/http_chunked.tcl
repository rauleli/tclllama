# ========================================================================
# http_chunked.tcl -- Incremental HTTP/1.1 request transfer decoding
# Project: Tcl-Llama
# Module: Chunked request framing
# Description: Remove bounded framing from arbitrary binary read fragments.
# Public API: None. The HTTP transport drives the internal decoder.
# Dependencies: Tcl 8.6 and the package's HTTP wire grammar and errors.
# Configuration: The listener supplies the validated ingress limits.
# Lifecycle: Each message owns a fresh state dictionary and body accumulator.
# Restrictions: Serialized calls in one interpreter. No channel access or callbacks.
# References: HTTP_TRANSPORT.md and RFC 9112 section 7.1.
# ========================================================================

##########
##########
## Namespace: ::tclllama::http::chunked
## Description: Consume one chunked message and identify its exact binary boundary.
## Public API: None.
## Internal groups: Initialization, grammar and incremental decoding.
## State: Grammar and policy constants here; per-message state belongs to the caller.
## Dependencies: Tcl core and ::tclllama::http::wire.
## Lifecycle: Initialize once per message and discard state after completion or failure.
## Restrictions: Feed only binary channel data or equivalent octet-valued Tcl values.
namespace eval ::tclllama::http::chunked {
    variable forbiddenFields {
        authorization cache-control connection cookie expect forwarded host keep-alive
        max-forwards pragma proxy-authenticate proxy-authorization proxy-connection range
        set-cookie te trailer transfer-encoding upgrade via www-authenticate
        accept accept-charset accept-encoding accept-language origin referer user-agent
        location retry-after vary date age expires etag last-modified
    }
    set qdtext {[\x09\x20\x21\x23-\x5b\x5d-\x7e\x80-\xff]}
    set quotedPair {\\[\x09\x20-\x7e\x80-\xff]}
    set quotedString [format {"(?:%s|%s)*"} $qdtext $quotedPair]
    variable extensionPattern [format {^(?:[ \t]*;[ \t]*%s(?:[ \t]*=[ \t]*(?:%s|%s))?)+$} \
        $::tclllama::http::wire::TOKEN $::tclllama::http::wire::TOKEN $quotedString]
    unset qdtext quotedPair quotedString
    variable trailerPattern [format {^(%s):[\x09\x20-\x7e]*$} \
        $::tclllama::http::wire::TOKEN]
}


# ---------- Decoder state and grammar ----------

##########
# ::tclllama::http::chunked::initialize
#
# Description: Build a fresh decoder with validated ingress quotas.
# Syntax: ::tclllama::http::chunked::initialize limits connectionFields
# Arguments: limits - Validated listener limits; connectionFields - Lowercase names
#    nominated by Connection in the initial head.
# Returns: A decoder dictionary in the size state.
# Errors: None expected after listener validation.
# Side effects: None.
proc ::tclllama::http::chunked::initialize {limits connectionFields} {
    variable forbiddenFields
    return [dict create stage size line {} lineBytes 0 digits 0 size 0 remaining 0 \
        decoded 0 chunks 0 framing 0 trailerBytes 0 trailerFields 0 \
        limits $limits forbidden [concat $forbiddenFields $connectionFields]]
}

##########
# ::tclllama::http::chunked::validateTrailer
#
# Description: Verify a trailer field before discarding it.
# Syntax: ::tclllama::http::chunked::validateTrailer line forbidden
# Arguments: line - Bounded binary field line excluding CRLF; forbidden - Lowercase names.
# Returns: Empty string; no fields are stored or merged.
# Errors: {TCLLLAMA_HTTP REQUEST 400} for malformed or forbidden fields.
# Side effects: None.
proc ::tclllama::http::chunked::validateTrailer {line forbidden} {
    variable trailerPattern
    if {![regexp $trailerPattern $line -> name]} {
        ::tclllama::http::wire::reject 400
    }
    set name [string tolower $name]
    if {$name in $forbidden || [string match content-* $name] || [string match if-* $name]} {
        ::tclllama::http::wire::reject 400
    }
    return {}
}


# ---------- Incremental decoding ----------

##########
# ::tclllama::http::chunked::feed
#
# Description:
#    Consume framing once and append only data octets to the caller's accumulator.
# Syntax: ::tclllama::http::chunked::feed decoderVar bodyVar input atEof
# Arguments:
#    decoderVar - Caller variable initialized by initialize.
#    bodyVar - Caller accumulator, initially empty.
#    input - Current fragment of binary octets; atEof - Boolean input closure flag.
# Returns:
#    Number of octets consumed from input. A complete state may leave a suffix.
# Errors:
#    {TCLLLAMA_HTTP REQUEST status}, with 400 for malformed or incomplete framing,
#    413 for chunk, body or framing limits and 431 for trailer quotas.
# Side effects:
#    Updates decoderVar and bodyVar. On failure the decoder enters error, releases
#    its partial line and empties bodyVar. Discard both variables after failure.
# Preconditions:
#    The caller owns both variables and calls feed serially. It may detach the decoded
#    fragment after each successful call. Only the complete state confirms source EOF.
# Processing flow:
#    P1. Advance the fragment cursor through data and charged framing.
#    P2. Resolve completion, truncation and error cleanup.
proc ::tclllama::http::chunked::feed {decoderVar bodyVar input atEof} {
    upvar 1 $decoderVar decoder $bodyVar body
    variable extensionPattern
    set cursor 0
    set available [string length $input]

    try {
        dict with decoder {
            # --- P1. Consume each octet according to the current state
            set chunkLimit [dict get $limits requestChunk]
            set bodyLimit [dict get $limits body]
            set sizeLineLimit [dict get $limits chunkLine]
            set framingLimit [dict get $limits chunkFraming]
            set trailerLineLimit [dict get $limits trailerLine]
            while {$cursor < $available && $stage ni {complete error}} {
                if {$stage eq "data"} {
                    set count [expr {min($remaining, $available - $cursor)}]
                    append body [string range $input $cursor [expr {$cursor + $count - 1}]]
                    incr cursor $count
                    incr decoded $count
                    incr remaining -$count
                    if {!$remaining} {
                        set stage dataCR
                    }
                    continue
                }

                if {[incr framing] > $framingLimit} {
                    ::tclllama::http::wire::reject 413
                }
                if {$stage in {trailers trailerLF} && [incr trailerBytes] >
                    [dict get $limits trailerBytes]} {
                    ::tclllama::http::wire::reject 431
                }
                set octet [string index $input $cursor]
                incr cursor
                switch -- $stage {
                    size - extension {
                        if {$octet eq "\r"} {
                            if {!$digits || ($stage eq "extension" &&
                                ![regexp $extensionPattern $line])} {
                                ::tclllama::http::wire::reject 400
                            }
                            set line {}
                            set lineBytes 0
                            set stage [expr {$size ? "sizeLF" : "terminal"}]
                        } else {
                            if {[incr lineBytes] > $sizeLineLimit} {
                                ::tclllama::http::wire::reject 413
                            }
                            if {$stage eq "size"} {
                                set digit [string first [string tolower $octet] 0123456789abcdef]
                                if {$digit >= 0} {
                                    incr digits
                                    # The previous digit bounded size by both ingress quotas.
                                    set size [expr {$size * 16 + $digit}]
                                    if {$size > $chunkLimit || $size > $bodyLimit - $decoded} {
                                        ::tclllama::http::wire::reject 413
                                    }
                                    continue
                                }
                                if {!$digits || $octet ni {";" " " "\t"}} {
                                    ::tclllama::http::wire::reject 400
                                }
                                set stage extension
                            }
                            if {$octet eq "\n"} {
                                ::tclllama::http::wire::reject 400
                            }
                            append line $octet
                        }
                    }
                    sizeLF - terminal - dataLF - trailerLF {
                        if {$octet ne "\n"} {
                            ::tclllama::http::wire::reject 400
                        }
                        switch -- $stage {
                            sizeLF {
                                if {[incr chunks] > [dict get $limits chunkCount]} {
                                    ::tclllama::http::wire::reject 413
                                }
                                set remaining $size
                                set stage data
                            }
                            terminal {
                                set stage trailers
                            }
                            dataLF {
                                set digits 0
                                set size 0
                                set stage size
                            }
                            trailerLF {
                                if {$line eq {}} {
                                    set stage complete
                                } else {
                                    validateTrailer $line $forbidden
                                    incr trailerFields
                                    set line {}
                                    set stage trailers
                                }
                            }
                        }
                    }
                    dataCR {
                        if {$octet ne "\r"} {
                            ::tclllama::http::wire::reject 400
                        }
                        set stage dataLF
                    }
                    trailers {
                        if {$octet eq "\r"} {
                            set stage trailerLF
                        } elseif {$octet eq "\n"} {
                            ::tclllama::http::wire::reject 400
                        } else {
                            if {$trailerFields >= [dict get $limits trailerFields]
                                || [string length $line] >= $trailerLineLimit} {
                                ::tclllama::http::wire::reject 431
                            }
                            append line $octet
                        }
                    }
                }
            }

            # --- P2. Return the exact boundary or reject an incomplete EOF
            if {$stage eq "error" || ($atEof && $stage ne "complete")} {
                ::tclllama::http::wire::reject 400
            }
        }
    } trap {TCLLLAMA_HTTP REQUEST} {message options} {
        dict set decoder stage error
        dict set decoder line {}
        set body {}
        return -options $options $message
    }
    return $cursor
}
