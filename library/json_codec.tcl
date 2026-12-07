# ========================================================================
# json_codec.tcl
# Project: Tcl-Llama
# Module: Strict application JSON codec
# Description: Decode bounded UTF-8 JSON octets and encode typed Tcl values.
# Public API: decode, encode, limits, make, type, payload, has, member, toNumber
#    in ::tclllama::json.
# Dependencies: Tcl 8.6 only.
# Configuration: Optional quota overrides per decode and encode call.
# Usage: package require tclllama::json 0.1.0. See JSON_CODEC.md.
# Lifecycle: Synchronous operations with call-local state and no owned resources.
# Restrictions: One UTF-8 document without a leading BOM, duplicate keys, or
#    unpaired surrogates. Application schema validation belongs to callers.
# References: RFC 8259 and RFC 3629.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllama::json
## Description: Typed JSON independent of application and transport.
## Public API: decode, encode, limits, make, type, payload, has, member, toNumber.
## Internal groups: Quotas, octet parser, typed values, and serializer.
## State: Constant quotas and lexical patterns. Cursors and buffers are call-local.
## Dependencies: Tcl core.
## Lifecycle: Initialized on load; has no resources to release.
## Restrictions: Unexported helpers are private. Values are ordinary Tcl lists.
namespace eval ::tclllama::json {
    namespace export decode encode limits make type payload has member toNumber

    variable DEFAULTS {
        inputBytes 8388608 depth 64 values 250000 members 32768
        elements 200000 keyBytes 8192 stringBytes 4194304 numberBytes 1024
        outputBytes 8388608
    }
    variable MAX_DEPTH 128
    variable MAX_SIZE 2147483647
    variable NUMBER {-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?}
    variable NUMBER_PREFIX "\\A$NUMBER"
    variable NUMBER_COMPLETE "\\A${NUMBER}\\Z"
    variable UTF8_PREFIX {
        \A(?:
              [\x00-\x7f]
            | [\xc2-\xdf][\x80-\xbf]
            | \xe0[\xa0-\xbf][\x80-\xbf]
            | [\xe1-\xec\xee-\xef][\x80-\xbf]{2}
            | \xed[\x80-\x9f][\x80-\xbf]
            | \xf0[\x90-\xbf][\x80-\xbf]{2}
            | [\xf1-\xf3][\x80-\xbf]{3}
            | \xf4[\x80-\x8f][\x80-\xbf]{2}
        )*
    }
    variable SHORT_ESCAPES [dict create \" \" \\ \\ / / b \b f \f n \n r \r t \t]
    variable QUOTING [list \" {\"} \\ {\\} \b {\b} \f {\f} \n {\n} \r {\r} \t {\t}]
    for {set code 0} {$code < 32} {incr code} {
        if {$code ni {8 9 10 12 13}} {
            lappend QUOTING [format %c $code] [format {\u%04x} $code]
        }
    }
    unset code
}


# ---------- Quotas and diagnostics ----------

##########
# ::tclllama::json::fail
#
# Description: Raise a fixed diagnostic without copying input text into the message.
# Syntax: ::tclllama::json::fail category message ?offset? ?detail?
# Arguments: category - Error class. message - Fixed English diagnostic.
#    offset - Zero-based input octet offset or empty. detail - Fixed code or empty.
# Returns: No normal result.
# Errors: TCLLLAMA JSON category, optionally followed by detail and offset.
# Side effects: None.
proc ::tclllama::json::fail {category message {offset {}} {detail {}}} {
    set errorCode [list TCLLLAMA JSON $category]
    if {$detail ne {}} {
        lappend errorCode $detail
    }
    if {$offset ne {}} {
        lappend errorCode $offset
        append message " at byte " $offset
    }
    throw $errorCode $message
}

##########
# ::tclllama::json::checkQuota
#
# Description: Enforce an inclusive count or size bound.
# Syntax: ::tclllama::json::checkQuota quota name count ?offset?
# Arguments: quota - Complete limits dict. name - Limit key. count - Observed units.
#    offset - Input octet offset or empty for encoder checks.
# Returns: Empty on success.
# Errors: TCLLLAMA JSON QUOTA name, with offset when supplied.
# Side effects: None.
proc ::tclllama::json::checkQuota {quota name count {offset {}}} {
    if {$count > [dict get $quota $name]} {
        fail QUOTA "JSON quota exceeded" $offset $name
    }
}

##########
# ::tclllama::json::limits
#
# Description: Supply defaults with validated overrides.
# Syntax: ::tclllama::json::limits ?overrides?
# Arguments: overrides - Flat Tcl name/value pairs, empty by default. Each name
#    occurs once. Values are decimal integers 0..2147483647, with depth at most 128.
# Returns: Complete dictionary of documented inclusive limits.
# Errors: TCLLLAMA JSON TYPE for invalid configuration.
# Side effects: None.
proc ::tclllama::json::limits {{overrides {}}} {
    try {
        variable DEFAULTS
        variable MAX_DEPTH
        variable MAX_SIZE
        set quota $DEFAULTS
        if {[catch {llength $overrides} length] || $length % 2} {
            fail TYPE "expected JSON quota name/value pairs"
        }
        set seen {}
        foreach {name maximum} $overrides {
            if {![dict exists $quota $name] || [dict exists $seen $name]
                || [string length $maximum] > 10
                || ![regexp {\A(?:0|[1-9][0-9]*)\Z} $maximum]
                || $maximum > $MAX_SIZE || ($name eq "depth" && $maximum > $MAX_DEPTH)} {
                fail TYPE "invalid JSON quota configuration"
            }
            dict set seen $name 1
            dict set quota $name $maximum
        }
        return $quota
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}


# ---------- Unicode and lexical parsing ----------

##########
# ::tclllama::json::utf8Prefix
#
# Description: Find the first invalid sequence in a byte-preserving Tcl value.
# Syntax: ::tclllama::json::utf8Prefix octets
# Arguments: octets - Tcl ByteArray or text with one code unit per octet.
# Returns: Length of the RFC 3629 scalar UTF-8 prefix in octets.
# Errors: None expected.
# Side effects: None.
proc ::tclllama::json::utf8Prefix {octets} {
    variable UTF8_PREFIX
    if {![regexp {[^\x00-\x7f]} $octets]} {
        return [string length $octets]
    }
    regexp -expanded -indices -- $UTF8_PREFIX $octets match
    return [expr {[lindex $match 1] + 1}]
}

##########
# ::tclllama::json::skipSpace
#
# Description: Consume only the four JSON whitespace octets.
# Syntax: ::tclllama::json::skipSpace octets cursorName
# Arguments: octets - Validated input. cursorName - Caller variable holding byte offset.
# Returns: Empty or updated cursor.
# Errors: None expected.
# Side effects: Advances the caller cursor.
proc ::tclllama::json::skipSpace {octets cursorName} {
    upvar 1 $cursorName offset
    if {[string index $octets $offset] in {" " "\t" "\n" "\r"}
        && [regexp -indices -start $offset {\A[\x20\x09\x0a\x0d]+} $octets match]} {
        set offset [expr {[lindex $match 1] + 1}]
    }
}

##########
# ::tclllama::json::hexUnit
#
# Description: Read exactly four ASCII hex digits of a Unicode escape.
# Syntax: ::tclllama::json::hexUnit octets offset
# Arguments: octets - Validated input. offset - Octet index of the first hex digit.
# Returns: Integer UTF-16 code unit.
# Errors: TCLLLAMA JSON ESCAPE offset for incomplete or nonhex digits.
# Side effects: None.
proc ::tclllama::json::hexUnit {octets offset} {
    set digits [string range $octets $offset [expr {$offset + 3}]]
    if {![regexp {\A[0-9A-Fa-f]{4}\Z} $digits]} {
        fail ESCAPE "invalid JSON Unicode escape" $offset
    }
    return [scan $digits %x]
}

##########
# ::tclllama::json::readEscape
#
# Description: Decode one JSON escape or escaped surrogate pair.
# Syntax: ::tclllama::json::readEscape octets cursorName
# Arguments: octets - Validated input. cursorName - Caller offset at the backslash.
# Returns: Pair of Tcl string and its standard UTF-8 octet count.
# Errors: TCLLLAMA JSON ESCAPE or SURROGATE, with input byte offset.
# Side effects: Advances the caller cursor.
# Processing flow: P1. Decode a short escape or read one hex unit.
#    P2. Resolve the surrogate pair or return a BMP scalar.
proc ::tclllama::json::readEscape {octets cursorName} {
    variable SHORT_ESCAPES
    upvar 1 $cursorName offset
    # --- P1. Decode a short escape or read one hex unit
    set start $offset
    incr offset
    set letter [string index $octets $offset]
    incr offset
    if {[dict exists $SHORT_ESCAPES $letter]} {
        return [list [dict get $SHORT_ESCAPES $letter] 1]
    }
    if {$letter ne "u"} {
        fail ESCAPE "invalid JSON escape" $start
    }
    set first [hexUnit $octets $offset]
    incr offset 4

    # --- P2. Resolve the surrogate pair or return a BMP scalar
    if {$first >= 0xd800 && $first <= 0xdbff} {
        if {[string range $octets $offset [expr {$offset + 1}]] ne {\u}} {
            fail SURROGATE "unpaired JSON high surrogate" $start
        }
        incr offset 2
        set second [hexUnit $octets $offset]
        if {$second < 0xdc00 || $second > 0xdfff} {
            fail SURROGATE "unpaired JSON high surrogate" $start
        }
        incr offset 4
        return [list [format %c%c $first $second] 4]
    }
    if {$first >= 0xdc00 && $first <= 0xdfff} {
        fail SURROGATE "unpaired JSON low surrogate" $start
    }
    set size [expr {$first < 0x80 ? 1 : ($first < 0x800 ? 2 : 3)}]
    return [list [format %c $first] $size]
}

##########
# ::tclllama::json::readString
#
# Description: Decode a quoted key or string with a bound on its UTF-8 size.
# Syntax: ::tclllama::json::readString octets cursorName quota name
# Arguments: octets - Validated input. cursorName - Caller offset at the opening quote.
#    quota - Limits dict. name - keyBytes or stringBytes.
# Returns: Tcl 8.6 string containing the decoded scalar sequence.
# Errors: TCLLLAMA JSON SYNTAX, ESCAPE, SURROGATE or QUOTA with input offset.
# Side effects: Advances the caller cursor.
# Processing flow: P1. Copy a bounded run of literal UTF-8. P2. Finish at a quote,
#    reject a malformed string, or append a decoded escape and repeat.
proc ::tclllama::json::readString {octets cursorName quota name} {
    upvar 1 $cursorName offset
    incr offset
    set result {}
    set size 0
    while {1} {
        # --- P1. Copy a bounded run of literal UTF-8
        if {[regexp -indices -start $offset {\A[^"\\\x00-\x1f]+} $octets match]} {
            set end [lindex $match 1]
            incr size [expr {$end - $offset + 1}]
            checkQuota $quota $name $size $offset
            append result [encoding convertfrom utf-8 [string range $octets $offset $end]]
            set offset [expr {$end + 1}]
        }

        # --- P2. Close the string or append one escaped scalar
        switch -exact -- [string index $octets $offset] {
            \" {
                incr offset
                return $result
            }
            \\ {
                set start $offset
                lassign [readEscape $octets offset] text width
                incr size $width
                checkQuota $quota $name $size $start
                append result $text
            }
            default {
                fail SYNTAX "unterminated JSON string or literal control" $offset
            }
        }
    }
}


# ---------- Decoding ----------

##########
# ::tclllama::json::readContainer
#
# Description: Read one object or array, checking cardinality before reading children.
# Syntax: ::tclllama::json::readContainer kind octets cursorName countName quota depth
# Arguments: kind - object or array. octets - Validated input. cursorName - Caller
#    opening delimiter offset. countName - Caller cumulative value count.
#    quota - Limits dict. depth - Enclosing container count including this container.
# Returns: Tagged object or array.
# Errors: Structured parser errors with input octet offset.
# Side effects: Advances the caller cursor and value count.
# Processing flow: P1. Bound nesting and recognize an empty container.
#    P2. Bound cardinality, check decoded object keys, then read children and separators.
proc ::tclllama::json::readContainer {kind octets cursorName countName quota depth} {
    upvar 1 $cursorName offset $countName total
    # --- P1. Check depth and the empty form
    checkQuota $quota depth $depth $offset
    set isObject [expr {$kind eq "object"}]
    if {$isObject} {
        set closing "\}"
        set countLimit members
    } else {
        set closing "\]"
        set countLimit elements
    }
    incr offset
    skipSpace $octets offset
    set result {}
    if {[string index $octets $offset] eq $closing} {
        incr offset
        return [list $kind $result]
    }

    # --- P2. Check cardinality, keys, and separators during traversal
    set seen {}
    for {set count 1} {1} {incr count} {
        checkQuota $quota $countLimit $count $offset
        if {$isObject} {
            if {[string index $octets $offset] ne "\""} {
                fail SYNTAX "expected a quoted JSON member name" $offset
            }
            set keyStart $offset
            set key [readString $octets offset $quota keyBytes]
            if {[dict exists $seen $key]} {
                fail DUPLICATE "duplicate JSON member name" $keyStart
            }
            dict set seen $key 1
            skipSpace $octets offset
            if {[string index $octets $offset] ne ":"} {
                fail SYNTAX "expected JSON member separator" $offset
            }
            incr offset
            lappend result $key
        }
        lappend result [readValue $octets offset total $quota $depth]
        skipSpace $octets offset
        set token [string index $octets $offset]
        if {$token eq $closing} {
            incr offset
            return [list $kind $result]
        }
        if {$token ne ","} {
            fail SYNTAX "expected JSON comma or closing delimiter" $offset
        }
        incr offset
        skipSpace $octets offset
    }
}

##########
# ::tclllama::json::readValue
#
# Description: Dispatch on a JSON token and charge the shared value quota.
# Syntax: ::tclllama::json::readValue octets cursorName countName quota depth
# Arguments: octets - Validated input. cursorName - Caller cursor in bytes.
#    countName - Caller cumulative value count. quota - Limits dict.
#    depth - Number of already open containers.
# Returns: One tagged value, preserving number spelling.
# Errors: Structured parser errors with input octet offset.
# Side effects: Advances the caller cursor and value count.
proc ::tclllama::json::readValue {octets cursorName countName quota depth} {
    variable NUMBER_PREFIX
    upvar 1 $cursorName offset $countName total
    skipSpace $octets offset
    checkQuota $quota values [incr total] $offset
    set token [string index $octets $offset]
    switch -exact -- $token {
        "\{" {
            return [readContainer object $octets offset total $quota [expr {$depth + 1}]]
        }
        "\[" {
            return [readContainer array $octets offset total $quota [expr {$depth + 1}]]
        }
        \" {
            return [list string [readString $octets offset $quota stringBytes]]
        }
        t - f - n {
            switch -exact -- $token {
                t {
                    set literal true
                }
                f {
                    set literal false
                }
                n {
                    set literal null
                }
            }
            set end [expr {$offset + [string length $literal] - 1}]
            if {[string range $octets $offset $end] ne $literal} {
                fail SYNTAX "invalid JSON literal" $offset
            }
            set offset [expr {$end + 1}]
            if {$token eq "n"} {
                return [list null {}]
            }
            return [list boolean $literal]
        }
        default {
            if {![regexp -indices -start $offset -- $NUMBER_PREFIX $octets match]} {
                fail SYNTAX "expected a JSON value" $offset
            }
            set end [lindex $match 1]
            checkQuota $quota numberBytes [expr {$end - $offset + 1}] $offset
            set lexeme [string range $octets $offset $end]
            set offset [expr {$end + 1}]
            return [list number $lexeme]
        }
    }
}

##########
# ::tclllama::json::decode
#
# Description: Validate octets and decode exactly one JSON value.
# Syntax: ::tclllama::json::decode octets ?overrides?
# Arguments: octets - ByteArray from binary I/O or equivalent octet sequence.
#    overrides - Optional quota name/value pairs as accepted by limits.
# Returns: Tagged Tcl value.
# Errors: TCLLLAMA JSON UTF8, SYNTAX (including BOM), ESCAPE, SURROGATE, DUPLICATE,
#    QUOTA or TYPE. Document errors include an input byte offset.
# Side effects: None.
# Processing flow: P1. Check input quota, UTF-8 and BOM. P2. Parse and check EOF.
# Example: set value [::tclllama::json::decode [encoding convertto utf-8 {"hello"}]]
proc ::tclllama::json::decode {octets {overrides {}}} {
    try {
        # --- P1. Check the binary boundary before converting string content
        set quota [limits $overrides]
        set size [string length $octets]
        checkQuota $quota inputBytes $size 0
        set valid [utf8Prefix $octets]
        if {$valid != $size} {
            fail UTF8 "invalid UTF-8 sequence" $valid
        }
        if {[string range $octets 0 2] eq "\xef\xbb\xbf"} {
            fail SYNTAX "leading JSON BOM is forbidden" 0
        }

        # --- P2. Read exactly one document
        set cursor 0
        set count 0
        set value [readValue $octets cursor count $quota 0]
        skipSpace $octets cursor
        if {$cursor != $size} {
            fail SYNTAX "unexpected octets after JSON value" $cursor
        }
        return $value
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}


# ---------- Typed values ----------

##########
# ::tclllama::json::valueType
#
# Description: Validate the tag and arity of a typed Tcl node.
# Syntax: ::tclllama::json::valueType node category
# Arguments: node - Candidate two-element Tcl list. category - TYPE or SERIALIZATION.
# Returns: Object, array, string, number, boolean or null tag in lowercase.
# Errors: TCLLLAMA JSON category if the node shape is invalid.
# Side effects: None.
proc ::tclllama::json::valueType {node category} {
    if {[catch {llength $node} length] || $length != 2} {
        fail $category "expected a two-element JSON value"
    }
    set kind [lindex $node 0]
    if {$kind ni {object array string number boolean null}} {
        fail $category "unknown JSON value type"
    }
    return $kind
}

##########
# ::tclllama::json::type
#
# Description: Inspect the tag of a typed value.
# Syntax: ::tclllama::json::type node
# Arguments: node - Typed Tcl value.
# Returns: One lowercase JSON type tag.
# Errors: TCLLLAMA JSON TYPE for an invalid node shape.
# Side effects: None.
proc ::tclllama::json::type {node} {
    try {
        return [valueType $node TYPE]
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}

##########
# ::tclllama::json::payload
#
# Description: Extract the representation of a value of the expected JSON type.
# Syntax: ::tclllama::json::payload node expected
# Arguments: node - Typed Tcl value. expected - Lowercase JSON type tag.
# Returns: Tcl payload as documented for the expected type.
# Errors: TCLLLAMA JSON TYPE for invalid shape or mismatched type.
# Side effects: None.
proc ::tclllama::json::payload {node expected} {
    try {
        if {[type $node] ne $expected} {
            fail TYPE "incompatible JSON value type"
        }
        return [lindex $node 1]
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}

##########
# ::tclllama::json::has
#
# Description: Test object member presence, including values of type null.
# Syntax: ::tclllama::json::has node key
# Arguments: node - Object produced by decode or make. key - Decoded Tcl string.
# Returns: 1 for a present key, otherwise 0.
# Errors: TCLLLAMA JSON TYPE if the node is not an object.
# Side effects: None.
proc ::tclllama::json::has {node key} {
    try {
        return [dict exists [payload $node object] $key]
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}

##########
# ::tclllama::json::member
#
# Description: Return a named member as a tagged value.
# Syntax: ::tclllama::json::member node key
# Arguments: node - Object produced by decode or make. key - Decoded Tcl string.
# Returns: Typed member node, including an explicit null node.
# Errors: TCLLLAMA JSON TYPE or TCLLLAMA JSON MISSING.
# Side effects: None.
proc ::tclllama::json::member {node key} {
    try {
        set pairs [payload $node object]
        if {![dict exists $pairs $key]} {
            fail MISSING "JSON member is absent"
        }
        return [dict get $pairs $key]
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}

##########
# ::tclllama::json::checkScalar
#
# Description: Validate number, boolean and null payloads lexically.
# Syntax: ::tclllama::json::checkScalar kind data category
# Arguments: kind - number, boolean or null. data - Tcl payload.
#    category - TYPE or SERIALIZATION.
# Returns: Empty on success.
# Errors: TCLLLAMA JSON category on invalid scalar payload.
# Side effects: None.
proc ::tclllama::json::checkScalar {kind data category} {
    variable NUMBER_COMPLETE
    switch -exact -- $kind {
        number {
            if {![regexp -- $NUMBER_COMPLETE $data]} {
                fail $category "invalid JSON number lexeme"
            }
        }
        boolean {
            if {$data ni {true false}} {
                fail $category "expected true or false for JSON boolean"
            }
        }
        null {
            if {$data ne {}} {
                fail $category "expected an empty JSON null payload"
            }
        }
    }
}

##########
# ::tclllama::json::childCount
#
# Description: Check the list representation of a container before traversing it.
# Syntax: ::tclllama::json::childCount kind data category
# Arguments: kind - object or array. data - Tcl list payload.
#    category - TYPE or SERIALIZATION.
# Returns: Number of object pairs or array entries.
# Errors: TCLLLAMA JSON category on malformed container payload.
# Side effects: None.
proc ::tclllama::json::childCount {kind data category} {
    if {[catch {llength $data} length]} {
        fail $category "expected a JSON container list"
    }
    if {$kind eq "object"} {
        if {$length % 2} {
            fail $category "expected JSON object key/value pairs"
        }
        return [expr {$length / 2}]
    }
    return $length
}

##########
# ::tclllama::json::textUnits
#
# Description: Check that all Tcl surrogate code units are correctly paired.
# Syntax: ::tclllama::json::textUnits text category
# Arguments: text - Tcl string from a consumer. category - TYPE or SERIALIZATION.
# Returns: Empty on success.
# Errors: TCLLLAMA JSON category if the text cannot represent Unicode scalars.
# Side effects: None.
proc ::tclllama::json::textUnits {text category} {
    if {[regexp {[\ud800-\udfff]} $text]
        && ![regexp {\A(?:[^\ud800-\udfff]|[\ud800-\udbff][\udc00-\udfff])*\Z} $text]} {
        fail $category "unpaired surrogate in JSON text"
    }
}

##########
# ::tclllama::json::make
#
# Description: Construct one typed value using explicit kind and payload.
# Syntax: ::tclllama::json::make kind ?data?
# Arguments: kind - Lowercase type tag. data - Type-specific payload, empty by
#    default. Object input is an ordered flat list of key/node pairs. Array
#    input is a list of typed children. Children must come from make or decode.
# Returns: Two-element typed Tcl list.
# Errors: TCLLLAMA JSON TYPE for invalid immediate payload or child shape;
#    TCLLLAMA JSON DUPLICATE for repeated object names.
# Side effects: None.
# Processing flow: P1. Check the kind and immediate payload.
#    P2. Check immediate child shapes and decoded key uniqueness for containers.
# Example: ::tclllama::json::make object [list enabled [::tclllama::json::make boolean true]]
proc ::tclllama::json::make {kind {data {}}} {
    try {
        # --- P1. Check the kind and immediate scalar payload
        set node [list $kind $data]
        valueType $node TYPE
        if {$kind eq "string"} {
            textUnits $data TYPE
        } elseif {$kind ni {object array}} {
            checkScalar $kind $data TYPE
        }

        # --- P2. Check children before returning the container
        if {$kind eq "object"} {
            childCount $kind $data TYPE
            set seen {}
            foreach {key entry} $data {
                textUnits $key TYPE
                if {[dict exists $seen $key]} {
                    fail DUPLICATE "duplicate JSON member name"
                }
                dict set seen $key 1
                valueType $entry TYPE
            }
        } elseif {$kind eq "array"} {
            childCount $kind $data TYPE
            foreach entry $data {
                valueType $entry TYPE
            }
        }
        return $node
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}

##########
# ::tclllama::json::toNumber
#
# Description: Explicitly convert a number to signed int64 or finite binary64.
# Syntax: ::tclllama::json::toNumber node target
# Arguments: node - Typed number as returned by decode or make.
#    target - int64 for integer lexemes or double for real conversion.
# Returns: Tcl integer or rounded Tcl double. Double preserves signed zero.
# Errors: TCLLLAMA JSON TYPE for incompatible type, target or int64 spelling;
#    TCLLLAMA JSON RANGE for overflow or nonzero double values rounded to zero.
# Side effects: None.
# Processing flow: P1. Check the requested conversion and integer range.
#    P2. Handle exact zero and convert remaining decimal values to finite doubles.
proc ::tclllama::json::toNumber {node target} {
    try {
        # --- P1. Check the target, lexeme, and integer range
        set lexeme [payload $node number]
        checkScalar number $lexeme TYPE
        switch -exact -- $target {
            int64 {
                if {![regexp {\A-?[0-9]+\Z} $lexeme]} {
                    fail TYPE "int64 conversion requires a JSON integer lexeme"
                }
                if {[string length $lexeme] > 20
                    || $lexeme < -9223372036854775808 || $lexeme > 9223372036854775807} {
                    fail RANGE "JSON integer outside int64 range"
                }
                return [expr {$lexeme + 0}]
            }
            double {
                # Conversion continues below.
            }
            default {
                fail TYPE "unknown JSON number conversion"
            }
        }

        # --- P2. Preserve signed zero and reject binary64 overflow or underflow to zero
        if {[regexp {\A-?0(?:\.0+)?(?:[eE]|\Z)} $lexeme]} {
            return [expr {[string index $lexeme 0] eq "-" ? -0.0 : 0.0}]
        }
        if {[catch {expr {double($lexeme)}} result] || abs($result) == Inf || $result == 0.0} {
            fail RANGE "JSON number outside finite double range"
        }
        return $result
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}


# ---------- Serialization ----------

##########
# ::tclllama::json::writeBytes
#
# Description: Append UTF-8 octets within the shared serialized output quota.
# Syntax: ::tclllama::json::writeBytes bufferName quota octets
# Arguments: bufferName - Caller array holding octets and their length. quota - Limits dict.
#    octets - Already encoded UTF-8 or ASCII syntax.
# Returns: Empty on success.
# Errors: TCLLLAMA JSON QUOTA outputBytes.
# Side effects: Appends to a call-local buffer.
proc ::tclllama::json::writeBytes {bufferName quota octets} {
    upvar 1 $bufferName output
    set nextSize [expr {$output(size) + [string length $octets]}]
    checkQuota $quota outputBytes $nextSize
    append output(octets) $octets
    set output(size) $nextSize
    return {}
}

##########
# ::tclllama::json::writeString
#
# Description: Validate, quote and encode a Tcl string in bounded chunks.
# Syntax: ::tclllama::json::writeString bufferName quota name text
# Arguments: bufferName - Caller array holding octets and their length. quota - Limits dict.
#    name - keyBytes or stringBytes. text - Consumer's Tcl 8.6 string.
# Returns: Empty on success.
# Errors: TCLLLAMA JSON SERIALIZATION or QUOTA.
# Side effects: Appends to a call-local buffer.
# Processing flow: P1. Check cheap lower bounds before conversion.
#    P2. Validate and encode chunks without splitting a surrogate pair.
#    P3. Close the string after all chunks fit.
proc ::tclllama::json::writeString {bufferName quota name text} {
    variable QUOTING
    upvar 1 $bufferName output
    # --- P1. Use the code unit count as a lower bound on both octet counts
    set units [string length $text]
    checkQuota $quota $name $units
    checkQuota $quota outputBytes [expr {$output(size) + $units + 2}]
    writeBytes output $quota \"

    # --- P2. Convert and charge bounded chunks
    set size 0
    for {set first 0} {$first < $units} {set first [expr {$last + 1}]} {
        set last [expr {min($first + 4095, $units - 1)}]
        if {$last + 1 < $units
            && [regexp {[\ud800-\udbff]} [string index $text $last]]} {
            incr last
        }
        set chunk [string range $text $first $last]
        textUnits $chunk SERIALIZATION
        set octets [encoding convertto utf-8 $chunk]
        incr size [string length $octets]
        checkQuota $quota $name $size
        checkQuota $quota outputBytes [expr {$output(size) + [string length $octets]}]
        writeBytes output $quota [string map $QUOTING $octets]
    }

    # --- P3. Close the quoted value
    writeBytes output $quota \"
    return {}
}

##########
# ::tclllama::json::writeContainer
#
# Description: Validate and serialize the children of a tagged container.
# Syntax: ::tclllama::json::writeContainer bufferName countName quota kind data depth
# Arguments: bufferName - Caller array holding octets and their length. countName - Caller total value count.
#    quota - Limits dict. kind - object or array. data - Flat pairs or child list.
#    depth - Container depth including this container.
# Returns: Empty on success.
# Errors: TCLLLAMA JSON QUOTA, DUPLICATE or SERIALIZATION.
# Side effects: Updates a call-local buffer and count.
# Processing flow: P1. Check depth and cardinality. P2. Emit validated members
#    or elements in sequence and close the container.
proc ::tclllama::json::writeContainer {bufferName countName quota kind data depth} {
    upvar 1 $bufferName output $countName total
    # --- P1. Check depth and cardinality before descending
    checkQuota $quota depth $depth
    set length [childCount $kind $data SERIALIZATION]
    set isObject [expr {$kind eq "object"}]
    if {$isObject} {
        checkQuota $quota members $length
        writeBytes output $quota "\{"
    } else {
        checkQuota $quota elements $length
        writeBytes output $quota "\["
    }

    # --- P2. Validate and emit the children in encounter order
    set separator {}
    if {$isObject} {
        set seen {}
        foreach {key entry} $data {
            if {[dict exists $seen $key]} {
                fail DUPLICATE "duplicate JSON member name"
            }
            writeBytes output $quota $separator
            writeString output $quota keyBytes $key
            dict set seen $key 1
            writeBytes output $quota :
            writeValue output total $quota $entry $depth
            set separator ,
        }
        writeBytes output $quota "\}"
    } else {
        foreach entry $data {
            writeBytes output $quota $separator
            writeValue output total $quota $entry $depth
            set separator ,
        }
        writeBytes output $quota "\]"
    }
    return {}
}

##########
# ::tclllama::json::writeValue
#
# Description: Validate and emit one node of a caller-supplied typed tree.
# Syntax: ::tclllama::json::writeValue bufferName countName quota node depth
# Arguments: bufferName - Caller array holding octets and their length. countName - Caller total value count.
#    quota - Limits dict. node - Candidate tagged value. depth - Enclosing containers.
# Returns: Empty on success.
# Errors: TCLLLAMA JSON QUOTA, DUPLICATE or SERIALIZATION.
# Side effects: Updates a call-local buffer and count.
proc ::tclllama::json::writeValue {bufferName countName quota node depth} {
    upvar 1 $bufferName output $countName total
    checkQuota $quota values [incr total]
    set kind [valueType $node SERIALIZATION]
    set data [lindex $node 1]
    switch -exact -- $kind {
        object - array {
            writeContainer output total $quota $kind $data [expr {$depth + 1}]
        }
        string {
            writeString output $quota stringBytes $data
        }
        number - boolean - null {
            if {$kind eq "number"} {
                checkQuota $quota numberBytes [string length $data]
            }
            checkScalar $kind $data SERIALIZATION
            if {$kind eq "null"} {
                set data null
            }
            writeBytes output $quota $data
        }
    }
    return {}
}

##########
# ::tclllama::json::encode
#
# Description: Validate a typed tree and serialize a complete UTF-8 JSON document.
# Syntax: ::tclllama::json::encode node ?overrides?
# Arguments: node - Typed JSON value. overrides - Optional limits name/value pairs.
# Returns: ByteArray with compact JSON and no BOM.
# Errors: TCLLLAMA JSON TYPE for invalid limits, or QUOTA, DUPLICATE, SERIALIZATION.
# Side effects: None. The buffer is discarded on failure.
# Example: set bytes [::tclllama::json::encode [::tclllama::json::make number -0]]
proc ::tclllama::json::encode {node {overrides {}}} {
    try {
        set quota [limits $overrides]
        array set buffer {octets {} size 0}
        set count 0
        writeValue buffer count $quota $node 0
        return [binary format a* $buffer(octets)]
    } trap {TCLLLAMA JSON} {message options} {
        return -code error -errorcode [dict get $options -errorcode] \
            -errorinfo $message -errorstack {} $message
    }
}
