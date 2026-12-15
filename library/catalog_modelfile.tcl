# ========================================================================
# catalog_modelfile.tcl
# Project: Tcl-Llama
# Module: Modelfile data parser
# License: MIT (repository LICENSE).
# Description: Compile a bounded local recipe to ordered configuration layers.
# Public API: None. Used by ::tclllama::catalog::createModel.
# Dependencies: Tcl 8.6 and rl_json 0.15.7 or later in the 0.x series.
# Lifecycle: Parsing retains no state between calls.
# Restrictions: A fixed directive and parameter set. Performs no I/O or evaluation.
# ========================================================================

##########
##########
## Namespace: ::tclllama::catalog
## Description: Parse recipes for the catalog defined in model_catalog.tcl.
## Public API: None in this module.
## Internal groups: Syntax, parameter types and configuration serialization.
## State: None.
## Dependencies: The catalog configuration bound and rl_json.
## Lifecycle: Procedures load with the catalog package.
## Restrictions: Source selection and authorization belong to the caller of the parser.
namespace eval ::tclllama::catalog {}

##########
# ::tclllama::catalog::modelfileError
#
# Description: Report a diagnostic at a one-based source line.
# Syntax: ::tclllama::catalog::modelfileError kind line message
# Arguments: kind - Diagnostic class. line - One-based line. message - Reason.
# Returns: No normal result.
# Errors: TCLLLAMA CATALOG MODELFILE kind line.
# Side effects: None.
proc ::tclllama::catalog::modelfileError {kind line message} {
    throw [list TCLLLAMA CATALOG MODELFILE $kind $line] "Modelfile line $line: $message"
}

##########
# ::tclllama::catalog::modelfileValue
#
# Description:
#    Parse a literal value and consume continuation lines for triple-quoted text.
#
# Syntax:
#    ::tclllama::catalog::modelfileValue text lines indexName
#
# Arguments:
#    text - Remainder of the directive line after its command and optional key.
#    lines - All input lines. indexName - Caller's variable with the zero-based cursor.
#
# Returns:
#    Tcl string with delimiters removed and embedded newlines preserved.
#
# Errors:
#    TCLLLAMA CATALOG MODELFILE SYNTAX line for a missing value or malformed quotes.
#
# Side effects:
#    Advances the caller's cursor to the last consumed line.
#
# Processing flow:
#    P1. Choose a quoting form.
#    P2. Accumulate literal lines or return the unquoted value.
proc ::tclllama::catalog::modelfileValue {text lines indexName} {
    upvar 1 $indexName cursor
    set line [expr {$cursor + 1}]

    # --- P1. Choose a quoting form
    set text [string trimleft $text " \t"]
    if {$text eq {}} {
        modelfileError SYNTAX $line "missing value"
    }
    set quote {}
    if {[string range $text 0 2] eq {"""}} {
        set quote {"""}
    } elseif {[string index $text 0] eq {"}} {
        set quote {"}
    }
    if {$quote eq {}} {
        return [string trimright $text " \t"]
    }

    # --- P2. Collect literal text until the closing delimiter
    set remainder [string range $text [string length $quote] end]
    set value {}
    while {[set end [string first $quote $remainder]] < 0} {
        if {$quote eq {"} || [incr cursor] >= [llength $lines]} {
            modelfileError SYNTAX $line "unterminated quoted value"
        }
        append value $remainder \n
        set remainder [lindex $lines $cursor]
    }
    set after [expr {$end + [string length $quote]}]
    if {[string trim [string range $remainder $after end] " \t"] ne {}} {
        modelfileError SYNTAX $line "unexpected text after a quoted value"
    }
    append value [string range $remainder 0 [expr {$end - 1}]]
    return $value
}

##########
# ::tclllama::catalog::modelfileParameter
#
# Description:
#    Convert a parameter operand to a JSON construction specification.
#
# Syntax:
#    ::tclllama::catalog::modelfileParameter key value line
#
# Arguments:
#    key - Case-sensitive parameter name. value - Literal operand.
#    line - One-based source line for errors.
#
# Returns:
#    A two-element rl_json number or string specification.
#
# Errors:
#    TCLLLAMA CATALOG MODELFILE PARAMETER line for unsupported names or invalid values.
#
# Side effects:
#    None.
#
# Processing flow:
#    P1. Select a type from the supported parameter names.
#    P2. Check lexical form and the storage range.
proc ::tclllama::catalog::modelfileParameter {key value line} {
    # --- P1. Select the requested type
    if {$key eq {stop}} {
        return [list string $value]
    }

    # --- P2. Validate the supported representation
    if {$key in {num_ctx num_predict repeat_last_n seed top_k}} {
        if {[regexp {^-?(0|[1-9][0-9]{0,9})$} $value] &&
            $value >= -2147483648 && $value <= 2147483647} {
            return [list number $value]
        }
    } elseif {$key in {temperature top_p min_p repeat_penalty presence_penalty frequency_penalty}} {
        if {[string length $value] <= 128 &&
            [regexp {^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$} $value] &&
            ![catch {expr {abs(double($value)) <= 1.7976931348623157e308}} finite] && $finite} {
            return [list number $value]
        }
    } else {
        modelfileError PARAMETER $line "unsupported parameter name"
    }
    modelfileError PARAMETER $line "invalid numeric parameter"
}

##########
# ::tclllama::catalog::parseModelfile
#
# Description:
#    Produce ordered configuration overrides and a single source operand.
#
# Syntax:
#    ::tclllama::catalog::parseModelfile text
#
# Arguments:
#    text - Recipe text, at most CONFIG_LIMIT UTF-8 bytes.
#
# Returns:
#    Dict with from, sourceLine and layers. Each layer is a pair of role suffix and raw bytes.
#
# Errors:
#    TCLLLAMA CATALOG LIMIT or TCLLLAMA CATALOG MODELFILE class line. For NUL or
#    a bare carriage return, line identifies the first offending character.
#    Encoding errors propagate.
#
# Side effects:
#    None.
#
# Processing flow:
#    P1. Bound and normalize the recipe text, then reject invalid line characters.
#    P2. Parse directives and collect replacement fields in first-appearance order.
#    P3. Serialize bounded configuration payloads in that order.
proc ::tclllama::catalog::parseModelfile {text} {
    variable CONFIG_LIMIT

    # --- P1. Validate size and normalize line endings
    if {[string length $text] > $CONFIG_LIMIT ||
        [string length [encoding convertto utf-8 $text]] > $CONFIG_LIMIT} {
        throw {TCLLLAMA CATALOG LIMIT} "Modelfile exceeds the configuration byte limit"
    }
    set text [string map [list \r\n \n] $text]
    if {[regexp -indices {[\x00\r]} $text invalidRange]} {
        set precedingText [string range $text 0 [expr {[lindex $invalidRange 0] - 1}]]
        set line [expr {1 + [regexp -all \n $precedingText]}]
        modelfileError SYNTAX $line "NUL and bare carriage returns are unsupported"
    }
    set lines [split $text \n]
    set from {}
    set sourceLine 0
    set layers {}
    set fields {}
    set parameters {}
    set stops {}
    set messages {}

    # --- P2. Parse data directives
    for {set i 0} {$i < [llength $lines]} {incr i} {
        set line [expr {$i + 1}]
        set input [string trimleft [lindex $lines $i] " \t"]
        if {$input eq {} || [string index $input 0] eq {#}} {
            continue
        }
        if {![regexp {^([A-Za-z]+)(?:[ \t]+(.*))?$} $input -> directive operand]} {
            modelfileError SYNTAX $line "expected a directive"
        }
        set directive [string toupper $directive]
        if {$directive ni {FROM TEMPLATE SYSTEM PARAMETER LICENSE MESSAGE}} {
            modelfileError DIRECTIVE $line "unsupported directive $directive"
        }
        if {$directive in {PARAMETER MESSAGE}} {
            if {![regexp {^([^ \t]+)[ \t]+(.*)$} $operand -> key operand]} {
                modelfileError SYNTAX $line "$directive requires a key and value"
            }
        }
        set value [modelfileValue $operand $lines i]
        switch -exact -- $directive {
            FROM {
                if {$from ne {} || $value eq {} || [string first \n $value] >= 0} {
                    modelfileError SOURCE $line "FROM must occur once with a nonempty source"
                }
                set from $value
                set sourceLine $line
            }
            TEMPLATE -
            SYSTEM {
                dict set fields [string tolower $directive] $value
            }
            LICENSE {
                dict lappend fields license $value
            }
            PARAMETER {
                set spec [modelfileParameter $key $value $line]
                if {$key eq {stop}} {
                    lappend stops $spec
                    dict set parameters $key {}
                } else {
                    dict set parameters $key $spec
                }
                dict set fields params {}
            }
            MESSAGE {
                if {$key ni {system user assistant}} {
                    modelfileError MESSAGE $line "unsupported message role"
                }
                lappend messages [list object role [list string $key] content [list string $value]]
                dict set fields messages {}
            }
        }
    }
    if {$from eq {}} {
        modelfileError SOURCE 1 "FROM is required"
    }

    # --- P3. Serialize text layers and typed JSON without evaluation
    dict for {field value} $fields {
        switch -exact -- $field {
            params {
                if {[llength $stops]} {
                    dict set parameters stop [list array {*}$stops]
                }
                set value [::rl_json::json new object {*}$parameters]
            }
            messages {
                set value [::rl_json::json new array {*}$messages]
            }
            license {
                foreach license $value {
                    lappend layers [list license [encoding convertto utf-8 $license]]
                }
                continue
            }
        }
        set bytes [encoding convertto utf-8 $value]
        if {[string length $bytes] > $CONFIG_LIMIT} {
            throw {TCLLLAMA CATALOG LIMIT} "serialized configuration exceeds the byte limit"
        }
        lappend layers [list $field $bytes]
    }
    return [dict create from $from sourceLine $sourceLine layers $layers]
}
