# ========================================================================
# fragment.tcl
# Project: Tcl-Llama
# Module: RAG fragmentation
# Description: Split source text using a caller-supplied token budget and tokenizer.
# Public API: ::rag::fragment::split and its tokenizer adapter ::rag::fragment::llama_count.
# Dependencies: Tcl 8.6. The adapter also requires llama::tokenize.
# Usage: Source this library before calling split or constructing the adapter prefix.
# Lifecycle: Loading defines commands in the current interpreter. Each split owns its local state.
# Restrictions: Fragment offsets use Tcl string units. The budget includes the supplied prefix.
# References: Adapted conceptually from tclembedding's fragment.tcl. Its license is included
#    in examples/rag/similarity/LICENSE.tclembedding.
# ========================================================================

package require Tcl 8.6


##########
##########
## Namespace: ::rag::fragment
## Description: Measure source slices and return their boundaries.
## Public API: split, llama_count (called by qualified name).
## Internal groups: Unicode boundary traversal.
## State: None.
## Dependencies: Tcl string commands and a caller-selected counting command.
## Lifecycle: Commands are defined when the library is sourced.
## Restrictions: The caller owns the tokenizer context used by llama_count.
namespace eval ::rag::fragment {}

# ---------- Fragment boundaries ----------

##########
# ::rag::fragment::next_boundary
#
# Description: Advance by one Tcl string unit or a matched UTF-16 surrogate pair.
# Syntax: ::rag::fragment::next_boundary text offset
# Arguments: text - Source string. offset - Nonnegative integer position in Tcl units.
# Returns: The next position, or the string length if offset is at or beyond the end.
# Errors: None expected for valid arguments.
# Side effects: None.
# Preconditions: Start at a character boundary.
proc ::rag::fragment::next_boundary {text offset} {
    set size [string length $text]
    if {$offset >= $size} {
        return $size
    }
    scan [string index $text $offset] %c code
    set next [expr {$offset + 1}]
    if {$code >= 0xd800 && $code <= 0xdbff && $next < $size} {
        scan [string index $text $next] %c low
        if {$low >= 0xdc00 && $low <= 0xdfff} {
            incr next
        }
    }
    return $next
}

##########
# ::rag::fragment::split
#
# Description:
#    Partition text into contiguous slices that independently fit the token budget.
#
# Syntax:
#    ::rag::fragment::split text prefix budget count_command
#
# Arguments:
#    text - Nonempty source string.
#    prefix - Text prepended for measurement only.
#    budget - Positive integer maximum per measurement.
#    count_command - Tcl command prefix accepting one additional argument, the prefixed slice.
#
# Returns:
#    Ordered records of the form {start end text token_count}. The exclusive end and inclusive
#    start use Tcl string units. Concatenating the slices recovers the input. Each count is
#    the callback result for the emitted slice. Probe spacing can skip a longer fitting slice.
#
# Errors:
#    Raises "invalid token budget", "empty input", "invalid tokenizer count", or
#    "token budget cannot fit next character" for the corresponding validation failure.
#    Errors raised by the callback propagate to the caller.
#
# Side effects:
#    Invokes the counting command once per probe, including candidates ultimately discarded.
#
# Dependencies:
#    next_boundary and a counter that returns a nonnegative integer.
#
# Processing flow:
#    P1. Validate the budget and input, then initialize the result.
#    P2. Probe progressively longer candidates from the current boundary.
#    P3. Emit the last fitting candidate or raise an error if the first probe failed to fit.
#
# Execution cycle:
#    split invokes the counter synchronously in its interpreter and thread. Each probe completes
#    before the next begins. Calls use local traversal state. A reentrant counter is responsible
#    for any shared resources it uses. Processing ends at the end of the input or on error.
#
# Example:
#    ::rag::fragment::split abc {} 2 {string length}
proc ::rag::fragment::split {text prefix budget count_command} {
    # --- P1. Validate and initialize
    if {![string is integer -strict $budget] || $budget < 1} {
        error "invalid token budget"
    }
    if {$text eq ""} {
        error "empty input"
    }
    set size [string length $text]
    set start 0
    set result {}
    while {$start < $size} {
        # --- P2. Probe candidates
        set end [next_boundary $text $start]
        set best $start
        set best_count 0
        set step 1
        while {1} {
            set candidate [string range $text $start [expr {$end-1}]]
            set count [{*}$count_command "$prefix$candidate"]
            if {![string is integer -strict $count] || $count < 0} {
                error "invalid tokenizer count"
            }
            if {$count > $budget} {
                break
            }
            set best $end
            set best_count $count
            if {$end == $size} {
                break
            }
            set target [expr {min($size,$end+$step)}]
            while {$end < $target} {
                set end [next_boundary $text $end]
            }
            set step [expr {min(1024,$step*2)}]
        }
        # --- P3. Emit the last fitting candidate
        if {$best == $start} {
            error "token budget cannot fit next character"
        }
        lappend result [list $start $best [string range $text $start [expr {$best-1}]] $best_count]
        set start $best
    }
    return $result
}

# ---------- Tokenizer adapter ----------

##########
# ::rag::fragment::llama_count
#
# Description: Count tokens with the special-token settings used for embedding.
# Syntax: ::rag::fragment::llama_count context text
# Arguments: context - Borrowed tokenizer context. text - Complete input, including any prefix.
# Returns: Length of the token list from llama::tokenize.
# Errors: Propagates tokenizer errors or a malformed list result.
# Side effects: Calls the tokenizer in the current interpreter.
# Dependencies: llama::tokenize with -add_special true and -parse_special false.
# Preconditions: The caller supplies a valid context for the duration of the call.
# Execution cycle: When used by split, runs once per probe and returns synchronously.
#    The adapter owns no persistent state and does not reschedule itself.
# Example: set count_command [list ::rag::fragment::llama_count $context]
proc ::rag::fragment::llama_count {context text} {
    return [llength [llama::tokenize $context $text -add_special true -parse_special false]]
}
