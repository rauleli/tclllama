# ========================================================================
# embeddings_characterize_helpers.tcl -- Numeric characterization helpers
# Project: Tcl-Llama
# Module: Embedding result comparison support
# Public API: Internal namespace ::embeddingCharacterize only.
# Dependencies: Tcl 8.6.
# Lifecycle: Sourcing defines pure numeric comparison and norm helpers.
# Restrictions: Characterization invocation remains in embeddings_characterize.tcl.
# ========================================================================
package require Tcl 8.6

##########
##########
## Namespace: ::embeddingCharacterize
## Description: Provide coordinate-level comparisons for characterization.
## Public API: None. Helpers support the script entry point.
## Internal groups: Absolute and relative error, cosine, Euclidean norm.
## State: No persistent namespace variables.
## Dependencies: Tcl numeric commands.
## Lifecycle: Helpers live in the standalone script interpreter.
## Restrictions: Calculations use Tcl double arithmetic on the native list results.
namespace eval ::embeddingCharacterize {}

##########
# ::embeddingCharacterize::compare
#
# Description:
#    Compare same-length coordinate lists.
#
# Syntax:
#    ::embeddingCharacterize::compare left right
#
# Arguments:
#    left - Batched numeric vector.
#    right - Individual numeric reference.
#
# Returns:
#    Dictionary with valid, max_abs, max_relative and cosine. Unequal lengths or non-finite values
#        that reach the finite check yield valid 0. Relative error ignores reference magnitudes at
#        or below 1e-8. An unavailable relative error or zero-norm cosine is NA.
#
# Errors:
#    Invalid list/numeric input and Tcl arithmetic failures propagate.
#
# Side effects:
#    None.
#
# Preconditions:
#    Use finite lists within the numeric range of double arithmetic.
#
# Processing flow:
#    P1. Reject unequal lengths and initialize accumulators.
#    P2. Accumulate coordinate errors, dot product and squared norms.
#    P3. Compute cosine when defined and emit the comparison.
proc ::embeddingCharacterize::compare {left right} {
    # --- P1. Reject unequal lengths and initialize accumulators
    if {[llength $left] != [llength $right]} {
        return [dict create valid 0 max_abs NA max_relative NA cosine NA]
    }
    set maxAbsolute 0.0
    set maxRelative 0.0
    set hasRelative 0
    set dot 0.0
    set leftNorm 0.0
    set rightNorm 0.0
    # --- P2. Accumulate coordinate errors, dot product and squared norms
    foreach a $left b $right {
        set a [expr {double($a)}]
        set b [expr {double($b)}]
        if {![expr {abs($a) < Inf && abs($b) < Inf}]} {
            return [dict create valid 0 max_abs NA max_relative NA cosine NA]
        }
        set difference [expr {abs($a - $b)}]
        if {$difference > $maxAbsolute} {
            set maxAbsolute $difference
        }
        if {abs($b) > 1.0e-8} {
            set relative [expr {$difference / abs($b)}]
            if {$relative > $maxRelative} {
                set maxRelative $relative
            }
            set hasRelative 1
        }
        set dot [expr {$dot + $a * $b}]
        set leftNorm [expr {$leftNorm + $a * $a}]
        set rightNorm [expr {$rightNorm + $b * $b}]
    }
    # --- P3. Compute cosine when defined and emit the comparison
    if {$leftNorm <= 0.0 || $rightNorm <= 0.0} {
        set cosine NA
    } else {
        set cosine [expr {$dot / sqrt($leftNorm * $rightNorm)}]
    }
    return [dict create valid 1 max_abs $maxAbsolute \
        max_relative [expr {$hasRelative ? $maxRelative : "NA"}] cosine $cosine]
}

##########
# ::embeddingCharacterize::norm
#
# Description:
#    Compute a Euclidean norm without modifying the vector.
#
# Syntax:
#    ::embeddingCharacterize::norm vector
#
# Arguments:
#    vector - Numeric Tcl list.
#
# Returns:
#    Square root of the sum of squared coordinates.
#
# Errors:
#    Tcl numeric and list errors propagate.
#
# Side effects:
#    None.
proc ::embeddingCharacterize::norm {vector} {
    set squared 0.0
    foreach value $vector {
        set squared [expr {$squared + double($value) * double($value)}]
    }
    return [expr {sqrt($squared)}]
}

##########
# ::embeddingCharacterize::minimumCosine
#
# Description:
#    Return the minimum defined cosine or NA when no comparison defines one.
#
# Syntax:
#    ::embeddingCharacterize::minimumCosine values
#
# Arguments:
#    values - List of finite cosine values and the literal NA marker.
#
# Returns:
#    Lowest finite cosine, or NA when the list contains no defined value.
#
# Errors:
#    Raises TCL_ERROR for a value that is neither NA nor a finite number.
#
# Side effects:
#    None.
proc ::embeddingCharacterize::minimumCosine {values} {
    set found 0
    set minimum NA
    foreach value $values {
        if {$value eq "NA"} {
            continue
        }
        if {![string is double -strict $value] ||
            ![expr {abs(double($value)) < Inf}]} {
            error "invalid cosine value"
        }
        if {!$found || $value < $minimum} {
            set minimum $value
            set found 1
        }
    }
    return $minimum
}

