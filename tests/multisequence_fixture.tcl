# ========================================================================
# multisequence_fixture.tcl -- Token-aware multisequence prompt selection
# Project: Tcl-Llama
# Module: Binding regression tests
# Dependencies: Tcl 8.6 and the loaded tclllama package.
# Public API: ::tclllama::testfixtures::tokensForBatch and tokensForPair.
# Lifecycle: Synchronously tokenizes prompt candidates and returns the first
#     combination that satisfies the caller's combined token limits.
# Restrictions: Test support only; does not allocate native resources.
# ========================================================================

##########
## Namespace: ::tclllama::testfixtures
## Description: Select deterministic multisequence prompts by effective token count.
## Public API: tokensForBatch, tokensForPair.
## Internal groups: Prompt candidate search.
## State: None.
## Dependencies: Tcl 8.6 and llama::tokenize.
## Lifecycle: Loaded by test suites; no persistent state.
## Restrictions: Test support only; candidate ordering determines selection.
namespace eval ::tclllama::testfixtures {
    namespace export tokensForBatch tokensForPair
}

##########
# ::tclllama::testfixtures::tokensForBatch
#
# Description: Tokenize ordered prompt candidates until their combined count fits a batch.
# Syntax: ::tclllama::testfixtures::tokensForBatch handle capacity candidateGroups
# Arguments: handle - Live context; capacity - Combined token limit; candidateGroups - One
#     ordered prompt list per sequence.
# Returns: A list of {prompt tokenIds} pairs, one for each input group.
# Errors: Raises an error if no candidate combination fits or tokenization fails.
# Side effects: Calls llama::tokenize for candidate strings; does not change inference state.
# Dependencies: llama::tokenize.
proc ::tclllama::testfixtures::tokensForBatch {handle capacity candidateGroups} {
    if {$capacity < 1 || [llength $candidateGroups] < 1} {
        error "capacity and candidate groups must be nonempty"
    }
    set selected {}
    set total 0
    foreach candidates $candidateGroups {
        set match {}
        foreach prompt $candidates {
            set tokens [llama::tokenize $handle $prompt]
            set count [llength $tokens]
            if {$total + $count <= $capacity} {
                set match [list $prompt $tokens]
                set total [expr {$total + $count}]
                break
            }
        }
        if {$match eq {}} {
            error "no tokenized prompt combination fits n_batch $capacity"
        }
        lappend selected $match
    }
    return $selected
}

##########
# ::tclllama::testfixtures::tokensForPair
#
# Description: Select the first ordered prompt pair within an inclusive token range.
# Syntax: ::tclllama::testfixtures::tokensForPair handle minimum capacity left right
# Arguments: handle - Live context; minimum and capacity - Combined token bounds;
#     left and right - Ordered prompt candidates for each sequence.
# Returns: Two {prompt tokenIds} pairs, each with at least one token.
# Errors: Raises an error if no eligible pair exists or tokenization fails.
# Side effects: Tokenizes candidates without changing inference state.
# Dependencies: llama::tokenize.
proc ::tclllama::testfixtures::tokensForPair {handle minimum capacity left right} {
    set rightTokens [lmap prompt $right {
        list $prompt [llama::tokenize $handle $prompt]
    }]
    foreach prompt $left {
        set tokens [llama::tokenize $handle $prompt]
        set leftCount [llength $tokens]
        if {$leftCount == 0} {
            continue
        }
        foreach pair $rightTokens {
            set rightCount [llength [lindex $pair 1]]
            set total [expr {$leftCount + $rightCount}]
            if {$rightCount > 0 && $minimum <= $total && $total <= $capacity} {
                return [list [list $prompt $tokens] $pair]
            }
        }
    }
    error "no nonempty tokenized prompt pair has $minimum to $capacity tokens"
}
