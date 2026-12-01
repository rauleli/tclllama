#!/usr/bin/env tclsh
# ========================================================================
# embeddings_characterize.tcl -- Batch/individual numeric characterization
# Project: Tcl-Llama
# Module: Embedding measurement tools
# License: MIT (repository LICENSE).
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Compare a single eight-text native batch against individual embeddings of the same
#    multilingual inputs.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Standalone CLI. Emits an 11-column TSV with summary rows for input prefixes of 2, 4 and 8.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tclllama 0.1.0 and a local GGUF with compatible native sequence pooling and
#    attention.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads the selected GGUF and writes metrics to stdout. Keeps vectors in memory.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Positional packageDir, modelPath, label and optional taskPrefix, empty by default. Use a
#    label without TSV delimiters. The context requests model-default pooling and attention, two
#    threads and room for eight sequences.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh tests/embeddings_characterize.tcl build/local model.gguf label ?taskPrefix?
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    P1 validates arguments and loads the package. P2 builds the corpus and obtains batch and
#    individual vectors. P3 aggregates prefix errors and norms. P4 frees context then model.
#    Invalid CLI input exits 2. Dimension or numeric errors can terminate before all rows are
#    emitted.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    The complete eight-text corpus must fit one native batch. All three rows reuse that batch,
#    without timing separate batches or using a native counter. The reported differences and
#    cosine compare numeric outputs, without measuring semantic quality.
#
# ========================================================================

# --- P1. Validate options and load the package
if {$argc < 3 || $argc > 4} {
    puts stderr "Usage: embeddings_characterize.tcl packageDir modelPath label ?taskPrefix?"
    exit 2
}
set packageDir [file normalize [lindex $argv 0]]
set modelPath [file normalize [lindex $argv 1]]
set modelLabel [lindex $argv 2]
set taskPrefix [expr {$argc == 4 ? [lindex $argv 3] : {}}]
if {![file isfile $modelPath]} {
    puts stderr "model file is not readable: $modelPath"
    exit 2
}

lappend auto_path $packageDir
package require tclllama 0.1.0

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

# --- P2. Prepare the corpus and evaluate both routes
set texts [list \
    {A short English sentence about language models.} \
    {Texto breve en español: acción, pingüino, café y árbol.} \
    {A medium document describes native inference, sequence pooling, and vector representations.} \
    {La inferencia por lotes conserva el orden y separa las secuencias del contexto.} \
    {A repeated document about language models and native embeddings.} \
    {Texto similar en español: modelos nativos, vectores y secuencias independientes.} \
    {A longer entry combines UTF-8 symbols: naïve, café, and 東京 with ordinary English words.} \
    {Documento distinto de longitud media para comparar resultados numéricos y posiciones.}]
if {$taskPrefix ne {}} {
    set prefixed {}
    foreach text $texts {
        lappend prefixed "$taskPrefix$text"
    }
    set texts $prefixed
}

set model [llama::model_load $modelPath]
set context {}
try {
    set context [llama::embedding_context_create $model -options {
        pooling_type model attention_type model n_threads 2 n_threads_batch 2
        n_batch 2048 n_ubatch 512 n_seq_max 8
    }]
    set info [llama::info $context]
    set dimension [dict get $info model n_embd_out]
    set batched [llama::embed_batch $context $texts]
    set individual {}
    set tokenCounts {}
    foreach text $texts {
        lappend individual [llama::embed $context $text]
        lappend tokenCounts [llength [llama::tokenize $context $text]]
    }
    # --- P3. Aggregate coordinate errors, cosine and batched-vector norms
    # Prefix rows share an eight-text batch. The call columns describe the
    # selected comparison workload rather than timing or counting new calls.
    # Minimum cosine starts at 1.0 and only incorporates defined cosines.
    puts "model\tdimension\ttexts\ttokens\tbatch_native_calls\tindividual_native_calls\tmax_abs_error\tmax_relative_error_gt_1e-8\tminimum_cosine\tmin_l2_norm\tmax_l2_norm"
    foreach count {2 4 8} {
        set totalTokens 0
        set maxAbsolute 0.0
        set maxRelative 0.0
        set hasRelative 0
        set minimumCosine 1.0
        set minNorm Inf
        set maxNorm 0.0
        set valid 1
        for {set i 0} {$i < $count} {incr i} {
            incr totalTokens [lindex $tokenCounts $i]
            set comparison [::embeddingCharacterize::compare \
                [lindex $batched $i] [lindex $individual $i]]
            if {![dict get $comparison valid] ||
                [llength [lindex $batched $i]] != $dimension} {
                set valid 0
            }
            if {[dict get $comparison max_abs] ne "NA" &&
                [dict get $comparison max_abs] > $maxAbsolute} {
                set maxAbsolute [dict get $comparison max_abs]
            }
            if {[dict get $comparison max_relative] ne "NA"} {
                if {[dict get $comparison max_relative] > $maxRelative} {
                    set maxRelative [dict get $comparison max_relative]
                }
                set hasRelative 1
            }
            if {[dict get $comparison cosine] ne "NA" &&
                [dict get $comparison cosine] < $minimumCosine} {
                set minimumCosine [dict get $comparison cosine]
            }
            set currentNorm [::embeddingCharacterize::norm [lindex $batched $i]]
            if {$currentNorm < $minNorm} {
                set minNorm $currentNorm
            }
            if {$currentNorm > $maxNorm} {
                set maxNorm $currentNorm
            }
        }
        if {!$valid} {
            error "invalid vector dimensions or non-finite output in first $count texts"
        }
        set relative [expr {$hasRelative ? $maxRelative : "NA"}]
        puts [join [list $modelLabel $dimension $count $totalTokens 1 $count \
            $maxAbsolute $relative $minimumCosine $minNorm $maxNorm] "\t"]
    }
} finally {
    # --- P4. Release the context and model
    if {$context ne {}} {
        llama::context_free $context
    }
    llama::model_free $model
}
