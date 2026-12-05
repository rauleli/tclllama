#!/usr/bin/env tclsh
# ========================================================================
# fim.tcl -- Inspect or generate a StarCoder2 insertion from Tcl
# Project: Tcl-Llama
# Module: Binding examples
# License: MIT (repository LICENSE).
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Print the exact FIM prompt IDs, or emit only the generated insertion.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Command-line example. Stdout carries a Tcl ID list in prepare mode or
#    insertion bytes in generate mode. Generate diagnostics go to stderr.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6 and tclllama. Supply a local StarCoder2 GGUF with the PSM policy.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads a caller-selected GGUF. The script creates no files.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Use TCLLIBPATH to select the installed package if needed. The generation
#    mode uses CPU and reserves 16 output tokens.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh examples/fim.tcl prepare|generate model.gguf prefix suffix
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Load one model, execute one synchronous operation, then release the model.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    The synthetic fixture can verify this execution path with no claim about
#    insertion quality. Empty prefix and suffix are admitted.
#
# ========================================================================

if {$argc != 4 || [lindex $argv 0] ni {prepare generate}} {
    puts stderr {usage: tclsh examples/fim.tcl prepare|generate model.gguf prefix suffix}
    exit 2
}
lassign $argv mode path prefix suffix
package require tclllama 0.1.0
set model [llama::model_load $path -options {n_gpu_layers 0}]
try {
    if {$mode eq "prepare"} {
        puts [dict get [llama::fim prepare $model $prefix $suffix] prompt_ids]
    } else {
        set result [llama::fim generate $model $prefix $suffix -options {
            n_threads 2 max_tokens 16 sampling {temperature 0}
        }]
        puts stderr [dict get $result reason]
        fconfigure stdout -translation binary
        puts -nonewline [dict get $result insertion]
    }
} finally {
    llama::model_free $model
}
