#!/usr/bin/env tclsh
# ========================================================================
# lifecycle_resources.tcl -- Linux model lifecycle measurements
# Project: Tcl-Llama
# Module: Binding resource characterization
# License: MIT (repository LICENSE).
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Measure process memory and model-file mappings around repeated allocation, optional
#    inference and teardown.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Standalone CLI. Prints one key/value header and one space-delimited measurement per cycle
#    stage.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tclllama 0.1.0, Linux procfs with status, smaps_rollup and smaps, and a compatible
#    local GGUF.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads a local model and current process procfs files. Reports include resolved package and
#    model paths.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    packageDir and modelPath are positional. cycles is an integer 1..20, default 5. scenario
#    defaults to infer and accepts plain, infer, snapshot, multisequence, handles or
#    interpreter.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh tests/lifecycle_resources.tcl packageDir modelPath ?cycles? ?scenario?
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    P1 validates inputs and loads the binding. P2 records a before_init baseline for each cycle
#    and runs the chosen scenario. lifecycleRunScenario records workload and teardown stages.
#    Bad arity exits 2. Validation, workload and metric errors propagate.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    The probe samples aggregate process memory and GGUF path matches. Mapping checks cover
#    final release and survival in the two-handle scenario. RSS, HWM and PSS are observations
#    with no leak threshold or cross-process comparison. Results depend on Linux accounting,
#    allocator state and the fixture.
#
# ========================================================================

package require Tcl 8.6

source [file join [file dirname [info script]] lifecycle_resources_helpers.tcl]

# --- P1. Validate arguments, procfs and package availability
if {$argc < 2 || $argc > 4} {
    puts stderr "Usage: tclsh lifecycle_resources.tcl packageDir modelPath ?cycles? ?scenario?"
    puts stderr "Scenarios: plain, infer, snapshot, multisequence, handles, interpreter"
    exit 2
}

set packageDir [file normalize [lindex $argv 0]]
set modelPath [file normalize [lindex $argv 1]]
set cycles [expr {$argc >= 3 ? [lindex $argv 2] : 5}]
set scenario [expr {$argc >= 4 ? [lindex $argv 3] : "infer"}]
if {![string is integer -strict $cycles] || $cycles < 1 || $cycles > 20} {
    error "cycles must be an integer from 1 through 20"
}
if {![file isfile $modelPath]} {
    error "model file does not exist: $modelPath"
}
if {![file isfile /proc/self/smaps_rollup] || ![file isfile /proc/self/smaps]} {
    error "this probe requires Linux /proc/self/smaps and smaps_rollup"
}
lappend auto_path $packageDir
package require tclllama 0.1.0

puts "model=$modelPath scenario=$scenario cycles=$cycles package=$packageDir"
# --- P2. Record each baseline and run the selected workload
for {set cycle 1} {$cycle <= $cycles} {incr cycle} {
    lifecycleReport $modelPath $cycle before_init
    lifecycleRunScenario $modelPath $scenario $packageDir $cycle
}
