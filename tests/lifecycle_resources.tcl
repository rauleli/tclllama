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

# ---------- Linux process and GGUF mapping measurements ----------

##########
# ::lifecycleReadProcKilobytes
#
# Description:
#    Read one named numeric metric from a Linux proc status file.
#
# Syntax:
#    ::lifecycleReadProcKilobytes path field
#
# Arguments:
#    path - Readable proc file.
#    field - Fixed metric name such as VmRSS or VmHWM.
#
# Returns:
#    Integer with the source kB value interpreted as KiB.
#
# Errors:
#    TCL_ERROR for an absent metric or an I/O failure. A close error can replace an earlier error.
#
# Side effects:
#    Reads until a match or EOF, then closes the channel in finally.
proc lifecycleReadProcKilobytes {path field} {
    set channel [open $path r]
    try {
        while {[gets $channel line] >= 0} {
            if {[regexp [format {^%s:\s+([0-9]+)\s+kB$} $field] $line -> value]} {
                return $value
            }
        }
    } finally {
        close $channel
    }
    error "metric $field is unavailable in $path"
}

##########
# ::lifecycleMeasure
#
# Description:
#    Collect process and model mapping metrics from three procfs files.
#
# Syntax:
#    ::lifecycleMeasure modelPath
#
# Arguments:
#    modelPath - Normalized, nonempty model path used as a substring filter in mapping headers.
#
# Returns:
#    Dictionary with rss_kib, hwm_kib, available smaps_rollup fields, gguf_maps and GGUF mapping
#        Size, Rss and Pss totals in KiB.
#
# Errors:
#    Missing status fields, unreadable proc files and I/O errors propagate. Missing rollup fields
#        are absent from the dictionary.
#
# Side effects:
#    Reads process status, rollup and per-mapping totals sequentially and closes each acquired
#        channel.
#
# Dependencies:
#    Linux procfs and lifecycleReadProcKilobytes.
#
# Preconditions:
#    Run in the process whose mappings are measured. Other mappings with a matching path substring
#        can be counted.
#
# Processing flow:
#    P1. Read resident and high-water process memory.
#    P2. Collect process-level rollup fields.
#    P3. Aggregate matching model-file mapping metrics.
#    P4. Return the metric dictionary.
proc lifecycleMeasure {modelPath} {
    # --- P1. Read resident and high-water process memory
    set metrics [dict create \
        rss_kib [lifecycleReadProcKilobytes /proc/self/status VmRSS] \
        hwm_kib [lifecycleReadProcKilobytes /proc/self/status VmHWM]]

    # --- P2. Collect process-level rollup fields
    set rollup [open /proc/self/smaps_rollup r]
    try {
        while {[gets $rollup line] >= 0} {
            if {[regexp {^(Pss|Anonymous|Private_Clean|Private_Dirty|Shared_Clean|Shared_Dirty):\s+([0-9]+)\s+kB$} $line -> key value]} {
                dict set metrics [string tolower $key] $value
            }
        }
    } finally {
        close $rollup
    }

    # --- P3. Aggregate matching model-file mapping metrics
    set channel [open /proc/self/smaps r]
    set currentModel 0
    set size 0
    set rss 0
    set pss 0
    set mapCount 0
    set mapSize 0
    set mapRss 0
    set mapPss 0
    try {
        while {[gets $channel line] >= 0} {
            if {[regexp {^[0-9a-f]+-[0-9a-f]+\s} $line]} {
                if {$currentModel} {
                    incr mapCount
                    incr mapSize $size
                    incr mapRss $rss
                    incr mapPss $pss
                }
                set currentModel [expr {[string first $modelPath $line] >= 0}]
                set size 0
                set rss 0
                set pss 0
                continue
            }
            if {$currentModel && [regexp {^(Size|Rss|Pss):\s+([0-9]+)\s+kB$} $line -> field value]} {
                switch -- $field {
                    Size { set size $value }
                    Rss { set rss $value }
                    Pss { set pss $value }
                }
            }
        }
        if {$currentModel} {
            incr mapCount
            incr mapSize $size
            incr mapRss $rss
            incr mapPss $pss
        }
    } finally {
        close $channel
    }

    # --- P4. Return the metric dictionary
    dict set metrics gguf_maps $mapCount
    dict set metrics gguf_size_kib $mapSize
    dict set metrics gguf_rss_kib $mapRss
    dict set metrics gguf_pss_kib $mapPss
    return $metrics
}

##########
# ::lifecycleReport
#
# Description:
#    Print one cycle-stage measurement and return the metrics.
#
# Syntax:
#    ::lifecycleReport modelPath cycle stage
#
# Arguments:
#    modelPath - Normalized model path.
#    cycle - Caller cycle label.
#    stage - Single-word stage label.
#
# Returns:
#    Dictionary returned by lifecycleMeasure. Printed memory values are in KiB and gguf_maps is a
#        count.
#
# Errors:
#    Measurement and output errors propagate. With an absent rollup field the fallback branch
#        currently attempts to invoke n/a and can raise TCL_ERROR.
#
# Side effects:
#    Reads procfs through lifecycleMeasure and writes one line to stdout.
#
# Dependencies:
#    lifecycleMeasure and a writable stdout.
proc lifecycleReport {modelPath cycle stage} {
    set metrics [lifecycleMeasure $modelPath]
    set fields {rss_kib hwm_kib pss anonymous private_clean private_dirty shared_clean shared_dirty}
    set fields [lmap field $fields {
        if {[dict exists $metrics $field]} { dict get $metrics $field } else { "n/a" }
    }]
    puts "cycle=$cycle stage=$stage rss_kib=[lindex $fields 0] hwm_kib=[lindex $fields 1] pss_kib=[lindex $fields 2] anonymous_kib=[lindex $fields 3] private_clean_kib=[lindex $fields 4] private_dirty_kib=[lindex $fields 5] shared_clean_kib=[lindex $fields 6] shared_dirty_kib=[lindex $fields 7] gguf_maps=[dict get $metrics gguf_maps] gguf_size_kib=[dict get $metrics gguf_size_kib] gguf_rss_kib=[dict get $metrics gguf_rss_kib] gguf_pss_kib=[dict get $metrics gguf_pss_kib]"
    return $metrics
}

##########
# ::lifecycleCreateHandle
#
# Description:
#    Create the small context used by the resource scenarios.
#
# Syntax:
#    ::lifecycleCreateHandle modelPath scenario
#
# Arguments:
#    modelPath - Local compatible GGUF.
#    scenario - multisequence selects two independent sampling sequences. Other values use the
#        ordinary setup.
#
# Returns:
#    Live context handle owned by the caller.
#
# Errors:
#    Model and context errors propagate.
#
# Side effects:
#    Loads the model and requests context size 512, batch 32 and two threads.
#
# Dependencies:
#    llama::init.
proc lifecycleCreateHandle {modelPath scenario} {
    if {$scenario eq "multisequence"} {
        return [llama::init $modelPath 512 -options [dict create \
            n_seq_max 2 sequence_sampling true n_batch 32 \
            n_threads 2 n_threads_batch 2]]
    }
    return [llama::init $modelPath 512 -options [dict create \
        n_batch 32 n_threads 2 n_threads_batch 2]]
}

##########
# ::lifecycleRunScenario
#
# Description:
#    Run a bounded workload variant and check the fixture mappings on teardown.
#
# Syntax:
#    ::lifecycleRunScenario modelPath scenario packageDir cycle
#
# Arguments:
#    modelPath - Normalized GGUF path.
#    scenario - plain, infer, snapshot, multisequence, handles or interpreter.
#    packageDir - Package search directory for the child interpreter.
#    cycle - Label for measurement rows.
#
# Returns:
#    Empty string on successful completion.
#
# Errors:
#    TCL_ERROR for an unknown scenario, a failed mapping invariant or an underlying binding, procfs
#        or output error.
#
# Side effects:
#    Creates and frees context handles or a child interpreter. Records stage metrics. For handles,
#        requires a mapping after first free and none after both frees. Other scenarios require zero
#        after sole-handle or interpreter teardown.
#
# Dependencies:
#    llama commands, lifecycleCreateHandle, lifecycleReport and lifecycleMeasure.
#
# Preconditions:
#    Supply a model compatible with the chosen scenario. Run without other loads of the same model
#        in the process.
#
# Processing flow:
#    P1. For a single handle, measure initialization, workload and final release.
#    P2. For two handles, verify that the second retains mappings until its own release.
#    P3. For interpreter ownership, compare mappings before and after deleting the child.
proc lifecycleRunScenario {modelPath scenario packageDir cycle} {
    switch -- $scenario {
        plain - infer - snapshot - multisequence {
            # --- P1. Measure the single-handle lifecycle
            set handle [lifecycleCreateHandle $modelPath $scenario]
            try {
                lifecycleReport $modelPath $cycle after_init
                if {$scenario eq "infer"} {
                    llama::generate $handle "lifecycle check" -max_tokens 1
                } elseif {$scenario eq "snapshot"} {
                    llama::generate $handle "lifecycle snapshot" -max_tokens 1
                    llama::snapshot_save $handle
                    llama::snapshot_discard $handle
                } elseif {$scenario eq "multisequence"} {
                    set tokens [llama::tokenize $handle "lifecycle branches"]
                    llama::sequence $handle prefill 0 $tokens
                    llama::sequence $handle generate 0 -options {
                        temperature 0 seed 101
                    } -max_tokens 1
                    llama::sequence $handle fork 0 1
                    llama::sequence $handle generate 0 -max_tokens 1
                    llama::sequence $handle generate 1 -max_tokens 1
                }
                lifecycleReport $modelPath $cycle after_workload
            } finally {
                llama::free $handle
            }
            set afterFree [lifecycleReport $modelPath $cycle after_free]
            if {[dict get $afterFree gguf_maps] != 0} {
                error "GGUF mappings remain after freeing the only handle"
            }
        }
        handles {
            # --- P2. Check mapping survival and release with two handles
            set first [lifecycleCreateHandle $modelPath plain]
            set second {}
            try {
                lifecycleReport $modelPath $cycle after_first_handle
                set second [lifecycleCreateHandle $modelPath plain]
                lifecycleReport $modelPath $cycle after_second_handle
                llama::free $first
                set first {}
                set afterFirstFree [lifecycleReport $modelPath $cycle after_first_free]
                if {[dict get $afterFirstFree gguf_maps] == 0} {
                    error "second handle lost its GGUF mapping after first handle free"
                }
                llama::generate $second "second handle remains live" -max_tokens 1
            } finally {
                if {$first ne {}} { llama::free $first }
                if {$second ne {}} { llama::free $second }
            }
            set afterBothFree [lifecycleReport $modelPath $cycle after_both_free]
            if {[dict get $afterBothFree gguf_maps] != 0} {
                error "GGUF mappings remain after freeing both handles"
            }
        }
        interpreter {
            # --- P3. Measure before and after deleting the owning interpreter
            set child [interp create]
            try {
                interp eval $child [list lappend auto_path $packageDir]
                interp eval $child {package require tclllama 0.1.0}
                interp eval $child [list set modelPath $modelPath]
                interp eval $child {
                    set handle [llama::init $modelPath 512]
                    llama::generate $handle "interpreter teardown" -max_tokens 1
                }
                lifecycleReport $modelPath $cycle before_interp_delete
                interp delete $child
                lifecycleReport $modelPath $cycle after_interp_delete
            } finally {
                if {[interp exists $child]} { interp delete $child }
            }
            set afterDelete [lifecycleMeasure $modelPath]
            if {[dict get $afterDelete gguf_maps] != 0} {
                error "GGUF mappings remain after deleting the owning interpreter"
            }
        }
        default {
            error "scenario must be plain, infer, snapshot, multisequence, handles, or interpreter"
        }
    }
}

# ---------- Script entry point ----------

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
