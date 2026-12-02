# ========================================================================
# generation_benchmark_helpers.tcl -- Generation statistics and output helpers
# Project: Tcl-Llama
# Module: Laboratory benchmark support
# Public API: Internal namespace ::generationBenchmark only.
# Dependencies: Tcl 8.6 and optional Linux procfs.
# Lifecycle: Sourcing defines helpers and benchmark metadata without loading a model.
# Restrictions: Benchmark execution remains in generation_benchmark.tcl.
# ========================================================================
package require Tcl 8.6

##########
##########
## Namespace: ::generationBenchmark
## Description: Summarize timings and emit benchmark rows.
## Public API: None. Helpers support the script entry point.
## Internal groups: Statistics, process memory and TSV output.
## State: llamaRevision is the configured engine identifier, threads the requested thread count
##    and contextSize the requested context length.
## Dependencies: Tcl core, optional Linux procfs, package metadata.
## Lifecycle: Initialized before CLI validation. Holds formatting inputs only.
## Restrictions: The revision and requested context fields are labels rather than runtime
##    verification.
namespace eval ::generationBenchmark {
    variable llamaRevision 1719dbb0ee7bdaf56de083079d3613bb670160a5
    variable threads 2
    variable contextSize 2048

    ##########
    # ::generationBenchmark::distribution
    #
    # Description:
    #    Summarize a real-valued sample.
    #
    # Syntax:
    #    ::generationBenchmark::distribution values
    #
    # Arguments:
    #    values - Nonempty list of real numbers in one unit.
    #
    # Returns:
    #    List containing the median and median absolute deviation. Even sample counts average the
    #        two central values for both statistics.
    #
    # Errors:
    #    TCL_ERROR on invalid numeric input or an empty sample.
    #
    # Side effects:
    #    None.
    #
    # Processing flow:
    #    P1. Sort the sample and compute the median.
    #    P2. Compute absolute deviations and take their median.
    proc distribution {values} {
        # --- P1. Sort the sample and compute the median
        set ordered [lsort -real $values]
        set count [llength $ordered]
        if {$count % 2} {
            set median [lindex $ordered [expr {$count / 2}]]
        } else {
            set median [expr {([lindex $ordered [expr {$count / 2 - 1}]] +
                [lindex $ordered [expr {$count / 2}]]) / 2.0}]
        }
        # --- P2. Compute absolute deviations and apply the median rule
        set deviations {}
        foreach value $ordered {
            lappend deviations [expr {abs($value - $median)}]
        }
        set orderedDeviations [lsort -real $deviations]
        if {$count % 2} {
            set mad [lindex $orderedDeviations [expr {$count / 2}]]
        } else {
            set mad [expr {([lindex $orderedDeviations [expr {$count / 2 - 1}]] +
                [lindex $orderedDeviations [expr {$count / 2}]]) / 2.0}]
        }
        return [list $median $mad]
    }

    ##########
    # ::generationBenchmark::memory
    #
    # Description:
    #    Collect process memory counters from Linux procfs.
    #
    # Syntax:
    #    ::generationBenchmark::memory
    #
    # Arguments:
    #    None.
    #
    # Returns:
    #    Dictionary rss_kb and peak_rss_kb from VmRSS and VmHWM, in kernel-reported kB. Each missing
    #        value is NA.
    #
    # Errors:
    #    Open, read and close errors propagate after a file passes the readability check.
    #
    # Side effects:
    #    Closes its input channel in finally.
    #
    # Preconditions:
    #    Readable /proc/self/status for actual counters.
    proc memory {} {
        set metrics [dict create rss_kb NA peak_rss_kb NA]
        if {![file readable /proc/self/status]} {
            return $metrics
        }
        set input [open /proc/self/status r]
        try {
            while {[gets $input line] >= 0} {
                if {[regexp {^VmRSS:\s+([0-9]+)\s+kB} $line -> value]} {
                    dict set metrics rss_kb $value
                } elseif {[regexp {^VmHWM:\s+([0-9]+)\s+kB} $line -> value]} {
                    dict set metrics peak_rss_kb $value
                }
            }
        } finally {
            close $input
        }
        return $metrics
    }

    ##########
    # ::generationBenchmark::emit
    #
    # Description:
    #    Emit one benchmark row in the CLI TSV column order.
    #
    # Syntax:
    #    ::generationBenchmark::emit kind model hash operation samples units ?requested?
    #
    # Arguments:
    #    kind - Record type, cold or warm.
    #    model - Caller label.
    #    hash - SHA-256 of the input file.
    #    operation - Measurement name.
    #    samples - List of elapsed milliseconds.
    #    units - Work per measurement, as reported by the caller.
    #    requested - Requested token cap or NA by default.
    #
    # Returns:
    #    Empty string.
    #
    # Errors:
    #    Statistics, memory and output errors propagate.
    #
    # Side effects:
    #    Writes one row to stdout. Leaves time and deviation empty for an empty sample and writes
    #        throughput NA if it cannot calculate a positive-duration rate.
    #
    # Dependencies:
    #    distribution, memory and Tcl package metadata.
    proc emit {kind model hash operation samples units {requested NA}} {
        variable llamaRevision
        variable threads
        variable contextSize
        if {[llength $samples] == 0} {
            set median $samples
            set mad $samples
        } else {
            lassign [distribution $samples] median mad
        }
        set memory [::generationBenchmark::memory]
        set throughput NA
        if {[string is double -strict $median] && $median > 0 && [string is double -strict $units]} {
            set throughput [expr {1000.0 * $units / $median}]
        }
        puts [join [list $kind $model $hash $llamaRevision [info patchlevel] \
            [package provide tclllama] $threads $contextSize $operation $median $mad \
            $throughput $units [dict get $memory rss_kb] [dict get $memory peak_rss_kb] $requested] "\t"]
    }
}

