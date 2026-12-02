# ========================================================================
# embeddings_benchmark_helpers.tcl -- Embedding benchmark support
# Project: Tcl-Llama
# Module: Embedding measurement support
# Public API: Internal namespace ::embeddingBenchmark only.
# Dependencies: Tcl 8.6 and optional Linux procfs.
# Lifecycle: Sourcing defines metadata, memory and statistics helpers without loading a model.
# Restrictions: Measurements remain in embeddings_benchmark.tcl.
# ========================================================================
package require Tcl 8.6

##########
##########
## Namespace: ::embeddingBenchmark
## Description: Support benchmark metadata, timing distributions and TSV.
## Public API: None. Helpers support the script entry point.
## Internal groups: CPU and memory probes, distribution, field sanitation.
## State: No persistent namespace variables.
## Dependencies: Tcl core and optional procfs files.
## Lifecycle: Defined after the CLI loads the package. Probes close their channels before
##    return.
## Restrictions: The script uses its measurements within the process that runs inference.
namespace eval ::embeddingBenchmark {}

##########
# ::embeddingBenchmark::cpuName
#
# Description:
#    Read the first matching CPU model name.
#
# Syntax:
#    ::embeddingBenchmark::cpuName
#
# Arguments:
#    None.
#
# Returns:
#    Trimmed model name or unavailable if procfs cannot be read or has no matching line.
#
# Errors:
#    Open/read/close errors can propagate after the readability check.
#
# Side effects:
#    Reads /proc/cpuinfo and closes it in finally.
#
# Dependencies:
#    Optional Linux procfs.
proc ::embeddingBenchmark::cpuName {} {
    if {![file readable /proc/cpuinfo]} {
        return unavailable
    }
    set channel [open /proc/cpuinfo r]
    try {
        while {[gets $channel line] >= 0} {
            if {[regexp {^model name\s*:\s*(.*)$} $line -> value]} {
                return [string trim $value]
            }
        }
    } finally {
        close $channel
    }
    return unavailable
}

##########
# ::embeddingBenchmark::memoryStatus
#
# Description:
#    Read process resident memory and its high-water mark.
#
# Syntax:
#    ::embeddingBenchmark::memoryStatus
#
# Arguments:
#    None.
#
# Returns:
#    Dictionary with rss_kb and peak_rss_kb in Linux kB (KiB), or NA for each missing field.
#
# Errors:
#    Open/read/close errors can propagate after the readability check.
#
# Side effects:
#    Reads /proc/self/status and closes it in finally.
#
# Dependencies:
#    Optional Linux procfs.
proc ::embeddingBenchmark::memoryStatus {} {
    set values [dict create rss_kb NA peak_rss_kb NA]
    if {![file readable /proc/self/status]} {
        return $values
    }
    set channel [open /proc/self/status r]
    try {
        while {[gets $channel line] >= 0} {
            if {[regexp {^VmRSS:\s+([0-9]+)\s+kB} $line -> value]} {
                dict set values rss_kb $value
            } elseif {[regexp {^VmHWM:\s+([0-9]+)\s+kB} $line -> value]} {
                dict set values peak_rss_kb $value
            }
        }
    } finally {
        close $channel
    }
    return $values
}

##########
# ::embeddingBenchmark::distribution
#
# Description:
#    Summarize a nonempty latency sample.
#
# Syntax:
#    ::embeddingBenchmark::distribution samples
#
# Arguments:
#    samples - List of real-valued durations in milliseconds.
#
# Returns:
#    Dictionary with median_ms, mad_ms, min_ms and max_ms. Even sample counts average the two middle
#        durations for median_ms and apply the same median rule to absolute deviations for mad_ms.
#
# Errors:
#    Malformed or empty numeric samples can raise Tcl errors.
#
# Side effects:
#    None.
#
# Processing flow:
#    P1. Order the durations and compute their median.
#    P2. Compute absolute deviations and take their median.
proc ::embeddingBenchmark::distribution {samples} {
    # --- P1. Order the durations and compute their median
    set ordered [lsort -real $samples]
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
    return [dict create median_ms $median mad_ms $mad min_ms [lindex $ordered 0] \
        max_ms [lindex $ordered end]]
}

##########
# ::embeddingBenchmark::field
#
# Description:
#    Flatten delimiters in one TSV field.
#
# Syntax:
#    ::embeddingBenchmark::field value
#
# Arguments:
#    value - Tcl text.
#
# Returns:
#    Text with each tab, CR and LF replaced by a space.
#
# Errors:
#    None expected for a valid invocation.
#
# Side effects:
#    None.
proc ::embeddingBenchmark::field {value} {
    return [string map [list "\t" { } "\r" { } "\n" { }] $value]
}

