#!/usr/bin/env tclsh
# ========================================================================
# inspect.tcl -- Host and package capability report
# Project: Tcl-Llama
# Module: Laboratory inspection
# License: MIT (repository LICENSE).
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Collect reported OS and CPU information, memory, compiler and optional GPU-tool results,
#    and package introspection without creating a model.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Standalone CLI. Output columns are key, status, value and reason, separated by tabs.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6. Optional Linux procfs and os-release, g++ or c++, lscpu, nvidia-smi, rocm-smi,
#    clinfo, ldd and tclllama 0.1.0.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads host metadata and optional package files. Writes to stdout or creates/truncates the
#    requested TSV, creating parent directories.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Optional -package-dir PATH and -output PATH. Empty package path omits binding queries and
#    empty output uses stdout.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh scripts/lab/inspect.tcl ?-package-dir path? ?-output path?
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    P1 parses options and selects an output channel. P2 emits OS, reported CPU and memory
#    evidence. P3 probes tools and the optional package. P4 closes owned output. Usage errors
#    exit 2. Probe failures normally become rows. Filesystem and channel errors may terminate
#    the script.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    CPU reporting uses the first flags line. Device enumeration and reported flags do not
#    verify instruction execution, OS extended register state or backend compute. Optional
#    commands run synchronously without a local deadline. Reports can contain host and path
#    data.
#
# ========================================================================

##########
##########
## Namespace: ::labInspect
## Description: Write report rows and gather optional inputs.
## Public API: None. Helpers support the script entry point.
## Internal groups: TSV, host files, tools and package queries.
## State: No persistent state. Package inspection may change auto_path.
## Dependencies: Tcl core, caller output, optional commands and package.
## Lifecycle: Initialized once before inspection. Opens and closes its own input channels.
## Restrictions: Callers own the report channel.
namespace eval ::labInspect {
    ##########
    # ::labInspect::row
    #
    # Description:
    #    Write one TSV row with flattened value and reason fields.
    #
    # Syntax:
    #    ::labInspect::row channel key state value reason
    #
    # Arguments:
    #    channel - Writable report channel.
    #    key - Probe identifier.
    #    state - Caller status.
    #    value - Observation.
    #    reason - Diagnostic or empty string.
    #
    # Returns:
    #    Empty string.
    #
    # Errors:
    #    Output errors propagate.
    #
    # Side effects:
    #    Replaces tabs and line breaks in value and reason only, then writes one row.
    proc row {channel key state value reason} {
        set clean [string map [list "\t" { } "\r" { } "\n" { }] $value]
        set why [string map [list "\t" { } "\r" { } "\n" { }] $reason]
        puts $channel "$key\t$state\t$clean\t$why"
    }

    ##########
    # ::labInspect::probeCommand
    #
    # Description:
    #    Run a discovered diagnostic synchronously and report its outcome.
    #
    # Syntax:
    #    ::labInspect::probeCommand channel key command arguments
    #
    # Arguments:
    #    channel - Writable report channel.
    #    key - Probe key.
    #    command - Executable word accepted by auto_execok and exec.
    #    arguments - Tcl list of argument words.
    #
    # Returns:
    #    Empty string.
    #
    # Errors:
    #    Lookup or execution failure becomes unsupported. Report output errors propagate.
    #
    # Side effects:
    #    Runs the command without a deadline, merges stderr into stdout, and emits trimmed output on
    #        success.
    proc probeCommand {channel key command arguments} {
        if {[auto_execok $command] eq {}} {
            row $channel $key unsupported {} "$command is unavailable"
            return
        }
        if {[catch {exec -keepnewline $command {*}$arguments 2>@1} output]} {
            row $channel $key unsupported $output "$command returned an error"
            return
        }
        row $channel $key pass [string trim $output] {}
    }

    ##########
    # ::labInspect::readFile
    #
    # Description:
    #    Read a complete host metadata file if readable.
    #
    # Syntax:
    #    ::labInspect::readFile path
    #
    # Arguments:
    #    path - Input file path.
    #
    # Returns:
    #    Text contents or an empty string for an unreadable or empty file.
    #
    # Errors:
    #    Open, read and close failures propagate after the readability check.
    #
    # Side effects:
    #    Opens input read-only and closes it in finally.
    proc readFile {path} {
        if {![file readable $path]} {
            return {}
        }
        set input [open $path r]
        try {
            set contents [read $input]
        } finally {
            close $input
        }
        return $contents
    }

    ##########
    # ::labInspect::probePackage
    #
    # Description:
    #    Report package load status and available native introspection.
    #
    # Syntax:
    #    ::labInspect::probePackage channel packageDir
    #
    # Arguments:
    #    channel - Writable report channel.
    #    packageDir - Candidate package search directory or empty string to omit.
    #
    # Returns:
    #    Empty string.
    #
    # Errors:
    #    Load and native query errors are written as rows. Channel errors propagate.
    #
    # Side effects:
    #    Appends the directory to auto_path, may load tclllama, and queries engine information,
    #        backends and devices. Does not confirm the loaded path.
    #
    # Dependencies:
    #    tclllama 0.1.0 for native queries.
    proc probePackage {channel packageDir} {
        if {$packageDir eq {}} {
            return
        }
        if {![file isdirectory $packageDir]} {
            row $channel tclllama unsupported {} "package directory not found: $packageDir"
            return
        }
        lappend ::auto_path [file normalize $packageDir]
        if {[catch {package require tclllama 0.1.0} message]} {
            row $channel tclllama fail $message {package load failed}
            return
        }
        row $channel tclllama pass [package provide tclllama] {}
        foreach {key command} {
            engine_info {llama::engine_info}
            backend_info {llama::backend_info}
            devices {llama::devices}
        } {
            if {[catch {{*}$command} value]} {
                row $channel "llama_$key" unsupported $value {native query failed}
            } else {
                row $channel "llama_$key" pass $value {}
            }
        }
    }
}

# --- P1. Parse options and acquire the report channel
set packageDir {}
set outputPath {}
if {$argc % 2} {
    puts stderr "Usage: inspect.tcl ?-package-dir path? ?-output path?"
    exit 2
}
foreach {option value} $argv {
    switch -- $option {
        -package-dir {set packageDir $value}
        -output {set outputPath $value}
        default {
            puts stderr "Unknown option: $option"
            exit 2
        }
    }
}

if {$outputPath eq {}} {
    set channel stdout
} else {
    file mkdir [file dirname [file normalize $outputPath]]
    set channel [open $outputPath w]
}
try {
    # --- P2. Report OS, CPU flags and memory
    puts $channel "key\tstatus\tvalue\treason"
    ::labInspect::row $channel hostname pass [info hostname] {}
    ::labInspect::row $channel os pass $::tcl_platform(os) {}
    ::labInspect::row $channel os_version pass $::tcl_platform(osVersion) {}
    ::labInspect::row $channel machine pass $::tcl_platform(machine) {}
    ::labInspect::row $channel tcl_version pass [info patchlevel] {}
    set release [::labInspect::readFile /etc/os-release]
    if {$release eq {}} {
        ::labInspect::row $channel os_release unsupported {} {/etc/os-release unavailable}
    } else {
        set releaseName \
            [expr {[regexp -line {^(PRETTY_NAME|NAME)=?(.*)$} $release -> key value] ? $value : $release}]
        ::labInspect::row $channel os_release pass $releaseName {}
    }
    set cpuInfo [::labInspect::readFile /proc/cpuinfo]
    set memInfo [::labInspect::readFile /proc/meminfo]
    set swapInfo [::labInspect::readFile /proc/swaps]

    set flags {}
    if {[regexp -line {^flags\s*:\s*(.*)$} $cpuInfo -> flags]} {
        set flags [lsort -unique [split $flags]]
        foreach {feature aliases} {
            sse {sse}
            sse2 {sse2}
            sse3 {sse3 pni}
            ssse3 {ssse3}
            sse4_1 {sse4_1}
            sse4_2 {sse4_2}
            sse4a {sse4a}
            avx {avx}
            avx2 {avx2}
            avx512f {avx512f}
            avx512bw {avx512bw}
            avx512dq {avx512dq}
            avx512vl {avx512vl}
            avx512_vnni {avx512_vnni}
        } {
            set present 0
            foreach alias $aliases {
                if {[lsearch -exact $flags $alias] >= 0} {
                    set present 1
                }
            }
            ::labInspect::row $channel "cpu_$feature" \
                [expr {$present ? "pass" : "unsupported"}] \
                [expr {$present ? "present" : "absent"}] {reported CPU flags}
        }
    } else {
        ::labInspect::row $channel cpu_flags unsupported {} \
            {CPU flags not available in /proc/cpuinfo}
    }

    if {[regexp -line {^model name\s*:\s*(.*)$} $cpuInfo -> value]} {
        ::labInspect::row $channel cpu_model pass $value {}
    } elseif {[regexp -line {^Hardware\s*:\s*(.*)$} $cpuInfo -> value]} {
        ::labInspect::row $channel cpu_model pass $value {}
    } else {
        ::labInspect::row $channel cpu_model unsupported {} {CPU model string unavailable}
    }

    set ram {}
    if {[regexp -line {^MemTotal:\s*(.*)$} $memInfo -> ram]} {
        ::labInspect::row $channel ram pass [string trim $ram] {}
    } else {
        ::labInspect::row $channel ram unsupported {} {MemTotal not available}
    }
    foreach field {SwapTotal SwapFree} {
        if {[regexp -line "^$field:\\s*(.*)$" $memInfo -> value]} {
            ::labInspect::row $channel [string tolower $field] pass [string trim $value] {}
        } else {
            ::labInspect::row $channel [string tolower $field] unsupported {} \
                {not reported by /proc/meminfo}
        }
    }
    # --- P3. Probe diagnostic tools and the optional package
    if {[auto_execok g++] ne {}} {
        ::labInspect::probeCommand $channel compiler [auto_execok g++] {--version}
    } elseif {[auto_execok c++] ne {}} {
        ::labInspect::probeCommand $channel compiler [auto_execok c++] {--version}
    } else {
        ::labInspect::row $channel compiler unsupported {} {no C++ compiler found}
    }
    foreach {key command arguments} {
        lscpu lscpu {-J}
        nvidia_smi nvidia-smi {--query-gpu=name,driver_version --format=csv,noheader}
        rocm_smi rocm-smi {--showproductname}
        opencl clinfo {-l}
    } {
        ::labInspect::probeCommand $channel $key $command $arguments
    }

    if {$packageDir ne {}} {
        ::labInspect::probePackage $channel $packageDir
        set extension [file join $packageDir tclllama.so]
        if {[file isfile $extension]} {
            ::labInspect::probeCommand $channel linked_libraries ldd [list $extension]
        } else {
            ::labInspect::row $channel linked_libraries unsupported {} "$extension not found"
        }
    }
} finally {
    # --- P4. Close the report file if the script opened it
    if {$channel ne "stdout"} {
        close $channel
    }
}
