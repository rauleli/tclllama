# ========================================================================
# inspect_helpers.tcl -- Bounded laboratory inspection probes
# Project: Tcl-Llama
# Module: Host and package capability inspection support
# Public API: Internal namespace ::labInspect only.
# Dependencies: Tcl 8.6. GNU timeout and Bash are required to run external probes.
# Lifecycle: Sourcing defines helpers; no host inspection starts until called.
# Restrictions: External diagnostic commands have a finite execution deadline.
# ========================================================================
package require Tcl 8.6

##########
##########
## Namespace: ::labInspect
## Description: Write report rows and gather optional inputs.
## Public API: None. Helpers support the script entry point.
## Internal groups: TSV, host files, tools and package queries.
## State: commandTimeoutSeconds limits external diagnostics to five seconds by default. Package
##    inspection may change auto_path.
## Dependencies: Tcl core, GNU timeout, caller output, optional commands and package.
## Lifecycle: Initialized once before inspection. Opens and closes its own input channels.
## Restrictions: Callers own the report channel.
namespace eval ::labInspect {
    variable commandTimeoutSeconds 5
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
    #    Missing timeout support or a failed/timed-out command becomes unsupported. Report output
    #        errors propagate.
    #
    # Side effects:
    #    Merges tool stderr into stdout and reads GNU timeout diagnostics from a private temporary
    #        file. TERM is sent at the deadline and KILL follows after one grace second.
    proc probeCommand {channel key command arguments} {
        if {[auto_execok $command] eq {}} {
            row $channel $key unsupported {} "$command is unavailable"
            return
        }
        set timeout [auto_execok timeout]
        set bash [auto_execok bash]
        if {$timeout eq {} || $bash eq {}} {
            row $channel $key unsupported {} {GNU timeout or Bash is unavailable}
            return
        }
        variable commandTimeoutSeconds
        set timedCommand [list {*}$timeout --verbose --signal=TERM --kill-after=1s \
            ${commandTimeoutSeconds}s {*}$bash -c {exec -- "$@" 2>&1} probe $command {*}$arguments]
        set monitor [file tempfile monitorPath]
        close $monitor
        try {
            set code [catch {exec -keepnewline {*}$timedCommand 2> $monitorPath} output]
            set diagnostics [readFile $monitorPath]
        } finally {
            file delete $monitorPath
        }
        if {$code != 0} {
            set reason "$command returned an error"
            if {[regexp {\m(?:TERM|KILL)\M} $diagnostics]} {
                set reason "$command exceeded ${commandTimeoutSeconds}-second timeout"
            }
            row $channel $key unsupported $output $reason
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

