# ========================================================================
# server_cli.tcl
# Project: Tcl-Llama
# Module: Foreground service host
# License: See LICENSE.
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Start and observe a server instance under the foreground launcher.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Internal launcher entry point. Use tclllama-server for operator access.
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tclllama::server, and Linux procfs for the inherited pulse pipe.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Loads packages beside this script and opens the inherited control and pulse pipes.
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    See SERVER.md for the options and environment.
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclllama-server ?--config path? ?--set key value ...?
#    Writes one readiness line to stdout. Startup errors go to stderr.
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    EOF on the inherited control pipe requests stop. Send a pulse each lifecycle turn until
#    cleanup or escalation. The launcher owns final process collection.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Run under the launcher with its private pipes.
# ========================================================================

package require Tcl 8.6
set auto_path [linsert $auto_path 0 [file dirname [file normalize [info script]]]]

##########
##########
## Namespace: ::tclllama::serverHost
## Description: Connect the process watchdog and the service event loop.
## Public API: None.
## Internal groups: Startup, periodic observation and shutdown.
## State: Control and pulse channels, current service and final exit status.
## Dependencies: Tcl channels and the server package.
## Lifecycle: One launch and one stop per process.
## Restrictions: The launcher assigns the control and pulse descriptors.
namespace eval ::tclllama::serverHost {
    variable control
    variable pulse
    variable service
    variable result
}

##########
# ::tclllama::serverHost::finish
#
# Description: Publish a final exit result to the owning event loop.
# Syntax: finish code reason
# Arguments: code - Exit status; reason - Safe diagnostic label or empty.
# Returns: Empty string.
# Errors: None expected.
# Side effects: Disables control callbacks and wakes the driver.
proc ::tclllama::serverHost::finish {code reason} {
    variable control
    variable result
    fileevent $control readable {}
    if {$reason ne {}} {
        puts stderr "tclllama-server: $reason"
    }
    set result $code
    return {}
}

##########
# ::tclllama::serverHost::onControl
#
# Description: Request shutdown after the launcher closes its control channel.
# Syntax: onControl
# Arguments: None.
# Returns: Empty string.
# Errors: Shutdown errors become process escalation.
# Side effects: Closes admission and initiates cancellation.
# Execution cycle: Readable control pipe, disarmed on EOF.
proc ::tclllama::serverHost::onControl {} {
    variable control
    variable service
    read $control 1
    if {[eof $control]} {
        fileevent $control readable {}
        if {[catch {::tclllama::server::stop $service}]} {
            finish 3 stopControl
        }
    }
    return {}
}

##########
# ::tclllama::serverHost::tick
#
# Description: Advance the application lifecycle and pulse the watchdog.
# Syntax: tick
# Arguments: None.
# Returns: Empty string.
# Errors: Failed observations or pulse writes request escalation.
# Side effects: Publishes a pulse or sets the final exit status.
# Processing flow: P1. Inspect service and finalize a confirmed stop.
#    P2. Report escalation or schedule the next pulse.
# Execution cycle: Runs on the host event loop every 100 ms, until finish.
proc ::tclllama::serverHost::tick {} {
    variable pulse
    variable service

    # --- P1. Observe release and destroy only after confirmation
    if {[catch {
        set snapshot [::tclllama::server::poll $service]
        set state [dict get $snapshot state]
        if {$state eq "stopped"} {
            ::tclllama::server::destroy $service
        }
    }]} {
        finish 3 observationFailed
        return {}
    }

    # --- P2. Report stop or pulse while the event loop remains alive
    switch -- $state {
        stopped {
            finish 0 {}
        }
        escalated {
            finish 3 [dict get $snapshot reason]
        }
        default {
            if {[catch {puts -nonewline $pulse .}]} {
                finish 3 watchdogUnavailable
            } else {
                after 100 [namespace code tick]
            }
        }
    }
    return {}
}

##########
# ::tclllama::serverHost::main
#
# Description: Run one foreground service controlled by the launcher.
# Syntax: main controlFd pulseFd arguments
# Arguments: controlFd, pulseFd - Inherited pipe FDs; arguments - CLI option list.
# Returns: Process exit code.
# Errors: Startup errors return 2; unexpected host errors reach the top level.
# Side effects: Owns the service and pulse channel for the process lifetime.
# Processing flow: P1. Load and validate settings. P2. Start and publish readiness.
#    P3. Run the event loop until completion or escalation.
proc ::tclllama::serverHost::main {controlFd pulseFd arguments} {
    variable control
    variable pulse
    variable service
    variable result

    # --- P1. Load the package and validate data configuration
    if {[catch {package require tclllama::server}]} {
        puts stderr "tclllama-server: packageUnavailable"
        return 2
    }
    if {[catch {
        ::tclllama::server::config::fromCommandLine $arguments [array get ::env]
    } config]} {
        puts stderr "tclllama-server: invalid configuration: $config"
        return 2
    }

    # --- P2. Set up control, start the service and publish readiness
    set control [open /proc/self/fd/$controlFd {RDONLY NONBLOCK}]
    try {
        fconfigure $control -blocking 0
        set pulse [open /proc/self/fd/$pulseFd wb]
        fconfigure $pulse -buffering none
        if {[catch {::tclllama::server::start $config} service options]} {
            switch -- [lrange [dict get $options -errorcode] 0 1] {
                {POSIX EADDRINUSE} {set reason addressInUse}
                {TCL PACKAGE} {set reason packageUnavailable}
                {SERVER H3} {set reason socketModuleUnavailable}
                default {set reason startupFailed}
            }
            puts stderr "tclllama-server: $reason"
            return 2
        }
        fileevent $control readable [namespace code onControl]
        set port [dict get [::tclllama::server::info $service] port]
        puts "tclllama-server ready 127.0.0.1:$port"
        flush stdout
        puts -nonewline $pulse R

        # --- P3. Run event turns until teardown completes or escalates
        after 0 [namespace code tick]
        vwait [namespace which -variable result]
        return $result
    } finally {
        close $control
        if {[info exists pulse]} {
            close $pulse
        }
    }
}

if {[catch {::tclllama::serverHost::main [lindex $argv 0] [lindex $argv 1] [lrange $argv 2 end]} code]} {
    puts stderr "tclllama-server: hostFailure"
    exit 3
}
exit $code
