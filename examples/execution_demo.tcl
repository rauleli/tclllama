# ========================================================================
# execution_demo.tcl
# Project: Tcl-Llama
# Module: Direct asynchronous binary consumer example
# License: See LICENSE.
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Run a specialized synthetic producer, acknowledge deltas and close.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Standalone Tcl script. Prints binary fragments as hexadecimal.
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6 and the installed tclllama::execution::thread package.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Each job sources the adjacent execution_producer.tcl.
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    Run tclsh examples/execution_demo.tcl with TCLLIBPATH set to the
#    installed package directory.
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Start one owner, await release, drain and collect the owner. Exit
#    normally on success or propagate a Tcl error to the shell.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use a standalone interpreter with a working Tcl event loop.
# ========================================================================

package require tclllama::execution::thread 0.1.0

##########
# ::consumeExecution
#
# Description: Report binary data and acknowledge each consumed delta.
# Syntax: consumeExecution event
# Arguments: event - Version 1 execution event dict.
# Returns: Unspecified.
# Errors: Tcl I/O or credit errors propagate to the supervisor.
# Side effects: Prints data, records terminal status and signals release.
# Execution cycle: The supervisor invokes this prefix in the main event loop.
##########
proc ::consumeExecution {event} {
    switch -- [dict get $event type] {
        delta {
            set data [dict get $event data]
            puts [binary encode hex $data]
            $::executor credit [dict get $event id] [dict get $event seq] [string length $data] 1
        }
        terminal {
            set ::outcome [dict get $event outcome]
        }
        released {
            set ::released 1
        }
    }
}

set file [file join [file dirname [file normalize [info script]]] execution_producer.tcl]
set executor [::tclllama::execution::thread::create \
    [dict create binary [dict create kinds copy file $file]]]
try {
    set request [dict create id 1 kind copy data [binary format H* 00ff80c3]]
    set admission [$executor submit $request [list ::consumeExecution]]
    if {[dict get $admission state] ne "accepted"} {
        error "submission failed: $admission"
    }
    vwait released
    if {$outcome ne "ok"} {
        error "producer completed with outcome $outcome"
    }
} finally {
    $executor close drain [expr {[::tclllama::execution::now] + 2000}]
    while {[dict get [$executor info] state] ne "closed"} {
        after 2 {set ::closePulse 1}
        vwait ::closePulse
    }
    $executor destroy
}
