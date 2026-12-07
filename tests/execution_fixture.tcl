# ========================================================================
# execution_fixture.tcl
# Project: Tcl-Llama
# Module: Synthetic Thread producer for execution tests
# License: See LICENSE.
# Description: Exercise byte transfer, cancellation, limits and owned channels.
# Public API: produce in the assigned job interpreter.
# Dependencies: Tcl 8.6 and the Thread producer aliases.
# Files: The hold kind opens a test-owned file with a job-owned channel.
# Lifecycle: The file is sourced anew for every assignment.
# Restrictions: Only for model-free tests.
# ========================================================================

##########
# ::produce
#
# Description: Run a deterministic operation selected by the request kind.
# Syntax: produce request
# Arguments: request - Validated execution request dict.
# Returns: Binary fixture result where applicable.
# Errors: Injected failure or producer checkpoint/emit error.
# Side effects: May hold a channel, publish deltas or delay at checkpoints.
# Processing flow: Select the fixture behavior, then return the payload.
##########
proc ::produce {request} {
    set data [dict get $request data]

    # --- P1. Select the fixture behavior
    switch -- [dict get $request kind] {
        stream {
            for {set i 0} {$i < 2} {incr i} {
                ::tclllama::execution::emit delta $data
            }
        }
        stress {
            for {set i 0} {$i < 192} {incr i} {
                ::tclllama::execution::emit delta $data
            }
        }
        delay {
            for {set i 0} {$i < 200} {incr i} {
                after 3
                ::tclllama::execution::checkpoint
            }
        }
        pause {
            after 350
        }
        hold {
            # Leave the channel registered solely in the child interpreter.
            set channel [open $data r]
            ::tclllama::execution::emit progress {stage open count 1 unit channels}
            ::tclllama::execution::emit delta hello
        }
        failure {
            ::tclllama::execution::emit delta $data
            error "injected producer exception"
        }
        oversized {
            return [string repeat x 16385]
        }
    }

    # --- P2. Return the fixture payload
    return $data
}
