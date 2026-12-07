# ========================================================================
# execution_producer.tcl
# Project: Tcl-Llama
# Module: Synthetic byte-copy producer for the execution example
# License: See LICENSE.
# Description: Publish a byte payload in bounded chunks and return it whole.
# Public API: produce (in the job interpreter).
# Dependencies: Execution Thread producer aliases.
# Lifecycle: Sourced into a fresh job interpreter for every assignment.
# Restrictions: The consumer must grant credit for each emitted delta.
# ========================================================================

##########
# ::produce
#
# Description: Copy the request payload in chunks of at most 2048 bytes.
# Syntax: produce request
# Arguments: request - Execution request dict containing byte payload data.
# Returns: Original byte array.
# Errors: A cancelled or invalid emit propagates to the owner runtime.
# Side effects: May block on delta credit inside the owner interpreter.
##########
proc ::produce {request} {
    set data [dict get $request data]
    for {set offset 0} {$offset < [string length $data]} {incr offset 2048} {
        set chunk [string range $data $offset [expr {$offset + 2047}]]
        ::tclllama::execution::emit delta $chunk
    }
    return $data
}
