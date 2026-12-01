# ========================================================================
# generate.tcl
# Project: Tcl-Llama
# Module: RAG generation adapters
# Description: Return one chat result from tclllama or a local Ollama service.
# Public API: ::rag::generate::native and ::rag::generate::ollama.
# Dependencies: Tcl 8.6. Native needs tclllama. Ollama loads Tcl http, json::write and rl_json
#    0.15.7 on invocation.
# Configuration: Caller supplies a native context and sampling options, or an Ollama loopback
#    port, model and millisecond timeout. Both take a generation token limit.
# Usage: Bind runtime arguments in a command prefix and let the REPL append the messages list.
# Lifecycle: Native borrows an existing context. Ollama owns the HTTP token until request
#    processing ends.
# Restrictions: Ollama uses nonstreaming HTTP on IPv4 loopback. Caller chooses what evidence may
#    be passed to the generator.
# ========================================================================

package require Tcl 8.6


##########
##########
## Namespace: ::rag::generate
## Description: Adapt runtime results to the REPL answer-string contract.
## Public API: native, ollama, called by qualified name.
## Internal groups: Native chat and local HTTP chat.
## State: None retained by this namespace.
## Dependencies: tclllama or Tcl http with both JSON libraries.
## Lifecycle: One synchronous call per response. The embedding pipeline and model installation
##    are caller responsibilities.
## Restrictions: Context and server reentrancy depend on their runtimes. Do not reuse a busy
##    native context recursively.
namespace eval ::rag::generate {}


# ---------- Chat callbacks ----------

##########
# ::rag::generate::native
#
# Description:
#    Request detailed native chat output and annotate token, context or cancellation truncation.
#
# Syntax:
#    ::rag::generate::native context options max_tokens messages
#
# Arguments:
#    context - Borrowed tclllama chat context.
#    options - Sampling options dictionary accepted by llama::chat.
#    max_tokens - Positive generated-token limit passed through.
#    messages - Complete list of role/content dictionaries.
#
# Returns:
#    Output text with an incomplete-response suffix for token_limit, context_limit or cancelled.
#
# Errors:
#    llama::chat and missing result keys propagate to the caller.
#
# Side effects:
#    Executes inference on the supplied context. Does not free it.
#
# Execution cycle:
#    The REPL invokes the prefix synchronously on its interpreter with messages appended. It
#        consumes the returned text and reports callback errors. No timer, rescheduling or
#        reentry into the same busy context is assumed.
proc ::rag::generate::native {context options max_tokens messages} {
    set result [llama::chat $context $messages -options $options \
        -max_tokens $max_tokens -details true]
    set answer [dict get $result output]
    set reason [dict get $result reason]
    if {$reason in {token_limit context_limit cancelled}} {
        append answer "\n\[Response incomplete: $reason\]"
    }
    return $answer
}

##########
# ::rag::generate::ollama
#
# Description:
#    Post a complete chat request to a local Ollama model and validate its completion.
#
# Syntax:
#    ::rag::generate::ollama port model timeout_ms max_tokens messages
#
# Arguments:
#    port - Integer IPv4 loopback port, 1..65535.
#    model - Nonempty installed model name.
#    timeout_ms - Positive HTTP timeout in milliseconds.
#    max_tokens - Positive num_predict in generated tokens.
#    messages - List of dictionaries containing role and content.
#
# Returns:
#    Nonempty message content. Adds a token-limit note for done_reason length, or a
#        missing-reason note when that lookup fails.
#
# Errors:
#    Rejects invalid settings, non-ok transport status, non-200 HTTP response, invalid JSON
#        object, done other than boolean true, and missing or empty content. Package, encoding,
#        message dictionary and HTTP errors can propagate. Cleanup failure in finally supersedes
#        a pending result or error.
#
# Side effects:
#    Loads HTTP and JSON packages when needed and sends UTF-8 messages with stream and think
#        false and fixed sampling/context settings. Owns a successfully returned HTTP token and
#        cleans it up in finally. Does not install or unload models.
#
# Preconditions:
#    A local Ollama server can serve the requested model and the caller authorizes sending
#        message text to it.
#
# Processing flow:
#    P1. Load dependencies and validate limits.
#    P2. Encode messages and submit the loopback request.
#    P3. Validate transport and response completion.
#    P4. Release the request token.
#
# Execution cycle:
#    The REPL appends messages and invokes synchronously in its interpreter. The call waits for
#        the HTTP result or failure; Tcl http can service events while waiting. No application
#        retry, timer or reentry is provided. The REPL consumes the returned answer or reports
#        the error.
#
# Example:
#    [list ::rag::generate::ollama 11434 example-model 120000 32] builds a prefix for the REPL.
proc ::rag::generate::ollama {port model timeout_ms max_tokens messages} {
    # --- P1. Load dependencies and validate limits
    package require http
    package require json::write
    package require rl_json 0.15.7
    if {![string is integer -strict $port] || $port < 1 || $port > 65535
        || ![string is integer -strict $timeout_ms] || $timeout_ms < 1
        || ![string is integer -strict $max_tokens] || $max_tokens < 1 || $model eq ""} {
        error "invalid Ollama configuration"
    }
    # --- P2. Encode messages and submit the loopback request
    set items {}
    foreach message $messages {
        lappend items \
            [::json::write object role [::json::write string [dict get $message role]] content [::json::write string [dict get $message content]]]
    }
    set options \
        [::json::write object temperature 0.2 top_k 40 top_p 0.9 num_ctx 2048 num_thread 2 num_predict $max_tokens]
    set body \
        [::json::write object model [::json::write string $model] stream false think false options $options messages [::json::write array {*}$items]]
    set token [::http::geturl "http://127.0.0.1:$port/api/chat" -method POST \
        -type application/json -query [encoding convertto utf-8 $body] -timeout $timeout_ms]
    try {
        # --- P3. Validate transport and response completion
        if {[::http::status $token] ne "ok"} {
            error "Ollama request failed: [::http::status $token]"
        }
        if {[::http::ncode $token] != 200} {
            error "Ollama HTTP status [::http::ncode $token]"
        }
        set data [encoding convertfrom utf-8 [::http::data $token]]
        if {![::rl_json::json valid $data] || [::rl_json::json type $data] ne "object"} {
            error "invalid Ollama JSON"
        }
        if {[catch {::rl_json::json type $data done} type] || $type ne "boolean" || ![::rl_json::json get $data done]} {
            error "incomplete Ollama response"
        }
        if {[catch {::rl_json::json get $data message content} answer] || $answer eq ""} {
            error "missing Ollama response content"
        }
        if {[catch {::rl_json::json get $data done_reason} reason]} {
            append answer "\n\[Completion reason unavailable\]"
        } elseif {$reason eq "length"} {
            append answer "\n\[Response incomplete: token limit\]"
        }
        return $answer
    } finally {
        # --- P4. Release the request token
        ::http::cleanup $token
    }
}
