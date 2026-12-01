#!/usr/bin/env tclsh
# ========================================================================
# interactive_ollama.tcl
# Project: Tcl-Llama
# Module: RAG interactive local Ollama generation
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Start the shared evidence-backed REPL with local Ollama generation. Only generation uses
#    the loopback Ollama /api/chat endpoint. tclllama computes query embeddings.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Command-line entry point.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tclllama 0.1.0, the selected SQL driver and similarity
#    function, the shared RAG libraries, and the Tcl http, json::write and rl_json packages and
#    a listening local Ollama with the requested model.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads a configuration dictionary and embedding GGUF. SQLite also opens the database file
#    and loads the supplied similarity extension. MySQL uses an existing database and local
#    socket.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    The application requires the exact ingestion configuration. See lib/app.tcl for keys,
#    units and environment overrides. An optional trailing --verbose writes a launch message
#    to stderr. --debug also reports Tcl and package versions and the selected backend. By
#    default the client emits no startup diagnostics. Native engine logging uses its own
#    defaults. TCLLLAMA_OLLAMA_PORT selects the local port (default 11434).
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh interactive_ollama.tcl backend location database user extension corpus
#    embedding_model config_file ollama_model ?--verbose|--debug?
#    backend is sqlite or mysql. location is a SQLite database path or MySQL socket. database
#    and user apply to MySQL, extension applies to SQLite, and corpus selects an existing
#    complete corpus.
#    Reads questions from stdin and prints status, answers and requested sources on stdout. EOF
#    and documented exit aliases end normally. Package, launch and uncaught session errors reach
#    tclsh. The REPL reports question failures and continues.
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Load the binding, selected store and common modules, then hand off to app::run. The
#    application owns model, context and store cleanup and borrows the standard channels.
#    Retrieval and generation calls run synchronously in the REPL.
#
#    P1. Load the binding and parse the optional trailing diagnostic flag.
#    P2. Validate the selected backend and source the RAG libraries.
#    P3. Report launch when requested and hand off to the shared application.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use trusted model, configuration and extension files and a permitted private corpus. The
#    shared application is a single active session per interpreter. Messages are sent only to
#    the configured IPv4 loopback port.
#
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    examples/rag/lib/app.tcl and examples/rag/lib/repl.tcl.
# ========================================================================

# --- P1. Load the binding and parse the optional trailing diagnostic flag
package require Tcl 8.6
package require tclllama 0.1.0
set diagnosticFlag {}
if {[llength $argv] && [lindex $argv end] in {--verbose --debug}} {
    set diagnosticFlag [lindex $argv end]
    set argv [lrange $argv 0 end-1]
}
# --- P2. Validate the selected backend and source the RAG libraries
set here [file dirname [file normalize [info script]]]
if {![llength $argv] || [lindex $argv 0] ni {sqlite mysql}} {
    error "first argument must be sqlite or mysql"
}
set backend [lindex $argv 0]
if {$diagnosticFlag eq "--debug"} {
    puts stderr [format {RAG startup: Tcl %s, tclllama %s, backend %s.} \
        [info patchlevel] [package present tclllama] $backend]
}
source [file join $here lib ${backend}_store.tcl]
foreach name {binding retrieve generate repl app} {
    source [file join $here lib $name.tcl]
}
# --- P3. Report launch when requested and hand off to the shared application
if {$diagnosticFlag ne {}} {
    puts stderr "RAG startup: launching ollama session."
}
::rag::app::run ollama {*}$argv
