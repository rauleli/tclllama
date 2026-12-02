# ========================================================================
# app.tcl
# Project: Tcl-Llama
# Module: RAG application orchestration
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Initialize the embedding pipeline, open the selected retrieval store and run a chat session
#    with a native or Ollama generator.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::rag::app::run. The REPL uses ::rag::app::retrieve as an internal callback.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, Tcllib sha256 1.x, tclllama, the binding, retrieve, generate and repl libraries, and the
#    selected SQL driver and similarity implementation.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads a UTF-8 Tcl configuration dictionary and an embedding GGUF. SQLite also opens the
#    existing index and loads a caller-selected extension. Native generation opens a separate
#    GGUF.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Configuration keys describe index identity, embedding and generation limits.
#    TCLLLAMA_RAG_MIN_SCORE and TCLLLAMA_RAG_TOPK override configured retrieval limits.
#    TCLLLAMA_OLLAMA_PORT overrides the default port 11434. TCLLLAMA_RAG_MODEL_LABEL overrides
#    the displayed generator label.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    The native and Ollama interactive examples source this file and call run with explicit
#    paths and backend settings.
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Each run loads its contexts, borrows standard channels for the REPL and attempts to release
#    successfully acquired models, contexts and store on exit.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    One active session per interpreter. Callers must select trusted configuration, extension
#    and model files and keep corpus data in private storage.
# ========================================================================

package require Tcl 8.6
package require sha256 1


##########
##########
## Namespace: ::rag::app
## Description: Share a session and retrieval callback between native and Ollama entry points.
## Public API: run, called by qualified name.
## Internal groups: Retrieval callback and session orchestration.
## State: embed_context, backend, corpus, store_config, query_prefix and min_score describe the
##    current session.
## Dependencies: The selected ::rag store and the binding, retrieve, generate and repl modules.
## Lifecycle: State is initialized on source and overwritten by run. Cleanup attempts to release
##    handles but does not reset the session variables.
## Restrictions: Retrieve only during the active run. Shared state makes overlapping or
##    reentrant runs unsupported.
namespace eval ::rag::app {
    variable embed_context {}
    variable backend {}
    variable corpus {}
    variable store_config {}
    variable query_prefix {}
    variable min_score {}
}


# ---------- Retrieval callback ----------

##########
# ::rag::app::retrieve
#
# Description:
#    Forward a REPL question to the shared query pipeline with the active settings.
#
# Syntax:
#    ::rag::app::retrieve question topk
#
# Arguments:
#    question - Tcl text to embed.
#    topk - Positive maximum number of ranked rows requested before score filtering.
#
# Returns:
#    Ordered evidence dictionaries with text and source, or an empty list.
#
# Errors:
#    Retrieval and state-dependent errors propagate to the REPL.
#
# Side effects:
#    Reads session variables and borrows the active store and embedding context.
#
# Preconditions:
#    run has opened and checked the store and created the embedding context.
#
# Execution cycle:
#    The REPL invokes this prefix synchronously in its interpreter and appends question and
#        topk. One call per ordinary question. The caller consumes evidence or handles the
#        failure. Reentry into application setup is unsupported.
proc ::rag::app::retrieve {question topk} {
    variable backend
    variable corpus
    variable store_config
    variable embed_context
    variable query_prefix
    variable min_score
    return [::rag::retrieve::query $backend $corpus $store_config $embed_context $query_prefix $min_score $question $topk]
}


# ---------- Chat session ----------

##########
# ::rag::app::run
#
# Description:
#    Validate configuration, acquire retrieval and generation resources, and run the common
#        REPL.
#
# Syntax:
#    ::rag::app::run mode backend location database user extension corpus embedding_model
#        config_file generator
#
# Arguments:
#    mode - native or ollama.
#    backend - sqlite or mysql.
#    location - Existing SQLite path or local MySQL socket path.
#    database, user - MySQL database and account. SQLite ignores both.
#    extension - SQLite similarity extension path. MySQL ignores it.
#    corpus - ID of a completed index.
#    embedding_model - Path to the embedding GGUF to hash and load.
#    config_file - UTF-8 Tcl dictionary read as data. Required keys are model_sha256, dimension,
#        embedding_context, document_prefix, query_prefix, min_score, topk, max_context_chars,
#        max_history_chars and generation_max_tokens. Optional binding_sha256 pins the loaded
#        module. Optional threads defaults to 2 and must be 1..256. Context and generation sizes
#        are in tokens, character limits in Tcl string units, dimension in float components, and
#        topk in rows.
#    generator - Native GGUF path or an installed Ollama model name.
#
# Returns:
#    The REPL result, normally empty on EOF or an exit command.
#
# Errors:
#    Rejects invalid mode, arity or backend, missing keys, mismatched hashes or embedding
#        dimension, and invalid thread counts. Configuration, channel, package, store, native
#        runtime and uncaught REPL errors propagate. If a store open fails, run leaves any
#        partial cleanup to that implementation. SQLite open attempts its own cleanup after
#        acquisition and propagates the initialization error. A configuration-channel close or
#        extension-disable error in finally can supersede an earlier error. Final session cleanup
#        catches and discards each cleanup error, allowing later attempts to proceed.
#
# Side effects:
#    Reads configuration and model files, updates namespace state, opens a SQL connection, and
#        may enable SQLite extension loading briefly. Prints startup labels to stdout and passes
#        stdin/stdout to the REPL. Ollama generation sends messages to the loopback server with
#        a timeout of 120000 milliseconds. On exit, attempts to release each nonempty handle
#        in order: generation context, embedding context, embedding model. Then attempts to
#        close the store only if its open returned successfully. Each attempt runs under catch.
#        Standard channels remain caller-owned.
#
# Dependencies:
#    ::rag::binding::verify, the selected store, llama commands, ::rag::generate and
#        ::rag::repl::run.
#
# Preconditions:
#    The caller loads the sibling libraries and tclllama. The stored corpus must match the
#        complete ingestion configuration. An Ollama server, when selected, is already running.
#
# Processing flow:
#    P1. Validate invocation and read configuration.
#    P2. Verify module and model identity and derive settings.
#    P3. Open the store and load the SQLite similarity function when selected.
#    P4. Check corpus configuration and create the embedding context.
#    P5. Select the generation context or Ollama request prefix.
#    P6. Display session labels and drive the REPL.
#    P7. Attempt cleanup in dependency order.
#
# Execution cycle:
#    Prints the startup banner, then blocks in the REPL. Retrieval and generation run as
#        synchronous prefixes on the same interpreter. No periodic work is scheduled. The shared
#        session does not support nested or concurrent runs.
proc ::rag::app::run {mode args} {
    variable embed_context
    variable backend
    variable corpus
    variable store_config
    variable query_prefix
    variable min_score
    # --- P1. Validate invocation and read configuration
    if {$mode ni {native ollama} || [llength $args] != 9} {
        error "usage: backend location database user extension corpus embedding_model config_file generator"
    }
    lassign $args backend location database user extension corpus embedding config_file generator
    if {$backend ni {sqlite mysql}} {
        error "backend must be sqlite or mysql"
    }
    set f [open $config_file r]
    try {fconfigure $f -encoding utf-8; set config [string trim [read $f]]} finally {
        close $f
    }
    foreach key {model_sha256 dimension embedding_context document_prefix query_prefix min_score topk max_context_chars max_history_chars generation_max_tokens} {
        if {![dict exists $config $key]} {
            error "configuration missing $key"
        }
    }
    # --- P2. Verify module and model identity and derive settings
    ::rag::binding::verify $config
    set expected_hash [dict get $config model_sha256]
    if {![regexp {^[0-9a-f]{64}$} $expected_hash] || [::sha2::sha256 -hex -filename $embedding] ne $expected_hash} {
        error "embedding model hash mismatch"
    }
    set dimension [dict get $config dimension]
    set query_prefix [dict get $config query_prefix]
    set min_score [dict get $config min_score]
    if {[info exists ::env(TCLLLAMA_RAG_MIN_SCORE)]} {
        set min_score $::env(TCLLLAMA_RAG_MIN_SCORE)
    }
    set topk [dict get $config topk]
    if {[info exists ::env(TCLLLAMA_RAG_TOPK)]} {
        set topk $::env(TCLLLAMA_RAG_TOPK)
    }
    set threads [expr {[dict exists $config threads] ? [dict get $config threads] : 2}]
    if {![string is integer -strict $threads] || $threads < 1 || $threads > 256} {
        error "invalid thread count"
    }
    set store_config \
        [list rag-ingest-v1 $config prefix [dict get $config document_prefix] dimension $dimension]
    set store_open 0
    set model {}
    set embed_context {}
    set generation_context {}
    try {
        # --- P3. Open the store and load the SQLite similarity function when selected
        if {$backend eq "sqlite"} {
            ::rag::sqlite::open $location 0
            set store_open 1
            set extension [file normalize $extension]
            ::rag::sqlite::db enable_load_extension 1
            try {
                ::rag::sqlite::db eval {SELECT load_extension($extension,'sqlite3_similarity_init')}
            } finally {
                ::rag::sqlite::db enable_load_extension 0
            }
        } else {
            ::rag::mysql::open $location $database $user
            set store_open 1
        }
        # --- P4. Check corpus configuration and create the embedding context
        ::rag::${backend}::check_config $corpus $store_config
        set model [llama::model_load $embedding]
        set embed_context \
            [llama::embedding_context_create $model [dict get $config embedding_context] -options [list pooling_type model attention_type model n_threads $threads n_threads_batch $threads n_batch 256 n_ubatch 256 n_seq_max 4]]
        if {[dict get [llama::info $embed_context] model n_embd_out] != $dimension} {
            error "model dimension mismatch"
        }
        # --- P5. Select the generation context or Ollama request prefix
        if {$mode eq "native"} {
            set generation_context \
                [llama::init $generator 2048 -options {n_threads 2 n_threads_batch 2}]
            set generate \
                [list ::rag::generate::native $generation_context {temperature 0.2 top_k 40 top_p 0.9} [dict get $config generation_max_tokens]]
        } else {
            set port 11434
            if {[info exists ::env(TCLLLAMA_OLLAMA_PORT)]} {
                set port $::env(TCLLLAMA_OLLAMA_PORT)
            }
            set generate \
                [list ::rag::generate::ollama $port $generator 120000 [dict get $config generation_max_tokens]]
        }
        # --- P6. Display session labels and drive the REPL
        set model_label $generator
        if {[info exists ::env(TCLLLAMA_RAG_MODEL_LABEL)]} {
            set model_label $::env(TCLLLAMA_RAG_MODEL_LABEL)
        } elseif {$mode eq "native"} {
            set model_label [file tail $generator]
        }
        set backend_label [string totitle $backend]
        puts "Chat RAG local. Escribe /ayuda para ver los comandos."
        puts "Modelo seleccionado: $model_label"
        puts "Base seleccionada: $backend_label ($corpus)"
        puts "Cada pregunta se procesa de forma independiente."
        ::rag::repl::run stdin stdout ::rag::app::retrieve $generate $topk \
            [dict get $config max_context_chars] [dict get $config max_history_chars]
    } finally {
        # --- P7. Attempt cleanup in dependency order
        if {$generation_context ne ""} {
            catch {llama::free $generation_context}
        }
        if {$embed_context ne ""} {
            catch {llama::context_free $embed_context}
        }
        if {$model ne ""} {
            catch {llama::model_free $model}
        }
        if {$store_open} {
            catch {::rag::${backend}::close}
        }
    }
}
