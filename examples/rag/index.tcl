#!/usr/bin/env tclsh
# ========================================================================
# index.tcl
# Project: Tcl-Llama
# Module: RAG corpus indexing
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Build or resume one private SQL corpus from extractor JSON Lines and tclllama embeddings.
#    The script fragments the entire input before opening the store.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Command-line entry point.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tclllama 0.1.0, Tcllib sha256 1.x, rl_json 0.15.7, json::write and the selected SQL driver
#    (sqlite3 or tdbc::mysql). Uses the binding, fragmentation, extraction and ingestion
#    libraries.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads the configuration dictionary, embedding GGUF and UTF-8 LF-delimited extractor
#    records. The database path must be outside the public source tree for SQLite. MySQL
#    connects to an existing dedicated database through the supplied local socket.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    The configuration is a Tcl dictionary read as data. Required fields are model_sha256,
#    model_reference, model_revision, quantization, pooling, normalization, input_sha256,
#    dimension, embedding_context, document_prefix, token_budget and batch_size. Pooling is
#    model, normalization is l2, model metadata is nonempty, and dimension is 384 or 768 for the
#    store. Token budget is 1..256 including the prefix and batch_size is 1..4 fragments.
#    embedding_context is in tokens. Optional threads defaults to 2 and is limited to 1..256.
#    Optional binding_sha256 pins the module. The MySQL driver can use the password from
#    TCLLLAMA_RAG_MYSQL_PASSWORD.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh index.tcl backend location database user action corpus source_id input_jsonl
#    config_file embedding_model
#    backend is sqlite or mysql, and action is create or resume. location is the SQLite file or
#    MySQL socket; database and user are used only for MySQL. corpus identifies the SQL corpus.
#    source_id is the nonempty stable input identifier recorded in each fragment.
#    Success prints input_records, fragments and status=complete to stdout. Progress goes to
#    stderr. Argument, validation, file, model and store errors propagate as Tcl errors and exit
#    nonzero from tclsh.
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Verify the binding and on-disk hashes. Own input/configuration channels while reading;
#    their finally blocks close them and a close failure can supersede an earlier error. Free an
#    acquired embedding context before its model. Attempt to close a successfully opened store
#    before disposing of either model resource; the last three cleanup calls suppress errors.
#
#    P1. Load dependencies and select the backend and action.
#    P2. Read the dictionary, verify provenance and derive batch settings.
#    P3. Acquire the model and create a matching embedding context.
#    P4. Read and fragment UTF-8 records with a synchronous token counter.
#    P5. Recheck input stability and open or initialize the selected store.
#    P6. Run checkpointed ingestion and report completion.
#    P7. Attempt cleanup of the store, context and model.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use an installed model and caller-approved private data. Use stable input and exact
#    configuration when resuming. Fragments are held in memory. Coordinate writers to the
#    selected corpus and use a dedicated schema for MySQL. Database commits already made can
#    survive failure. The SQLite library releases its connection if initialization fails.
#
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    examples/rag/README.md and examples/rag/lib/ingest.tcl.
# ========================================================================

# --- P1. Load dependencies and select the backend and action
package require Tcl 8.6
package require tclllama 0.1.0
package require sha256 1
package require rl_json 0.15.7
set here [file dirname [file normalize [info script]]]
if {[llength $argv] != 10} {
    error "usage: backend location database user create|resume corpus source_id input_jsonl config_file embedding_model"
}
lassign $argv backend location database user action corpus source_id input_file config_file \
    embedding
if {$backend ni {sqlite mysql} || $action ni {create resume}} {
    error "invalid backend or action"
}
source [file join $here lib ${backend}_store.tcl]
foreach name {binding fragment extract ingest} {
    source [file join $here lib $name.tcl]
}
# --- P2. Read the dictionary, verify provenance and derive batch settings
set config_channel [open $config_file r]
try {fconfigure $config_channel -encoding utf-8; set config [string trim [read $config_channel]]} finally {
    close $config_channel
}
foreach key {model_sha256 model_reference model_revision quantization pooling normalization input_sha256 dimension embedding_context document_prefix token_budget batch_size} {
    if {![dict exists $config $key]} {
        error "configuration missing $key"
    }
}
if {[dict get $config pooling] ne "model" || [dict get $config normalization] ne "l2"} {
    error "unsupported pooling or normalization"
}
foreach key {model_reference model_revision quantization} {
    if {[dict get $config $key] eq ""} {
        error "empty model metadata: $key"
    }
}
::rag::binding::verify $config
set model_sha [::sha2::sha256 -hex -filename $embedding]
set input_sha [::sha2::sha256 -hex -filename $input_file]
if {$model_sha ne [dict get $config model_sha256] || $input_sha ne [dict get $config input_sha256]} {
    error "input or model hash mismatch"
}
set dimension [dict get $config dimension]
set prefix [dict get $config document_prefix]
set budget [dict get $config token_budget]
set batch_size [dict get $config batch_size]
set threads [expr {[dict exists $config threads] ? [dict get $config threads] : 2}]
if {![string is integer -strict $threads] || $threads < 1 || $threads > 256} {
    error "invalid thread count"
}
if {![string is integer -strict $batch_size] || $batch_size < 1 || $batch_size > 4 || ![string is integer -strict $budget] || $budget < 1 || $budget > 256} {
    error "invalid token budget or batch size"
}
set opened 0
set model {}
set context {}
try {
    # --- P3. Acquire the model and create a matching embedding context
    set model [llama::model_load $embedding]
    set context \
        [llama::embedding_context_create $model [dict get $config embedding_context] -options [list pooling_type model attention_type model n_threads $threads n_threads_batch $threads n_batch 1024 n_ubatch 1024 n_seq_max 4]]
    if {[dict get [llama::info $context] model n_embd_out] != $dimension} {
        error "model dimension mismatch"
    }

    # The splitter calls the prefix in this interpreter with the prefixed candidate text. It
    # borrows the live context for each probe and propagates tokenizer failures.
    set count_command [list ::rag::fragment::llama_count $context]
    set records {}
    set seen {}
    set lines 0
    # --- P4. Read and fragment UTF-8 records with a synchronous token counter
    set input [open $input_file r]
    try {
        fconfigure $input -encoding utf-8 -translation lf
        while {[gets $input line] >= 0} {
            incr lines
            set parts \
                [::rag::extract::record $line $source_id $input_sha $prefix $budget $count_command]
            set key \
                [list [::rl_json::json get $line source] [::rl_json::json get $line conversation_id] [::rl_json::json get $line node_id] [::rl_json::json get $line part]]
            if {[dict exists $seen $key]} {
                error "duplicate input key at line $lines"
            }
            dict set seen $key 1
            lappend records {*}$parts
            if {$lines % 500 == 0} \
                {puts stderr "fragmented_records=$lines fragments=[llength $records]"; flush stderr}
        }
    } finally {
        close $input
    }
    # --- P5. Recheck input stability and open or initialize the selected store
    if {[::sha2::sha256 -hex -filename $input_file] ne $input_sha} {
        error "input changed during fragmentation"
    }
    if {$backend eq "sqlite"} {
        ::rag::sqlite::open $location [expr {$action eq "create"}]
        set opened 1
    } else {
        ::rag::mysql::open $location $database $user
        set opened 1
        if {$action eq "create"} {
            ::rag::mysql::init
        }
    }
    # --- P6. Run checkpointed ingestion and report completion
    set count \
        [::rag::ingest::run $backend $corpus $config $dimension $records $context $prefix $batch_size]
    puts "input_records=$lines fragments=$count status=complete"
} finally {
    # --- P7. Attempt cleanup of the store, context and model
    if {$opened} {
        catch {::rag::${backend}::close}
    }
    if {$context ne ""} {
        catch {llama::context_free $context}
    }
    if {$model ne ""} {
        catch {llama::model_free $model}
    }
}
