# ========================================================================
# ingest.tcl
# Project: Tcl-Llama
# Module: RAG ingestion and checkpoints
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Embed prepared fragments in bounded batches and persist contiguous rows with resumable
#    store checkpoints.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::rag::ingest::run.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tclllama and a loaded SQLite or MySQL RAG store.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    Open the selected store and create a matching embedding context, then pass prepared record
#    pairs to run.
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    One call starts or resumes a corpus, verifies its committed prefix, writes new batches and
#    marks completion. The caller closes the store and frees the context.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Supply stable configuration and records on resume. Stored fragments and their text are
#    private corpus data.
#
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    Checkpoint pattern adapted from tclembedding's sql_ingest.tcl. See
#    examples/rag/similarity/LICENSE.tclembedding.
# ========================================================================

package require Tcl 8.6


##########
##########
## Namespace: ::rag::ingest
## Description: Coordinate tclllama embedding batches and SQL store checkpoints.
## Public API: run, called by qualified name.
## Internal groups: None.
## State: None. The selected store owns persistent checkpoint state.
## Dependencies: llama::embed_batch and begin, verify, append and finish in the selected store.
## Lifecycle: Each invocation borrows the caller's connection and context. Individual
##    transactions belong to the store.
## Restrictions: Use the same immutable inputs across resume attempts. Callers coordinate
##    exclusive ingestion of a corpus.
namespace eval ::rag::ingest {}

##########
# ::rag::ingest::run
#
# Description:
#    Verify committed rows, embed the remaining records, then complete the store checkpoint.
#
# Syntax:
#    ::rag::ingest::run backend id config dimension records context prefix batch_size
#
# Arguments:
#    backend - sqlite or mysql.
#    id - Corpus ID accepted by the selected store.
#    config - Caller-defined stable metadata for model, tokenizer, pooling, normalization,
#        fragmentation and source identity. Stored as part of the ordered list rag-ingest-v1,
#        config, prefix, prefix value, dimension and dimension value.
#    dimension - Embedding float count, 384 or 768 as enforced by the store.
#    records - Nonempty list of two-element pairs: UTF-8 JSON record bytes and nonempty Tcl
#        text.
#    context - Borrowed embedding context.
#    prefix - Text prepended before embedding.
#    batch_size - Integer fragment count per embedding call, 1..32.
#
# Returns:
#    Total fragment count after successful finish, including previously committed fragments.
#
# Errors:
#    Rejects unsupported backend, invalid batch size, empty or malformed fragment pairs, wrong
#        embedding result count, or an unexpected returned checkpoint. Store, binding, Tcl and
#        diagnostic output errors propagate. Prior commits remain available for resume.
#
# Side effects:
#    Creates or resumes a corpus and writes L2-normalized f32le vectors with zero-based sequence
#        numbers. Accumulates whole embedding batches and flushes at 64 or more pending rows or
#        at the end, so a commit can exceed 64 rows. Writes and flushes stderr after commits
#        divisible by 1024 or at the last new commit. Marks completion after all expected rows
#        are present.
#
# Preconditions:
#    The caller has prepared an open store and a compatible context. Input records and
#        configuration must match the existing checkpoint, if any.
#
# Processing flow:
#    P1. Validate ingestion inputs.
#    P2. Open or resume the corpus checkpoint and verify committed bytes.
#    P3. Embed remaining fragments and persist checkpoint batches.
#    P4. Mark the corpus complete and return its total.
proc ::rag::ingest::run {backend id config dimension records context prefix batch_size} {
    # --- P1. Validate ingestion inputs
    if {$backend ni {sqlite mysql}} {
        error "unsupported backend"
    }
    if {![string is integer -strict $batch_size] || $batch_size < 1 || $batch_size > 32} {
        error "invalid batch size"
    }
    set total [llength $records]
    if {$total == 0} {
        error "empty corpus"
    }
    foreach record $records {
        if {[llength $record] != 2 || [lindex $record 1] eq ""} {
            error "invalid fragment"
        }
    }
    # --- P2. Open or resume the corpus checkpoint and verify committed bytes
    set store ::rag::${backend}
    set store_config [list rag-ingest-v1 $config prefix $prefix dimension $dimension]
    set checkpoint [${store}::begin $id $store_config $dimension $total]
    for {set i 0} {$i < $checkpoint} {incr i} {
        ${store}::verify $id $i [lindex $records $i 0]
    }
    # --- P3. Embed remaining fragments and persist checkpoint batches
    set pending {}
    for {set i $checkpoint} {$i < $total} {} {
        set last [expr {min($total,$i+$batch_size)}]
        set texts {}
        for {set j $i} {$j < $last} {incr j} {
            lappend texts "$prefix[lindex $records $j 1]"
        }
        set vectors [llama::embed_batch $context $texts -normalize l2 -format f32le]
        if {[llength $vectors] != $last-$i} {
            error "embedding result count mismatch"
        }
        set rows {}
        for {set j $i} {$j < $last} {incr j} {
            lappend rows [list $j [lindex $records $j 0] [lindex $vectors [expr {$j-$i}]]]
        }
        lappend pending {*}$rows
        set i $last
        if {[llength $pending] >= 64 || $i == $total} {
            set committed [${store}::append $id $pending]
            if {$committed != $i} {
                error "checkpoint did not advance as expected"
            }
            set pending {}
            if {$i % 1024 == 0 || $i == $total} \
                {puts stderr "committed_fragments=$i total=$total"; flush stderr}
        }
    }
    # --- P4. Mark the corpus complete and return its total
    ${store}::finish $id
    return $total
}
