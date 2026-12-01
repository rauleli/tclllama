# ========================================================================
# retrieve.tcl
# Project: Tcl-Llama
# Module: RAG semantic retrieval
# Description: Query a completed corpus with an embedding and return ranked evidence and source
#    metadata.
# Public API: ::rag::retrieve::query.
# Dependencies: Tcl 8.6, rl_json 0.15.7, tclllama and an open SQLite or MySQL RAG store with
#    similarity support.
# Usage: Source this library after preparing the selected store and embedding context. Supply
#    the exact ingestion configuration.
# Lifecycle: Each call borrows the embedding context and store. It retains no handles or
#    results.
# Restrictions: Use the matching embedding model and prefixes. Compare scores only within the
#    applicable embedding configuration.
# ========================================================================

package require Tcl 8.6
package require rl_json 0.15.7


##########
##########
## Namespace: ::rag::retrieve
## Description: Prepare a query embedding and decode selected records into evidence.
## Public API: query, called by qualified name.
## Internal groups: None.
## State: None.
## Dependencies: llama::embed, the selected store and rl_json.
## Lifecycle: Query operations are synchronous. Ownership of the model context and connection
##    remains with the caller.
## Restrictions: Caller must authorize result access and provide the immutable configuration for
##    the matching corpus.
namespace eval ::rag::retrieve {}

##########
# ::rag::retrieve::query
#
# Description:
#    Check corpus configuration, embed the question and decode evidence above the score cutoff.
#
# Syntax:
#    ::rag::retrieve::query backend corpus expected_config context prefix min_score question
#        topk
#
# Arguments:
#    backend - sqlite or mysql.
#    corpus - Completed corpus ID.
#    expected_config - Exact stored ingestion configuration.
#    context - Borrowed matching embedding context.
#    prefix - Tcl text prepended to the question.
#    min_score - Finite unitless cosine threshold in the inclusive range -1..1.
#    question - Tcl text.
#    topk - Positive maximum number of ranked rows, validated by the store after embedding.
#
# Returns:
#    Ordered list of dictionaries with text and source. Source contains conversation, message,
#        fragment, zero-based sequence and score. The score filter is inclusive and can return
#        fewer than topk rows or an empty list.
#
# Errors:
#    Rejects unknown backend, invalid threshold, invalid stored JSON object, and missing text or
#        provenance keys in selected rows. Store, binding and extraction errors propagate. Field
#        presence is checked independently of field type.
#
# Side effects:
#    Reads the store, runs embedding with L2 normalization and f32le output, and decodes
#        selected UTF-8 records. Does not close the caller's resources.
#
# Preconditions:
#    The store is open, the similarity function is available and the embedding context matches
#        the ingestion configuration.
#
# Processing flow:
#    P1. Validate backend and cosine threshold.
#    P2. Verify persisted configuration, embed and rank.
#    P3. Filter by score and decode record provenance.
proc ::rag::retrieve::query {backend corpus expected_config context prefix min_score question topk} {
    # --- P1. Validate backend and cosine threshold
    if {$backend ni {sqlite mysql}} {
        error "unsupported backend"
    }
    if {![string is double -strict $min_score] || [catch {expr {double($min_score)==double($min_score) && abs(double($min_score)) <= 1.0}} valid] || !$valid} {
        error "invalid score threshold"
    }
    # --- P2. Verify persisted configuration, embed and rank
    ::rag::${backend}::check_config $corpus $expected_config
    set vector [llama::embed $context "$prefix$question" -normalize l2 -format f32le]
    set matches [::rag::${backend}::search $corpus $vector $topk]
    # --- P3. Filter by score and decode record provenance
    set result {}
    foreach match $matches {
        lassign $match sequence line score
        if {$score < $min_score} {
            continue
        }
        set json [encoding convertfrom utf-8 $line]
        if {![::rl_json::json valid $json] || [::rl_json::json type $json] ne "object"} {
            error "invalid stored record"
        }
        foreach key {text conversation_id message_id fragment_index} {
            if {$key ni [::rl_json::json keys $json]} {
                error "stored record lacks provenance"
            }
        }
        set text [::rl_json::json get $json text]
        set conversation [::rl_json::json get $json conversation_id]
        set message [::rl_json::json get $json message_id]
        set fragment [::rl_json::json get $json fragment_index]
        lappend result [dict create text $text source [list \
            conversation $conversation message $message fragment $fragment \
            sequence $sequence score $score]]
    }
    return $result
}
