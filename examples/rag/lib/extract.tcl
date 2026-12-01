# ========================================================================
# extract.tcl
# Project: Tcl-Llama
# Module: RAG extractor adapter
# Description: Convert one extractor JSONL record to provenance-bearing fragments bounded by an
#    embedding token budget.
# Public API: ::rag::extract::record.
# Dependencies: Tcl 8.6, rl_json 0.15.7, json::write and ::rag::fragment::split.
# Usage: Source this library and the fragment library, then pass a decoded line to record.
# Lifecycle: Each call returns serialized records and text in memory. The caller owns their
#    storage and the tokenizer.
# Restrictions: Input and output can contain private text. Use caller-authorized storage.
# References: Adapted from tclembedding's examples/03-chatgpt-export/fragment.tcl. See
#    examples/rag/similarity/LICENSE.tclembedding.
# ========================================================================

package require Tcl 8.6
package require rl_json 0.15.7
package require json::write


##########
##########
## Namespace: ::rag::extract
## Description: Validate extractor records and assemble fragments with source metadata.
## Public API: record, called by qualified name.
## Internal groups: None.
## State: None.
## Dependencies: rl_json, json::write and the fragment splitter.
## Lifecycle: Stateless between records. No channels are acquired.
## Restrictions: The caller supplies provenance and the tokenizer for the target embedding
##    model.
namespace eval ::rag::extract {}

##########
# ::rag::extract::record
#
# Description:
#    Validate one extractor version 1 object and split its text on the supplied token budget.
#
# Syntax:
#    ::rag::extract::record line source_id source_hash prefix budget count_command
#
# Arguments:
#    line - Tcl string holding one JSON object. Requires version with extracted value 1,
#        nonempty string source, conversation_id, node_id, message_id, role and text,
#        nonnegative integer JSON numbers position and part, and string, number or null
#        create_time. Role is user or assistant.
#    source_id - Nonempty stable caller-supplied input identifier.
#    source_hash - Exactly 64 lowercase hexadecimal SHA-256 characters for the source file,
#        supplied by the caller.
#    prefix - Text prepended for counting.
#    budget - Positive token budget including the prefix.
#    count_command - Tcl command prefix for the splitter, returning a nonnegative integer token
#        count.
#
# Returns:
#    Ordered pairs of UTF-8 JSON bytes and original fragment text. Metadata includes source
#        identity, conversation, node, message, role, position, timestamp and part. Fragment
#        indices start at zero. char_start and exclusive char_end are Tcl string indices.
#        token_count includes the prefix and token_budget records the supplied limit.
#
# Errors:
#    Rejects malformed identity or JSON, missing or invalid fields, unsupported version or role,
#        and invalid timestamp. Parser, splitter, tokenizer, serialization and encoding failures
#        propagate.
#
# Side effects:
#    Calls the caller's counter via split. No file or database access here.
#
# Processing flow:
#    P1. Validate input identity and required record fields.
#    P2. Preserve the timestamp and split the source text.
#    P3. Serialize each fragment and its provenance as UTF-8.
#
# Execution cycle:
#    split invokes the supplied prefix synchronously in the same interpreter with one appended
#        string, prefix plus candidate fragment. It can call more than once per output fragment,
#        including rejected candidates. Errors reach the record caller. The counter must
#        tolerate repeated probes; reentry into a stateful tokenizer depends on that tokenizer.
proc ::rag::extract::record {line source_id source_hash prefix budget count_command} {
    # --- P1. Validate input identity and required record fields
    if {$source_id eq "" || ![regexp {^[0-9a-f]{64}$} $source_hash]} {
        error "invalid input identity"
    }
    if {![::rl_json::json valid $line] || [::rl_json::json type $line] ne "object"} {
        error "invalid input JSON"
    }
    set keys [::rl_json::json keys $line]
    foreach key {version source conversation_id node_id message_id position role create_time part text} {
        if {$key ni $keys} {
            error "missing input field: $key"
        }
    }
    if {[::rl_json::json get $line version] ne "1"} {
        error "unsupported extractor version"
    }
    set values {}
    foreach key {source conversation_id node_id message_id role text} {
        if {[::rl_json::json type $line $key] ne "string"} {
            error "invalid input field: $key"
        }
        set value [::rl_json::json get $line $key]
        if {$value eq ""} {
            error "empty input field: $key"
        }
        dict set values $key $value
    }
    foreach key {position part} {
        if {[::rl_json::json type $line $key] ne "number" || ![string is integer -strict [::rl_json::json get $line $key]] || [::rl_json::json get $line $key] < 0} {
            error "invalid input field: $key"
        }
        dict set values $key [::rl_json::json get $line $key]
    }
    if {[::rl_json::json get $line role] ni {user assistant}} {
        error "unsupported role"
    }
    if {[::rl_json::json type $line create_time] ni {string number null}} {
        error "invalid timestamp"
    }
    # --- P2. Preserve the timestamp and split the source text
    set timestamp [::rl_json::json extract $line create_time]
    set chunks [::rag::fragment::split [dict get $values text] $prefix $budget $count_command]
    # --- P3. Serialize each fragment and its provenance as UTF-8
    set output {}
    set index 0
    foreach chunk $chunks {
        lassign $chunk start end text token_count
        set record [::json::write object \
            fragment_version [::json::write string 1] \
            input_source_id [::json::write string $source_id] \
            input_sha256 [::json::write string $source_hash] \
            source [::json::write string [dict get $values source]] \
            conversation_id [::json::write string [dict get $values conversation_id]] \
            node_id [::json::write string [dict get $values node_id]] \
            message_id [::json::write string [dict get $values message_id]] \
            role [::json::write string [dict get $values role]] \
            position [dict get $values position] create_time $timestamp \
            part [dict get $values part] fragment_index $index \
            char_start $start char_end $end token_count $token_count token_budget $budget \
            text [::json::write string $text]]
        lappend output [list [encoding convertto utf-8 $record] $text]
        incr index
    }
    return $output
}
