#!/usr/bin/env tclsh
# ========================================================================
# mirror_mysql.tcl
# Project: Tcl-Llama
# Module: RAG corpus mirror
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Copy one completed SQLite corpus to MySQL/InnoDB by preserving serialized records, f32le
#    vectors and their SHA-256 digests.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Command-line entry point.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, sqlite3, tdbc::mysql and sha256 through the RAG store libraries.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads the supplied SQLite store and writes to an existing dedicated MySQL database via its
#    local socket.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    SQLite must be schema version 1. The destination account needs access to the RAG tables and
#    permission to create them for create. TCLLLAMA_RAG_MYSQL_PASSWORD is optional driver input.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh mirror_mysql.tcl sqlite_path socket database user action corpus
#    action is create or resume. corpus is the source and destination corpus identifier. Use
#    create before destination tables exist and resume with matching destination corpus metadata
#    if present.
#    Stdout reports mirrored_fragments, status=complete and equal_hashes=yes on success. Full
#    batches emit progress on stderr. Invalid arguments, failed integrity checks and store/SQL
#    errors propagate to tclsh.
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Open and verify the source, initialize or resume the destination, then compare rows and
#    hashes before marking completion and checking destination integrity. Each destination
#    append commits its checkpoint. After the destination is marked building, an error triggers
#    a best-effort status reset and preserves the original Tcl error options. The script
#    attempts to close successfully opened connections in reverse acquisition order. Cleanup
#    errors are suppressed.
#
#    P1. Validate the CLI and source the store libraries.
#    P2. Open and verify the complete source corpus.
#    P3. Open the destination, match its checkpoint and set building status.
#    P4. Verify committed rows and append new rows in batches of up to 128.
#    P5. Compare ordered sequences, both digests and row counts.
#    P6. Mark completion, verify destination integrity and report the result.
#    P7. On error, attempt to return the destination to building and rethrow.
#    P8. Attempt to close both successfully opened connections.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Keep both stores private and stable during the copy. The source, comparison and destination
#    writes do not share a transaction. No model or similarity function is needed for this copy.
#    The SQLite library releases its own connection if initialization fails.
#
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    examples/rag/lib/sqlite_store.tcl and examples/rag/lib/mysql_store.tcl.
# ========================================================================

# --- P1. Validate the CLI and source the store libraries
package require Tcl 8.6
set here [file dirname [file normalize [info script]]]
if {[llength $argv] != 6} {
    error "usage: sqlite_path socket database user create|resume corpus"
}
lassign $argv sqlite_path socket database user action corpus
if {$action ni {create resume}} {
    error "action must be create or resume"
}
source [file join $here lib sqlite_store.tcl]
source [file join $here lib mysql_store.tcl]
set sqlite_open 0
set mysql_open 0
set started 0
try {
    # --- P2. Open and verify the complete source corpus
    ::rag::sqlite::open $sqlite_path 0
    set sqlite_open 1
    set rows \
        [::rag::sqlite::db eval {SELECT config,dimension,expected FROM corpora WHERE id=$corpus AND status='complete'}]
    if {[llength $rows] != 3} {
        error "source corpus missing or incomplete"
    }
    lassign $rows config dimension expected
    ::rag::sqlite::verify_complete $corpus $dimension
    # --- P3. Open the destination, match its checkpoint and set building status
    ::rag::mysql::open $socket $database $user
    set mysql_open 1
    if {$action eq "create"} {
        ::rag::mysql::init
    }
    set checkpoint [::rag::mysql::begin $corpus $config $dimension $expected]
    ::rag::mysql::run {UPDATE rag_corpora SET status='building' WHERE id=:corpus} \
        [list corpus $corpus]
    set started 1
    # --- P4. Verify committed rows and append new rows in batches of up to 128
    set batch {}

    # SQLite invokes this body synchronously for each ordered row with columns in the local row
    # array. The body verifies or queues bytes and may synchronously write to MySQL. Its normal
    # Tcl result is ignored; errors stop the scan.
    ::rag::sqlite::db eval {SELECT sequence,line_data,line_sha,vector,vector_sha FROM fragments WHERE corpus=$corpus ORDER BY sequence} row {
        if {$row(sequence) < $checkpoint} {
            ::rag::mysql::verify $corpus $row(sequence) $row(line_data)
            set saved [::rag::mysql::run {SELECT vector_sha FROM rag_fragments WHERE corpus=:corpus AND sequence_no=:sequence} [list corpus $corpus sequence $row(sequence)]]
            if {[llength $saved] != 1 || [lindex $saved 0 0] ne $row(vector_sha)} {error "destination vector differs from source"}
        } else {
            lappend batch [list $row(sequence) $row(line_data) $row(vector)]
            if {[llength $batch] == 128} {
                set checkpoint [::rag::mysql::append $corpus $batch]
                set batch {}
                puts stderr "mirrored_fragments=$checkpoint total=$expected"
                flush stderr
            }
        }
    }
    if {[llength $batch]} {
        set checkpoint [::rag::mysql::append $corpus $batch]
    }
    # --- P5. Compare ordered sequences, both digests and row counts
    set target \
        [::rag::mysql::run {SELECT sequence_no,line_sha,vector_sha FROM rag_fragments WHERE corpus=:corpus ORDER BY sequence_no} [list corpus $corpus]]
    set index 0

    # The ordered comparison runs once per source row in the same frame and advances index.
    # SQLite ignores the normal result and stops on a mismatch. Neither row body reenters the
    # SQLite connection or schedules work.
    ::rag::sqlite::db eval {SELECT sequence,line_sha,vector_sha FROM fragments WHERE corpus=$corpus ORDER BY sequence} row {
        if {[lindex $target $index] ne [list $row(sequence) $row(line_sha) $row(vector_sha)]} {error "source and destination differ"}
        incr index
    }
    if {$index != $expected || [llength $target] != $expected} {
        error "source and destination counts differ"
    }
    # --- P6. Mark completion, verify destination integrity and report the result
    ::rag::mysql::finish $corpus
    ::rag::mysql::verify_complete $corpus $dimension
    puts "mirrored_fragments=$index status=complete equal_hashes=yes"
} on error {message options} {
    # --- P7. On error, attempt to return the destination to building and rethrow
    if {$started} {
        catch {::rag::mysql::run {UPDATE rag_corpora SET status='building' WHERE id=:corpus} [list corpus $corpus]}
    }
    return -options $options $message
} finally {
    # --- P8. Attempt to close both successfully opened connections
    if {$mysql_open} {
        catch {::rag::mysql::close}
    }
    if {$sqlite_open} {
        catch {::rag::sqlite::close}
    }
}
