# ========================================================================
# sqlite_store.tcl
# Project: Tcl-Llama
# Module: SQLite RAG persistence
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Store serialized RAG fragments and f32le vectors with transactional checkpoints, integrity
#    verification and cosine ranking.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::rag::sqlite::open, close, begin, append, verify, finish, verify_complete, search and
#    check_config.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, sqlite3 and Tcllib sha256 1.x. Search requires a loaded cosine_similarity_v2 function on the
#    current connection.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Opens a private SQLite database outside the source root computed at load time. Creation
#    reserves a new path exclusively with mode 0600.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    The caller supplies the database path and whether to create a new store. The supported
#    schema user_version is 1.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    Open a private path, write or verify a corpus, then close. Register the similarity function
#    before search.
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    The namespace holds one SQLite connection command. Each write method uses a SQLite
#    transaction for its own changes. The caller closes a successfully opened connection.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Keep stored records private and coordinate writers with read verification and ranking.
#    SQLite bind variables supply data values.
#
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    Adapted from tclembedding's examples/03-chatgpt-export/sqlite_retrieval.tcl. See
#    examples/rag/similarity/LICENSE.tclembedding.
# ========================================================================

package require Tcl 8.6
package require sqlite3
package require sha256 1


##########
##########
## Namespace: ::rag::sqlite
## Description: Manage one SQLite store and its corpus checkpoints.
## Public API: open, close, begin, append, verify, finish, verify_complete, search and
##    check_config, called by qualified name.
## Internal groups: Vector validation, connection, checkpoint writes, integrity and retrieval.
## State: public_root is the normalized source root computed at load time. SQLite creates
##    ::rag::sqlite::db for the active connection.
## Dependencies: sqlite3, sha256 and the similarity extension for search.
## Lifecycle: After a setup error, open attempts to close the acquired connection and
##    preserves the original error even if cleanup fails. The caller uses close after a
##    successful open. Transaction and per-row scripts run in their enclosing procedure scope.
## Restrictions: One connection per interpreter for this namespace. Callers coordinate writers
##    and avoid reentry on the shared connection.
namespace eval ::rag::sqlite {
    variable public_root [file normalize [file join [file dirname [info script]] .. .. ..]]
}


# ---------- Vector and digest helpers ----------

##########
# ::rag::sqlite::validate_vector
#
# Description:
#    Check that an embedding has the expected f32le length, finite components and nonzero norm.
#
# Syntax:
#    ::rag::sqlite::validate_vector vector dimension
#
# Arguments:
#    vector - Byte array with one little-endian IEEE float32 per component.
#    dimension - Expected component count.
#
# Returns:
#    Empty result on success.
#
# Errors:
#    Reports wrong length, nonfinite components or zero norm. Tcl expression errors can
#        propagate for invalid dimensions.
#
# Side effects:
#    None.
#
# Processing flow:
#    P1. Check the four-byte-per-component length.
#    P2. Decode floats and reject nonfinite or zero-norm input.
proc ::rag::sqlite::validate_vector {vector dimension} {
    # --- P1. Check the four-byte-per-component length
    if {[string length $vector] != 4*$dimension} {
        error "vector dimension mismatch"
    }
    # --- P2. Decode floats and reject nonfinite or zero-norm input
    binary scan $vector r* values
    set norm 0.0
    foreach value $values {
        if {[catch {expr {double($value)==double($value) && abs(double($value)) < Inf}} finite] || !$finite} {
            error "non-finite vector"
        }
        set norm [expr {$norm+double($value)*double($value)}]
    }
    if {$norm == 0.0} {
        error "zero vector"
    }
}

##########
# ::rag::sqlite::digest
#
# Description: Compute a hexadecimal SHA-256 digest from bytes.
# Syntax: ::rag::sqlite::digest bytes
# Arguments: bytes - Byte string passed directly to sha256.
# Returns: Hexadecimal SHA-256 string.
# Errors: Hashing errors propagate.
# Side effects: None.
proc ::rag::sqlite::digest {bytes} {
    return [::sha2::sha256 -hex $bytes]
}


# ---------- Connection and schema ----------

##########
# ::rag::sqlite::open
#
# Description:
#    Open an existing database or initialize a new private store.
#
# Syntax:
#    ::rag::sqlite::open path create
#
# Arguments:
#    path - Caller-supplied private filesystem path, normalized before checking its location.
#    create - Tcl boolean. True reserves a new file exclusively; false requires an existing
#        regular file.
#
# Returns:
#    Empty result after checking schema version 1.
#
# Errors:
#    Rejects paths inside the configured source root, a second active store, missing existing
#        files and unsupported schema versions. File and SQLite setup errors propagate with
#        their original message and Tcl options. If ordinary close fails, attempt to delete
#        the SQLite command by renaming it to the empty name. Both cleanup errors are
#        suppressed. The command may remain if neither cleanup attempt succeeds.
#
# Side effects:
#    May create a file. Opens ::rag::sqlite::db, enables foreign keys and, on creation, installs
#        schema version 1 and both tables in a transaction. The caller closes a successfully
#        opened connection. A file reserved during creation can remain after setup fails.
#
# Preconditions:
#    The caller has filesystem permissions for the chosen path and retains responsibility for
#        path selection.
#
# Processing flow:
#    P1. Enforce source-root exclusion and single connection ownership.
#    P2. Reserve a new file or require an existing one.
#    P3. Acquire the SQLite connection.
#    P4. Enable foreign keys and initialize a new schema transactionally.
#    P5. Check the supported schema version.
#    P6. Attempt cleanup after an initialization error, then propagate the original error.
#
# Execution cycle:
#    On creation, SQLite evaluates the schema transaction body once in this procedure's frame
#        after starting the transaction. The body returns the schema eval result, normally
#        empty. SQLite commits on success and rolls back a failed body. The body runs
#        synchronously and schedules no work.
proc ::rag::sqlite::open {path create} {
    variable public_root
    set path [file normalize $path]
    # --- P1. Enforce source-root exclusion and single connection ownership
    if {$path eq $public_root || [string first "$public_root/" "$path/"] == 0} {
        error "database must be outside the public source tree"
    }
    if {[llength [info commands ::rag::sqlite::db]]} {
        error "store already open"
    }
    # --- P2. Reserve a new file or require an existing one
    if {$create} {
        set f [::open $path {WRONLY CREAT EXCL} 0600]
        ::close $f
    } elseif {![file isfile $path]} {
        error "database does not exist"
    }
    # --- P3. Acquire the SQLite connection
    sqlite3 ::rag::sqlite::db $path -create false
    try {
        # --- P4. Enable foreign keys and initialize a new schema transactionally
        db eval {PRAGMA foreign_keys=ON}
        if {$create} {
            db transaction {
                db eval {
                    PRAGMA user_version=1;
                    CREATE TABLE corpora (
                        id TEXT PRIMARY KEY, config TEXT NOT NULL,
                        config_sha TEXT NOT NULL, dimension INTEGER NOT NULL,
                        expected INTEGER NOT NULL, progress INTEGER NOT NULL,
                        status TEXT NOT NULL CHECK(status IN ('building','complete'))
                    );
                    CREATE TABLE fragments (
                        corpus TEXT NOT NULL, sequence INTEGER NOT NULL,
                        line_data BLOB NOT NULL, line_sha TEXT NOT NULL,
                        vector BLOB NOT NULL, vector_sha TEXT NOT NULL,
                        PRIMARY KEY(corpus,sequence),
                        FOREIGN KEY(corpus) REFERENCES corpora(id)
                    );
                }
            }
        }
        # --- P5. Check the supported schema version
        if {[db onecolumn {PRAGMA user_version}] != 1} {
            error "unsupported database schema"
        }
    } on error {message options} {
        # --- P6. Attempt to release the connection and propagate the original error
        if {[catch {db close}]} {
            catch {rename ::rag::sqlite::db {}}
        }
        return -options $options $message
    }
}

##########
# ::rag::sqlite::close
#
# Description: Close and destroy the current SQLite connection.
# Syntax: ::rag::sqlite::close
# Arguments: None.
# Returns: SQLite close result, normally empty.
# Errors: Missing connection and SQLite close errors propagate.
# Side effects: Releases the connection command and invalidates its use.
# Preconditions: A connection is open in this namespace.
proc ::rag::sqlite::close {} {
    db close
}


# ---------- Checkpoint writes ----------

##########
# ::rag::sqlite::begin
#
# Description:
#    Start or resume a corpus with matching immutable metadata and a consistent checkpoint.
#
# Syntax:
#    ::rag::sqlite::begin id config dimension expected
#
# Arguments:
#    id - Corpus identifier.
#    config - Exact configuration text, hashed after UTF-8 encoding and stored as SQLite text.
#    dimension - 384 or 768 float components.
#    expected - Positive expected fragment count.
#
# Returns:
#    Committed fragment count, zero for a new corpus.
#
# Errors:
#    Rejects invalid dimension/count, immutable configuration conflict and checkpoint count/tail
#        mismatch. SQLite transaction errors propagate and failed transaction bodies roll back.
#
# Side effects:
#    In a transaction, inserts a building corpus when absent and reads its configuration and
#        checkpoint. An existing matching corpus can already be complete.
#
# Preconditions:
#    The current connection is open on a version-1 store.
#
# Processing flow:
#    P1. Validate counts and hash the configuration.
#    P2. Insert missing state and compare immutable metadata inside a transaction.
#    P3. Verify progress against row count and the highest sequence.
#
# Execution cycle:
#    SQLite runs the transaction body once in the current frame after starting the transaction.
#        The body sets progress for the surrounding procedure and returns an empty successful
#        result. Failure aborts the body. No callbacks or deferred work are scheduled.
proc ::rag::sqlite::begin {id config dimension expected} {
    # --- P1. Validate counts and hash the configuration
    if {![string is integer -strict $dimension] || $dimension ni {384 768} ||
        ![string is integer -strict $expected] || $expected < 1} {
        error "invalid dimension or expected count"
    }
    set config_sha [digest [encoding convertto utf-8 $config]]
    # --- P2. Insert missing state and compare immutable metadata inside a transaction
    db transaction {
        db eval {INSERT OR IGNORE INTO corpora VALUES($id,$config,$config_sha,$dimension,$expected,0,'building')}
        set n [db onecolumn {SELECT count(*) FROM corpora WHERE id=$id AND config=$config AND config_sha=$config_sha AND dimension=$dimension AND expected=$expected}]
        if {$n != 1} {error "corpus configuration conflict"}
        # --- P3. Verify progress against row count and the highest sequence
        set progress [db onecolumn {SELECT progress FROM corpora WHERE id=$id}]
        set count [db onecolumn {SELECT count(*) FROM fragments WHERE corpus=$id}]
        set last [db onecolumn {SELECT max(sequence) FROM fragments WHERE corpus=$id}]
        if {$progress != $count || ($progress > 0 && $last != $progress-1)} {
            error "checkpoint mismatch"
        }
    }
    return $progress
}

##########
# ::rag::sqlite::append
#
# Description:
#    Insert consecutively numbered rows and advance the building corpus checkpoint in one
#        transaction.
#
# Syntax:
#    ::rag::sqlite::append id rows
#
# Arguments:
#    id - Building corpus identifier.
#    rows - Nonempty list of triples containing zero-based sequence, UTF-8 JSON record bytes and
#        f32le vector bytes.
#
# Returns:
#    Committed fragment count after appending the batch.
#
# Errors:
#    Rejects empty or malformed batches, nonbuilding state, invalid sequence/length and
#        nonfinite or zero vectors. SQLite or hashing failures propagate; failed transaction
#        bodies roll back.
#
# Side effects:
#    Validates and inserts records and vectors with their hashes, then updates progress. These
#        writes commit together.
#
# Preconditions:
#    The current store is open. Incoming sequences start at progress and remain below the
#        expected count.
#
# Processing flow:
#    P1. Reject an empty batch.
#    P2. Read the building corpus state inside the transaction.
#    P3. Validate, hash and insert each sequential row.
#    P4. Advance the checkpoint in the same transaction.
#
# Execution cycle:
#    SQLite runs the transaction body synchronously in the current frame after starting the
#        transaction. The body returns the checkpoint update result, normally empty, and exposes
#        progress to the surrounding procedure. Failure aborts the body. No callback reentry is
#        expected.
proc ::rag::sqlite::append {id rows} {
    # --- P1. Reject an empty batch
    if {![llength $rows]} {
        error "empty batch"
    }
    # --- P2. Read the building corpus state inside the transaction
    db transaction {
        set state [db eval {SELECT progress,dimension,expected FROM corpora WHERE id=$id AND status='building'}]
        if {[llength $state] != 3} {error "corpus is not building"}
        lassign $state progress dimension expected
        # --- P3. Validate, hash and insert each sequential row
        foreach row $rows {
            if {[llength $row] != 3} {error "invalid row"}
            lassign $row sequence line vector
            if {$sequence != $progress || $sequence >= $expected || [string length $vector] != 4*$dimension} {
                error "invalid sequence or vector dimension"
            }
            binary scan $vector r* values
            set norm 0.0
            foreach v $values {
                if {[catch {expr {double($v)==double($v) && abs(double($v)) < Inf}} finite] || !$finite} {
                    error "non-finite vector"
                }
                set norm [expr {$norm+double($v)*double($v)}]
            }
            if {$norm == 0.0} {error "zero vector"}
            set line_sha [digest $line]
            set vector_sha [digest $vector]
            db eval {INSERT INTO fragments VALUES($id,$sequence,$line,$line_sha,$vector,$vector_sha)}
            incr progress
        }
        # --- P4. Advance the checkpoint in the same transaction
        db eval {UPDATE corpora SET progress=$progress WHERE id=$id}
    }
    return $progress
}


# ---------- Checkpoint verification and completion ----------

##########
# ::rag::sqlite::verify
#
# Description:
#    Check a stored record against expected bytes and verify both saved hashes.
#
# Syntax:
#    ::rag::sqlite::verify id sequence line
#
# Arguments:
#    id - Corpus identifier.
#    sequence - Zero-based row number.
#    line - Expected serialized UTF-8 record bytes.
#
# Returns:
#    Empty result when the persisted row and its hashes match.
#
# Errors:
#    Reports missing or mismatched stored row. SQLite and hashing errors propagate.
#
# Side effects:
#    Reads one fragment and its vector through a bound query.
#
# Preconditions:
#    The current store is open.
#
# Execution cycle:
#    SQLite executes the db eval body synchronously in this procedure's frame for each matching
#        row, populating the local row array. The body sets found before checking the row,
#        returns an empty result that SQLite ignores, and raises an error on mismatch. There is
#        no timer or user callback; the body does not reenter the database.
proc ::rag::sqlite::verify {id sequence line} {
    set found 0
    db eval {SELECT line_data,line_sha,vector,vector_sha FROM fragments WHERE corpus=$id AND sequence=$sequence} row {
        set found 1
        if {$row(line_data) ne $line || [digest $row(line_data)] ne $row(line_sha) ||
            [digest $row(vector)] ne $row(vector_sha)} {error "stored row mismatch"}
    }
    if {!$found} {
        error "missing stored row"
    }
}

##########
# ::rag::sqlite::finish
#
# Description:
#    Set status to complete only when expected count, checkpoint and row count agree.
#
# Syntax:
#    ::rag::sqlite::finish id
#
# Arguments:
#    id - Corpus identifier.
#
# Returns:
#    SQLite transaction result, normally empty for the update.
#
# Errors:
#    Reports incomplete or missing corpus. SQLite errors propagate; a failed transaction body
#        rolls back.
#
# Side effects:
#    Checks counts and writes the completion flag in a transaction.
#
# Preconditions:
#    The current store is open.
#
# Processing flow:
#    P1. Check that expected, checkpoint and persisted counts agree in a transaction.
#    P2. Make the corpus visible to retrieval.
#
# Execution cycle:
#    SQLite runs the transaction body once in this frame after starting the transaction. It uses
#        the boolean test to decide whether to raise an error or run the update and return its
#        result. No deferred execution or callback reentry occurs.
proc ::rag::sqlite::finish {id} {
    # --- P1. Check that expected, checkpoint and persisted counts agree in a transaction
    db transaction {
        set n [db onecolumn {SELECT count(*) FROM corpora WHERE id=$id AND expected=progress AND progress=(SELECT count(*) FROM fragments WHERE corpus=$id)}]
        if {$n != 1} {error "incomplete corpus"}
        # --- P2. Make the corpus visible to retrieval
        db eval {UPDATE corpora SET status='complete' WHERE id=$id}
    }
}


# ---------- Completed corpus queries ----------

##########
# ::rag::sqlite::verify_complete
#
# Description:
#    Verify completed state, contiguous sequences, vector byte lengths and stored hashes.
#
# Syntax:
#    ::rag::sqlite::verify_complete id dimension
#
# Arguments:
#    id - Corpus identifier.
#    dimension - Expected f32le component count, four bytes per component.
#
# Returns:
#    Empty result on success.
#
# Errors:
#    Reports missing or incomplete corpus, row integrity mismatch or wrong row count. SQLite and
#        hashing errors propagate.
#
# Side effects:
#    Scans all corpus rows in sequence order and checks each row's hashes. Performs no writes
#        and does not start a read transaction across queries.
#
# Preconditions:
#    The current store is open. The caller coordinates concurrent writers for a stable view.
#
# Processing flow:
#    P1. Read expected count for a completed corpus.
#    P2. Scan ordered rows and check sequence, size and digests.
#    P3. Compare scanned and expected counts.
#
# Execution cycle:
#    SQLite runs the db eval body synchronously once per returned row in this procedure's frame
#        with columns in the local row array. It increments the expected sequence and returns
#        the increment result, which SQLite ignores. An error stops the scan. The body has no
#        timer and does not reenter SQLite.
proc ::rag::sqlite::verify_complete {id dimension} {
    # --- P1. Read expected count for a completed corpus
    set expected [db onecolumn {SELECT expected FROM corpora WHERE id=$id AND status='complete'}]
    if {$expected eq ""} {
        error "corpus incomplete or missing"
    }
    # --- P2. Scan ordered rows and check sequence, size and digests
    set index 0
    db eval {SELECT sequence,line_data,line_sha,vector,vector_sha FROM fragments WHERE corpus=$id ORDER BY sequence} row {
        if {$row(sequence) != $index || [string length $row(vector)] != 4*$dimension ||
            [digest $row(line_data)] ne $row(line_sha) || [digest $row(vector)] ne $row(vector_sha)} {error "stored corpus integrity error"}
        incr index
    }
    # --- P3. Compare scanned and expected counts
    if {$index != $expected} {
        error "stored corpus incomplete"
    }
}

##########
# ::rag::sqlite::search
#
# Description:
#    Rank rows in a verified completed corpus using the SQLite cosine function.
#
# Syntax:
#    ::rag::sqlite::search id vector topk
#
# Arguments:
#    id - Completed corpus identifier.
#    vector - Query f32le byte array with the corpus dimension.
#    topk - Positive integer maximum row count.
#
# Returns:
#    Triples of zero-based sequence, UTF-8 record bytes and cosine score. Order is descending
#        score then ascending sequence, omitting NULL scores.
#
# Errors:
#    Rejects invalid topk, missing or incomplete corpus, invalid vectors and integrity failures.
#        SQLite or hashing errors propagate.
#
# Side effects:
#    Reads and verifies the corpus, runs the similarity function and checks hashes on selected
#        rows. Performs no writes or explicit read transaction across those queries.
#
# Preconditions:
#    The current store is open and cosine_similarity_v2 is registered on its connection.
#
# Processing flow:
#    P1. Validate the row limit and locate completed corpus state.
#    P2. Check the query vector and stored corpus integrity.
#    P3. Rank with bound values and collect verified results.
#
# Execution cycle:
#    SQLite invokes the db eval body synchronously with columns exposed as the local row array.
#        The body appends one validated triple per ranked row and returns the growing list,
#        which SQLite ignores. An error ends the query. No periodic work or callback reentry
#        occurs.
proc ::rag::sqlite::search {id vector topk} {
    # --- P1. Validate the row limit and locate completed corpus state
    if {![string is integer -strict $topk] || $topk < 1} {
        error "invalid topk"
    }
    set dimension [db onecolumn {SELECT dimension FROM corpora WHERE id=$id AND status='complete'}]
    if {$dimension eq ""} {
        error "corpus incomplete or missing"
    }
    # --- P2. Check the query vector and stored corpus integrity
    validate_vector $vector $dimension
    verify_complete $id $dimension
    # --- P3. Rank with bound values and collect verified results
    set result {}
    db eval {SELECT sequence,line_data,line_sha,vector,vector_sha,cosine_similarity_v2(vector,$vector) AS score FROM fragments WHERE corpus=$id AND cosine_similarity_v2(vector,$vector) IS NOT NULL ORDER BY score DESC,sequence ASC LIMIT $topk} row {
        if {[digest $row(line_data)] ne $row(line_sha) || [digest $row(vector)] ne $row(vector_sha)} {error "stored row mismatch"}
        lappend result [list $row(sequence) $row(line_data) $row(score)]
    }
    return $result
}

##########
# ::rag::sqlite::check_config
#
# Description: Require an exact stored configuration and digest on a completed corpus.
# Syntax: ::rag::sqlite::check_config id expected
# Arguments: id - Completed corpus ID. expected - Exact configuration text, compared as SQLite
#    text and hashed as UTF-8.
# Returns: Empty result when exactly one completed corpus matches.
# Errors: Reports configuration mismatch for missing, incomplete or differently configured
#    corpus. SQLite and hashing errors propagate.
# Side effects: Reads corpus state using bound values.
# Preconditions: The current store is open.
proc ::rag::sqlite::check_config {id expected} {
    set hash [digest [encoding convertto utf-8 $expected]]
    set n \
        [db onecolumn {SELECT count(*) FROM corpora WHERE id=$id AND status='complete' AND config=$expected AND config_sha=$hash}]
    if {$n != 1} {
        error "corpus configuration mismatch"
    }
}
