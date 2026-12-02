# ========================================================================
# mysql_store.tcl
# Project: Tcl-Llama
# Module: MySQL RAG persistence
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Persist UTF-8 records and little-endian float embeddings with InnoDB checkpoints, integrity
#    checks and cosine ranking.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::rag::mysql::open, close, init, begin, append, verify, finish, verify_complete, search and
#    check_config. run executes trusted prepared SQL.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tdbc::mysql, Tcllib sha256 1.x and MySQL with InnoDB and cosine_similarity_v2 for ranking.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Uses a caller-selected local MySQL socket and an existing dedicated database.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    open takes a socket path, database and account. TCLLLAMA_RAG_MYSQL_PASSWORD, when set,
#    supplies the password to the driver.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    Open a dedicated database, initialize a new store once, build or query a corpus, then close
#    the handle.
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    The namespace holds a single live connection command. DML methods own their transactions.
#    run owns statement and result handles for one query.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use a private database. Send only trusted SQL structure to run and bind all data values.
#    Coordinate writers with retrieval, whose read checks do not share a snapshot across
#    queries.
#
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    Adapted from tclembedding's examples/03-chatgpt-export/mysql_retrieval.tcl. See
#    examples/rag/similarity/LICENSE.tclembedding.
# ========================================================================

package require Tcl 8.6
package require tdbc::mysql
package require sha256 1


##########
##########
## Namespace: ::rag::mysql
## Description: Manage one MySQL connection and transactional RAG checkpoints.
## Public API: open, close, init, begin, append, verify, finish, verify_complete, search and
##    check_config. run is a trusted SQL helper also called by tooling.
## Internal groups: Vector validation, connection and statements, checkpoint writes, integrity
##    and retrieval.
## State: The driver creates ::rag::mysql::db for the active connection.
## Dependencies: tdbc::mysql, sha256, InnoDB and the server cosine UDF for search.
## Lifecycle: open creates the command, close destroys it. Prepared statements and result sets
##    are scoped to run. begin, append and finish initiate and commit or attempt rollback of
##    their own transactions.
## Restrictions: Callers must serialize access to the fixed connection and avoid starting these
##    write methods inside another transaction. Corpus identifiers are stored as ASCII
##    VARCHAR(191).
namespace eval ::rag::mysql {}


# ---------- Vector and digest helpers ----------

##########
# ::rag::mysql::validate_vector
#
# Description:
#    Check that an embedding has the expected f32le layout, finite values and nonzero norm.
#
# Syntax:
#    ::rag::mysql::validate_vector vector dimension
#
# Arguments:
#    vector - Byte array with one little-endian IEEE float32 per component.
#    dimension - Expected component count supplied by caller.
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
proc ::rag::mysql::validate_vector {vector dimension} {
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
# ::rag::mysql::digest
#
# Description: Compute a hexadecimal SHA-256 digest from bytes.
# Syntax: ::rag::mysql::digest bytes
# Arguments: bytes - Byte string passed directly to sha256.
# Returns: Hexadecimal SHA-256 string.
# Errors: Hashing errors propagate.
# Side effects: None.
proc ::rag::mysql::digest {bytes} {
    return [::sha2::sha256 -hex $bytes]
}


# ---------- Connection and statement ownership ----------

##########
# ::rag::mysql::open
#
# Description: Connect to the supplied existing database through the selected local socket.
# Syntax: ::rag::mysql::open socket database user
# Arguments: socket - Existing filesystem path to the MySQL socket. database - Nonempty database
#    name. user - Nonempty MySQL account name.
# Returns: The connection constructor's result, the ::rag::mysql::db command.
# Errors: Rejects a missing socket path or empty database or user. Driver connection or
#    command-creation errors propagate.
# Side effects: Reads the optional password from the environment and creates a connection
#    command for the caller to close.
# Preconditions: The database and account exist, and no current store occupies the connection
#    command.
proc ::rag::mysql::open {socket database user} {
    if {![file exists $socket] || $database eq "" || $user eq ""} {
        error "invalid connection arguments"
    }
    set options [list -socket $socket -database $database -user $user]
    if {[info exists ::env(TCLLLAMA_RAG_MYSQL_PASSWORD)]} {
        lappend options -password $::env(TCLLLAMA_RAG_MYSQL_PASSWORD)
    }
    tdbc::mysql::connection create ::rag::mysql::db {*}$options
}

##########
# ::rag::mysql::close
#
# Description: Close and destroy the active driver connection.
# Syntax: ::rag::mysql::close
# Arguments: None.
# Returns: The driver's close result, normally empty.
# Errors: Missing connection and driver close errors propagate.
# Side effects: Releases the connection command and invalidates its use.
# Preconditions: open succeeded and the caller has finished using the store.
proc ::rag::mysql::close {} {
    db close
}

##########
# ::rag::mysql::run
#
# Description:
#    Execute a prepared statement and collect its result rows.
#
# Syntax:
#    ::rag::mysql::run sql values ?binary_names?
#
# Arguments:
#    sql - Trusted SQL template with named parameters.
#    values - Dictionary mapping parameter names to bound values.
#    binary_names - Names to bind as varbinary, default empty.
#
# Returns:
#    List of rows as column lists in driver order, empty when no rows are returned.
#
# Errors:
#    TDBC prepare, bind, execute and fetch errors propagate. Result or statement close errors in
#        finally may supersede earlier failures, with statement close running last.
#
# Side effects:
#    Executes SQL on the live connection and can read or mutate database state. Owns the
#        statement and any result set created, closes the result before the statement, and
#        leaves transaction control to the caller or SQL.
#
# Preconditions:
#    The connection is open. SQL structure is trusted and parameter names match the statement.
#
# Processing flow:
#    P1. Prepare the SQL template.
#    P2. Declare binary bindings and execute with bound values.
#    P3. Collect result rows.
#    P4. Release result and then statement resources.
#
# Example:
#    ::rag::mysql::run {SELECT :value} [dict create value example]
proc ::rag::mysql::run {sql values {binary_names {}}} {
    # --- P1. Prepare the SQL template
    set stmt [db prepare $sql]
    try {
        # --- P2. Declare binary bindings and execute with bound values
        foreach name $binary_names {
            $stmt paramtype $name varbinary
        }
        set rs [$stmt execute $values]
        try {
            # --- P3. Collect result rows
            set rows {}
            while {[$rs nextlist row]} {
                lappend rows $row
            }
            return $rows
        } finally {
            # --- P4. Release result and then statement resources
            $rs close
        }
    } finally {
        $stmt close
    }
}


# ---------- Schema and checkpoint writes ----------

##########
# ::rag::mysql::init
#
# Description:
#    Initialize both InnoDB tables if neither store table exists.
#
# Syntax:
#    ::rag::mysql::init
#
# Arguments:
#    None.
#
# Returns:
#    Row list from the second CREATE, normally empty.
#
# Errors:
#    Rejects either preexisting RAG table. Query and DDL errors propagate.
#
# Side effects:
#    Creates corpus and fragment tables with primary and foreign keys. The two DDL statements
#        are separate; if the second fails the first can persist.
#
# Preconditions:
#    The caller uses a dedicated database with table creation privileges.
#
# Processing flow:
#    P1. Check the dedicated store table names.
#    P2. Create the corpus table before its dependent fragment table.
proc ::rag::mysql::init {} {
    # --- P1. Check the dedicated store table names
    set n \
        [lindex [run {SELECT count(*) FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name IN ('rag_corpora','rag_fragments')} {}] 0 0]
    if {$n != 0} {
        error "store already exists or is incomplete"
    }
    # --- P2. Create the corpus table before its dependent fragment table
    run \
        {CREATE TABLE rag_corpora (id VARCHAR(191) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY, config LONGBLOB NOT NULL, config_sha CHAR(64) NOT NULL, dimension INT NOT NULL, expected BIGINT NOT NULL, progress BIGINT NOT NULL, status VARCHAR(16) NOT NULL) ENGINE=InnoDB} \
        {}
    run \
        {CREATE TABLE rag_fragments (corpus VARCHAR(191) CHARACTER SET ascii COLLATE ascii_bin NOT NULL, sequence_no BIGINT NOT NULL, line_data LONGBLOB NOT NULL, line_sha CHAR(64) NOT NULL, vector BLOB NOT NULL, vector_sha CHAR(64) NOT NULL, PRIMARY KEY(corpus,sequence_no), FOREIGN KEY(corpus) REFERENCES rag_corpora(id)) ENGINE=InnoDB} \
        {}
}

##########
# ::rag::mysql::begin
#
# Description:
#    Start or resume a corpus and check its stored configuration and committed checkpoint.
#
# Syntax:
#    ::rag::mysql::begin id config dimension expected
#
# Arguments:
#    id - Corpus identifier in the database's ASCII key domain.
#    config - Exact configuration text, encoded to UTF-8 for storage, comparison and SHA-256.
#    dimension - 384 or 768 float components.
#    expected - Positive expected fragment count.
#
# Returns:
#    Committed fragment count, zero for a new corpus.
#
# Errors:
#    Rejects invalid dimension or count, configuration/status conflict or count/tail checkpoint
#        mismatch. A transaction error triggers an attempted rollback and is rethrown with its
#        original Tcl options. Transaction-start errors propagate directly.
#
# Side effects:
#    Locks matching corpus state with FOR UPDATE, inserts a building row if absent, and commits
#        after checkpoint checks.
#
# Preconditions:
#    Tables exist on the current connection and the caller is outside a transaction.
#
# Processing flow:
#    P1. Validate dimensions and hash the UTF-8 configuration.
#    P2. Start a transaction and lock, compare or initialize corpus state.
#    P3. Check existing configuration and extract progress.
#    P4. Compare the checkpoint with stored row count and tail, then commit.
#    P5. Attempt rollback and propagate the original transaction error.
proc ::rag::mysql::begin {id config dimension expected} {
    # --- P1. Validate dimensions and hash the UTF-8 configuration
    if {![string is integer -strict $dimension] || $dimension ni {384 768} || ![string is integer -strict $expected] || $expected < 1} {
        error "invalid dimension or expected count"
    }
    set config [encoding convertto utf-8 $config]
    set hash [digest $config]
    # --- P2. Start a transaction and lock, compare or initialize corpus state
    db begintransaction
    try {
        set state \
            [run {SELECT config,config_sha,dimension,expected,progress,status FROM rag_corpora WHERE id=:id FOR UPDATE} [list id $id]]
        if {![llength $state]} {
            run \
                {INSERT INTO rag_corpora VALUES(:id,:config,:hash,:dimension,:expected,0,'building')} \
                [list id $id config $config hash $hash dimension $dimension expected $expected] \
                {config}
            set progress 0
        } else {
            # --- P3. Check existing configuration and extract progress
            lassign [lindex $state 0] saved savedhash d e progress status
            if {$saved ne $config || $savedhash ne $hash || $d != $dimension || $e != $expected || $status ni {building complete}} {
                error "corpus configuration conflict"
            }
        }
        # --- P4. Compare the checkpoint with stored row count and tail, then commit
        lassign \
            [lindex [run {SELECT count(*),max(sequence_no) FROM rag_fragments WHERE corpus=:id} [list id $id]] 0] \
            count last
        if {$count != $progress || ($progress > 0 && $last != $progress-1)} {
            error "checkpoint mismatch"
        }
        db commit
    } on error {message options} {
        # --- P5. Attempt rollback and propagate the original transaction error
        catch {db rollback}
        return -options $options $message
    }
    return $progress
}

##########
# ::rag::mysql::append
#
# Description:
#    Append consecutive rows and advance the building corpus checkpoint atomically.
#
# Syntax:
#    ::rag::mysql::append id rows
#
# Arguments:
#    id - Existing building corpus ID.
#    rows - Nonempty list of triples with zero-based sequence, UTF-8 JSON record bytes and f32le
#        vector bytes.
#
# Returns:
#    Committed fragment count after appending the batch.
#
# Errors:
#    Rejects empty or malformed batches, nonbuilding state, sequence or length mismatch,
#        nonfinite or zero vectors. Transaction errors trigger attempted rollback and propagate
#        with original options; transaction-start errors propagate directly.
#
# Side effects:
#    Locks the building state with FOR UPDATE. Stores row and vector bytes through binary
#        bindings along with their SHA-256 digests. Inserts and checkpoint update commit
#        together.
#
# Preconditions:
#    Tables exist and the caller is outside a transaction. The first sequence equals the current
#        checkpoint and later rows are contiguous and below expected.
#
# Processing flow:
#    P1. Reject an empty batch.
#    P2. Start the transaction and lock the building corpus.
#    P3. Validate, hash and insert each sequential row.
#    P4. Update the checkpoint and commit.
#    P5. Attempt rollback and rethrow transaction errors.
proc ::rag::mysql::append {id rows} {
    # --- P1. Reject an empty batch
    if {![llength $rows]} {
        error "empty batch"
    }
    # --- P2. Start the transaction and lock the building corpus
    db begintransaction
    try {
        set state \
            [run {SELECT progress,dimension,expected FROM rag_corpora WHERE id=:id AND status='building' FOR UPDATE} [list id $id]]
        if {[llength $state] != 1} {
            error "corpus is not building"
        }
        lassign [lindex $state 0] progress dimension expected
        # --- P3. Validate, hash and insert each sequential row
        foreach row $rows {
            if {[llength $row] != 3} {
                error "invalid row"
            }
            lassign $row sequence line vector
            if {$sequence != $progress || $sequence >= $expected || [string length $vector] != 4*$dimension} {
                error "invalid sequence or vector dimension"
            }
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
            set line_sha [digest $line]
            set vector_sha [digest $vector]
            run \
                {INSERT INTO rag_fragments VALUES(:id,:sequence,:line,:line_sha,:vector,:vector_sha)} \
                [list id $id sequence $sequence line $line line_sha $line_sha vector $vector vector_sha $vector_sha] \
                {line vector}
            incr progress
        }
        # --- P4. Update the checkpoint and commit
        run {UPDATE rag_corpora SET progress=:progress WHERE id=:id} \
            [list id $id progress $progress]
        db commit
    } on error {message options} {
        # --- P5. Attempt rollback and rethrow transaction errors
        catch {db rollback}
        return -options $options $message
    }
    return $progress
}


# ---------- Checkpoint verification and completion ----------

##########
# ::rag::mysql::verify
#
# Description: Compare a committed record to supplied bytes and check both stored digests.
# Syntax: ::rag::mysql::verify id sequence line
# Arguments: id - Corpus identifier. sequence - Zero-based row number. line - Expected
#    serialized UTF-8 record bytes.
# Returns: Empty result if verification succeeds.
# Errors: Reports missing row or byte/digest mismatch. SQL and hashing failures propagate.
# Side effects: Reads one persisted fragment and its vector. Does not update the checkpoint.
# Preconditions: The caller has an initialized open store.
proc ::rag::mysql::verify {id sequence line} {
    set rows \
        [run {SELECT line_data,line_sha,vector,vector_sha FROM rag_fragments WHERE corpus=:id AND sequence_no=:sequence} [list id $id sequence $sequence]]
    if {[llength $rows] != 1} {
        error "missing stored row"
    }
    lassign [lindex $rows 0] saved line_sha vector vector_sha
    if {$saved ne $line || [digest $saved] ne $line_sha || [digest $vector] ne $vector_sha} {
        error "stored row mismatch"
    }
}

##########
# ::rag::mysql::finish
#
# Description:
#    Mark a corpus complete when its expected count, progress and row count agree.
#
# Syntax:
#    ::rag::mysql::finish id
#
# Arguments:
#    id - Corpus identifier.
#
# Returns:
#    The driver's successful commit result, normally empty.
#
# Errors:
#    Missing or incomplete corpus and SQL errors propagate. An error after transaction start
#        triggers attempted rollback before rethrowing with original options.
#
# Side effects:
#    Locks the corpus row, checks the row count and sets status to complete in one transaction.
#
# Preconditions:
#    The open store is initialized and the caller is outside a transaction.
#
# Processing flow:
#    P1. Begin the transaction and lock the corpus record.
#    P2. Check stored count and progress, then mark complete and commit.
#    P3. Attempt rollback and propagate the original failure.
proc ::rag::mysql::finish {id} {
    # --- P1. Begin the transaction and lock the corpus record
    db begintransaction
    try {
        set state \
            [run {SELECT expected,progress FROM rag_corpora WHERE id=:id FOR UPDATE} [list id $id]]
        # --- P2. Check stored count and progress, then mark complete and commit
        set count \
            [lindex [run {SELECT count(*) FROM rag_fragments WHERE corpus=:id} [list id $id]] 0 0]
        if {[llength $state] != 1 || [lindex $state 0 0] != $count || [lindex $state 0 1] != $count} {
            error "incomplete corpus"
        }
        run {UPDATE rag_corpora SET status='complete' WHERE id=:id} [list id $id]
        db commit
    } on error {message options} {
        # --- P3. Attempt rollback and propagate the original failure
        catch {db rollback}
        return -options $options $message
    }
}


# ---------- Completed corpus queries ----------

##########
# ::rag::mysql::verify_complete
#
# Description:
#    Verify complete state, sequence coverage, vector size and stored digests.
#
# Syntax:
#    ::rag::mysql::verify_complete id dimension
#
# Arguments:
#    id - Corpus identifier.
#    dimension - Expected f32le component count, four bytes per component.
#
# Returns:
#    Empty result on success.
#
# Errors:
#    Reports missing or incomplete corpus, unexpected aggregate result or failed integrity
#        checks. SQL and numeric conversion failures propagate.
#
# Side effects:
#    Reads corpus state and aggregates counts, bounds, byte sizes and SHA-256 checks on the
#        server. Does not fetch individual BLOBs or change rows.
#
# Preconditions:
#    The connection is open and the schema's primary key guarantees unique sequences. Concurrent
#        writes must be coordinated by the caller for a stable view.
#
# Processing flow:
#    P1. Require completed state and obtain the expected count.
#    P2. Aggregate sequence, size and hash checks on the server.
#    P3. Compare aggregate results against expected coverage and zero failures.
proc ::rag::mysql::verify_complete {id dimension} {
    # --- P1. Require completed state and obtain the expected count
    set state \
        [run {SELECT expected FROM rag_corpora WHERE id=:id AND status='complete'} [list id $id]]
    if {[llength $state] != 1} {
        error "corpus incomplete or missing"
    }
    set expected [lindex $state 0 0]
    set size [expr {4*$dimension}]
    # --- P2. Aggregate sequence, size and hash checks on the server
    set result [run {SELECT COUNT(*),MIN(sequence_no),MAX(sequence_no),
        SUM(OCTET_LENGTH(vector)<>:size),
        SUM(BINARY line_sha<>BINARY SHA2(line_data,256)),
        SUM(BINARY vector_sha<>BINARY SHA2(vector,256))
        FROM rag_fragments WHERE corpus=:id} [list id $id size $size]]
    if {[llength $result] != 1} {
        error "stored corpus integrity error"
    }
    # --- P3. Compare aggregate results against expected coverage and zero failures
    lassign [lindex $result 0] count first last bad_size bad_lines bad_vectors
    if {$count != $expected || $first != 0 || $last != $expected-1 ||
        $bad_size != 0 || $bad_lines != 0 || $bad_vectors != 0} {
        error "stored corpus integrity error"
    }
}

##########
# ::rag::mysql::search
#
# Description:
#    Rank rows in a verified completed corpus using the registered MySQL cosine function.
#
# Syntax:
#    ::rag::mysql::search id vector topk
#
# Arguments:
#    id - Completed corpus identifier.
#    vector - Query f32le byte array in the corpus dimension.
#    topk - Positive integer maximum row count.
#
# Returns:
#    Triples containing zero-based sequence, UTF-8 record bytes and cosine score. Orders by
#        descending score, with ascending sequence for ties. NULL scores are omitted.
#
# Errors:
#    Rejects invalid topk, missing or incomplete corpus, invalid vector or integrity mismatch.
#        SQL, hashing and UDF errors propagate.
#
# Side effects:
#    Reads corpus state and rows, exercises the server similarity UDF and verifies hashes again
#        on selected rows. No writes or read transaction are started here.
#
# Preconditions:
#    Open initialized store with cosine_similarity_v2 registered.
#
# Processing flow:
#    P1. Validate the row limit and locate completed corpus state.
#    P2. Validate the query vector and persisted corpus integrity.
#    P3. Run cosine ranking with a bound binary query vector.
#    P4. Verify returned record digests and emit ranked triples.
proc ::rag::mysql::search {id vector topk} {
    # --- P1. Validate the row limit and locate completed corpus state
    if {![string is integer -strict $topk] || $topk < 1} {
        error "invalid topk"
    }
    set state \
        [run {SELECT dimension FROM rag_corpora WHERE id=:id AND status='complete'} [list id $id]]
    if {[llength $state] != 1} {
        error "corpus incomplete or missing"
    }
    set dimension [lindex $state 0 0]
    # --- P2. Validate the query vector and persisted corpus integrity
    validate_vector $vector $dimension
    verify_complete $id $dimension
    # --- P3. Run cosine ranking with a bound binary query vector
    set rows \
        [run {SELECT sequence_no,line_data,line_sha,vector,vector_sha,cosine_similarity_v2(vector,:vector) AS score FROM rag_fragments WHERE corpus=:id AND cosine_similarity_v2(vector,:vector) IS NOT NULL ORDER BY score DESC,sequence_no ASC LIMIT :topk} [list id $id vector $vector topk $topk] {vector}]
    # --- P4. Verify returned record digests and emit ranked triples
    set result {}
    foreach row $rows {
        lassign $row sequence line line_sha stored_vector vector_sha score
        if {[digest $line] ne $line_sha || [digest $stored_vector] ne $vector_sha} {
            error "stored row mismatch"
        }
        lappend result [list $sequence $line $score]
    }
    return $result
}

##########
# ::rag::mysql::check_config
#
# Description: Require exact embedding configuration and digest for a completed corpus.
# Syntax: ::rag::mysql::check_config id expected
# Arguments: id - Completed corpus identifier. expected - Exact configuration text, encoded to
#    UTF-8 for comparison.
# Returns: Empty result when exactly one matching corpus exists.
# Errors: Reports configuration mismatch including missing or incomplete corpus. SQL, encoding
#    and hashing errors propagate.
# Side effects: Reads corpus state using bound configuration bytes and digest.
# Preconditions: The store is open and initialized.
proc ::rag::mysql::check_config {id expected} {
    set expected [encoding convertto utf-8 $expected]
    set hash [digest $expected]
    set rows \
        [run {SELECT count(*) FROM rag_corpora WHERE id=:id AND status='complete' AND config=:expected AND config_sha=:hash} [list id $id expected $expected hash $hash] {expected}]
    if {[lindex $rows 0 0] != 1} {
        error "corpus configuration mismatch"
    }
}
