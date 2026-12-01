/**
 * ========================================================================
 * @file sqlite_similarity.c
 * @brief Register cosine similarity as a SQLite loadable scalar function.
 * Project: Tcl-Llama
 * Module: SQLite similarity adapter
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * sqlite3_similarity_init. Registers SQL cosine_similarity_v2(blob, blob).
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * SQLite extension ABI and similarity.h.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Configuration:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Registration uses SQLITE_UTF8, SQLITE_DETERMINISTIC and SQLITE_INNOCUOUS on the supplied
 * connection.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Load the compiled extension through SQLite and use binary32 little-endian BLOB values. SELECT
 * cosine_similarity_v2(X'0000803F', X'0000803F') returns 1.0.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * SQLite owns the connection, callback context, value objects and registration. The extension
 * stores the supplied API table through SQLITE_EXTENSION_INIT2. It allocates no
 * per-registration or per-query state.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * The host must support the baseline build and supply the SQLite extension routines, including
 * innocuous function registration. Invalid vector inputs yield SQL NULL.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * similarity.h and the tclembedding provenance in the component README and
 * LICENSE.tclembedding.
 *
 * ========================================================================
 */

#include <sqlite3ext.h>
SQLITE_EXTENSION_INIT1
#include "similarity.h"


/* ========================================================================
 * Module: SQLite registration and callback
 * Description: Map SQLite BLOB values to the byte-oriented cosine contract.
 * Public API: sqlite3_similarity_init and SQL cosine_similarity_v2.
 * Internal groups: SQL argument translation and extension initialization.
 * State: SQLite extension API table supplied by the loader.
 * Dependencies: SQLite extension functions and the shared cosine call.
 * Lifecycle: SQLite invokes the callback within statement evaluation and owns all SQL values.
 * Restrictions: Complete extension initialization before invoking the registered function.
 * ========================================================================
 */

/**
 * @brief Compute SQL cosine similarity from two SQLite BLOBs.
 * @param[in] context Borrowed SQLite result context for this invocation.
 * @param[in] argc SQL argument count supplied by SQLite.
 * @param[in] argv Borrowed array of argc SQLite value objects. Does not retain objects or BLOB
 *     pointers.
 * @pre SQLite supplies a live result context and valid value objects.
 * @par Side effects
 * Publishes one double on success or SQL NULL for a wrong count, non-BLOB inputs, invalid
 *     lengths, nonfinite data or zero norms. No resources are transferred to the caller.
 * @par Processing flow
 * P1. Require exactly two BLOB arguments.
 * P2. Borrow BLOB pointers and obtain int byte counts from SQLite. Check the counts before
 *     converting them to size_t and calling the kernel.
 * P3. Publish the finite double.
 * @par Execution cycle
 * SQLite calls this synchronous scalar callback during evaluation of a registered SQL
 * expression. Result and byte pointers are local to the invocation. There is no deferred work
 * or connection reentry.
 */
static void cosine_sqlite(sqlite3_context *context, int argc, sqlite3_value **argv) {
    // --- P1. Validate count and SQL argument types
    if (argc != 2 || sqlite3_value_type(argv[0]) != SQLITE_BLOB ||
        sqlite3_value_type(argv[1]) != SQLITE_BLOB) {
        sqlite3_result_null(context);
        return;
    }
    // --- P2. Borrow BLOB bytes and call the kernel
    int na = sqlite3_value_bytes(argv[0]);
    int nb = sqlite3_value_bytes(argv[1]);
    const unsigned char *a = sqlite3_value_blob(argv[0]);
    const unsigned char *b = sqlite3_value_blob(argv[1]);
    double value;
    if (na < 0 || nb < 0 || !similarity_cosine_f32le(a, b, (size_t)na, (size_t)nb, &value)) {
        sqlite3_result_null(context);
        return;
    }
    // --- P3. Set the SQLite result
    sqlite3_result_double(context, value);
}

/**
 * @brief Install the SQLite extension API table and register the two-argument SQL function.
 * @param[in] db Borrowed SQLite connection receiving the function definition.
 * @param[out] error Host-provided message output pointer, left untouched by this adapter.
 * @param[in] api SQLite extension routine table supplied by the loader.
 * @return The SQLite status from sqlite3_create_function_v2, including SQLITE_OK on success.
 * @pre Invoked by a compatible SQLite loader with a live connection and API table.
 * @par Side effects
 * Sets the extension API pointer and registers the callback on db. There is no application data
 * or destructor associated with the registration.
 * @par Execution cycle
 * The SQLite loader calls the entry point synchronously. Later statements use the registered
 * callback while the connection and extension remain live.
 */
#ifdef _WIN32
__declspec(dllexport)
#endif
int sqlite3_similarity_init(sqlite3 *db, char **error, const sqlite3_api_routines *api) {
    (void)error;
    SQLITE_EXTENSION_INIT2(api);
    return sqlite3_create_function_v2(db,
        "cosine_similarity_v2",
        2,
        SQLITE_UTF8 | SQLITE_DETERMINISTIC | SQLITE_INNOCUOUS,
        NULL,
        cosine_sqlite,
        NULL,
        NULL,
        NULL);
}
