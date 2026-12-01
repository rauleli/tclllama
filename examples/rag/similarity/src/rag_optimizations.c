/**
 * ========================================================================
 * @file rag_optimizations.c
 * @brief Expose the shared byte-oriented cosine kernel as a MySQL-compatible UDF.
 * Project: Tcl-Llama
 * Module: MySQL similarity adapter
 * License: MIT
 * Copyright (c) 2024
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * cosine_similarity_init, cosine_similarity, cosine_similarity_deinit. Deploy with matching
 * export and SQL registration names.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * MySQL or MariaDB UDF development headers, the C standard library and similarity.h.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Configuration:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * COSINE_STANDALONE omits the SQL UDF. Older MySQL and MariaDB header profiles use my_bool and
 * char flags; the modern branch uses bool and unsigned char flags.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Build a shared object against the destination server ABI. Register its REAL UDF with the
 * matching symbol name and supply binary32 little-endian string or BLOB values.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * The host owns all descriptor structures, buffers and flags. Successful initialization records
 * nullable output and decimal metadata. The adapter retains no per-instance allocation.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * The server must provide proper pointers and lengths. The module does not reinterpret header
 * versions as runtime compatibility.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * similarity.h and the tclembedding provenance in the component README and
 * LICENSE.tclembedding.
 *
 * ========================================================================
 */

#include <stddef.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include "similarity.h"
#ifndef COSINE_STANDALONE
#include <mysql.h>
#include <stdbool.h>
#endif
#ifndef COSINE_STANDALONE


/* ========================================================================
 * Module: MySQL UDF entry points
 * Description: Translate server argument descriptors and result flags.
 * Public API: The init, row evaluation and deinit functions.
 * Internal groups: ABI aliases and callback lifecycle.
 * State: No retained UDF data.
 * Dependencies: Server UDF structures and the shared cosine contract.
 * Lifecycle: Initialization is followed by row evaluations and server-controlled teardown.
 * Restrictions: The module must be built for the server ABI that will load it.
 * ========================================================================
 */

#if defined(MARIADB_BASE_VERSION) || (defined(MYSQL_VERSION_ID) && MYSQL_VERSION_ID < 80000)
/**
 * @brief UDF init status type for older MySQL and MariaDB headers.
 */
typedef my_bool cosine_init_result;

/**
 * @brief UDF result and error flag type for older MySQL and MariaDB headers.
 */
typedef char cosine_flag_type;
#else
/**
 * @brief UDF init status type for modern MySQL headers.
 */
typedef bool cosine_init_result;

/**
 * @brief UDF result and error flag type for modern MySQL headers.
 */
typedef unsigned char cosine_flag_type;
#endif
/**
 * @brief Accept two string-class SQL arguments and declare nullable numeric output.
 * @param[in,out] initid Borrowed UDF_INIT descriptor. On success sets maybe_null and decimals.
 * @param[in] args Borrowed UDF_ARGS descriptor. Reads arg_count and arg_type.
 * @param[out] message Writable server diagnostic buffer with room for the invalid-argument
 *     message.
 * @retval 0 Argument types accepted. Sets maybe_null to one and decimals to 31, the unspecified
 *     scale.
 * @retval 1 Missing descriptor or type array, incorrect arity, or a non-string-class argument.
 *     Writes a diagnostic to message.
 * @pre A valid message buffer is required even for invalid input. If args describes two
 * arguments and arg_type is present, it contains two readable type entries.
 * @par Execution cycle
 * The server validates the UDF invocation synchronously before evaluating rows. No arguments or
 * buffers are retained.
 */
cosine_init_result cosine_similarity_init(UDF_INIT *initid, UDF_ARGS *args, char *message) {
    if (!initid || !args || args->arg_count != 2 || !args->arg_type ||
        args->arg_type[0] != STRING_RESULT || args->arg_type[1] != STRING_RESULT) {
        strcpy(message, "cosine_similarity requires two float32 little-endian blobs");
        return 1;
    }
    initid->maybe_null = 1;

    // The server uses 31 for an unspecified number of decimal places.
    initid->decimals = 31;
    return 0;
}

/**
 * @brief Compute cosine or set MySQL-compatible row error and NULL flags.
 * @param[in] initid Borrowed initialization descriptor, unused in row evaluation.
 * @param[in] args Borrowed row descriptor. Reads count, argument pointers and unsigned long
 *     lengths in bytes.
 * @param[out] is_null Writable server flag. Cleared on entry and set for SQL NULL or invalid
 *     vector data.
 * @param[out] error Writable server error flag. Set for an invalid descriptor; otherwise left
 *     as supplied by the server.
 * @return The finite cosine on success or 0.0 when a flag reports failure or NULL. A valid
 * cosine can also be zero.
 * @pre The server provides valid writable flag pointers. When present for a two-argument call,
 * args and lengths have two entries and non-null byte buffers cover their stated extents for
 * accepted shapes.
 * @par Processing flow
 * P1. Clear is_null and validate the row descriptor.
 * P2. Map SQL NULL pointers or unrepresentable lengths to a NULL result.
 * P3. Call the kernel and map invalid data to NULL, otherwise return the result.
 * @par Execution cycle
 * Called synchronously for each row evaluated by the server. Uses no retained buffer or
 * per-instance state. The server interprets the flags and manages the connection.
 */
double cosine_similarity(
    UDF_INIT *initid, UDF_ARGS *args, cosine_flag_type *is_null, cosine_flag_type *error) {
    (void)initid;
    // --- P1. Initialize and validate row state
    *is_null = 0;
    if (!args || args->arg_count != 2 || !args->args || !args->lengths) {
        *error = 1;
        return 0.0;
    }
    // --- P2. Handle SQL NULL and pre-conversion length limits
    if (!args->args[0] || !args->args[1]) {
        *is_null = 1;
        return 0.0;
    }
#if ULONG_MAX > SIZE_MAX
    if (args->lengths[0] > SIZE_MAX || args->lengths[1] > SIZE_MAX) {
        *is_null = 1;
        return 0.0;
    }
#endif
    // --- P3. Compute or report invalid vector data
    double result;
    if (!similarity_cosine_f32le((const unsigned char *)args->args[0],
            (const unsigned char *)args->args[1],
            (size_t)args->lengths[0],
            (size_t)args->lengths[1],
            &result)) {
        *is_null = 1;
        return 0.0;
    }
    return result;
}

/**
 * @brief Complete the server's UDF teardown without releasing host storage.
 * @param[in] initid Borrowed UDF_INIT descriptor, unused.
 * @par Execution cycle
 * The server invokes teardown after it finishes the UDF instance. Initialization acquired no
 * per-instance resource.
 */
void cosine_similarity_deinit(UDF_INIT *initid) {
    (void)initid;
}
#endif
