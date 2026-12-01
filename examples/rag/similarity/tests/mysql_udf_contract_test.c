/**
 * ========================================================================
 * @file mysql_udf_contract_test.c
 * @brief Check MySQL-style UDF flags and vector validation with synthetic descriptors.
 * Project: Tcl-Llama
 * Module: RAG MySQL UDF contract test
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Standalone native test with no arguments.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * C11, math library, the kernel and UDF sources, and tests/mysql_udf_stub/mysql.h.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Compile this translation unit with the stub include directory and link libm. Run
 * mysql_udf_contract_test. Prints its summary on success and exits 1 at the first failed
 * assertion.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * All encoded bytes, lengths, descriptors and flags live on main's stack. No server or
 * persistent resources are opened.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * The fixture validates source-level semantics only. Its substitute types carry no server ABI
 * guarantee.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * The fixture is retained as supplied. See the component README and LICENSE.tclembedding for
 * provenance.
 *
 * ========================================================================
 */

#include "../src/similarity.c"
#include "../src/rag_optimizations.c"
#include <stdio.h>
#include <stdlib.h>
/**
 * @brief Stop the standalone test when a fixture assertion fails.
 * @param[in] ok Nonzero for a passing assertion.
 * @param[in] message Borrowed NUL-terminated label used at failure.
 * @par Side effects
 * Prints the label to stderr and exits with status 1 on failure.
 */
static void check(int ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", message);
        exit(1);
    }
}

/**
 * @brief Exercise UDF initialization, row flags and recovery across synthetic inputs.
 * @retval 0 All assertions passed.
 * @par Processing flow
 * P1. Initialize two string descriptors and check a valid cosine.
 * P2. Exercise rejection paths for arity, type, NULL, shape, zero norm and NaN.
 * P3. Verify recovery on a valid row and the structural error flag.
 * @par Side effects
 * Prints a summary to stdout. The check helper terminates the process with status 1 if any
 *     assertion fails.
 */
int main(void) {
    // --- P1. Prepare synthetic descriptors and verify the valid case
    UDF_INIT init = {0};
    enum Item_result types[] = {STRING_RESULT, STRING_RESULT};
    unsigned char one[] = {0, 0, 0x80, 0x3f}, zero[] = {0, 0, 0, 0}, nan[] = {0, 0, 0xc0, 0x7f};
    char *values[] = {(char *)one, (char *)one};
    unsigned long lengths[] = {4, 4};
    UDF_ARGS args = {2, types, values, lengths};
    char message[256] = {0};
    cosine_flag_type is_null = 0, error = 0;
    check(!cosine_similarity_init(&init, &args, message) && init.maybe_null && init.decimals == 31,
        "init");
    check(cosine_similarity(&init, &args, &is_null, &error) == 1.0 && !is_null && !error,
        "valid vector");
    // --- P2. Exercise invalid invocation and data cases
    args.arg_count = 1;
    check(cosine_similarity_init(&init, &args, message), "argument count");
    args.arg_count = 2;
    types[1] = INT_RESULT;
    check(cosine_similarity_init(&init, &args, message), "argument type");
    types[1] = STRING_RESULT;
    values[0] = NULL;
    is_null = error = 0;
    cosine_similarity(&init, &args, &is_null, &error);
    check(is_null && !error, "NULL input");
    values[0] = (char *)one;
    lengths[1] = 3;
    is_null = error = 0;
    cosine_similarity(&init, &args, &is_null, &error);
    check(is_null && !error, "invalid length");
    lengths[1] = 4;
    lengths[1] = 8;
    is_null = error = 0;
    cosine_similarity(&init, &args, &is_null, &error);
    check(is_null && !error, "different dimensions");
    lengths[1] = 4;
    lengths[0] = lengths[1] = 0;
    is_null = error = 0;
    cosine_similarity(&init, &args, &is_null, &error);
    check(is_null && !error, "empty vectors");
    lengths[0] = lengths[1] = 4;
    values[0] = values[1] = (char *)zero;
    is_null = error = 0;
    cosine_similarity(&init, &args, &is_null, &error);
    check(is_null && !error, "zero vector");
    values[0] = values[1] = (char *)nan;
    is_null = error = 0;
    cosine_similarity(&init, &args, &is_null, &error);
    check(is_null && !error, "NaN vector");
    // --- P3. Verify recovery and a structural error
    values[0] = values[1] = (char *)one;
    cosine_similarity(&init, &args, &is_null, &error);
    check(!is_null && !error, "valid row after invalid");
    args.args = NULL;
    is_null = error = 0;
    cosine_similarity(&init, &args, &is_null, &error);
    check(error && !is_null, "structural error");
    puts("synthetic UDF contract tests passed; no real ABI or server tested");
    return 0;
}
