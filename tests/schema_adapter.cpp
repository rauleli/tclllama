/**
 * ========================================================================
 * @file schema_adapter.cpp
 * @brief Check the supported JSON Schema subset with static input strings.
 * Project: Tcl-Llama
 * Module: Native binding tests
 * License: MIT (see LICENSE).
 * Public API: Standalone test executable.
 * Dependencies: ../generic/schema_adapter.h and the pinned llama.cpp JSON/GBNF conversion sources.
 * Usage: Run make -f Makefile.local schema-adapter-test.
 * Lifecycle: The adapter borrows each input and returns an independent grammar string.
 *     Returned temporaries are discarded within the test.
 * Restrictions: Run with runtime checks enabled. No Tcl interpreter, model, grammar equivalence
 *     check or grammar evaluation is involved.
 *
 * ========================================================================
 */
#include "../generic/schema_adapter.h"
#include "test_check.h"
#include <stdexcept>

// ---------- Directed scenarios ----------

/**
 * @brief Check the supported JSON Schema subset with static input strings.
 * @retval 0 All ten rejections and two nonempty grammar checks passed with runtime checks enabled.
 * @note The rejection loop accepts std::invalid_argument only. Other exceptions are
 *       uncaught, including failures outside that loop. A failed runtime check exits nonzero.
 * @par Ownership
 * Input strings have static storage. The adapter does not retain them. Grammar
 * strings and caught exception objects are managed by the C++ runtime.
 *
 * @par Processing flow
 * P1. Require invalid_argument for malformed and unsupported schemas.
 * P2. Require nonempty output for a string enum and a bounded integer array.
 */
int main() {
    // --- P1. Require invalid_argument for malformed and unsupported schemas
    const char *invalid[] = {"{",
        "[]",
        "false",
        "{}",
        R"({"type":"string","pattern":"abc"})",
        R"({"type":"integer","minimum":0})",
        R"({"type":"object","properties":{}})",
        R"({"type":"array","items":{"type":"boolean"},"minItems":2,"maxItems":1})",
        R"({"type":"string","enum":[true]})",
        R"({"type":"string","$ref":"#/x"})"};
    for (const char *s : invalid) {
        bool failed = false;
        try {
            ConvertJsonSchema(s);
        } catch (const std::invalid_argument &) {
            failed = true;
        }
        TEST_CHECK(failed);
    }
    // --- P2. Require nonempty output for a string enum and a bounded integer array
    TEST_CHECK(!ConvertJsonSchema(R"({"type":"string","enum":["a","b"]})").empty());
    TEST_CHECK(!ConvertJsonSchema(
        R"({"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2})")
            .empty());
    return 0;
}
