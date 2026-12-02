/**
 * ========================================================================
 * @file test_check.h
 * @brief Runtime checks for native regression executables.
 * Project: Tcl-Llama
 * Module: Native binding tests
 * Dependencies: C++11 standard library.
 * Public API: TEST_CHECK(expression) for test executables.
 * Lifecycle: Reports a failed condition and returns nonzero from main.
 * Restrictions: Use only in main; the macro is independent of NDEBUG.
 * ========================================================================
 */
#ifndef TCLLLAMA_TEST_CHECK_H
#define TCLLLAMA_TEST_CHECK_H

#include <cstdio>

/**
 * @brief Report the result of a native regression check.
 * @param[in] condition Result of the expression being evaluated.
 * @param[in] expression Source spelling of the checked expression.
 * @param[in] line Source line where the check appears.
 * @return True when the condition passes.
 * @par Side effects
 * Writes one diagnostic line to stderr on failure.
 */
inline bool test_check(bool condition, const char *expression, int line) {
    if (!condition)
        std::fprintf(stderr, "check failed at line %d: %s\n", line, expression);
    return condition;
}

#define TEST_CHECK(expression) \
    do { \
        if (!test_check((expression), #expression, __LINE__)) \
            return 1; \
    } while (0)

#endif
