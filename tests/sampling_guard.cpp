/**
 * ========================================================================
 * @file sampling_guard.cpp
 * @brief Check finite-logit and selected-score guards.
 * Project: Tcl-Llama
 * Module: Native binding tests
 * License: MIT (see LICENSE).
 * Public API: Standalone test executable.
 * Dependencies: ../generic/sampling_guard.h, llama.h and the C++ standard library.
 * Usage: Compile with c++ -std=c++11 -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/ggml/include"
 *     tests/sampling_guard.cpp -o sampling-guard-test and run ./sampling-guard-test.
 * Lifecycle: A single stack candidate array is mutated in sequence. No persistent resources.
 * Restrictions: Run with runtime checks enabled. No Tcl interpreter or model.
 *
 * ========================================================================
 */
#include "../generic/sampling_guard.h"
#include "test_check.h"
#include <limits>

// ---------- Directed scenarios ----------

/**
 * @brief Check finite-logit and selected-score guards.
 * @retval 0 All finite-value checks passed with runtime checks enabled.
 * @note A failed runtime check returns nonzero.
 * @par Ownership
 * The descriptor borrows the stack candidate array for the duration of the checks.
 *
 * @par Processing flow
 * P1. Reject an array without finite logits and reject its selection.
 * P2. Allow one finite logit while the selected index remains invalid by score.
 * P3. Select the finite candidate, then reject its NaN probability.
 */
int main() {
    // --- P1. Reject an array without finite logits and reject its selection
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    llama_token_data values[] = {{0, -inf, 0}, {1, -inf, nan}};
    llama_token_data_array a = {values, 2, 1, false};
    TEST_CHECK(!HasSelectableCandidate(a));
    TEST_CHECK(!HasValidSelection(a));
    // --- P2. Allow one finite logit while the selected index remains invalid by score
    values[0].logit = 1.0f;
    TEST_CHECK(HasSelectableCandidate(a));
    TEST_CHECK(!HasValidSelection(a));
    // --- P3. Select the finite candidate, then reject its NaN probability
    a.selected = 0;
    TEST_CHECK(HasValidSelection(a));
    values[0].p = nan;
    TEST_CHECK(!HasValidSelection(a));
    return 0;
}
