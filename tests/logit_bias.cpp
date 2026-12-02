/**
 * ========================================================================
 * @file logit_bias.cpp
 * @brief Check native logit bias and all-candidate suppression.
 * Project: Tcl-Llama
 * Module: Native binding tests
 * License: MIT (see LICENSE).
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Standalone test executable.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     llama.cpp and the binding helper in ../generic/sampling_guard.h.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Run make -f Makefile.local logit-bias-test.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Each scenario creates and frees its sampler. The stack candidate array
 *     persists across both scenarios and the second reuses the modified logits.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Synthetic candidates only. Run with runtime checks enabled. No Tcl interpreter
 *     or GGUF fixture is used.
 *
 * ========================================================================
 */
#include "llama.h"
#include "test_check.h"
#include "../generic/sampling_guard.h"

#include <cmath>
#include <limits>
#include <memory>

// ---------- Directed scenarios ----------

/**
 * @brief Check native logit bias and all-candidate suppression.
 * @retval 0 Both bias and candidate guard checks passed with runtime checks enabled.
 * @note A failed runtime check returns nonzero. Native exceptions are uncaught.
 * @par Ownership
 * Descriptors borrow stack arrays. A scoped owner releases each sampler on all
 * return paths. The engine copies each bias table during sampler construction.
 *
 * @par Processing flow
 * P1. Apply positive, negative and negative-infinite biases.
 * P2. Release the first sampler and apply complete suppression.
 */
int main() {
    // --- P1. Apply positive, negative and negative-infinite biases
    llama_token_data values[] = {{0, 1.0f, 0.0f}, {1, 2.0f, 0.0f}, {2, 3.0f, 0.0f}};
    llama_token_data_array candidates = {values, 3, -1, false};
    llama_logit_bias adjustments[] = {
        {0, 2.5f}, {1, -1.25f}, {2, -std::numeric_limits<float>::infinity()}};
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> bias(
        llama_sampler_init_logit_bias(3, 3, adjustments), llama_sampler_free);
    TEST_CHECK(bias != nullptr);

    llama_sampler_apply(bias.get(), &candidates);
    TEST_CHECK(values[0].logit == 3.5f);
    TEST_CHECK(values[1].logit == 0.75f);
    TEST_CHECK(std::isinf(values[2].logit) && values[2].logit < 0.0f);
    TEST_CHECK(HasSelectableCandidate(candidates));

    // --- P2. Release the first sampler and apply complete suppression
    llama_logit_bias suppress_all[] = {{0, -std::numeric_limits<float>::infinity()},
        {1, -std::numeric_limits<float>::infinity()},
        {2, -std::numeric_limits<float>::infinity()}};
    bias.reset(llama_sampler_init_logit_bias(3, 3, suppress_all));
    TEST_CHECK(bias != nullptr);
    candidates.selected = -1;
    llama_sampler_apply(bias.get(), &candidates);
    TEST_CHECK(!HasSelectableCandidate(candidates));
    return 0;
}
