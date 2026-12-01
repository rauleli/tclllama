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
 *     Synthetic candidates only. Run with assertions enabled. No Tcl interpreter
 *     or GGUF fixture is used.
 *
 * ========================================================================
 */
#include "llama.h"
#include "../generic/sampling_guard.h"

#include <cassert>
#include <cmath>
#include <limits>

// ---------- Directed scenarios ----------

/**
 * @brief Check native logit bias and all-candidate suppression.
 * @retval 0 Both bias and candidate guard checks passed with assertions enabled.
 * @note A failed assertion aborts the process. Native exceptions are uncaught.
 * @par Ownership
 * Descriptors borrow stack arrays. The test frees each sampler on the success
 * path. The engine copies each bias table during sampler construction.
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
    llama_sampler *bias = llama_sampler_init_logit_bias(3, 3, adjustments);
    assert(bias != nullptr);

    llama_sampler_apply(bias, &candidates);
    assert(values[0].logit == 3.5f);
    assert(values[1].logit == 0.75f);
    assert(std::isinf(values[2].logit) && values[2].logit < 0.0f);
    assert(HasSelectableCandidate(candidates));

    // --- P2. Release the first sampler and apply complete suppression
    llama_sampler_free(bias);
    llama_logit_bias suppress_all[] = {{0, -std::numeric_limits<float>::infinity()},
        {1, -std::numeric_limits<float>::infinity()},
        {2, -std::numeric_limits<float>::infinity()}};
    bias = llama_sampler_init_logit_bias(3, 3, suppress_all);
    assert(bias != nullptr);
    candidates.selected = -1;
    llama_sampler_apply(bias, &candidates);
    assert(!HasSelectableCandidate(candidates));
    llama_sampler_free(bias);
    return 0;
}
