/**
 * ========================================================================
 * @file sampling_guard.h
 * @brief Check candidate scores before accepting a sampled token.
 *
 * Project: Tcl-Llama
 * Module: Sampling
 * Public API: HasSelectableCandidate and HasValidSelection (translation-unit local).
 * Dependencies: llama.h and the C++ floating-point classification functions.
 * Lifecycle: Each check borrows the candidates for the duration of the call.
 * Restrictions: Candidate storage must remain readable and stable while inspected.
 *
 * ========================================================================
 */
#ifndef TCLLLAMA_SAMPLING_GUARD_H
#define TCLLLAMA_SAMPLING_GUARD_H

#include <cmath>

#include "llama.h"

// ---------- Candidate validation ----------

/**
 * @brief Inspect candidate logits before sampling.
 * @param[in] candidates Borrowed array with size readable entries.
 * @return True if any logit is finite. An empty array yields false.
 */
static bool HasSelectableCandidate(const llama_token_data_array &candidates) {
    for (size_t i = 0; i < candidates.size; ++i) {
        if (std::isfinite(candidates.data[i].logit)) {
            return true;
        }
    }
    return false;
}

/**
 * @brief Validate the sampler's selection before accepting its token.
 * @param[in] candidates Borrowed array and selected index.
 * @return True if the index is in range and its logit and probability are both finite.
 * @pre An in-range index addresses a readable entry in the candidate array.
 */
static bool HasValidSelection(const llama_token_data_array &candidates) {
    return candidates.selected >= 0 && (size_t)candidates.selected < candidates.size &&
           std::isfinite(candidates.data[candidates.selected].logit) &&
           std::isfinite(candidates.data[candidates.selected].p);
}
#endif
