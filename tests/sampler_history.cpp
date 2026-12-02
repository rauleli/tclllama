/**
 * ========================================================================
 * @file sampler_history.cpp
 * @brief Measure penalty history, reset, and clone isolation.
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
 *     llama.cpp static PIC archives and the C++ standard library.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Run make -f Makefile.local sampler-history-test.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Create the active, cloned, fresh and peer samplers. Scoped owners release
 *     every successfully created sampler even when setup or a runtime check fails.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Uses synthetic logits and serial calls. No Tcl interpreter or model is loaded.
 *
 * ========================================================================
 */
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <memory>

// ---------- Fixture helpers ----------

/**
 * @brief Apply the penalty sampler to token 7 and a comparison candidate.
 * @param[in,out] sampler Borrowed live penalty sampler.
 * @return The resulting logit for token 7, whose initial logit is 2.0.
 * @par Side effects
 * The engine updates stack-backed candidates in place. This helper does not accept tokens.
 */
static float score(llama_sampler *sampler) {
    llama_token_data candidates[] = {{7, 2.0f, 0.0f}, {8, 1.5f, 0.0f}};
    llama_token_data_array array = {candidates, 2, -1, false};
    llama_sampler_apply(sampler, &array);
    return candidates[0].logit;
}

/**
 * @brief Apply the penalty sampler to one synthetic token.
 * @param[in,out] sampler Borrowed live penalty sampler.
 * @param[in] token Candidate token ID for the supplied sampler.
 * @return The token's resulting logit, initially 2.0.
 * @par Side effects
 * The engine updates the stack-backed candidate. This helper does not accept tokens.
 */
static float score_token(llama_sampler *sampler, llama_token token) {
    llama_token_data candidate = {token, 2.0f, 0.0f};
    llama_token_data_array array = {&candidate, 1, -1, false};
    llama_sampler_apply(sampler, &array);
    return candidate.logit;
}

// ---------- Directed scenarios ----------

/**
 * @brief Measure penalty history, reset, and clone isolation.
 * @retval 0 All seven measured logits match their expectations within 0.001.
 * @retval 1 Active sampler creation failed or a logit comparison failed.
 * @retval 2 At least one clone or the fresh sampler could not be created.
 * @note Native exceptions are not converted to status codes. Runtime checks return nonzero.
 * @par Ownership
 * The test owns four independent samplers and releases them on every return path.
 * @par Side effects
 * Mutates the active and cloned histories and writes the measured logits to stdout.
 *
 * @par Processing flow
 * P1. Accept token 7 in the active sampler and construct the peers.
 * P2. Compare inherited history with a freshly constructed sampler.
 * P3. Accept token 8 in the clone and check isolation.
 * P4. Check reset, print the scores and release samplers.
 */
int main() {
    // --- P1. Accept token 7 in the active sampler and construct the peers
    using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
    Sampler active(llama_sampler_init_penalties(16, 8, 2.0f, 0.0f, 0.0f),
        llama_sampler_free);
    if (!active)
        return 1;
    llama_sampler_accept(active.get(), 7);
    Sampler cloned(llama_sampler_clone(active.get()), llama_sampler_free);
    Sampler fresh(llama_sampler_init_penalties(16, 8, 2.0f, 0.0f, 0.0f),
        llama_sampler_free);
    Sampler peer(cloned ? llama_sampler_clone(cloned.get()) : nullptr, llama_sampler_free);
    if (!cloned || !fresh || !peer)
        return 2;
    // --- P2. Compare inherited history with a freshly constructed sampler
    float before = score(active.get());
    float copied = score(cloned.get());
    float rebuilt = score(fresh.get());
    // --- P3. Accept token 8 in the clone and check isolation
    llama_sampler_accept(cloned.get(), 8);
    float active_after_clone_change = score_token(active.get(), 8);
    float clone_after_change = score_token(cloned.get(), 8);
    float peer_after_clone_change = score_token(peer.get(), 8);
    // --- P4. Check reset, print the scores and release samplers
    llama_sampler_reset(active.get());
    float cleared = score(active.get());
    std::printf("accepted=%.1f cloned=%.1f rebuilt=%.1f reset=%.1f clone_isolated=%.1f/%.1f/%.1f\n",
        before,
        copied,
        rebuilt,
        cleared,
        active_after_clone_change,
        clone_after_change,
        peer_after_clone_change);
    return !(std::fabs(before - 1.0f) < 0.001f && std::fabs(copied - 1.0f) < 0.001f &&
             std::fabs(rebuilt - 2.0f) < 0.001f && std::fabs(cleared - 2.0f) < 0.001f &&
             std::fabs(active_after_clone_change - 2.0f) < 0.001f &&
             std::fabs(clone_after_change - 1.0f) < 0.001f &&
             std::fabs(peer_after_clone_change - 2.0f) < 0.001f);
}
