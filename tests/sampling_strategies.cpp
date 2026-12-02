/**
 * ========================================================================
 * @file sampling_strategies.cpp
 * @brief Characterize filters and terminal samplers with synthetic logits.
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
 *     Pinned llama.cpp, its static PIC archives and the C++ standard library.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Run make -f Makefile.local sampling-strategies-test.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Each scenario owns its samplers and clones and frees them on completion.
 *     Stack arrays are rebuilt when advancing Adaptive-P with new candidates.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Checks remain active with NDEBUG. Expectations use the pinned engine and fixed seeds.
 *     Runs scenarios serially without Tcl or a model.
 *
 * ========================================================================
 */
#include "llama.h"
#include "test_check.h"

#include <cmath>

// ---------- Fixture helpers ----------

/**
 * @brief Look for a token ID in the current candidate range.
 * @param[in] candidates Borrowed array after any in-place filtering.
 * @param[in] token Token ID to look up.
 * @return True if the ID is present within the current size.
 * @pre The current data pointer addresses size readable entries.
 */
static bool HasToken(const llama_token_data_array &candidates, llama_token token) {
    for (size_t i = 0; i < candidates.size; ++i) {
        if (candidates.data[i].id == token)
            return true;
    }
    return false;
}

// ---------- Directed scenarios ----------

/**
 * @brief Characterize filters and terminal samplers with synthetic logits.
 * @retval 0 All sampler runtime checks passed.
 * @note A failed runtime check exits nonzero. Native exceptions are uncaught.
 * @par Ownership
 * Candidate descriptors borrow mutable stack arrays. Clone handles are separately
 * owned. Release each sampler with llama_sampler_free on the successful path.
 * @par Side effects
 * Apply operations can update logits, candidate ranges and selections in place.
 * Accept and reset mutate the relevant sampler's own state.
 * @par Fixture expectations
 * The temperature comparison allows 1e-6 per logit. The pinned Adaptive-P
 * clone copies EMA and pending fields and initializes its RNG from the seed.
 * The probe advances the original five times, then requires a selection
 * difference within 16 comparisons. XTC compares the original and clone's
 * surviving token IDs. DRY checks a penalty after accepting 1, 2, 1.
 * Clone or reset calls without a follow-up check exercise lifecycle only.
 *
 * @par Processing flow
 * P1. Check sigma zero preserves size and positive sigma filters finite logits.
 * P2. Compare static and extended temperature with zero dynamic range.
 * P3. Clone both samplers and check Adaptive-P selects an in-range candidate.
 * P4. Require the advanced Adaptive-P sampler and its reseeded clone to diverge.
 * P5. Check typical filtering reduces the set and retains token 0.
 * P6. Compare XTC filtering with its clone, then exercise reset.
 * P7. Check DRY penalizes the repeating candidate, then clone and reset.
 */
int main() {
    // --- P1. Check sigma zero preserves size and positive sigma filters finite logits
    {
        llama_token_data values[] = {
            {0, 4.0f, 0.0f}, {1, 3.0f, 0.0f}, {2, 2.0f, 0.0f}, {3, 0.0f, 0.0f}};
        llama_token_data_array candidates = {values, 4, -1, false};
        llama_sampler *disabled = llama_sampler_init_top_n_sigma(0.0f);
        TEST_CHECK(disabled != nullptr);
        llama_sampler_apply(disabled, &candidates);
        TEST_CHECK(candidates.size == 4);
        llama_sampler_free(disabled);

        llama_sampler *sigma = llama_sampler_init_top_n_sigma(0.5f);
        TEST_CHECK(sigma != nullptr);
        llama_sampler *sigma_clone = llama_sampler_clone(sigma);
        TEST_CHECK(sigma_clone != nullptr);
        llama_sampler_apply(sigma, &candidates);
        size_t finite_logits = 0;
        for (size_t i = 0; i < candidates.size; ++i) {
            if (std::isfinite(candidates.data[i].logit))
                ++finite_logits;
        }
        TEST_CHECK(finite_logits > 0 && finite_logits < 4);
        llama_sampler_free(sigma_clone);
        llama_sampler_free(sigma);
    }

    // --- P2. Compare static and extended temperature with zero dynamic range
    {
        llama_token_data legacy_values[] = {{0, 3.0f, 0.0f}, {1, 1.0f, 0.0f}};
        llama_token_data extended_values[] = {{0, 3.0f, 0.0f}, {1, 1.0f, 0.0f}};
        llama_token_data_array legacy = {legacy_values, 2, -1, false};
        llama_token_data_array extended = {extended_values, 2, -1, false};
        llama_sampler *standard = llama_sampler_init_temp(0.7f);
        llama_sampler *dynamic_disabled = llama_sampler_init_temp_ext(0.7f, 0.0f, 1.0f);
        TEST_CHECK(standard != nullptr && dynamic_disabled != nullptr);
        llama_sampler_apply(standard, &legacy);
        llama_sampler_apply(dynamic_disabled, &extended);
        TEST_CHECK(std::fabs(legacy_values[0].logit - extended_values[0].logit) < 1e-6f);
        TEST_CHECK(std::fabs(legacy_values[1].logit - extended_values[1].logit) < 1e-6f);
        llama_sampler_free(dynamic_disabled);
        llama_sampler_free(standard);
    }

    // --- P3. Clone both samplers and check Adaptive-P selects an in-range candidate
    {
        llama_token_data values[] = {{0, 4.0f, 0.0f}, {1, 3.0f, 0.0f}, {2, 2.0f, 0.0f}};
        llama_token_data_array candidates = {values, 3, -1, false};
        llama_sampler *temperature = llama_sampler_init_temp_ext(0.8f, 0.2f, 1.0f);
        llama_sampler *adaptive = llama_sampler_init_adaptive_p(0.3f, 0.9f, 17);
        TEST_CHECK(temperature != nullptr && adaptive != nullptr);
        llama_sampler *temperature_clone = llama_sampler_clone(temperature);
        llama_sampler *adaptive_clone = llama_sampler_clone(adaptive);
        TEST_CHECK(temperature_clone != nullptr && adaptive_clone != nullptr);
        llama_sampler_apply(temperature, &candidates);
        llama_sampler_apply(adaptive, &candidates);
        TEST_CHECK(candidates.selected >= 0 && candidates.selected < (int)candidates.size);
        llama_sampler_accept(adaptive, candidates.data[candidates.selected].id);
        llama_sampler_free(adaptive_clone);
        llama_sampler_free(temperature_clone);
        llama_sampler_free(adaptive);
        llama_sampler_free(temperature);
    }

    // --- P4. Require the advanced Adaptive-P sampler and its reseeded clone to diverge
    {
        llama_sampler *adaptive = llama_sampler_init_adaptive_p(0.3f, 0.9f, 29);
        TEST_CHECK(adaptive != nullptr);
        for (int i = 0; i < 5; ++i) {
            llama_token_data values[] = {
                {0, 4.0f, 0.0f}, {1, 3.0f, 0.0f}, {2, 2.0f, 0.0f}, {3, 1.0f, 0.0f}};
            llama_token_data_array candidates = {values, 4, -1, false};
            llama_sampler_apply(adaptive, &candidates);
            TEST_CHECK(candidates.selected >= 0 && candidates.selected < 4);
            llama_sampler_accept(adaptive, candidates.data[candidates.selected].id);
        }
        llama_sampler *clone = llama_sampler_clone(adaptive);
        TEST_CHECK(clone != nullptr);
        bool diverged = false;
        for (int i = 0; i < 16 && !diverged; ++i) {
            llama_token_data left[] = {
                {0, 4.0f, 0.0f}, {1, 3.0f, 0.0f}, {2, 2.0f, 0.0f}, {3, 1.0f, 0.0f}};
            llama_token_data right[] = {
                {0, 4.0f, 0.0f}, {1, 3.0f, 0.0f}, {2, 2.0f, 0.0f}, {3, 1.0f, 0.0f}};
            llama_token_data_array a = {left, 4, -1, false};
            llama_token_data_array b = {right, 4, -1, false};
            llama_sampler_apply(adaptive, &a);
            llama_sampler_apply(clone, &b);
            TEST_CHECK(a.selected >= 0 && a.selected < 4);
            TEST_CHECK(b.selected >= 0 && b.selected < 4);
            diverged = left[a.selected].id != right[b.selected].id;
            llama_sampler_accept(adaptive, left[a.selected].id);
            llama_sampler_accept(clone, right[b.selected].id);
        }
        TEST_CHECK(diverged);
        llama_sampler_free(clone);
        llama_sampler_free(adaptive);
    }

    // --- P5. Check typical filtering reduces the set and retains token 0
    {
        llama_token_data values[] = {
            {0, 3.0f, 0.0f}, {1, 2.9f, 0.0f}, {2, 0.0f, 0.0f}, {3, -4.0f, 0.0f}};
        llama_token_data_array candidates = {values, 4, -1, false};
        llama_sampler *typical = llama_sampler_init_typical(0.5f, 1);
        TEST_CHECK(typical != nullptr);
        llama_sampler_apply(typical, &candidates);
        TEST_CHECK(candidates.size > 0 && candidates.size < 4);
        TEST_CHECK(HasToken(candidates, 0));
        llama_sampler_free(typical);
    }

    // --- P6. Compare XTC filtering with its clone, then exercise reset
    {
        llama_token_data values_a[] = {{0, 3.0f, 0.0f}, {1, 2.9f, 0.0f}, {2, 0.0f, 0.0f}};
        llama_token_data values_b[] = {{0, 3.0f, 0.0f}, {1, 2.9f, 0.0f}, {2, 0.0f, 0.0f}};
        llama_token_data_array a = {values_a, 3, -1, false};
        llama_token_data_array b = {values_b, 3, -1, false};
        llama_sampler *xtc = llama_sampler_init_xtc(1.0f, 0.4f, 1, 42);
        TEST_CHECK(xtc != nullptr);
        llama_sampler *clone = llama_sampler_clone(xtc);
        TEST_CHECK(xtc != nullptr && clone != nullptr);
        llama_sampler_apply(xtc, &a);
        llama_sampler_apply(clone, &b);
        TEST_CHECK(a.size == 2 && b.size == 2);
        TEST_CHECK(!HasToken(a, 0) && !HasToken(b, 0));
        TEST_CHECK(a.data[0].id == b.data[0].id && a.data[1].id == b.data[1].id);
        llama_sampler_reset(xtc);
        llama_sampler_reset(clone);
        llama_sampler_free(xtc);
        llama_sampler_free(clone);
    }

    // --- P7. Check DRY penalizes the repeating candidate, then clone and reset
    {
        llama_token_data values[] = {{1, 10.0f, 0.0f}, {2, 10.0f, 0.0f}, {3, 10.0f, 0.0f}};
        llama_token_data_array candidates = {values, 3, -1, false};
        llama_sampler *dry = llama_sampler_init_dry(nullptr, 1.0f, 1.75f, 1, 16, nullptr, 0);
        TEST_CHECK(dry != nullptr);
        llama_sampler_accept(dry, 1);
        llama_sampler_accept(dry, 2);
        llama_sampler_accept(dry, 1);
        llama_sampler_apply(dry, &candidates);
        TEST_CHECK(values[1].logit < 10.0f);
        TEST_CHECK(values[2].logit == 10.0f);
        llama_sampler *clone = llama_sampler_clone(dry);
        TEST_CHECK(clone != nullptr);
        llama_sampler_reset(dry);
        llama_sampler_reset(clone);
        llama_sampler_free(dry);
        llama_sampler_free(clone);
    }

    return 0;
}
