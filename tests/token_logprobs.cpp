/**
 * ========================================================================
 * @file token_logprobs.cpp
 * @brief Compare preselection logprob ranking with independent small distributions.
 * Project: Tcl-Llama
 * Module: Binding regression tests
 * License: MIT (repository LICENSE).
 * Public API: Standalone executable with exit status zero on success.
 * Dependencies: C++11 standard library and the binding numerical helper.
 * Lifecycle: Runs deterministic checks with stack fixtures only.
 * Restrictions: This executable does not load a model or call a sampler.
 * ========================================================================
 */

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "../generic/token_logprobs.h"
#include "test_check.h"

/**
 * @brief Check closed-form distributions, ranking and invalid-input behavior.
 * @retval 0 Every case passed.
 * @retval 1 A value or ordering disagreed with the independent oracle.
 */
int main() {
    const float mask = -std::numeric_limits<float>::infinity();
    TokenLogprob selected{};
    std::vector<TokenLogprob> top;

    // Analytic weights for a 3:1:1 distribution with one masked entry.
    const float weighted[] = {0.0f, mask, static_cast<float>(std::log(3.0)), 0.0f};
    TEST_CHECK(rank_token_logprobs(weighted, 4, 3, 20, selected, top));
    TEST_CHECK(selected.id == 3 && std::fabs(selected.logprob - std::log(0.2)) < 1e-7);
    TEST_CHECK(top.size() == 3 && top[0].id == 2 && top[1].id == 0 && top[2].id == 3);
    TEST_CHECK(std::fabs(std::exp(top[0].logprob) - 0.6) < 1e-7);
    TEST_CHECK(std::fabs(std::exp(top[0].logprob) + std::exp(top[1].logprob) +
        std::exp(top[2].logprob) - 1.0) < 1e-14);

    // Extreme offsets must not erase a uniform distribution or overflow subtraction.
    const float extreme[] = {FLT_MAX, -FLT_MAX, FLT_MAX, mask, -1.0f};
    TEST_CHECK(rank_token_logprobs(extreme, 5, 1, 4, selected, top));
    TEST_CHECK(std::isfinite(selected.logprob));
    TEST_CHECK(std::exp(selected.logprob) == 0.0);
    TEST_CHECK(top[0].id == 0 && top[1].id == 2 && top[2].id == 4 && top[3].id == 1);
    TEST_CHECK(top[0].logprob == -std::log(2.0) && top[0].logprob == top[1].logprob);
    TEST_CHECK(rank_token_logprobs(extreme, 5, 2, 0, selected, top));
    TEST_CHECK(top.empty() && selected.logprob == -std::log(2.0));

    const float single[] = {mask, -10000.0f, mask};
    TEST_CHECK(rank_token_logprobs(single, 3, 1, 1, selected, top));
    TEST_CHECK(top.size() == 1 && top[0].id == 1 && selected.logprob == 0.0);
    const float masked[] = {mask, mask};
    const float invalid_nan[] = {std::numeric_limits<float>::quiet_NaN(), 0.0f};
    const float invalid_inf[] = {0.0f, std::numeric_limits<float>::infinity()};
    TEST_CHECK(!rank_token_logprobs(masked, 2, 0, 1, selected, top));
    TEST_CHECK(!rank_token_logprobs(invalid_nan, 2, 1, 1, selected, top));
    TEST_CHECK(!rank_token_logprobs(invalid_inf, 2, 0, 1, selected, top));
    TEST_CHECK(!rank_token_logprobs(nullptr, 0, 0, 1, selected, top));
    TEST_CHECK(!rank_token_logprobs(single, 3, 2, 0, selected, top));
    TEST_CHECK(!rank_token_logprobs(single, 3, -1, 0, selected, top));
    TEST_CHECK(!rank_token_logprobs(single, 3, 1, -1, selected, top));
    TEST_CHECK(!rank_token_logprobs(single, 3, 1, 21, selected, top));
    TEST_CHECK(top.size() == 1 && top[0].id == 1 && selected.logprob == 0.0);
    std::puts("token_logprobs: analytic oracle, masks, ties, extremes and bounds passed");
    return 0;
}
