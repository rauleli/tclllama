/**
 * ========================================================================
 * @file token_logprobs.h
 * @brief Compute bounded observations of read-only vocabulary logits.
 * Project: Tcl-Llama
 * Module: Sampling
 * License: MIT (repository LICENSE).
 * Public API: Translation-unit local numerical helpers.
 * Dependencies: C++11 and finite IEEE floating-point arithmetic.
 * Lifecycle: Input scores are borrowed for a call. Results contain values only.
 * Restrictions: Negative infinity denotes a masked ID.
 * ========================================================================
 */
#ifndef TCLLLAMA_TOKEN_LOGPROBS_H
#define TCLLLAMA_TOKEN_LOGPROBS_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

constexpr int max_top_logprobs = 20;
constexpr int max_logprob_tokens = 4096;
constexpr int max_logprob_vocab = 1024 * 1024;

/** @brief Identify one token and its natural log probability. */
struct TokenLogprob {
    int id;
    double logprob;
};

/**
 * @brief Validate scores and find the finite softmax origin.
 * @param[in] logits Borrowed readable array, or null if unavailable.
 * @param[in] count Number of vocabulary IDs in the array.
 * @param[out] maximum Highest score, set to negative infinity before scanning.
 * @return True for at least one finite score and no NaN or positive infinity.
 * Negative infinity masks an entry. Empty input is invalid.
 */
static bool logprob_maximum(const float *logits, int count, float &maximum) {
    maximum = -std::numeric_limits<float>::infinity();
    if (!logits || count <= 0 || count > max_logprob_vocab) {
        return false;
    }
    for (int id = 0; id < count; ++id) {
        const float score = logits[id];
        if (std::isnan(score) || score == std::numeric_limits<float>::infinity()) {
            return false;
        }
        maximum = std::max(maximum, score);
    }
    return std::isfinite(maximum);
}

/**
 * @brief Compute a selected logprob and up to N most likely finite candidates.
 * @param[in] logits Borrowed vocabulary-order scores, readable for count entries.
 * @param[in] count Number of vocabulary IDs.
 * @param[in] chosen Selected ID, which must have a finite score.
 * @param[in] top Number of top entries, zero through max_top_logprobs.
 * @param[out] selected Owned scalar result, assigned on success.
 * @param[out] alternatives Replaced with value copies in descending score order.
 * @return False for invalid bounds, scores or selection. Outputs stay unchanged.
 * @throws std::exception Allocation of bounded ranking storage failed.
 * Ties sort by ascending ID. The top list can include the chosen ID. The
 * normalizer uses every finite candidate, and the mask never contributes.
 *
 * @par Processing flow
 * - P1. Validate all scores and find their maximum.
 * - P2. Accumulate shifted weights and retain a bounded heap of candidate IDs.
 * - P3. Copy the selected and ranked log probabilities.
 */
static bool rank_token_logprobs(const float *logits, int count, int chosen, int top,
    TokenLogprob &selected, std::vector<TokenLogprob> &alternatives) {
    // --- P1. Find the log-sum-exp origin and validate the chosen ID
    float maximum;
    if (chosen < 0 || chosen >= count || top < 0 || top > max_top_logprobs ||
        !logprob_maximum(logits, count, maximum) || !std::isfinite(logits[chosen])) {
        return false;
    }

    // --- P2. Normalize against the full support and rank with bounded storage
    // The ordering puts the lowest-ranked retained ID at the heap root.
    const auto better = [logits](int left, int right) {
        return logits[left] > logits[right] || (logits[left] == logits[right] && left < right);
    };
    std::vector<int> best;
    best.reserve(static_cast<size_t>(top));
    double sum = 0.0;
    for (int id = 0; id < count; ++id) {
        if (!std::isfinite(logits[id])) {
            continue;
        }
        sum += std::exp(static_cast<double>(logits[id]) - maximum);
        if (static_cast<int>(best.size()) < top) {
            best.push_back(id);
            std::push_heap(best.begin(), best.end(), better);
        } else if (top && better(id, best.front())) {
            std::pop_heap(best.begin(), best.end(), better);
            best.back() = id;
            std::push_heap(best.begin(), best.end(), better);
        }
    }

    // --- P3. Copy numeric results after ordering the retained IDs
    std::sort_heap(best.begin(), best.end(), better);
    const double log_sum = std::log(sum);
    std::vector<TokenLogprob> ranked;
    ranked.reserve(best.size());
    for (const int id : best) {
        ranked.push_back({id, (static_cast<double>(logits[id]) - maximum) - log_sum});
    }
    selected = {chosen, (static_cast<double>(logits[chosen]) - maximum) - log_sum};
    alternatives.swap(ranked);
    return true;
}

#endif
