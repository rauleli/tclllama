/**
 * ========================================================================
 * @file control_vector.cpp
 * @brief Compare native logits with, without, and after removing a control vector.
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
 *     llama.cpp, its CPU backend and the C++ standard library.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Files:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Reads one inference-capable GGUF supplied as argv[1].
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Configuration:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     CPU only, context length 512, batch and microbatch size 16, two threads per mode.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Build build/local/control-vector-test with Makefile.local, then run
 *     build/local/control-vector-test model.gguf. Exit status reports the failing phase.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Initialize the backend, load one model and run two contexts in the same process.
 *     Scoped owners release both contexts, the model and backend on every return path.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Run as a standalone probe. Requires a compatible model with usable weights,
 *     at least two layers and valid token ID 1. It measures changes in logits,
 *     with no Tcl invocation or assessment of generation quality.
 *
 * ========================================================================
 */
#include "llama.h"
#include "test_check.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <memory>

/**
 * @brief Own backend initialization for the lifetime of main.
 * @par Ownership
 * The instance owns one process backend initialization and releases it on destruction.
 * @par Side effects
 * The constructor initializes backend state; the destructor releases it.
 */
class BackendGuard {
public:
    /**
     * @brief Initialize the native backend.
     */
    BackendGuard() { llama_backend_init(); }

    /**
     * @brief Release the native backend.
     */
    ~BackendGuard() { llama_backend_free(); }

    /**
     * @brief Prevent duplicate ownership of one backend initialization.
     */
    BackendGuard(const BackendGuard &) = delete;

    /**
     * @brief Prevent duplicate ownership of one backend initialization.
     */
    BackendGuard &operator=(const BackendGuard &) = delete;
};

// ---------- Directed scenarios ----------

/**
 * @brief Compare native logits with, without, and after removing a control vector.
 * @param[in] argc Argument count, including the executable name.
 * @param[in] argv Borrowed arguments. argv[1] is the GGUF path when argc is two.
 * @retval 0 Removing the vector restores logits to an L1 distance below 0.001.
 * @retval 2 Expected one model argument.
 * @retval 3 Model load failed.
 * @retval 4 At least one context could not be created.
 * @retval 5 Vector application or initial decode failed.
 * @retval 6 The initial L1 distance is zero or non-finite.
 * @retval 7 Vector removal or the comparison decode failed.
 * @retval 8 Restored L1 distance is not below 0.001, including a NaN comparison.
 * @retval 9 The model has no positive vector dimension or fewer than two layers.
 * @note Allocation and engine exceptions are not translated into exit codes.
 * @par Ownership
 * Scoped owners release the process backend, model and contexts on every return path.
 * The contexts depend on the model.
 * The input vector owns its elements, which the engine copies into backend storage.
 * The batch borrows the stack token. Logits and vocabulary are borrowed from the
 * corresponding context and model. Context a is left untouched while b is decoded
 * again and its logits pointer is reacquired.
 * @par Side effects
 * Reads the GGUF, initializes native backend state and prints the two L1 distances
 * when both comparisons run. Disabling the adapter leaves its native allocation
 * available for reuse until the owning context is freed.
 * @par Concurrency
 * The probe performs API calls in sequence. Engine workers may run within a decode.
 *
 * @par Processing flow
 * P1. Check the argument and load the CPU model.
 * P2. Create equivalent contexts and apply the vector to context b.
 * P3. Decode token 1 in both contexts and measure the L1 change.
 * P4. Clear context b, remove the vector and measure restored logits.
 * P5. Print both distances, release resources and evaluate restoration.
 */
int main(int argc, char **argv) {
    // --- P1. Check the argument and load the CPU model
    if (!test_check(argc == 2, "argc == 2", __LINE__))
        return 2;
    BackendGuard backend;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!test_check(m != nullptr, "model load succeeded", __LINE__))
        return 3;
    // --- P2. Create equivalent contexts and apply the vector to context b
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    std::unique_ptr<llama_context, decltype(&llama_free)> a(
        llama_init_from_model(m.get(), cp), llama_free);
    std::unique_ptr<llama_context, decltype(&llama_free)> b(
        llama_init_from_model(m.get(), cp), llama_free);
    if (!test_check(a && b, "both contexts were created", __LINE__))
        return 4;
    int dim = llama_model_n_embd(m.get()), layers = llama_model_n_layer(m.get());
    if (!test_check(dim > 0 && layers > 1, "model dimensions support a control vector", __LINE__))
        return 9;
    std::vector<float> vector((size_t)dim * (layers - 1), 0.0f);
    vector[0] = 1.0f;
    int rc = llama_set_adapter_cvec(b.get(), vector.data(), vector.size(), dim, 1, 1);
    // --- P3. Decode token 1 in both contexts and measure the L1 change
    llama_token token = 1;
    auto batch = llama_batch_get_one(&token, 1);
    if (!test_check(rc == 0, "control vector was applied", __LINE__) ||
        !test_check(llama_decode(a.get(), batch) == 0, "context a decoded", __LINE__) ||
        !test_check(llama_decode(b.get(), batch) == 0, "context b decoded", __LINE__))
        return 5;
    const float *x = llama_get_logits_ith(a.get(), -1);
    const float *y = llama_get_logits_ith(b.get(), -1);
    if (!test_check(x != nullptr && y != nullptr, "decoded logits are available", __LINE__))
        return 5;
    double difference = 0;
    int n = llama_vocab_n_tokens(llama_model_get_vocab(m.get()));
    if (!test_check(n > 0, "model vocabulary is nonempty", __LINE__))
        return 5;
    for (int i = 0; i < n; ++i)
        difference += std::fabs((double)x[i] - y[i]);
    if (!test_check(std::isfinite(difference) && difference != 0,
            "control vector changed finite logits", __LINE__))
        return 6;
    // --- P4. Clear context b, remove the vector and measure restored logits
    llama_memory_clear(llama_get_memory(b.get()), true);
    if (!test_check(llama_set_adapter_cvec(b.get(), NULL, 0, dim, 1, 1) == 0,
            "control vector removal succeeded", __LINE__) ||
        !test_check(llama_decode(b.get(), batch) == 0, "restoration decode succeeded", __LINE__))
        return 7;
    y = llama_get_logits_ith(b.get(), -1);
    double restored = 0;
    for (int i = 0; i < n; ++i)
        restored += std::fabs((double)x[i] - y[i]);
    // --- P5. Print both distances, release resources and evaluate restoration
    std::printf("nonzero vector logits L1=%g; removed vector L1=%g\n", difference, restored);
    return test_check(restored < 0.001, "restored logits are within tolerance", __LINE__) ? 0 : 8;
}
