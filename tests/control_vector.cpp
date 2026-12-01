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
 *     The normal path frees both contexts, the model, then the backend. Early returns
 *     after acquisition bypass some or all native teardown.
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
#include <vector>
#include <cmath>
#include <cstdio>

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
 * @note Allocation and engine exceptions are not translated into exit codes.
 * @par Ownership
 * The process owns the model and contexts. The contexts depend on the model.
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
    if (argc != 2)
        return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m)
        return 3;
    // --- P2. Create equivalent contexts and apply the vector to context b
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    llama_context *a = llama_init_from_model(m, cp), *b = llama_init_from_model(m, cp);
    if (!a || !b)
        return 4;
    int dim = llama_model_n_embd(m), layers = llama_model_n_layer(m);
    std::vector<float> vector((size_t)dim * (layers - 1), 0.0f);
    vector[0] = 1.0f;
    int rc = llama_set_adapter_cvec(b, vector.data(), vector.size(), dim, 1, 1);
    // --- P3. Decode token 1 in both contexts and measure the L1 change
    llama_token token = 1;
    auto batch = llama_batch_get_one(&token, 1);
    if (rc || llama_decode(a, batch) || llama_decode(b, batch))
        return 5;
    const float *x = llama_get_logits_ith(a, -1), *y = llama_get_logits_ith(b, -1);
    double difference = 0;
    int n = llama_vocab_n_tokens(llama_model_get_vocab(m));
    for (int i = 0; i < n; ++i)
        difference += std::fabs((double)x[i] - y[i]);
    if (!std::isfinite(difference) || difference == 0)
        return 6;
    // --- P4. Clear context b, remove the vector and measure restored logits
    llama_memory_clear(llama_get_memory(b), true);
    if (llama_set_adapter_cvec(b, NULL, 0, dim, 1, 1) || llama_decode(b, batch))
        return 7;
    y = llama_get_logits_ith(b, -1);
    double restored = 0;
    for (int i = 0; i < n; ++i)
        restored += std::fabs((double)x[i] - y[i]);
    // --- P5. Print both distances, release resources and evaluate restoration
    std::printf("nonzero vector logits L1=%g; removed vector L1=%g\n", difference, restored);
    llama_free(a);
    llama_free(b);
    llama_model_free(m);
    llama_backend_free();
    return restored < 0.001 ? 0 : 8;
}
