/**
 * ========================================================================
 * @file similarity_no_avx_test.c
 * @brief Verify that concurrent cosine dispatch avoids AVX-family entry points on a non-AVX
 *     host.
 * Project: Tcl-Llama
 * Module: RAG non-AVX dispatch test
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Standalone native test with no arguments.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Baseline C11, POSIX threads, libm, the dispatcher, and linker `--wrap` for AVX and AVX2.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Run similarity_no_avx_test on x86-64 lacking AVX. It reports unavailable test conditions on
 * AVX hosts and returns 2.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Workers use local vectors. The process shares one atomic call count and reads it after all
 * successful joins.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * The wrappers record and reject accidental advanced calls without entering the advanced
 * kernels.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * similarity_dispatch.c, similarity.h and LICENSE.tclembedding.
 *
 * ========================================================================
 */

#include "../src/similarity.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>


/* ========================================================================
 * Module: Non-AVX path assertions
 * Description: Count attempted advanced dispatch while checking valid and invalid calls
 *     concurrently.
 * Public API: Test executable and linker interceptors.
 * Internal groups: Intercepted kernels and thread workers.
 * State: One atomic counter starts at zero.
 * Dependencies: POSIX threads, C11 atomics and linker wrapping.
 * Lifecycle: The host check precedes thread creation. Workers finish before the count is read.
 * Restrictions: No wrapper forwards to an advanced implementation.
 * ========================================================================
 */

/**
 * @brief Sum of attempts to enter either AVX-family path.
 */
static _Atomic unsigned long advanced_calls;

/**
 * @brief Record an unexpected AVX attempt without executing the kernel.
 * @param[in] a Ignored first input buffer.
 * @param[in] b Ignored second input buffer.
 * @param[in] x Ignored first byte length.
 * @param[in] y Ignored second byte length.
 * @param[out] z Ignored result pointer, left unchanged.
 * @retval 0 The intercepted attempt is rejected.
 * @par Execution cycle
 * The linker redirects the call synchronously. Each interception atomically increments the
 * shared count.
 */
int __wrap_similarity_avx_cosine(
    const unsigned char *a, const unsigned char *b, size_t x, size_t y, double *z) {
    (void)a;
    (void)b;
    (void)x;
    (void)y;
    (void)z;
    atomic_fetch_add(&advanced_calls, 1);
    return 0;
}

/**
 * @brief Record an unexpected AVX2 attempt without executing the kernel.
 * @param[in] a Ignored first input buffer.
 * @param[in] b Ignored second input buffer.
 * @param[in] x Ignored first byte length.
 * @param[in] y Ignored second byte length.
 * @param[out] z Ignored result pointer, left unchanged.
 * @retval 0 The intercepted attempt is rejected.
 * @par Execution cycle
 * The linker redirects the call synchronously. Each interception atomically increments the
 * shared count.
 */
int __wrap_similarity_avx2_cosine(
    const unsigned char *a, const unsigned char *b, size_t x, size_t y, double *z) {
    (void)a;
    (void)b;
    (void)x;
    (void)y;
    (void)z;
    atomic_fetch_add(&advanced_calls, 1);
    return 0;
}

/**
 * @brief Check dispatch success and unchanged output upon invalid length.
 * @param[in] unused Thread argument supplied as null.
 * @return Null on success, or a non-null sentinel on mismatch.
 * @par Execution cycle
 * pthread_create runs the worker 10,000 iterations in one thread with local storage. The joiner
 * reads its result as a status.
 */
static void *worker(void *unused) {
    (void)unused;
    const unsigned char a[] = {0, 0, 128, 63, 0, 0, 0, 64};
    for (int i = 0; i < 10000; i++) {
        double result = -1;
        if (!similarity_cosine_f32le(a, a, 8, 8, &result) || fabs(result - 1.0) > 1e-12)
            return (void *)(uintptr_t)1;
        result = 17;
        if (similarity_cosine_f32le(a, a, 8, 4, &result) || result != 17)
            return (void *)(uintptr_t)1;
    }
    return NULL;
}

/**
 * @brief Require a compatible host and confirm both advanced wrappers remain unused.
 * @retval 0 Every worker passed and the advanced call count was zero.
 * @retval 1 Thread, result or interception assertion failed.
 * @retval 2 The host is outside the test's non-AVX x86-64 conditions.
 * @par Processing flow
 * P1. Detect unsupported host conditions without entering SIMD kernels.
 * P2. Start and join eight workers.
 * P3. Require no attempts to enter advanced variants and report success.
 */
int main(void) {
// --- P1. Gate the test on host capability
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx")) {
        puts("requires a non-AVX CPU");
        return 2;
    }
#else
    return 2;
#endif
    // --- P2. Start and join workers
    pthread_t threads[8];
    for (int i = 0; i < 8; i++)
        if (pthread_create(&threads[i], NULL, worker, NULL))
            return 1;
    for (int i = 0; i < 8; i++) {
        void *r;
        if (pthread_join(threads[i], &r) || r)
            return 1;
    }
    // --- P3. Check that no advanced route was called
    if (atomic_load(&advanced_calls))
        return 1;
    puts("concurrent dispatch: no AVX/AVX2 calls");
    return 0;
}
