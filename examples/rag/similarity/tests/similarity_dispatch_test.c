/**
 * ========================================================================
 * @file similarity_dispatch_test.c
 * @brief Verify runtime cosine dispatch and concurrent numerical equivalence.
 * Project: Tcl-Llama
 * Module: RAG dispatch test
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Standalone native test with no arguments.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * C11 atomics, POSIX threads, libm, separately built variants and linker `--wrap` support.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Link the guarded dispatcher with all variants and wrap the three optional cosine symbols. Run
 * similarity_dispatch_test on a compatible x86-64 baseline with SSE2.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Eight threads use private vectors and share only the atomic counters. On success main joins
 * them all and reads the counters.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * The direct SSE2 kernel requires CPU and OS support. The dispatcher must gate the advanced
 * calls. Build the driver at the baseline rather than with the highest linked profile.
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
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdatomic.h>

/* Contract: similarity.h, similarity_cosine_f32le (scalar build of similarity.c). */
int similarity_scalar_cosine(
    const unsigned char *, const unsigned char *, size_t, size_t, double *);

/* Contract: similarity.h, similarity_cosine_f32le (SSE2 build of similarity.c). */
int similarity_sse2_cosine(const unsigned char *, const unsigned char *, size_t, size_t, double *);

/* Contract: similarity_sse2_cosine via the linker's unwrapped alias. */
int __real_similarity_sse2_cosine(
    const unsigned char *, const unsigned char *, size_t, size_t, double *);

/* Contract: similarity_avx.c, KERNEL_NAME in the AVX build. */
int __real_similarity_avx_cosine(
    const unsigned char *, const unsigned char *, size_t, size_t, double *);

/* Contract: similarity_avx.c, KERNEL_NAME in the AVX2 build. */
int __real_similarity_avx2_cosine(
    const unsigned char *, const unsigned char *, size_t, size_t, double *);


/* ========================================================================
 * Module: Threaded dispatch assertions
 * Description: Count selected cosine variants while testing concurrent calls.
 * Public API: Test executable and linker wrappers.
 * Internal groups: Three variant counters and the thread worker.
 * State: The relaxed atomic counters record call counts; workers share no result buffers.
 * Dependencies: POSIX thread launch/join and linker-provided aliases.
 * Lifecycle: Counters start at zero for each process and are read after successful joins.
 * Restrictions: Variant entry is subject to the same execution prerequisites as its real
 *     kernel.
 * ========================================================================
 */

/**
 * @brief Total calls through the SSE2 wrapper from direct or dispatched sites.
 */
static _Atomic unsigned long sse2_calls;

/**
 * @brief Total calls through the AVX wrapper.
 */
static _Atomic unsigned long avx_calls;

/**
 * @brief Total calls through the AVX2 wrapper.
 */
static _Atomic unsigned long avx2_calls;

/**
 * @brief Count the wrapped SSE2 call and forward to the real kernel.
 * @param[in] a Borrowed first little-endian input byte buffer.
 * @param[in] b Borrowed second little-endian input byte buffer.
 * @param[in] na Byte length of a.
 * @param[in] nb Byte length of b.
 * @param[out] out Caller-owned double, written only on success.
 * @return The real kernel status, with the same shape and numerical contract.
 * @pre The caller has verified SSE2 compatibility.
 * @par Execution cycle
 * The linker redirects direct and dispatched calls synchronously. Adds one to the relaxed
 * atomic counter per attempt.
 */
int __wrap_similarity_sse2_cosine(
    const unsigned char *a, const unsigned char *b, size_t na, size_t nb, double *out) {
    atomic_fetch_add_explicit(&sse2_calls, 1, memory_order_relaxed);
    return __real_similarity_sse2_cosine(a, b, na, nb, out);
}

/**
 * @brief Count the wrapped AVX call and forward to the real kernel.
 * @param[in] a Borrowed first little-endian input byte buffer.
 * @param[in] b Borrowed second little-endian input byte buffer.
 * @param[in] na Byte length of a.
 * @param[in] nb Byte length of b.
 * @param[out] out Caller-owned double, written only on success.
 * @return The real kernel status, with the same shape and numerical contract.
 * @pre The dispatcher has verified AVX CPU and OS support.
 * @par Execution cycle
 * The linker redirects the call synchronously. Adds one to the relaxed atomic counter per
 * attempt.
 */
int __wrap_similarity_avx_cosine(
    const unsigned char *a, const unsigned char *b, size_t na, size_t nb, double *out) {
    atomic_fetch_add_explicit(&avx_calls, 1, memory_order_relaxed);
    return __real_similarity_avx_cosine(a, b, na, nb, out);
}

/**
 * @brief Count the wrapped AVX2 call and forward to the real kernel.
 * @param[in] a Borrowed first little-endian input byte buffer.
 * @param[in] b Borrowed second little-endian input byte buffer.
 * @param[in] na Byte length of a.
 * @param[in] nb Byte length of b.
 * @param[out] out Caller-owned double, written only on success.
 * @return The real kernel status, with the same shape and numerical contract.
 * @pre The dispatcher has verified AVX2 CPU and OS support.
 * @par Execution cycle
 * The linker redirects the call synchronously. Adds one to the relaxed atomic counter per
 * attempt.
 */
int __wrap_similarity_avx2_cosine(
    const unsigned char *a, const unsigned char *b, size_t na, size_t nb, double *out) {
    atomic_fetch_add_explicit(&avx2_calls, 1, memory_order_relaxed);
    return __real_similarity_avx2_cosine(a, b, na, nb, out);
}

/**
 * @brief Compare scalar, SSE2 and dispatched cosine and verify rejection preserves output.
 * @param[in] unused Thread argument supplied as null by main.
 * @return Null on success, or a non-null sentinel on the first discrepancy.
 * @par Execution cycle
 * pthread_create invokes one worker per thread. Each repeats 10,000 valid cases and invalid
 * dispatch checks using local vectors. The joiner reads the exit value as a status only.
 */
static void *worker(void *unused) {
    (void)unused;
    const unsigned char a[] = {0, 0, 128, 63, 0, 0, 0, 64}, b[] = {0, 0, 0, 64, 0, 0, 128, 63};
    for (int i = 0; i < 10000; i++) {
        double x = 0, y = 0, z = 0;
        if (!similarity_scalar_cosine(a, b, 8, 8, &x) || !similarity_sse2_cosine(a, b, 8, 8, &y) ||
            !similarity_cosine_f32le(a, b, 8, 8, &z) || fabs(x - y) > 1e-12 || fabs(y - z) > 1e-12)
            return (void *)(uintptr_t)1;
        z = 19;
        if (similarity_cosine_f32le(a, b, 8, 4, &z) || z != 19)
            return (void *)(uintptr_t)1;
    }
    return NULL;
}

/**
 * @brief Run eight workers and compare actual variant call counts with the expected ISA choice.
 * @retval 0 Workers and variant counts agree with the expected behavior.
 * @retval 1 Thread creation, join, numeric comparison or counter check failed.
 * @par Processing flow
 * P1. Start workers and join them, stopping the process on failure.
 * P2. Derive expected variant counts from host support.
 * P3. Read the relaxed atomic totals and report the result.
 */
int main(void) {
    // --- P1. Start and join the eight workers
    pthread_t threads[8];
    for (int i = 0; i < 8; i++)
        if (pthread_create(&threads[i], NULL, worker, NULL))
            return 1;
    for (int i = 0; i < 8; i++) {
        void *result;
        if (pthread_join(threads[i], &result) || result)
            return 1;
    }
    // --- P2. Apply host support to the aggregate counts
    unsigned long expected_sse2_calls = 80000;

    // The eight workers together call SSE2 directly 80,000 times and invoke dispatch 160,000 times.
    unsigned long expected_avx_calls = 0;
    unsigned long expected_avx2_calls = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) {
        expected_avx2_calls = 160000;
    } else if (__builtin_cpu_supports("avx")) {
        expected_avx_calls = 160000;
    } else {
        expected_sse2_calls += 160000;
    }
#else
    expected_sse2_calls += 160000;
#endif
    // --- P3. Check the counters against the chosen profile
    unsigned long actual_sse2 = atomic_load_explicit(&sse2_calls, memory_order_relaxed);
    unsigned long actual_avx = atomic_load_explicit(&avx_calls, memory_order_relaxed);
    unsigned long actual_avx2 = atomic_load_explicit(&avx2_calls, memory_order_relaxed);
    if (actual_sse2 != expected_sse2_calls || actual_avx != expected_avx_calls ||
        actual_avx2 != expected_avx2_calls) {
        fprintf(stderr,
            "dispatch counts: SSE2 %lu/%lu, AVX %lu/%lu, AVX2 %lu/%lu\n",
            actual_sse2,
            expected_sse2_calls,
            actual_avx,
            expected_avx_calls,
            actual_avx2,
            expected_avx2_calls);
        return 1;
    }
    puts("scalar, SSE2, selected SIMD path and concurrent dispatch passed");
    return 0;
}
