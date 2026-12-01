/**
 * ========================================================================
 * @file similarity_dispatch.c
 * @brief Choose a cosine implementation using the available CPU and OS state.
 * Project: Tcl-Llama
 * Module: RAG runtime dispatch
 * Public API: similarity.h declares similarity_cosine_f32le and similarity_dot_f32le.
 * Dependencies: Scalar kernel; optional linked SSE2, AVX and AVX2 kernels; GCC or Clang x86-64
 *     CPU queries.
 * Configuration: TCLEMBEDDING_HAVE_SSE2, TCLEMBEDDING_HAVE_AVX and TCLEMBEDDING_HAVE_AVX2
 *     announce separately linked cosine symbols.
 * Usage: Compile this file for the x86-64 ABI baseline and link it with the selected kernels.
 * Lifecycle: Check features at each cosine call. Dispatch retains no mutable state.
 * Restrictions: Keep this object free of advanced ISA code generation. Optional lanes are
 *     enabled only in supported builds.
 * References: similarity.h, similarity_baseline.h and similarity_avx.c.
 * ========================================================================
 */

#include "similarity.h"


/* ========================================================================
 * Module: CPU and OS dispatch
 * Description: Dispatch to the best eligible linked cosine kernel.
 * Public API: The dot and cosine calls in similarity.h.
 * Internal groups: Capability predicates and variant entry points.
 * State: None.
 * Dependencies: CPUID, guarded XGETBV and linked kernel entry points.
 * Lifecycle: Synchronous selection per cosine call. Dot product always calls the scalar object.
 * Restrictions: A variant is eligible only when compiled in and supported on the live CPU and
 *     OS.
 * ========================================================================
 */

#if (defined(TCLEMBEDDING_HAVE_SSE2) || defined(TCLEMBEDDING_HAVE_AVX) ||                          \
     defined(TCLEMBEDDING_HAVE_AVX2)) &&                                                           \
    defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#ifdef TCLEMBEDDING_HAVE_SSE2
/**
 * @brief Check SSE2 eligibility under the x86-64 ABI.
 * @retval 1 CPUID leaf 1 is available and its SSE2 bit is set.
 * @retval 0 The feature or leaf is unavailable.
 * @pre The build assumes the x86-64 ABI preserves XMM state.
 */
static int similarity_runtime_sse2(void) {
    unsigned int a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (d & bit_SSE2) != 0;
}
#endif
#if defined(TCLEMBEDDING_HAVE_AVX) || defined(TCLEMBEDDING_HAVE_AVX2)
/**
 * @brief Verify AVX instructions and OS preservation of XMM and YMM state.
 * @retval 1 CPUID advertises AVX, XSAVE and OSXSAVE, and XCR0 enables both XMM and YMM.
 * @retval 0 Any required leaf, flag or state bit is missing.
 * @par Processing flow
 * P1. Query leaf 1 and require all three flags before executing XGETBV.
 * P2. Read XCR0 and test the XMM and YMM bits.
 */
static int similarity_runtime_avx(void) {
    unsigned int a, b, c, d, lo, hi;
    // --- P1. Require the AVX, XSAVE and OSXSAVE flags
    if (!__get_cpuid(1, &a, &b, &c, &d) ||
        (c & (bit_AVX | bit_XSAVE | bit_OSXSAVE)) != (bit_AVX | bit_XSAVE | bit_OSXSAVE))
        return 0;
    // --- P2. Query XCR0 only after the prerequisite check
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    (void)hi;
    return (lo & 6u) == 6u;
}
#endif
#ifdef TCLEMBEDDING_HAVE_AVX2
/**
 * @brief Check the AVX2 feature after verifying the AVX CPU and OS prerequisites.
 * @retval 1 The AVX predicate succeeds and CPUID leaf 7 subleaf 0 advertises AVX2.
 * @retval 0 AVX state or the AVX2 feature is unavailable.
 */
static int similarity_runtime_avx2(void) {
    unsigned int a, b, c, d;
    return similarity_runtime_avx() && __get_cpuid_count(7, 0, &a, &b, &c, &d) &&
           (b & bit_AVX2) != 0;
}
#endif
#endif
/* Contract: similarity.h, similarity_cosine_f32le (scalar build of similarity.c). */
int similarity_scalar_cosine(
    const unsigned char *, const unsigned char *, size_t, size_t, double *);

/* Contract: similarity.h, similarity_dot_f32le (scalar build of similarity.c). */
int similarity_scalar_dot(const unsigned char *, const unsigned char *, size_t, size_t, double *);
#ifdef TCLEMBEDDING_HAVE_SSE2
/* Contract: similarity.h, similarity_cosine_f32le (SSE2 build of similarity.c). */
int similarity_sse2_cosine(const unsigned char *, const unsigned char *, size_t, size_t, double *);
#endif
#ifdef TCLEMBEDDING_HAVE_AVX
/* Contract: similarity_avx.c, KERNEL_NAME in the AVX build. */
int similarity_avx_cosine(const unsigned char *, const unsigned char *, size_t, size_t, double *);
#endif
#ifdef TCLEMBEDDING_HAVE_AVX2
/* Contract: similarity_avx.c, KERNEL_NAME in the AVX2 build. */
int similarity_avx2_cosine(const unsigned char *, const unsigned char *, size_t, size_t, double *);
#endif

/*
 * Function: similarity_cosine_f32le
 * Contract: similarity.h, similarity_cosine_f32le.
 * Description: Forward the original arguments to the first eligible kernel.
 * Processing flow:
 * P1. Try linked and supported cosine variants in priority order AVX2, AVX, SSE2.
 * P2. Use the scalar fallback when no linked variant qualifies.
 */
int similarity_cosine_f32le(
    const unsigned char *a, const unsigned char *b, size_t na, size_t nb, double *out) {
// --- P1. Check linked and eligible SIMD variants in priority order
#if defined(TCLEMBEDDING_HAVE_AVX2) && defined(__x86_64__) &&                                      \
    (defined(__GNUC__) || defined(__clang__))
    if (similarity_runtime_avx2())
        return similarity_avx2_cosine(a, b, na, nb, out);
#endif
#if defined(TCLEMBEDDING_HAVE_AVX) && defined(__x86_64__) &&                                       \
    (defined(__GNUC__) || defined(__clang__))
    if (similarity_runtime_avx())
        return similarity_avx_cosine(a, b, na, nb, out);
#endif
#if defined(TCLEMBEDDING_HAVE_SSE2) && defined(__x86_64__) &&                                      \
    (defined(__GNUC__) || defined(__clang__))
    if (similarity_runtime_sse2())
        return similarity_sse2_cosine(a, b, na, nb, out);
#endif
    // --- P2. Fall back to the scalar implementation
    return similarity_scalar_cosine(a, b, na, nb, out);
}

/*
 * Function: similarity_dot_f32le
 * Contract: similarity.h, similarity_dot_f32le.
 * Description: Forward directly to scalar dot product with the original output policy.
 */
int similarity_dot_f32le(
    const unsigned char *a, const unsigned char *b, size_t na, size_t nb, double *out) {
    return similarity_scalar_dot(a, b, na, nb, out);
}
