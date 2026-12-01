/**
 * ========================================================================
 * @file similarity_avx.c
 * @brief Build one x86-64 AVX-family cosine kernel from a shared source.
 * Project: Tcl-Llama
 * Module: RAG AVX and AVX2 cosine
 * Public API: Internal similarity_avx_cosine or similarity_avx2_cosine, selected at compile
 *     time.
 * Dependencies: x86 intrinsics, math.h and little-endian binary32.
 * Usage: Compile this source separately with `-mavx` for AVX or `-mavx2` and TCLEMBEDDING_AVX2
 *     for AVX2. Link the desired object into the guarded dispatcher.
 * Lifecycle: Borrows input and output storage during a call and allocates scratch arrays on the
 *     stack.
 * Restrictions: Disable fast-math. A direct call requires CPU support for the chosen ISA and OS
 *     support for the XMM/YMM state.
 * References: similarity.h and similarity_dispatch.c. See the component README and
 *     LICENSE.tclembedding.
 * ========================================================================
 */

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "cosine_similarity requires non-finite checks; disable fast-math"
#endif


/* ========================================================================
 * Module: Advanced cosine kernels
 * Description: Share the reduction between AVX and AVX2 profiles.
 * Public API: The selected internal cosine entry point.
 * Internal groups: Profile selection, vector reduction and scalar tail.
 * State: None.
 * Dependencies: The selected x86 instruction set and IEEE 754 binary32.
 * Lifecycle: CPUID and OS checks are performed by the dispatcher or direct caller before entry.
 * Restrictions: The compile-time float checks do not check the CPU or OS.
 * ========================================================================
 */

_Static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
                   FLT_MAX_EXP == 128,
    "binary32 required");
#if defined(TCLEMBEDDING_AVX2)
/**
 * @brief Alias the function definition to the AVX2 entry point for this build.
 */
#define KERNEL_NAME similarity_avx2_cosine
#else
/**
 * @brief Alias the function definition to the AVX entry point for this build.
 */
#define KERNEL_NAME similarity_avx_cosine
#endif

/**
 * @brief Compute cosine with an AVX or AVX2 kernel selected at compile time.
 * @param[in] a First borrowed binary32 little-endian input buffer.
 * @param[in] b Second borrowed binary32 little-endian input buffer.
 * @param[in] na Positive byte length of a divisible by four.
 * @param[in] nb Byte length of b, equal to na.
 * @param[out] out Writable, aligned, caller-owned double. Preserved on failure.
 * @retval 1 The finite cosine was stored in out.
 * @retval 0 A pointer or shape is invalid, a component or accumulation is nonfinite, a norm is
 *     zero, or the resulting cosine is nonfinite.
 * @pre Input buffers cover the given lengths and may be unaligned. The caller has verified CPU
 * and OS support for the selected ISA.
 * @par Processing flow
 * P1. Validate shape and initialize the accumulators.
 * P2. Copy full eight-component blocks and reject nonfinite lanes. AVX2 tests exponent masks
 *     while AVX checks each element.
 * P3. Reduce lanes and accumulate the scalar tail.
 * P4. Check norms and result before committing the output.
 */
int KERNEL_NAME(const unsigned char *a, const unsigned char *b, size_t na, size_t nb, double *out) {
    // --- P1. Validate shape and initialize accumulators
    if (!a || !b || !out || !na || na != nb || na % 4)
        return 0;
    size_t n = na / 4, i = 0;
    __m256d dot = _mm256_setzero_pd(), aa = _mm256_setzero_pd(), bb = _mm256_setzero_pd();
    double sd = 0, sa = 0, sb = 0;
    // --- P2. Validate and accumulate complete blocks
    for (; n - i >= 8; i += 8) {
        float av[8], bv[8];
        memcpy(av, a + i * 4, sizeof av);
        memcpy(bv, b + i * 4, sizeof bv);
#if defined(TCLEMBEDDING_AVX2)
        __m256i mask = _mm256_set1_epi32(0x7f800000);
        __m256i ai = _mm256_loadu_si256((const __m256i *)(const void *)av);
        __m256i bi = _mm256_loadu_si256((const __m256i *)(const void *)bv);
        __m256i bad_a = _mm256_cmpeq_epi32(_mm256_and_si256(ai, mask), mask);
        __m256i bad_b = _mm256_cmpeq_epi32(_mm256_and_si256(bi, mask), mask);
        if (_mm256_movemask_epi8(_mm256_or_si256(bad_a, bad_b)))
            return 0;
#else
        for (size_t j = 0; j < 8; j++)
            if (!isfinite(av[j]) || !isfinite(bv[j]))
                return 0;
#endif
        for (size_t j = 0; j < 8; j += 4) {
            __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(av + j));
            __m256d y = _mm256_cvtps_pd(_mm_loadu_ps(bv + j));
            dot = _mm256_add_pd(dot, _mm256_mul_pd(x, y));
            aa = _mm256_add_pd(aa, _mm256_mul_pd(x, x));
            bb = _mm256_add_pd(bb, _mm256_mul_pd(y, y));
        }
    }
    // --- P3. Reduce SIMD lanes and process the scalar tail
    double lanes[4];
    _mm256_storeu_pd(lanes, dot);
    for (int j = 0; j < 4; j++)
        sd += lanes[j];
    _mm256_storeu_pd(lanes, aa);
    for (int j = 0; j < 4; j++)
        sa += lanes[j];
    _mm256_storeu_pd(lanes, bb);
    for (int j = 0; j < 4; j++)
        sb += lanes[j];
    for (; i < n; i++) {
        float x, y;
        memcpy(&x, a + i * 4, 4);
        memcpy(&y, b + i * 4, 4);
        if (!isfinite(x) || !isfinite(y))
            return 0;
        sd += (double)x * y;
        sa += (double)x * x;
        sb += (double)y * y;
    }
    // --- P4. Validate and commit the result
    if (!isfinite(sd) || !isfinite(sa) || !isfinite(sb) || sa <= 0 || sb <= 0)
        return 0;
    double result = (sd / sqrt(sa)) / sqrt(sb);
    if (!isfinite(result))
        return 0;
    *out = result;
    return 1;
}
