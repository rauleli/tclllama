/**
 * ========================================================================
 * @file similarity.c
 * @brief Implement scalar dot product and scalar or SSE2 cosine.
 * Project: Tcl-Llama
 * Module: RAG baseline kernels
 * License: MIT
 * Copyright (c) 2024
 * Public API: See similarity.h. Build aliases may expose these implementations to the
 *     dispatcher.
 * Dependencies: C binary32 support, math.h and optional SSE2 intrinsics on x86.
 * Usage: Compile a baseline scalar object. Enable COSINE_ENABLE_SSE2 for a separate cosine
 *     object where SSE2 is available. COSINE_FORCE_SCALAR disables the SIMD block.
 * Lifecycle: Per-call stack storage. All pointers are borrowed for the call.
 * Restrictions: Disable fast-math and finite-only optimizations. Direct SSE2 calls require a
 *     compatible CPU and OS. Scalar describes the arithmetic path; x86-64 baseline code
 *     generation may still use SSE2.
 * References: Prototype contracts in similarity.h. tclembedding provenance in the component
 *     README and LICENSE.tclembedding.
 * ========================================================================
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include "similarity.h"
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "cosine_similarity requires non-finite checks; disable fast-math"
#endif
#if defined(COSINE_ENABLE_SSE2) && defined(__SSE2__) &&                                            \
    (defined(__i386__) || defined(__x86_64__)) && !defined(COSINE_FORCE_SCALAR)
#include <emmintrin.h>
#include <xmmintrin.h>
/**
 * @brief Enable the SSE2 reduction block for the eligible build profile.
 */
#define COSINE_SSE2 1
#else
/**
 * @brief Use scalar cosine arithmetic for this build profile.
 */
#define COSINE_SSE2 0
#endif


/* ========================================================================
 * Module: Baseline vector arithmetic
 * Description: Decode little-endian bytes and use double-precision accumulators.
 * Public API: similarity.h declares the public calls.
 * Internal groups: Byte decoding, cosine reduction and scalar dot product.
 * State: None.
 * Dependencies: Conforming binary32 float representation and compatible integer and float
 *     object representations.
 * Lifecycle: Stack buffers and accumulators live only for a call.
 * Restrictions: The SIMD loop is compiled only in the selected SSE2 profile.
 * ========================================================================
 */

_Static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
                   FLT_MAX_EXP == 128,
    "IEEE 754 binary32 floats are required");

/**
 * @brief Reconstruct one IEEE 754 binary32 value from four little-endian bytes.
 * @param[in] p Borrowed pointer to four readable bytes. Byte alignment suffices.
 * @return Decoded float, including NaN or infinity if encoded. The arithmetic caller checks
 * finiteness.
 * @pre The host represents binary32 bit patterns consistently when copied from uint32_t into
 * float.
 */
static float read_float32_le(const unsigned char *p) {
    uint32_t bits =
        (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

/*
 * Function: similarity_cosine_f32le
 * Contract: similarity.h, similarity_cosine_f32le.
 * Description: Reduce the dot product and both squared norms in double precision.
 * Implementation notes: The optional SSE2 block decodes four components at a time into local
 *     arrays and uses unaligned loads. The scalar loop handles the tail or all components in a
 *     scalar build.
 * Processing flow:
 * P1. Validate pointers and byte lengths.
 * P2. When compiled for SSE2, reduce complete four-component blocks.
 * P3. Decode and accumulate remaining components.
 * P4. Validate the norms and result before writing output.
 */
int similarity_cosine_f32le(const unsigned char *a,
    const unsigned char *b,
    size_t bytes_a,
    size_t bytes_b,
    double *output) {
    // --- P1. Validate pointers and byte lengths
    if (!a || !b || !output || bytes_a == 0 || bytes_a != bytes_b || bytes_a % 4 != 0)
        return 0;
    size_t n = bytes_a / 4, i = 0;
    double dot = 0.0, aa = 0.0, bb = 0.0;
#if COSINE_SSE2
    // --- P2. Reduce complete four-component blocks in the SSE2 build
    __m128d dot0 = _mm_setzero_pd(), dot1 = _mm_setzero_pd();
    __m128d aa0 = _mm_setzero_pd(), aa1 = _mm_setzero_pd();
    __m128d bb0 = _mm_setzero_pd(), bb1 = _mm_setzero_pd();
    for (; n - i >= 4; i += 4) {
        float av[4], bv[4];
        for (size_t j = 0; j < 4; j++) {
            av[j] = read_float32_le(a + 4 * (i + j));
            bv[j] = read_float32_le(b + 4 * (i + j));
            if (!isfinite(av[j]) || !isfinite(bv[j]))
                return 0;
        }
        __m128 va = _mm_loadu_ps(av), vb = _mm_loadu_ps(bv);
        __m128d a0 = _mm_cvtps_pd(va), b0 = _mm_cvtps_pd(vb);
        __m128d a1 = _mm_cvtps_pd(_mm_movehl_ps(va, va));
        __m128d b1 = _mm_cvtps_pd(_mm_movehl_ps(vb, vb));
        dot0 = _mm_add_pd(dot0, _mm_mul_pd(a0, b0));
        dot1 = _mm_add_pd(dot1, _mm_mul_pd(a1, b1));
        aa0 = _mm_add_pd(aa0, _mm_mul_pd(a0, a0));
        aa1 = _mm_add_pd(aa1, _mm_mul_pd(a1, a1));
        bb0 = _mm_add_pd(bb0, _mm_mul_pd(b0, b0));
        bb1 = _mm_add_pd(bb1, _mm_mul_pd(b1, b1));
    }
    double temp[2];
    _mm_storeu_pd(temp, _mm_add_pd(dot0, dot1));
    dot = temp[0] + temp[1];
    _mm_storeu_pd(temp, _mm_add_pd(aa0, aa1));
    aa = temp[0] + temp[1];
    _mm_storeu_pd(temp, _mm_add_pd(bb0, bb1));
    bb = temp[0] + temp[1];
#endif
    // --- P3. Accumulate the scalar elements
    for (; i < n; i++) {
        double x = read_float32_le(a + 4 * i), y = read_float32_le(b + 4 * i);
        if (!isfinite(x) || !isfinite(y))
            return 0;
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    // --- P4. Validate the norms and result before writing output
    if (!isfinite(dot) || !isfinite(aa) || !isfinite(bb) || aa <= 0.0 || bb <= 0.0)
        return 0;
    double result = (dot / sqrt(aa)) / sqrt(bb);
    if (!isfinite(result))
        return 0;
    *output = result;
    return 1;
}

/*
 * Function: similarity_dot_f32le
 * Contract: similarity.h, similarity_dot_f32le.
 * Description: Accumulate scalar products in double precision in every build of this file.
 * Implementation notes: Finiteness checks precede the sole write to output. A zero-length
 *     buffer is invalid; a nonempty zero vector is valid for dot product.
 */
int similarity_dot_f32le(const unsigned char *a,
    const unsigned char *b,
    size_t bytes_a,
    size_t bytes_b,
    double *output) {
    if (!a || !b || !output || bytes_a == 0 || bytes_a != bytes_b || bytes_a % 4 != 0)
        return 0;
    double dot = 0.0;
    for (size_t i = 0; i < bytes_a / 4; i++) {
        double x = read_float32_le(a + 4 * i), y = read_float32_le(b + 4 * i);
        if (!isfinite(x) || !isfinite(y))
            return 0;
        dot += x * y;
    }
    if (!isfinite(dot))
        return 0;
    *output = dot;
    return 1;
}
