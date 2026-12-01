/**
 * ========================================================================
 * @file similarity_baseline.h
 * @brief Reject high-ISA options in explicitly guarded baseline objects.
 * Project: Tcl-Llama
 * Module: RAG baseline build checks
 * Public API: Compile-time guard only.
 * Dependencies: Compiler target macros.
 * Usage: Force-include with `-include` for the x86-64 baseline objects.
 * Lifecycle: The preprocessor checks enabled target features for each translation unit.
 * Restrictions: The guard covers the listed x86-64 feature macros. Compile AVX and AVX2 kernels
 *     separately and leave this header out of those objects.
 * References: similarity_dispatch.c and similarity_avx.c.
 * ========================================================================
 */

#if defined(__x86_64__) &&                                                                         \
    (defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) ||      \
        defined(__SSE4A__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) ||     \
        defined(__FMA__) || defined(__FMA4__) || defined(__F16C__) || defined(__BMI__) ||          \
        defined(__BMI2__) || defined(__POPCNT__) || defined(__AES__) || defined(__PCLMUL__) ||     \
        defined(__LZCNT__) || defined(__XOP__) || defined(__MOVBE__))
#error "similarity build exceeds the x86-64 instruction baseline"
#endif
