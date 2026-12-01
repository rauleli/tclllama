/**
 * ========================================================================
 * @file similarity_compare_test.c
 * @brief Compare cosine outputs from independently compiled scalar and SSE2 libraries.
 * Project: Tcl-Llama
 * Module: RAG scalar and SSE2 comparison
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Standalone native test.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * C11, POSIX dynamic loading, libm and two compatible similarity shared libraries.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Files:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Opens paths to caller-supplied scalar and SSE2 shared objects.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * similarity_compare_test scalar_library sse2_library. Prints maximum absolute and relative
 * differences on success.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Opens both libraries locally with eager binding. Uses their symbols while live and closes
 * both in reverse order on success. Early failure terminates the process.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Caller supplies trusted compatible binaries. This driver requires host SSE2 support for the
 * SSE2 library.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * similarity.h and LICENSE.tclembedding.
 *
 * ========================================================================
 */

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
/**
 * @brief Borrowed function pointer retrieved from an open similarity library.
 * @par Contract
 * Parameters are two binary32 little-endian buffers, the respective byte lengths and a writable
 *     double, in that order. See similarity.h. The pointer is usable only while its library
 *     remains open.
 */
typedef int (*cosine_fn)(const unsigned char *, const unsigned char *, size_t, size_t, double *);

/**
 * @brief Resolve the public cosine symbol in the supplied shared object.
 * @param[in] handle Borrowed live dlopen handle.
 * @return Callable pointer valid while handle remains open.
 * @pre Host uses a compatible dlsym representation. The symbol has the cosine_fn signature.
 * @par Side effects
 * Exits with code 2 if the symbol is null or the two pointer representations have different
 * sizes.
 */
static cosine_fn load_fn(void *handle) {
    void *symbol = dlsym(handle, "similarity_cosine_f32le");
    cosine_fn fn = NULL;
    if (sizeof(fn) != sizeof(symbol) || !symbol)
        exit(2);
    memcpy(&fn, &symbol, sizeof(fn));
    return fn;
}

/**
 * @brief Serialize one host binary32 component in little-endian order.
 * @param[out] p Borrowed buffer of four writable bytes with any alignment.
 * @param[in] x Float whose binary32 bit pattern is copied.
 * @pre Host float is a 32-bit IEEE 754 representation consistent with uint32_t bit order.
 */
static void store(unsigned char *p, float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    for (int j = 0; j < 4; j++)
        p[j] = (unsigned char)(bits >> (8 * j));
}

/**
 * @brief Compare 768 dimensions using a deterministic synthetic sequence and unaligned inputs.
 * @param[in] argc Must be 3.
 * @param[in] argv Borrowed vector with scalar then SSE2 library paths.
 * @retval 0 Every finite absolute difference is strictly below 1e-12.
 * @retval 1 Unexpected kernel rejection or a difference at or above the tolerance.
 * @retval 2 Wrong arity or inability to open a library. Symbol failure exits with the same
 *     code.
 * @par Processing flow
 * P1. Open libraries and resolve both cosine symbols.
 * P2. Generate vectors at a one-byte offset and compare both paths.
 * P3. Report the extrema and close the libraries on success.
 */
int main(int argc, char **argv) {
    // --- P1. Validate arguments and load both symbols
    if (argc != 3)
        return 2;
    void *a = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *b = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!a || !b)
        return 2;
    cosine_fn scalar = load_fn(a), sse2 = load_fn(b);
    // --- P2. Generate and compare synthetic vectors
    unsigned char left[768 * 4 + 1], right[768 * 4 + 1];
    double max_abs = 0, max_rel = 0;
    uint32_t state = 123456789u;
    for (size_t n = 1; n <= 768; n++) {
        for (size_t i = 0; i < n; i++) {
            state = 1664525u * state + 1013904223u;
            float x = (float)((int)(state % 20001) - 10000) / 10000.0f;
            state = 1664525u * state + 1013904223u;
            float y = (float)((int)(state % 20001) - 10000) / 10000.0f;
            store(left + 1 + 4 * i, x);
            store(right + 1 + 4 * i, y);
        }
        double x, y;
        if (!scalar(left + 1, right + 1, 4 * n, 4 * n, &x) ||
            !sse2(left + 1, right + 1, 4 * n, 4 * n, &y))
            return 1;
        double delta = fabs(x - y);
        if (delta > max_abs)
            max_abs = delta;
        if (fabs(x) > 1e-12 && delta / fabs(x) > max_rel)
            max_rel = delta / fabs(x);
        if (delta >= 1e-12)
            return 1;
    }
    // --- P3. Report the error metrics and close the libraries
    printf("cases=768 scalar_vs_sse2_max_abs=%.17g max_relative_nonzero=%.17g tolerance=1e-12\n",
        max_abs,
        max_rel);
    dlclose(b);
    dlclose(a);
    return 0;
}
