/**
 * ========================================================================
 * @file similarity_avx_compare.c
 * @brief Compare one directly selected AVX-family cosine kernel against the scalar kernel.
 * Project: Tcl-Llama
 * Module: RAG advanced kernel comparison
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Standalone native test.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Baseline x86-64 C11 driver, math library, and separately built scalar, AVX and AVX2 objects.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * similarity_avx_compare avx|avx2. Use only a CPU and OS with support for the requested path.
 * The driver checks support before direct calls. Reports 768 dimensions and maximum absolute
 * difference on success.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Runs synchronously with local byte arrays; no external fixture storage or handles.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * Compile the test driver at the ABI baseline. Only the selected kernel runs when its CPU and
 * OS prerequisite passes.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * similarity.h, similarity_avx.c and LICENSE.tclembedding.
 *
 * ========================================================================
 */

#include "../src/similarity.h"
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
/* Contract: similarity_avx.c, KERNEL_NAME in the AVX build. */
int similarity_avx_cosine(const unsigned char *, const unsigned char *, size_t, size_t, double *);

/* Contract: similarity_avx.c, KERNEL_NAME in the AVX2 build. */
int similarity_avx2_cosine(const unsigned char *, const unsigned char *, size_t, size_t, double *);

/* Contract: similarity.h, similarity_cosine_f32le (scalar build of similarity.c). */
int similarity_scalar_cosine(
    const unsigned char *, const unsigned char *, size_t, size_t, double *);

/**
 * @brief Borrowed callable for either selected cosine kernel.
 * @par Contract
 * Arguments are the two binary32 little-endian byte buffers, their lengths in bytes, and a
 * writable double, in that order. The return and output follow similarity.h. The caller
 * verifies CPU and OS support before invoking the selected kernel.
 */
typedef int (*fn)(const unsigned char *, const unsigned char *, size_t, size_t, double *);

/**
 * @brief Encode a binary32 bit pattern into the fixture's byte buffer.
 * @param[out] p Borrowed pointer to four writable bytes. May be unaligned.
 * @param[in] bits 32-bit pattern written least-significant byte first.
 */
static void store(unsigned char *p, uint32_t bits) {
    for (int i = 0; i < 4; i++)
        p[i] = (unsigned char)(bits >> (8 * i));
}

/**
 * @brief Check numerical results and invalid-data handling in one advanced kernel.
 * @param[in] argc Must be 2.
 * @param[in] argv Borrowed argument vector; the second word selects avx or avx2.
 * @retval 0 All comparisons and rejection checks passed.
 * @retval 1 Unexpected rejection, output mutation on failure, or tolerance violation.
 * @retval 2 Invalid CLI or unavailable CPU/OS support.
 * @par Processing flow
 * P1. Validate the selector and gate execution on live CPU and OS support.
 * P2. Compare against scalar cosine at dimensions 1 through 768 at offset one byte.
 * P3. Check invalid scalar tails, complete blocks and mis-sized inputs.
 * P4. Check extreme finite inputs and report the maximum error.
 */
int main(int argc, char **argv) {
    // --- P1. Validate the selector and verify live ISA support
    if (argc != 2 || (strcmp(argv[1], "avx") && strcmp(argv[1], "avx2"))) {
        fprintf(stderr, "usage: similarity_avx_compare avx|avx2\n");
        return 2;
    }
    int selected = strcmp(argv[1], "avx2") == 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (selected ? !__builtin_cpu_supports("avx2") : !__builtin_cpu_supports("avx")) {
        puts("Selected CPU/OS feature is unavailable");
        return 2;
    }
#else
    return 2;
#endif
    // --- P2. Compare deterministic synthetic vectors with scalar cosine
    unsigned char a[768 * 4 + 1], b[768 * 4 + 1];
    fn paths[] = {similarity_avx_cosine, similarity_avx2_cosine};
    double maxdiff = 0;
    for (size_t n = 1; n <= 768; n++) {
        for (size_t i = 0; i < n; i++) {
            float x = (float)((int)(i % 41) - 20) / 7.0f, y = (float)((int)(i % 37) - 18) / 9.0f;
            uint32_t u, v;
            memcpy(&u, &x, 4);
            memcpy(&v, &y, 4);
            store(a + 1 + 4 * i, u);
            store(b + 1 + 4 * i, v);
        }
        double reference;
        if (!similarity_scalar_cosine(a + 1, b + 1, n * 4, n * 4, &reference))
            return 1;
        for (int p = selected; p <= selected; p++) {
            double result = 9;
            if (!paths[p](a + 1, b + 1, n * 4, n * 4, &result))
                return 1;
            double delta = fabs(result - reference);
            if (delta > maxdiff)
                maxdiff = delta;
            if (delta > 1e-12)
                return 1;
        }
    }
    // --- P3. Exercise rejection and the unchanged-output policy
    const uint32_t invalid[] = {0, 0x7fc00000u, 0x7f800000u, 0xff800000u};
    for (int p = selected; p <= selected; p++)
        for (int i = 0; i < 4; i++) {
            store(a + 1, invalid[i]);
            store(b + 1, 0x3f800000u);
            double out = 17;
            if (paths[p](a + 1, b + 1, 4, 4, &out) || out != 17)
                return 1;
            if (paths[p](a + 1, b + 1, 4, 3, &out) || out != 17)
                return 1;
            for (int j = 0; j < 8; j++) {
                store(a + 1 + 4 * j, invalid[i]);
                store(b + 1 + 4 * j, 0x3f800000u);
            }
            if (paths[p](a + 1, b + 1, 32, 32, &out) || out != 17)
                return 1;
        }
    for (int p = selected; p <= selected; p++) {
        for (int j = 0; j < 8; j++) {
            // --- P4. Exercise extreme finite values
            store(a + 1 + 4 * j, 0x7f7fffffu);
            store(b + 1 + 4 * j, 1u);
        }
        double out = 0;
        if (!paths[p](a + 1, b + 1, 32, 32, &out) || fabs(out - 1.0) > 1e-12)
            return 1;
    }
    printf("%s cases=768 max_abs=%.17g tolerance=1e-12\n", argv[1], maxdiff);
    return 0;
}
