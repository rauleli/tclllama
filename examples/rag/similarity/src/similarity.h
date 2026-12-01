/**
 * ========================================================================
 * @file similarity.h
 * @brief Declare the public binary32 dot-product and cosine interfaces.
 * Project: Tcl-Llama
 * Module: RAG similarity API
 * Public API: similarity_dot_f32le, similarity_cosine_f32le.
 * Dependencies: C size_t from stddef.h.
 * Usage: Include this header and link either the direct implementation or the public
 *     dispatcher.
 * Lifecycle: Each call borrows its input and output storage. No resource survives a call.
 * Restrictions: Supply binary32 little-endian bytes. Use a build appropriate for the CPU and
 *     OS.
 * References: tclembedding provenance is recorded in the component README and
 *     LICENSE.tclembedding.
 * ========================================================================
 */

#ifndef TCLEMBEDDING_SIMILARITY_H
#define TCLEMBEDDING_SIMILARITY_H
#include <stddef.h>

/**
 * @brief Compute the dot product of two IEEE 754 binary32 little-endian vectors.
 * @param[in] a First vector as a readable byte buffer.
 * @param[in] b Second vector as a readable byte buffer.
 * @param[in] bytes_a Byte length of a, positive and divisible by four.
 * @param[in] bytes_b Byte length of b, equal to bytes_a.
 * @param[out] out Pointer to a writable double. The value is unchanged on failure.
 * @retval 1 The finite dot product was stored in out. Zero vectors are valid.
 * @retval 0 A pointer is null, the shape is invalid, an element is nonfinite, or the
 *     accumulation is nonfinite.
 * @pre For a valid shape, both input buffers cover their respective byte lengths. The output
 * points to a properly aligned double. Input bytes need no float or SIMD alignment. The kernel
 * derives the dimension from bytes_a divided by four without a fixed corpus dimension.
 * @par Ownership
 * All storage belongs to the caller. The function retains no pointers.
 * @par Side effects
 * Stores one double on success. Computation uses double-precision accumulation.
 */
int similarity_dot_f32le(
    const unsigned char *a, const unsigned char *b, size_t bytes_a, size_t bytes_b, double *out);

/**
 * @brief Compute cosine similarity for two nonzero IEEE 754 binary32 little-endian vectors.
 * @param[in] a First vector as a readable byte buffer.
 * @param[in] b Second vector as a readable byte buffer.
 * @param[in] bytes_a Byte length of a, positive and divisible by four.
 * @param[in] bytes_b Byte length of b, equal to bytes_a.
 * @param[out] out Pointer to a writable double. The value is unchanged on failure.
 * @retval 1 The finite cosine was stored in out.
 * @retval 0 A pointer is null, the shape is invalid, an element or intermediate is nonfinite, a
 *     norm is zero, or the result is nonfinite.
 * @pre For a valid shape, both input buffers cover their respective byte lengths. The output
 * points to a properly aligned double. Input bytes need no float or SIMD alignment. The kernel
 * derives the dimension from bytes_a divided by four without a fixed corpus dimension.
 * @par Ownership
 * The caller owns the buffers and result. No pointer is retained.
 * @par Side effects
 * Stores one double on success. Accumulation order can differ across implementations and
 * rounding can affect the result.
 * @par Example
 * Encode the component 1.0 and compare the vector to itself.
 * @code{.c}
 * const unsigned char one[] = {0x00, 0x00, 0x80, 0x3f};
 * double cosine = 0.0;
 * int ok = similarity_cosine_f32le(one, one, sizeof(one), sizeof(one), &cosine);
 * @endcode
 * The example encodes one component with value 1.0. A successful result is 1.0.
 */
int similarity_cosine_f32le(
    const unsigned char *a, const unsigned char *b, size_t bytes_a, size_t bytes_b, double *out);
#endif
