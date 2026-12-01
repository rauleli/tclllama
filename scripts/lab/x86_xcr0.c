/**
 * ========================================================================
 * @file x86_xcr0.c
 * @brief Report CPUID save-state bits and, when enabled, XCR0.
 * Project: Tcl-Llama
 * Module: Laboratory hardware validation
 * License: MIT (repository LICENSE).
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Description:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Query CPUID leaf 1 before reading XCR0. Execute XGETBV only when both
 *     XSAVE and OSXSAVE are available.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Command-line entry point with no arguments. Prints one line containing
 *     xsave, osxsave and xcr0 fields. Each indicator can be unknown when
 *     CPUID leaf 1 is unavailable. XCR0 is hexadecimal or unknown.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     x86, a GCC-compatible cpuid.h and inline assembler, fixed-width
 *     integer types and the C standard I/O library.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Run x86_xcr0 as a short-lived child. The laboratory validator compiles
 *     it with cc -O2 -march=x86-64 -mtune=generic and parses stdout.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Query the current CPU, print one record and return zero.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Build for baseline x86. The probe samples its executing CPU and
 *     issues no AVX instruction. Register state alone does not establish
 *     profile eligibility or prove that a workload executed.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     scripts/lab/validate_hardware.tcl, ::hardwareValidation::xcr0Decision.
 *
 * ========================================================================
 */

#include <cpuid.h>
#include <stdint.h>
#include <stdio.h>

/**
 * @brief Emit the CPUID and XCR0 record used by the laboratory validator.
 * @return 0 on all explicit paths, including unavailable or disabled state.
 * @par Side effects
 * Queries local CPU state and writes to stdout without checking I/O errors.
 * @par Processing flow
 * P1. Query CPUID leaf 1 and report unknown fields when it is unavailable.
 * P2. Decode XSAVE and OSXSAVE and return early when either bit is clear.
 * P3. Read XCR0 with ECX zero, join its high and low words, and report it.
 */
int main(void) {
    // --- P1. Query CPUID leaf 1
    // CPUID writes four registers. Only its ECX result is decoded here.
    unsigned int a;
    unsigned int b;
    unsigned int c;
    unsigned int d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) {
        puts("xsave=unknown osxsave=unknown xcr0=unknown");
        return 0;
    }
    // --- P2. Require hardware and OS support before XGETBV
    unsigned int xsave = (c >> 26) & 1U;
    unsigned int osxsave = (c >> 27) & 1U;
    if (!xsave || !osxsave) {
        printf("xsave=%u osxsave=%u xcr0=unknown\n", xsave, osxsave);
        return 0;
    }
    // --- P3. Read XCR0 and emit the combined register value
    uint32_t lo;
    uint32_t hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    printf("xsave=1 osxsave=1 xcr0=0x%llx\n", (unsigned long long)(((uint64_t)hi << 32) | lo));
    return 0;
}
