/**
 * ========================================================================
 * @file stream_buffer.cpp
 * @brief Check streaming text assembly and termination with synthetic byte pieces.
 * Project: Tcl-Llama
 * Module: Native binding tests
 * License: MIT (see LICENSE).
 * Public API: Standalone test executable.
 * Dependencies: ../generic/stream_buffer.h and the C++ standard library.
 * Usage: Compile with c++ -std=c++11 tests/stream_buffer.cpp -o stream-buffer-test
 *     and run ./stream-buffer-test.
 * Lifecycle: Each scenario initializes its own TextBuffer, pushes byte spans, and flushes
 *     with finish. Buffers and strings are destroyed on return.
 * Restrictions: Run with runtime checks enabled. No interpreter, model, callback or concurrent
 *     access is used.
 *
 * ========================================================================
 */
#include "../generic/stream_buffer.h"
#include "test_check.h"
#include <string>

// ---------- Directed scenarios ----------

/**
 * @brief Check streaming text assembly and termination with synthetic byte pieces.
 * @retval 0 The five assembled-output scenarios passed with runtime checks enabled.
 * @note A failed runtime check exits nonzero. Standard library allocation exceptions are uncaught.
 * @par Ownership
 * Each buffer owns its retained bytes. Input spans are borrowed for push calls.
 * The output string owns the chunks accumulated for comparison.
 *
 * @par Processing flow
 * P1. Hold a split UTF-8 sequence until the remaining bytes arrive.
 * P2. Recognize a split stop marker and discard subsequent bytes.
 * P3. Flush a partial stop marker as visible text.
 * P4. Retain all 1000 bytes of an ordinary long piece.
 * P5. Flush each byte of an incomplete UTF-8 tail as U+FFFD.
 */
int main() {
    // --- P1. Hold a split UTF-8 sequence until the remaining bytes arrive
    TextBuffer utf;
    std::string text;
    text += utf.push("A\xf0\x9f", 3);
    TEST_CHECK(text == "A");
    text += utf.push("\x98\x80", 2);
    text += utf.finish();
    TEST_CHECK(text == "A\xf0\x9f\x98\x80");
    // --- P2. Recognize a split stop marker and discard subsequent bytes
    TextBuffer marker;
    text = marker.push("hello <|im_", 11);
    text += marker.push("end|>ignored", 12);
    text += marker.finish();
    TEST_CHECK(marker.stopped() && text == "hello ");
    // --- P3. Flush a partial stop marker as visible text
    TextBuffer partial;
    text = partial.push("visible <end", 12);
    text += partial.finish();
    TEST_CHECK(text == "visible <end");
    // --- P4. Retain all 1000 bytes of an ordinary long piece
    TextBuffer long_piece;
    std::string long_text(1000, 'x');
    text = long_piece.push(long_text.data(), long_text.size());
    text += long_piece.finish();
    TEST_CHECK(text == long_text);
    // --- P5. Flush each byte of an incomplete UTF-8 tail as U+FFFD
    TextBuffer incomplete;
    text = incomplete.push("ok\xe2\x82", 4);
    text += incomplete.finish();
    TEST_CHECK(text == "ok\xef\xbf\xbd\xef\xbf\xbd");
    // --- P6. Keep overlapping, fragmented and UTF-8 markers out of output
    TextBuffer configured(false, {"STOP", "STOPPED", "🛑"});
    TEST_CHECK(configured.push("xST", 3) == "x");
    TEST_CHECK(configured.push("OP", 2).empty() && !configured.stopped());
    TEST_CHECK(configured.push("PED more", 8).empty() && configured.stopped());
    TextBuffer unicode(false, {"🛑"});
    TEST_CHECK(unicode.push("a\xf0\x9f", 3) == "a");
    TEST_CHECK(unicode.push("\x9b\x91" "tail", 6).empty() && unicode.stopped());
    TextBuffer overlap(false, {"abcdef", "bc"});
    TEST_CHECK(overlap.push("abc", 3).empty() && !overlap.stopped());
    TEST_CHECK(overlap.push("x", 1) == "a" && overlap.stopped());
    TextBuffer partial_custom(false, {"abab", "zz"});
    TEST_CHECK(partial_custom.push("xaba", 4) == "x");
    TEST_CHECK(partial_custom.finish() == "aba");
    return 0;
}
