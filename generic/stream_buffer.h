/**
 * ========================================================================
 * @file stream_buffer.h
 * @brief Buffer token pieces for incremental UTF-8 output.
 *
 * Project: Tcl-Llama
 * Module: Streaming
 * Public API: TextBuffer, push(), finish() and stopped().
 * Dependencies: C++ strings and C string length.
 * Configuration: The constructor enables textual stop filtering by default.
 * Usage: Append pieces with push() and collect the final suffix with finish().
 * Lifecycle: Each instance owns its pending bytes until emitted, discarded or destroyed.
 * Restrictions: Serialize concurrent access to an instance that is being modified.
 *
 * ========================================================================
 */
#ifndef TCLLLAMA_STREAM_BUFFER_H
#define TCLLLAMA_STREAM_BUFFER_H

#include <string>
#include <cstring>
#include <algorithm>
#include <vector>

/** @brief Full and tentative stop matches at one candidate byte boundary. */
struct TextStopMatch {
    const std::string *full = nullptr;
    bool pending = false;
};

/**
 * @brief Find the longest stop at a boundary and detect incomplete prefixes.
 * @param[in] bytes Available bytes starting at the candidate boundary.
 * @param[in] length Number of available bytes.
 * @param[in] stops Validated nonempty UTF-8 markers.
 * @param[in] final Whether additional bytes can still arrive.
 * @return Longest complete match and whether a longer match may arrive.
 */
inline TextStopMatch match_text_stop(const char *bytes, size_t length,
    const std::vector<std::string> &stops, bool final) {
    TextStopMatch result;
    for (const auto &stop : stops) {
        if (std::memcmp(bytes, stop.data(), std::min(length, stop.size())) != 0) {
            continue;
        }
        if (length < stop.size()) {
            result.pending = result.pending || !final;
        } else if (!result.full || stop.size() > result.full->size()) {
            result.full = &stop;
        }
    }
    return result;
}

/* ========================================================================
 * Module: TextBuffer
 * Description: Incrementally decode token bytes and recognize configured stop markers.
 * Public API: Constructor, push(), finish() and stopped().
 * Internal groups: Marker lookup and prefix extraction.
 * State: Pending bytes, marker filtering policy and latched stop status.
 * Dependencies: std::string and std::strlen.
 * Lifecycle: A complete enabled marker stops the instance permanently.
 * Restrictions: Preserve piece order within each stream.
 * ========================================================================
 */
/** @brief Hold incomplete UTF-8 sequences and possible stop marker prefixes between pieces. */
class TextBuffer {
    std::string pending;         ///< Bytes retained until their output boundary is known.
    bool stopped_ = false;       ///< Latched when an enabled marker terminates output.
    std::vector<std::string> stops_; ///< Built-in and caller markers for this invocation.

    // ---------- Prefix extraction ----------

    /**
     * @brief Access the fixed textual stop markers.
     * @return Borrowed immutable list of strings with static lifetime.
     */
    static const std::vector<std::string> &markers() {
        static const std::vector<std::string> values = {
            "<end_of_turn>", "<start_of_turn>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"};
        return values;
    }

    /**
     * @brief Extract the available output and remove consumed input.
     * @param[in] final Flush a partial marker or truncated UTF-8 at the end of input.
     * @return Owned UTF-8 output, with one replacement character per rejected byte.
     * @note String allocation and length errors propagate to the caller.
     * @par Processing flow
     * P1. Locate the earliest full marker or retain a possible marker prefix.
     * P2. Decode the available bytes, retaining incomplete sequences when streaming.
     * P3. Consume emitted input and discard the remaining bytes on a full marker.
     */
    std::string take(bool final) {
        // --- P1. Determine the emission boundary
        size_t end = pending.size();
        bool marker = false;
        for (size_t pos = 0; !stops_.empty() && pos < pending.size(); ++pos) {
            const auto match = match_text_stop(pending.data() + pos, pending.size() - pos, stops_, final);
            if (match.pending || match.full) {
                end = pos;
                marker = !match.pending;
                break;
            }
        }
        // --- P2. Decode the available prefix
        std::string result;
        size_t i = 0;
        while (i < end) {
            unsigned char c = (unsigned char)pending[i];
            size_t count =
                c < 0x80
                    ? 1
                    : (c >= 0xc2 && c <= 0xdf
                              ? 2
                              : (c >= 0xe0 && c <= 0xef ? 3 : (c >= 0xf0 && c <= 0xf4 ? 4 : 0)));
            if (count > 1 && i + count > end && !final && !marker) {
                break;
            }
            bool valid = count && i + count <= end;
            if (valid && count > 1) {
                for (size_t j = 1; j < count; ++j) {
                    if (((unsigned char)pending[i + j] & 0xc0) != 0x80) {
                        valid = false;
                    }
                }
                unsigned char second = (unsigned char)pending[i + 1];
                if ((c == 0xe0 && second < 0xa0) || (c == 0xed && second >= 0xa0) ||
                    (c == 0xf0 && second < 0x90) || (c == 0xf4 && second >= 0x90)) {
                    valid = false;
                }
            }
            if (valid) {
                result.append(pending, i, count);
                i += count;
            } else {
                result.append("\xef\xbf\xbd", 3);
                ++i;
            }
        }
        // --- P3. Advance the buffer and latch the stop state
        pending.erase(0, i);
        if (marker) {
            pending.clear();
            stopped_ = true;
        }
        return result;
    }

  public:
    // ---------- Stream operations ----------

    /**
     * @brief Start an empty stream with optional textual stop filtering.
     * @param[in] filter_markers Recognize built-in stop markers if true.
     * @param[in] stops Caller-defined markers, copied for this call.
     */
    explicit TextBuffer(bool filter_markers = true, const std::vector<std::string> &stops = {})
        : stops_(stops) {
        if (filter_markers) {
            stops_.insert(stops_.end(), markers().begin(), markers().end());
        }
    }

    /**
     * @brief Copy a token piece into the stream and return its safe UTF-8 prefix.
     * @param[in] bytes Caller-owned buffer valid for length bytes during the call.
     * @param[in] length Number of bytes to copy.
     * @return Independent output, possibly empty if more bytes are needed or stopped.
     * @note A complete enabled marker discards the marker and subsequent bytes.
     *       Further pushes return empty. String allocation and length errors propagate.
     */
    std::string push(const char *bytes, size_t length) {
        if (stopped_) {
            return std::string();
        }
        pending.append(bytes, length);
        return take(false);
    }

    /**
     * @brief Flush pending bytes, replacing malformed or incomplete UTF-8.
     * @return Remaining text, including partial marker text, or empty if already stopped.
     * @note Flushing alone permits further pushes. String allocation and length errors propagate.
     */
    std::string finish() {
        return stopped_ ? std::string() : take(true);
    }

    /**
     * @brief Inspect the latched stream status.
     * @return True once an enabled stop marker has been consumed.
     */
    bool stopped() const {
        return stopped_;
    }
};
#endif
