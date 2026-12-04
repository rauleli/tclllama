/**
 * ========================================================================
 * @file chat_parser.cpp
 * @brief Project partial chat responses and verify complete native PEG parses.
 * Project: Tcl-Llama
 * Module: Advanced text chat parsing
 * License: MIT (repository LICENSE).
 * Public API: See chat_parser.h.
 * Dependencies: Pinned common/chat PEG and the binding's JSON checks.
 * Lifecycle: Each observation has a fresh PEG context and discards its AST.
 * Restrictions: Structured consolidation is limited to characterized formats.
 * ========================================================================
 */
#include "chat_parser.h"

#include <algorithm>
#include <set>

#include "chat-peg-parser.h"

/* ========================================================================
 * Namespace: tclllama_chat
 * Description: Check response bytes and verify the framing of projected messages.
 * Public API: Internal contracts in chat_parser.h.
 * Internal groups: UTF-8, framing and projection.
 * State: Local offsets and AST-derived spans.
 * Dependencies: common/chat and strict JSON validation.
 * Lifecycle: Complete and partial observations use the same retained arena.
 * Restrictions: Raw responses carry no native token identity.
 * ========================================================================
 */
namespace tclllama_chat {

constexpr size_t call_limit = 64;

/*
 * Function: complete_utf8_prefix
 * Contract: chat_parser.h, tclllama_chat::complete_utf8_prefix.
 * Description: Validate available continuation octets before retaining a suffix.
 * Processing flow:
 * - P1. Determine the expected width and restricted second-byte range.
 * - P2. Check each available byte and return only a scalar boundary.
 */
size_t complete_utf8_prefix(std::string_view bytes, size_t start) {
    while (start < bytes.size()) {
        // --- P1. Classify the lead byte and range of the second octet
        const auto lead = static_cast<unsigned char>(bytes[start]);
        if (lead > 0 && lead < 0x80) {
            ++start;
            continue;
        }
        if (lead < 0xc2 || lead > 0xf4) {
            throw Error("UTF8", "response contains an invalid UTF-8 lead byte or U+0000");
        }
        const size_t width = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
        const unsigned char minimum = lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : 0x80;
        const unsigned char maximum = lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : 0xbf;

        // --- P2. Reject invalid bytes even if the current scalar is incomplete
        for (size_t i = 1; i < width; ++i) {
            if (i == bytes.size() - start) {
                return start;
            }
            const auto byte = static_cast<unsigned char>(bytes[start + i]);
            if (byte < (i == 1 ? minimum : 0x80) || byte > (i == 1 ? maximum : 0xbf)) {
                throw Error("UTF8", "response contains an invalid UTF-8 continuation byte");
            }
        }
        start += width;
    }
    return start;
}


// ---------- Framing and complete JSON ----------

/** @brief Raw JSON object span and argument lexemes from a strict tool subtree. */
struct CallEnvelope {
    size_t start;
    size_t end = 0;
    std::string_view arguments;
};

/**
 * @brief Identify a delimiter or a distinctive prefix left at the end of text.
 * @param[in] text Content outside the grammar's delimiter and JSON nodes.
 * @param[in] delimiter Reserved marker spelling.
 * @param[in] at_end Whether the text span extends to the end of the response.
 * @return True for a literal marker or an unfinished prefix of at least two bytes.
 */
static bool has_framing(std::string_view text, std::string_view delimiter, bool at_end) {
    if (text.find(delimiter) != std::string_view::npos) {
        return true;
    }
    if (!at_end) {
        return false;
    }
    for (size_t count = std::min(text.size(), delimiter.size() - 1); count >= 2; --count) {
        if (text.substr(text.size() - count) == delimiter.substr(0, count)) {
            return true;
        }
    }
    return false;
}

/**
 * @brief Reject fallback content that swallowed framing in a characterized family.
 * @param[in] policy Family and size of the previously rendered prefix.
 * @param[in] node Content or reasoning node in the strict result.
 * @param[in] input_size Byte size of the effective response including its prefix.
 * @throws Error A full or dangling delimiter occupies a text span.
 */
static void check_text_framing(const ParserPolicy &policy, const common_peg_ast_node &node,
    size_t input_size) {
    const bool at_end = node.end == input_size;
    if (policy.family == TemplateFamily::qwen_3 &&
        (has_framing(node.text, "<think>", at_end) ||
            has_framing(node.text, "</think>", at_end))) {
        throw Error("INTEGRITY", "Qwen3 response contains unconsumed thinking framing");
    }

    // Transport checks apply only to bytes supplied to the parser.
    const auto prefix_size = policy.native.generation_prompt.size();
    if (node.end <= prefix_size) {
        return;
    }
    const auto suffix = node.text.substr(node.start < prefix_size ? prefix_size - node.start : 0);
    if (policy.family == TemplateFamily::qwen_3) {
        if (has_framing(suffix, "<|im_start|>", at_end) ||
            has_framing(suffix, "<|im_end|>", at_end) ||
            (node.tag == common_chat_peg_builder::CONTENT &&
                (has_framing(suffix, "<tool_call>", at_end) ||
                    has_framing(suffix, "</tool_call>", at_end) ||
                    has_framing(suffix, "<tool_response>", at_end) ||
                    has_framing(suffix, "</tool_response>", at_end)))) {
            throw Error("INTEGRITY", "Qwen3 response contains unconsumed message or tool framing");
        }
    } else if (policy.family == TemplateFamily::llama_3) {
        for (const auto marker : {"<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
                "<|eom_id|>", "<|begin_of_text|>", "<|end_of_text|>", "<|python_tag|>"}) {
            if (has_framing(suffix, marker, at_end)) {
                throw Error("INTEGRITY", "Llama 3.2 response contains unconsumed message framing");
            }
        }
    }
}

/**
 * @brief Verify object spans, argument lexemes, and Qwen3's outer call tags.
 * @param[in] family Characterized family of the tool envelope.
 * @param[in] input Effective prefix and response sent to the strict PEG.
 * @param[in] envelope Complete tool subtree offsets and argument view.
 * @throws Error Missing framing or an invalid JSON document.
 */
static void check_envelope(TemplateFamily family, std::string_view input,
    const CallEnvelope &envelope) {
    constexpr std::string_view whitespace = " \t\r\n";
    if (family == TemplateFamily::qwen_3) {
        constexpr std::string_view opening = "<tool_call>";
        constexpr std::string_view closing = "</tool_call>";
        const auto before = input.substr(0, envelope.start).find_last_not_of(whitespace);
        const auto after = input.find_first_not_of(whitespace, envelope.end);
        if (before == std::string_view::npos || before + 1 < opening.size() ||
            input.substr(before + 1 - opening.size(), opening.size()) != opening ||
            after == std::string_view::npos || input.substr(after, closing.size()) != closing) {
            throw Error("INTEGRITY", "Qwen3 tool call requires both outer tags");
        }
    }
    validate_json(input.substr(envelope.start, envelope.end - envelope.start), true);
    validate_json(envelope.arguments, true);
}

/**
 * @brief Collect strict tool spans and reject framing projected as ordinary text.
 * @param[in] policy Characterized family and tool policy.
 * @param[in] context Successful strict parse context.
 * @param[in] result Fully consumed root result.
 * @return Closed tools in AST order with original lexical spans.
 * @throws Error Unexpected or invalid framing, JSON or AST structure.
 */
static std::vector<CallEnvelope> inspect_ast(const ParserPolicy &policy,
    const common_peg_parse_context &context, const common_peg_parse_result &result) {
    using Tags = common_chat_peg_builder;
    std::vector<CallEnvelope> envelopes;
    /*
     * Inspect one node in pre-order. Borrow node text from the parse context,
     * recording only closed tool objects in their wire order.
     */
    const auto inspect_node = [&](const common_peg_ast_node &node) {
        if (node.is_partial || !node.invalid_utf8.empty()) {
            throw Error("INTEGRITY", "strict response contains an incomplete PEG node");
        }
        if (node.tag == Tags::REASONING ||
            (node.tag == Tags::CONTENT && !policy.response_schema)) {
            check_text_framing(policy, node, context.input.size());
        } else if (node.tag == Tags::TOOL_OPEN) {
            if ((!envelopes.empty() && !envelopes.back().end) || node.text != "{") {
                throw Error("INTEGRITY", "expected an opening tool object delimiter");
            }
            if (envelopes.size() == call_limit) {
                throw Error("LIMIT", "response exceeds 64 tool calls");
            }
            envelopes.push_back({node.start, 0, {}});
        } else if (node.tag == Tags::TOOL_ARGS) {
            if (envelopes.empty() || envelopes.back().end || !envelopes.back().arguments.empty()) {
                throw Error("INTEGRITY", "unexpected tool arguments in the PEG result");
            }
            envelopes.back().arguments = node.text;
        } else if (node.tag == Tags::TOOL_CLOSE) {
            if (envelopes.empty() || envelopes.back().end || node.text != "}" ||
                envelopes.back().arguments.empty()) {
                throw Error("INTEGRITY", "expected a closing tool object delimiter");
            }
            envelopes.back().end = node.end;
            check_envelope(policy.family, context.input, envelopes.back());
        }
    };
    context.ast.visit(result, inspect_node);
    if (!envelopes.empty() && !envelopes.back().end) {
        throw Error("INTEGRITY", "PEG result contains an unclosed tool call");
    }
    return envelopes;
}

/**
 * @brief Match closed envelopes to the mapped calls and validate plan constraints.
 * @param[in] policy Native catalogue, selection and cardinality.
 * @param[in] envelopes Strict AST call spans in message order.
 * @param[in,out] message Mapped message whose arguments are set to the original bytes.
 * @throws Error A mismatch with catalogue, cardinality, IDs or JSON restrictions.
 */
static void check_message(const ParserPolicy &policy, const std::vector<CallEnvelope> &envelopes,
    common_chat_msg &message) {
    const auto count = message.tool_calls.size();
    if (count != envelopes.size() ||
        (count && policy.tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE) ||
        (!count && policy.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) ||
        (count > 1 && (!policy.parallel_tools || policy.family != TemplateFamily::qwen_3))) {
        throw Error("INTEGRITY", "response tool count violates the plan or PEG result");
    }
    std::set<std::string> ids;
    for (size_t index = 0; index < count; ++index) {
        auto &call = message.tool_calls[index];
        if (std::find(policy.tool_names.begin(), policy.tool_names.end(), call.name) ==
                policy.tool_names.end() ||
            (!call.id.empty() && !ids.insert(call.id).second)) {
            throw Error("INTEGRITY", "response contains an undeclared tool or a repeated tool ID");
        }
        call.arguments = envelopes[index].arguments;
    }
    if (policy.response_schema) {
        validate_json(message.content, false);
    }
}


// ---------- PEG observation ----------

/*
 * Function: project_response
 * Contract: chat_parser.h, tclllama_chat::project_response.
 * Description: Map previews from lenient ASTs and finals from verified strict ASTs.
 * Processing flow:
 * - P1. Resolve pure text or require an applicable native PEG mapping.
 * - P2. Parse once and check strict success, consumption and framing for a final.
 * - P3. Project the same AST and apply the final message policy.
 */
common_chat_msg project_response(const ParserPolicy &policy, std::string_view bytes, bool complete,
    const llama_token *ids, size_t id_bytes) {
    // --- P1. Resolve the retained arena and the allowed consolidation policy
    common_chat_msg message;
    message.role = "assistant";
    if (policy.pure_content) {
        message.content = bytes;
        return message;
    }
    if (policy.native.parser.empty() ||
        (complete && policy.family == TemplateFamily::unknown)) {
        throw Error("UNSUPPORTED", "the chat plan has no accredited response parser for this mode");
    }

    // --- P2. A complete parse must consume the exact effective input
    auto input = policy.native.generation_prompt;
    input.text.append(bytes);
    if (ids && id_bytes) {
        input.tokens.insert(input.tokens.end(), ids, ids + id_bytes);
    }
    input.tokens.resize(input.text.size(), LLAMA_TOKEN_NULL);
    const auto flags = complete ? COMMON_PEG_PARSE_FLAG_COMPLETE : COMMON_PEG_PARSE_FLAG_LENIENT;
    common_peg_parse_context context(std::move(input.text), std::move(input.tokens), flags);
    const auto result = policy.native.parser.parse(context);
    if (complete && (!result.success() || result.end != context.input.size() ||
                        !result.invalid_utf8.empty())) {
        throw Error("INTEGRITY", "strict PEG did not accept and consume the complete response");
    }
    auto envelopes = complete ? inspect_ast(policy, context, result) : std::vector<CallEnvelope>{};

    // --- P3. Use the AST already tested, without a second lenient parse
    if (policy.native.format == COMMON_CHAT_FORMAT_PEG_GEMMA4) {
        common_chat_peg_gemma4_mapper(message).from_ast(context.ast, result);
    } else if (policy.native.format == COMMON_CHAT_FORMAT_PEG_MINIMAX_M3) {
        common_chat_peg_minimax_m3_mapper(message).from_ast(context.ast, result);
    } else {
        common_chat_peg_mapper(message).from_ast(context.ast, result);
    }
    if (message.tool_calls.size() > call_limit) {
        throw Error("LIMIT", "response exceeds 64 tool calls");
    }
    if (complete) {
        check_message(policy, envelopes, message);
    }
    return message;
}

} // namespace tclllama_chat
