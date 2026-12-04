/**
 * ========================================================================
 * @file chat_parser.h
 * @brief Define the native parsing snapshot and byte validation for chat plans.
 * Project: Tcl-Llama
 * Module: Advanced text chat parsing
 * License: MIT (repository LICENSE).
 * Public API: Internal to the binding.
 * Dependencies: C++17 and the pinned common/chat provider.
 * Lifecycle: A plan owns its policy and PEG arena. Each parse owns its AST.
 * Restrictions: Text suffixes with UTF-8 bytes and optional native token identities.
 * ========================================================================
 */
#ifndef TCLLLAMA_CHAT_PARSER_H
#define TCLLLAMA_CHAT_PARSER_H

#include <string_view>

#include "chat_input.h"

/* ========================================================================
 * Namespace: tclllama_chat
 * Description: Validate and parse assistant suffixes without Tcl side effects.
 * Public API: Internal declarations below.
 * Internal groups: UTF-8 boundary and native PEG integrity.
 * State: Immutable policy per plan and local scratch state per observation.
 * Dependencies: common/chat and native JSON validation.
 * Lifecycle: Used while the plan is retained by a command or a session.
 * Restrictions: Consolidation requires a characterized framing policy.
 * ========================================================================
 */
namespace tclllama_chat {

constexpr size_t response_limit = 64 * 1024;

enum class TemplateFamily { unknown, reference_text, llama_3, qwen_3 };

/** @brief Retain the native parser and the policy for consolidating its output. */
struct ParserPolicy {
    TemplateFamily family;
    common_chat_parser_params native;
    std::vector<std::string> tool_names;
    common_chat_tool_choice tool_choice;
    bool parallel_tools;
    bool response_schema;
    bool pure_content;
};

/**
 * @brief Check appended bytes and return the last complete scalar boundary.
 * @param[in] bytes Response prefix plus any newly received bytes.
 * @param[in] start Previously validated scalar boundary.
 * @return Byte offset before an incomplete scalar, or the size if complete.
 * @throws Error A malformed UTF-8 sequence or U+0000.
 */
size_t complete_utf8_prefix(std::string_view bytes, size_t start);

/**
 * @brief Project one observation or consolidate a consumed, validated PEG result.
 * @param[in] policy Parser snapshot owned by a live plan.
 * @param[in] bytes Valid UTF-8 response suffix with no pending bytes.
 * @param[in] complete Whether to require strict parsing and structural integrity.
 * @param[in] ids Optional native token map for the first id_bytes suffix bytes.
 * @param[in] id_bytes Length of the mapped prefix, at most the suffix size.
 * @return Assistant message with owned text and argument bytes.
 * @throws Error Quota, unsupported framing, UTF-8 output, or integrity failure.
 */
common_chat_msg project_response(const ParserPolicy &policy, std::string_view bytes, bool complete,
    const llama_token *ids = nullptr, size_t id_bytes = 0);

} // namespace tclllama_chat

#endif
