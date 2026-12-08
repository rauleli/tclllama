/**
 * ========================================================================
 * @file chat_input.h
 * @brief Describe the Tcl to native chat input boundary.
 * Project: Tcl-Llama
 * Module: Advanced text chat validation
 * License: MIT (repository LICENSE).
 * Public API: Internal to the binding.
 * Dependencies: Tcl Stubs, C++17, and the pinned common/chat provider.
 * Lifecycle: Validation returns native copies and retains no Tcl values.
 * Restrictions: Use on the owning interpreter thread.
 * ========================================================================
 */
#ifndef TCLLLAMA_CHAT_INPUT_H
#define TCLLLAMA_CHAT_INPUT_H

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <tcl.h>

#include "chat.h"

struct mtmd_bitmap;

/* ========================================================================
 * Namespace: tclllama_chat
 * Description: Input validation and Unicode conversion for textual chat.
 * Public API: Internal declarations below.
 * Internal groups: Error reporting, text conversion, and request validation.
 * State: Per invocation only.
 * Dependencies: Tcl and the pinned common/chat provider.
 * Lifecycle: A Tcl invocation borrows arguments and owns its native request.
 * Restrictions: Tcl calls run on the interpreter thread.
 * ========================================================================
 */
namespace tclllama_chat {

constexpr size_t template_limit = 64 * 1024;
constexpr size_t diagnostic_limit = 1024 * 1024;

/* ========================================================================
 * Module: Error
 * Description: Carry an advanced operation failure across native scopes.
 * Public API: Constructor and exception diagnostic.
 * Internal groups: Error classification.
 * State: Message and static reason identifier.
 * Dependencies: C++ standard exceptions.
 * Lifecycle: Thrown and caught inside the binding.
 * Restrictions: The reason must have static storage.
 * ========================================================================
 */
struct Error : std::runtime_error {
    const char *reason;

    /**
     * @brief Construct an advanced failure with a stable Tcl reason.
     * @param[in] category Static error reason.
     * @param[in] message Diagnostic copied by the exception.
     */
    Error(const char *category, const char *message) :
        std::runtime_error(message), reason(category) {}

    /**
     * @brief Construct an advanced failure with a diagnostic assembled at runtime.
     * @param[in] category Static error reason.
     * @param[in] message Diagnostic copied by the exception.
     */
    Error(const char *category, const std::string &message) :
        std::runtime_error(message), reason(category) {}
};

/** @brief Own every field of a validated chat render request. */
struct Request {
    common_chat_templates_inputs inputs;
#ifdef TCLLLAMA_STATIC_MTMD
    std::vector<std::shared_ptr<const mtmd_bitmap>> images;
#endif
    std::string variant = "default";
    std::string template_source;
    std::string tail = "prefix";
    std::string thinking = "auto";
    bool has_history = false;
    bool has_reasoning = false;
    bool has_instruction = false;
    bool has_developer = false;
    bool has_parallel_history = false;
    bool reject_special_data = false;
};

/**
 * @brief Decode a Tcl value as standard UTF-8, rejecting NUL and unpaired surrogates.
 * @param[in] value Borrowed Tcl object.
 * @param[in] limit Maximum UTF-8 byte count.
 * @return Owned UTF-8 bytes.
 * @throws Error Malformed or oversized text.
 */
std::string read_text(Tcl_Obj *value, size_t limit);

/**
 * @brief Make a Tcl Unicode value from standard UTF-8.
 * @param[in] text Canonical UTF-8 input.
 * @return A new unreferenced Tcl object.
 * @throws Error Invalid UTF-8 or U+0000 from the native provider.
 */
Tcl_Obj *new_text(std::string_view text);

/**
 * @brief Validate a complete JSON document without replacing its original lexemes.
 * @param[in] text Bounded standard UTF-8 JSON bytes.
 * @param[in] require_object Whether to require an object at the root.
 * @throws Error Invalid JSON, ambiguous or lossy values, or excessive nesting.
 */
void validate_json(std::string_view text, bool require_object);

/**
 * @brief Copy Tcl conversation and options into native chat structures.
 * @param[in,out] interp Interpreter used to resolve local image commands.
 * @param[in] messages Borrowed Tcl list of message dictionaries.
 * @param[in] options Borrowed closed dictionary, or null for defaults.
 * @return Owned and validated render request.
 * @throws Error Invalid input, JSON, modality, or a quota violation.
 */
Request read_request(Tcl_Interp *interp, Tcl_Obj *messages, Tcl_Obj *options);

} // namespace tclllama_chat

#endif
