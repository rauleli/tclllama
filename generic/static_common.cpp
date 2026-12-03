/**
 * ========================================================================
 * @file static_common.cpp
 * @brief Keep the pinned common/chat entry in the opt-in ELF module.
 * Project: Tcl-Llama
 * Module: Static common composition
 * License: MIT (repository LICENSE).
 * Public API: None. The linker map keeps the entry local to the module.
 * Dependencies: C++17 and the pinned upstream common/chat headers.
 * Lifecycle: The static link resolves the entry before installation.
 * Restrictions: This unit creates no Tcl commands or runtime state.
 * ========================================================================
 */
#include "chat.h"

/**
 * @brief Supply a typed link reference to the pinned upstream chat entry.
 * @return Pointer to common_chat_templates_apply from the linked provider.
 * @note Takes no arguments and does not invoke chat, allocate, or retain state.
 */
extern "C" auto tclllama_common_chat_entry() -> decltype(&common_chat_templates_apply) {
    return &common_chat_templates_apply;
}
