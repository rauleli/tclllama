/**
 * ========================================================================
 * @file schema_adapter.h
 * @brief Convert a supported JSON Schema to a GBNF grammar.
 * Project: Tcl-Llama
 * Module: JSON Schema adapter
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Description:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Expose a C++ string interface for grammar generation.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     ConvertJsonSchema(), declared in schema_adapter.h.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     C++ standard string and the linked schema adapter implementation.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Call ConvertJsonSchema() with JSON text.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Parsing, validation and conversion use per-call storage.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Only explicitly typed schemas in the subset below are accepted.
 *
 * ========================================================================
 */
#pragma once

#include <string>

/**
 * @brief Convert a supported JSON Schema to a GBNF grammar.
 * @param[in] text JSON source for the schema. The caller retains ownership.
 * @return Grammar stored in an independent string.
 * @throws std::invalid_argument On JSON syntax, subset or conversion errors.
 * @par Supported schemas
 * Each node has one explicit type. Objects require additionalProperties
 * set to false and a properties object with at most 64 entries. Optional
 * required names must be unique declared properties. Arrays require items.
 * Explicit minItems and maxItems must be ordered integers in [0, 64].
 * String, boolean, integer, number and null support either const or a
 * nonempty enum of up to 64 matching values. Only string-valued title
 * and description annotations are accepted. Root depth is zero; maximum
 * accepted depth is sixteen. Other keywords are rejected.
 * @code{.cpp}
 * auto grammar = ConvertJsonSchema(R"({"type":"string","const":"ok"})");
 * // The resulting GBNF accepts the JSON string "ok".
 * @endcode
 */
std::string ConvertJsonSchema(const std::string &text);
