/**
 * ========================================================================
 * @file schema_adapter.cpp
 * @brief Validate a schema before native GBNF conversion.
 * Project: Tcl-Llama
 * Module: JSON Schema adapter
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Description:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Validate the binding subset and delegate grammar generation to llama.cpp.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     ConvertJsonSchema(), declared in schema_adapter.h.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     llama.cpp common_json and json_schema_to_grammar().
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
 *     Validation starts at depth zero and rejects depth above sixteen.
 *
 * ========================================================================
 */
#include "schema_adapter.h"

#include <set>
#include <stdexcept>

#include "json-schema-to-grammar.h"

/** @brief JSON value used by the native schema converter. */
using J = common_json;

/**
 * @brief Recursively validate one node of the supported schema subset.
 * @param[in] s Borrowed schema node, read only for this call.
 * @param[in] depth Number of properties/items edges from the root.
 * @throws std::invalid_argument On a rejected keyword, type, limit or value.
 * @par Processing flow
 * P1 checks depth and type. P2 validates literals or child schemas.
 * P3 rejects remaining keywords and checks annotations.
 */
static void CheckSchema(const J &s, int depth) {
    // --- P1. Check depth and type.
    if (depth > 16 || !s.is_object()) {
        throw std::invalid_argument("schema must be an object; nesting limit is 16");
    }
    if (!s.contains("type") || !s.at("type").is_string()) {
        throw std::invalid_argument("explicit string type is required");
    }
    std::string type = s.at("type").get<std::string>();
    if (type != "object" && type != "array" && type != "string" && type != "integer" &&
        type != "number" && type != "boolean" && type != "null") {
        throw std::invalid_argument("unsupported type");
    }
    std::set<std::string> allowed = {"type", "title", "description"};
    // --- P2. Validate type-specific constraints.
    bool literal = s.contains("enum") || s.contains("const");
    if (literal) {
        if (s.contains("enum") && s.contains("const")) {
            throw std::invalid_argument("enum and const cannot be combined");
        }
        allowed.insert("enum");
        allowed.insert("const");
        // Validate borrowed v against the captured primitive type; throw
        // std::invalid_argument on mismatch. No value is retained.
        auto check = [&](const J &v) {
            bool valid = type == "string"    ? v.is_string()
                         : type == "boolean" ? v.is_boolean()
                         : type == "null"    ? v.is_null()
                         : type == "integer" ? v.is_number_integer()
                         : type == "number"  ? v.is_number()
                                             : false;
            if (!valid) {
                throw std::invalid_argument("enum/const values must match a primitive type");
            }
        };
        if (s.contains("const")) {
            check(s.at("const"));
        } else {
            const J &a = s.at("enum");
            if (!a.is_array() || a.empty() || a.size() > 64) {
                throw std::invalid_argument("enum requires 1..64 values");
            }
            for (const auto &v : a) {
                check(v);
            }
        }
    } else if (type == "object") {
        allowed.insert("properties");
        allowed.insert("required");
        allowed.insert("additionalProperties");
        if (!s.contains("additionalProperties") || !s.at("additionalProperties").is_boolean() ||
            s.at("additionalProperties").get<bool>()) {
            throw std::invalid_argument("objects require additionalProperties:false");
        }
        if (!s.contains("properties") || !s.at("properties").is_object() ||
            s.at("properties").size() > 64) {
            throw std::invalid_argument("properties must be an object with at most 64 entries");
        }
        for (const auto &[key, value] : s.at("properties").items()) {
            CheckSchema(value, depth + 1);
        }
        if (s.contains("required")) {
            if (!s.at("required").is_array()) {
                throw std::invalid_argument("required must be an array");
            }
            std::set<std::string> seen;
            for (const auto &v : s.at("required")) {
                if (!v.is_string()) {
                    throw std::invalid_argument("required entries must be strings");
                }
                auto name = v.get<std::string>();
                if (!s.at("properties").contains(name) || !seen.insert(name).second) {
                    throw std::invalid_argument(
                        "required entries must be unique declared properties");
                }
            }
        }
    } else if (type == "array") {
        allowed.insert("items");
        allowed.insert("minItems");
        allowed.insert("maxItems");
        if (!s.contains("items")) {
            throw std::invalid_argument("arrays require items schema");
        }
        CheckSchema(s.at("items"), depth + 1);
        int lo = 0;
        int hi = 64;
        for (const char *key : {"minItems", "maxItems"}) {
            if (s.contains(key)) {
                if (!s.at(key).is_number_integer()) {
                    throw std::invalid_argument("array limits must be integers");
                }
                auto n = s.at(key).get<int64_t>();
                if (n < 0 || n > 64) {
                    throw std::invalid_argument("array limits must be 0..64");
                }
                if (std::string(key) == "minItems") {
                    lo = (int)n;
                } else {
                    hi = (int)n;
                }
            }
        }
        if (lo > hi) {
            throw std::invalid_argument("minItems exceeds maxItems");
        }
    }
    // --- P3. Check keywords and annotations.
    for (const auto &[key, value] : s.items()) {
        if (!allowed.count(key)) {
            throw std::invalid_argument("unsupported keyword: " + key);
        }
        if ((key == "title" || key == "description") && !value.is_string()) {
            throw std::invalid_argument("annotations must be strings");
        }
    }
}

/*
 * Function: ConvertJsonSchema
 * Contract: schema_adapter.h, ConvertJsonSchema(const std::string &).
 * Description: Parse JSON, validate the binding subset and invoke llama.cpp.
 * Processing flow: P1 reports syntax errors; P2 reports conversion errors.
 */
std::string ConvertJsonSchema(const std::string &text) {
    // --- P1. Parse the supplied JSON text.
    J schema;
    try {
        schema = J::parse(text);
    } catch (const std::exception &e) {
        throw std::invalid_argument(std::string("JSON syntax error: ") + e.what());
    }
    // --- P2. Validate and convert the parsed schema.
    try {
        CheckSchema(schema, 0);
        return json_schema_to_grammar(schema, true);
    } catch (const std::exception &e) {
        throw std::invalid_argument(std::string("JSON Schema conversion error: ") + e.what());
    }
}
