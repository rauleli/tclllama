/**
 * ========================================================================
 * @file chat_input.cpp
 * @brief Validate conversation values and preserve JSON types at the render boundary.
 * Project: Tcl-Llama
 * Module: Advanced text chat validation
 * License: MIT (repository LICENSE).
 * Public API: See chat_input.h.
 * Dependencies: Tcl 8.6 Stubs and the pinned common/chat JSON and Jinja types.
 * Lifecycle: Validation retains native copies only within the render request.
 * Restrictions: Text only, with closed dictionaries and explicit JSON documents.
 * ========================================================================
 */
#include "chat_input.h"

#ifdef TCLLLAMA_STATIC_MTMD
#include "vision_media.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "ggml.h"

#define JSON_ASSERT GGML_ASSERT
#include <nlohmann/json.hpp>

/* ========================================================================
 * Namespace: tclllama_chat
 * Description: Implement the native input boundary for advanced chat.
 * Public API: See chat_input.h.
 * Internal groups: Unicode, JSON validation, and conversation validation.
 * State: Request-local owned values.
 * Dependencies: Tcl Unicode and list APIs and the pinned Jinja JSON serializer.
 * Lifecycle: Arguments are borrowed until the validated copies are returned.
 * Restrictions: No Tcl script evaluation or inference.
 * ========================================================================
 */
namespace tclllama_chat {

constexpr size_t request_limit = 128 * 1024;
constexpr size_t json_limit = 32 * 1024;
constexpr size_t message_limit = 128;
constexpr size_t tool_limit = 32;
constexpr size_t part_limit = 64;


// ---------- Unicode ----------

/**
 * @brief Append a validated nonzero Unicode scalar as standard UTF-8.
 * @param[in,out] text Destination byte string.
 * @param[in] scalar Unicode scalar value.
 */
static void append_scalar(std::string &text, uint32_t scalar) {
    if (scalar < 0x80) {
        text.push_back(static_cast<char>(scalar));
        return;
    }
    int trailing = scalar < 0x800 ? 1 : scalar < 0x10000 ? 2 : 3;
    const uint32_t prefixes[] = {0, 0xc0, 0xe0, 0xf0};
    text.push_back(static_cast<char>(prefixes[trailing] | (scalar >> (6 * trailing))));
    for (int shift = 6 * (trailing - 1); shift >= 0; shift -= 6) {
        text.push_back(static_cast<char>(0x80 | ((scalar >> shift) & 0x3f)));
    }
}

/*
 * Function: read_text
 * Contract: chat_input.h, tclllama_chat::read_text.
 * Description: Convert Tcl 8.6 surrogate pairs to canonical byte sequences.
 */
std::string read_text(Tcl_Obj *value, size_t limit) {
    int count = 0;
    const Tcl_UniChar *units = Tcl_GetUnicodeFromObj(value, &count);
    if (static_cast<size_t>(count) > limit) {
        throw Error("LIMIT", "chat text exceeds its byte quota");
    }
    std::string text;
    for (int i = 0; i < count; ++i) {
        uint32_t scalar = units[i];
        if (scalar >= 0xd800 && scalar <= 0xdbff && i + 1 < count &&
            units[i + 1] >= 0xdc00 && units[i + 1] <= 0xdfff) {
            scalar = 0x10000 + ((scalar - 0xd800) << 10) + (units[++i] - 0xdc00);
        }
        if (scalar == 0 || (scalar >= 0xd800 && scalar <= 0xdfff) || scalar > 0x10ffff) {
            throw Error("INPUT", "chat text contains NUL or an unpaired surrogate");
        }
        append_scalar(text, scalar);
        if (text.size() > limit) {
            throw Error("LIMIT", "chat text exceeds its byte quota");
        }
    }
    return text;
}

/**
 * @brief Decode exactly one nonzero standard UTF-8 scalar.
 * @param[in] text UTF-8 bytes.
 * @param[in,out] offset Index of the first byte, advanced past the scalar.
 * @return Scalar value.
 * @throws Error Invalid UTF-8, including overlong sequences or surrogate encodings.
 */
static uint32_t next_scalar(std::string_view text, size_t &offset) {
    const unsigned char first = text[offset++];
    if (first > 0 && first < 0x80) {
        return first;
    }
    if (first < 0xc2 || first > 0xf4) {
        throw Error("INTEGRITY", "native chat text is not valid non-NUL UTF-8");
    }
    const int trailing = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
    uint32_t scalar = first & (0x7f >> (trailing + 1));
    for (int i = 0; i < trailing; ++i) {
        if (offset == text.size() ||
            (static_cast<unsigned char>(text[offset]) & 0xc0) != 0x80) {
            throw Error("INTEGRITY", "native chat text contains an invalid UTF-8 sequence");
        }
        scalar = (scalar << 6) | (static_cast<unsigned char>(text[offset++]) & 0x3f);
    }
    const uint32_t minimum[] = {0, 0x80, 0x800, 0x10000};
    if (scalar < minimum[trailing] || scalar > 0x10ffff ||
        (scalar >= 0xd800 && scalar <= 0xdfff)) {
        throw Error("INTEGRITY", "native chat text contains an invalid Unicode scalar");
    }
    return scalar;
}

/*
 * Function: new_text
 * Contract: chat_input.h, tclllama_chat::new_text.
 * Description: Split supplementary Unicode scalars into Tcl 8.6 code units.
 */
Tcl_Obj *new_text(std::string_view text) {
    std::vector<Tcl_UniChar> units;
    for (size_t offset = 0; offset < text.size();) {
        uint32_t scalar = next_scalar(text, offset);
        if (sizeof(Tcl_UniChar) == 2 && scalar >= 0x10000) {
            scalar -= 0x10000;
            units.push_back(static_cast<Tcl_UniChar>(0xd800 + (scalar >> 10)));
            scalar = 0xdc00 + (scalar & 0x3ff);
        }
        units.push_back(static_cast<Tcl_UniChar>(scalar));
    }
    return Tcl_NewUnicodeObj(units.empty() ? nullptr : units.data(),
        static_cast<int>(units.size()));
}


// ---------- Explicit JSON documents ----------

/**
 * @brief Compare the decimal values of a validated float lexeme and its Jinja spelling.
 * @param[in] number Valid JSON number lexeme within the document quota.
 * @return Signed coefficient and base-ten exponent with redundant zeroes removed.
 */
static std::pair<std::string, int> decimal_value(std::string_view number) {
    std::string digits;
    int fractional = 0;
    bool point = false;
    const bool negative = number.front() == '-';
    size_t pos = negative ? 1 : 0;
    for (; pos < number.size() && number[pos] != 'e' && number[pos] != 'E'; ++pos) {
        if (number[pos] == '.') {
            point = true;
        } else {
            digits.push_back(number[pos]);
            fractional += point;
        }
    }
    const auto first = digits.find_first_not_of('0');
    if (first == std::string::npos) {
        return {negative ? "-0" : "0", 0};
    }
    int exponent = 0;
    if (pos < number.size()) {
        ++pos;
        const bool negative_exponent = number[pos] == '-';
        if (negative_exponent || number[pos] == '+') {
            ++pos;
        }
        for (; pos < number.size(); ++pos) {
            exponent = std::min(100000, exponent * 10 + (number[pos] - '0'));
        }
        if (negative_exponent) {
            exponent = -exponent;
        }
    }
    const auto last = digits.find_last_not_of('0');
    exponent += static_cast<int>(digits.size() - last - 1) - fractional;
    return {(negative ? "-" : "") + digits.substr(first, last - first + 1), exponent};
}

/* ========================================================================
 * Module: JsonCheck
 * Description: Reject ambiguous or lossy JSON before the renderer parses it.
 * Public API: nlohmann SAX callbacks.
 * Internal groups: Scalars, nesting, keys, and parser errors.
 * State: One bounded stack of key sets.
 * Dependencies: Pinned nlohmann JSON and Jinja scalar serialization.
 * Lifecycle: Construct for one document and discard after validation.
 * Restrictions: The caller decides whether the outer value must be an object.
 * ========================================================================
 */
struct JsonCheck : nlohmann::json_sax<nlohmann::ordered_json> {
    std::vector<std::set<std::string>> scopes;
    bool root_object = false;

    /** @brief Accept a JSON null. @return True to continue parsing. */
    bool null() override { return true; }

    /** @brief Accept a JSON boolean. @return True to continue parsing. */
    bool boolean(bool) override { return true; }

    /** @brief Accept a signed 64-bit JSON integer. @return True to continue parsing. */
    bool number_integer(number_integer_t) override { return true; }

    /**
     * @brief Check that Jinja can represent an unsigned integer without wraparound.
     * @param[in] value Parsed JSON integer.
     * @return True to continue parsing.
     * @throws Error The integer is outside signed 64-bit range.
     */
    bool number_unsigned(number_unsigned_t value) override {
        if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw Error("JSON", "JSON integer is outside the signed 64-bit range");
        }
        return true;
    }

    /**
     * @brief Reject decimals that change value when Jinja serializes them.
     * @param[in] value Parsed binary64.
     * @param[in] lexeme Original JSON token, including exponent when present.
     * @return True to continue parsing.
     * @throws Error Overflowed integer or a non-round-trippable decimal.
     */
    bool number_float(number_float_t value, const string_t &lexeme) override {
        if (!std::isfinite(value) || lexeme.find_first_of(".eE") == std::string::npos ||
            decimal_value(lexeme) != decimal_value(
                jinja::value_to_json(jinja::mk_val<jinja::value_float>(value)))) {
            throw Error("JSON", "JSON number would lose precision in the native renderer");
        }
        return true;
    }

    /**
     * @brief Check a decoded JSON string for the NUL scalar.
     * @param[in] text Parsed JSON string or object key.
     * @return True to continue parsing.
     * @throws Error A decoded NUL is present.
     */
    bool string(string_t &text) override {
        if (text.find('\0') != std::string::npos) {
            throw Error("JSON", "JSON strings must not contain U+0000");
        }
        return true;
    }

    /** @brief Reject a non-JSON binary value. @return False to stop parsing. */
    bool binary(binary_t &) override { return false; }

    /**
     * @brief Enter one JSON container, tracking whether the root was an object.
     * @param[in] object True for an object, false for an array.
     * @return True to continue parsing.
     * @throws Error The document exceeds the nesting cap.
     */
    bool enter(bool object) {
        if (scopes.size() == 48) {
            throw Error("LIMIT", "JSON nesting exceeds 48 containers");
        }
        if (scopes.empty()) {
            root_object = object;
        }
        scopes.emplace_back();
        return true;
    }

    /** @brief Enter a JSON object. @return True to continue parsing. */
    bool start_object(size_t) override { return enter(true); }

    /**
     * @brief Enforce uniqueness of decoded keys in the current object.
     * @param[in] name Decoded key, including resolved Unicode escapes.
     * @return True to continue parsing.
     * @throws Error Duplicate key or decoded NUL.
     */
    bool key(string_t &name) override {
        string(name);
        if (!scopes.back().insert(name).second) {
            throw Error("JSON", "JSON object contains a duplicate key");
        }
        return true;
    }

    /** @brief Leave a JSON object. @return True to continue parsing. */
    bool end_object() override {
        scopes.pop_back();
        return true;
    }

    /** @brief Enter a JSON array. @return True to continue parsing. */
    bool start_array(size_t) override { return enter(false); }

    /** @brief Leave a JSON array. @return True to continue parsing. */
    bool end_array() override {
        scopes.pop_back();
        return true;
    }

    /** @brief Stop on malformed JSON or numeric overflow. @return False. */
    bool parse_error(size_t, const std::string &, const nlohmann::detail::exception &) override {
        return false;
    }
};

/*
 * Function: validate_json
 * Contract: chat_input.h, tclllama_chat::validate_json.
 * Description: Apply the same lexical and numeric checks at both chat boundaries.
 */
void validate_json(std::string_view text, bool require_object) {
    JsonCheck checker;
    if (text.substr(0, 3) == "\xef\xbb\xbf" ||
        !nlohmann::ordered_json::sax_parse(text.begin(), text.end(), &checker) ||
        (require_object && !checker.root_object)) {
        throw Error("JSON", require_object ? "expected one complete JSON object without a BOM"
                                           : "expected one complete JSON value without a BOM");
    }
}

/**
 * @brief Validate one complete typed JSON object without rewriting its input bytes.
 * @param[in] value Tcl string containing the JSON document.
 * @return Owned original UTF-8 lexemes.
 * @throws Error Malformed JSON, wrong root type, or exceeded quotas.
 */
static std::string read_json(Tcl_Obj *value) {
    auto text = read_text(value, json_limit);
    validate_json(text, true);
    return text;
}


// ---------- Tcl lists and fields ----------

/**
 * @brief Borrow the elements of a bounded Tcl list.
 * @param[in] value Borrowed Tcl list.
 * @param[in] limit Maximum element count.
 * @return Borrowed objects in order, valid while the calling Tcl values are live.
 * @throws Error A malformed list or count above the limit.
 */
static std::vector<Tcl_Obj *> read_list(Tcl_Obj *value, size_t limit) {
    int count = 0;
    Tcl_Obj **elements = nullptr;
    if (Tcl_ListObjGetElements(nullptr, value, &count, &elements) != TCL_OK) {
        throw Error("INPUT", "expected a Tcl list");
    }
    if (static_cast<size_t>(count) > limit) {
        throw Error("LIMIT", "a chat list exceeds its element quota");
    }
    if (count == 0) {
        return {};
    }
    return {elements, elements + count};
}

using Fields = std::map<std::string, Tcl_Obj *>;

/**
 * @brief Read closed dictionary fields while detecting duplicate keys in pair lists.
 * @param[in] value Tcl dictionary or its list representation.
 * @param[in] names Allowed field names.
 * @return Borrowed field values, indexed by owned keys.
 * @throws Error Unknown, duplicate or unpaired field.
 */
static Fields read_fields(Tcl_Obj *value, std::initializer_list<std::string_view> names) {
    const auto words = read_list(value, 32);
    if (words.size() % 2 != 0) {
        throw Error("INPUT", "expected dictionary key/value pairs");
    }
    Fields fields;
    for (size_t i = 0; i < words.size(); i += 2) {
        auto key = read_text(words[i], 64);
        if (std::find(names.begin(), names.end(), key) == names.end()) {
            throw Error("INPUT", "unknown chat dictionary field");
        }
        if (!fields.emplace(std::move(key), words[i + 1]).second) {
            throw Error("INPUT", "duplicate chat dictionary field");
        }
    }
    return fields;
}

/**
 * @brief Resolve one mandatory field.
 * @param[in] fields Validated dictionary.
 * @param[in] name Required key.
 * @return Borrowed, non-null Tcl value.
 * @throws Error The field is missing.
 */
static Tcl_Obj *required(const Fields &fields, const char *name) {
    const auto found = fields.find(name);
    if (found == fields.end()) {
        throw Error("INPUT", "required chat dictionary field is missing");
    }
    return found->second;
}

/**
 * @brief Validate membership in a closed set of exact spellings.
 * @param[in] value Tcl text.
 * @param[in] allowed Accepted strings.
 * @return An owned matching value.
 * @throws Error Unrecognized value.
 */
static std::string choice(Tcl_Obj *value, std::initializer_list<std::string_view> allowed) {
    auto text = read_text(value, 64);
    if (std::find(allowed.begin(), allowed.end(), text) == allowed.end()) {
        throw Error("INPUT", "unrecognized chat role, part type, or option value");
    }
    return text;
}

/**
 * @brief Read a tool name or correlation identifier.
 * @param[in] value Tcl text with ASCII characters from the permitted set.
 * @return An owned nonempty identifier of up to 64 bytes.
 * @throws Error Invalid name or identifier.
 */
static std::string identifier(Tcl_Obj *value) {
    auto text = read_text(value, 64);
    if (text.empty() || text.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
            std::string::npos) {
        throw Error("INPUT", "tool names and call IDs require ASCII letters, digits, _ or -");
    }
    return text;
}

/**
 * @brief Read a message's text or its ordered typed parts.
 * @param[in,out] interp Interpreter used for image identity.
 * @param[in] fields Validated message dictionary.
 * @param[in,out] request Request retaining images in occurrence order.
 * @param[out] message Native message receiving exactly one content representation.
 * @throws Error Invalid fields, unsupported image role/profile, or invalid image.
 */
static void read_content(Tcl_Interp *interp, const Fields &fields, Request &request,
    common_chat_msg &message) {
#ifndef TCLLLAMA_STATIC_MTMD
    (void)interp;
    (void)request;
#endif
    const auto content = fields.find("content");
    const auto parts = fields.find("parts");
    if ((content == fields.end()) == (parts == fields.end())) {
        throw Error("INPUT", "each message requires exactly one of content or parts");
    }
    if (content != fields.end()) {
        message.content = read_text(content->second, request_limit);
        return;
    }
    const auto list = read_list(parts->second, part_limit);
    if (list.empty()) {
        throw Error("INPUT", "parts must be a nonempty list");
    }
    for (auto *value : list) {
        const auto part = read_fields(value, {"type", "text", "image"});
        if (choice(required(part, "type"), {"text", "image"}) == "image") {
#ifdef TCLLLAMA_STATIC_MTMD
            if (part.count("text")) {
                throw Error("INPUT", "image parts accept only type and image");
            }
            if (message.role != "user") {
                throw Error("UNSUPPORTED", "only user messages may contain images");
            }
            if (request.images.size() >= vision_image_limit) {
                throw Error("LIMIT", "a visual plan permits four image appearances");
            }
            auto image = tclllama_vision_image(interp, required(part, "image"));
            if (!image) {
                throw Error("HANDLE", "expected a live local image command");
            }
            request.images.push_back(std::move(image));
            message.content_parts.push_back({"image", {}, {}});
            continue;
#else
            throw Error("UNSUPPORTED", "image parts require a visual render profile");
#endif
        }
        if (part.count("image")) {
            throw Error("INPUT", "text parts accept only type and text");
        }
        message.content_parts.push_back({"text",
            read_text(required(part, "text"), request_limit), {}});
    }
}

/**
 * @brief Read the tool catalogue and apply defaults to closed render options.
 * @param[in] options Borrowed options, or null for defaults.
 * @param[in,out] request Request receiving configuration.
 * @throws Error Invalid fields or incompatible restrictions.
 *
 * @par Processing flow
 * - P1. Select the template, tail, thinking mode, and tool flags.
 * - P2. Validate the typed catalogue and any response schema.
 * - P3. Resolve tool choice and enforce option compatibility.
 */
static void read_options(Tcl_Obj *options, Request &request) {
    auto &input = request.inputs;
    if (!options) {
        input.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
        return;
    }
    // --- P1. Select the template and scalar options
    const auto fields = read_fields(options, {"template", "templateSource", "tail",
        "thinking", "tools", "toolChoice", "parallelTools", "responseSchemaJson",
        "rejectSpecialData"});
    if (fields.count("template") && fields.count("templateSource")) {
        throw Error("INPUT", "template and templateSource are mutually exclusive");
    }
    if (fields.count("template")) {
        request.variant = identifier(fields.at("template"));
        if (request.variant == "tts") {
            throw Error("UNSUPPORTED", "tts is not a textual chat variant");
        }
    }
    if (fields.count("templateSource")) {
        request.template_source = read_text(fields.at("templateSource"), template_limit);
        if (request.template_source.empty()) {
            throw Error("INPUT", "templateSource must be nonempty");
        }
        request.variant = "explicit";
    }
    if (fields.count("tail")) {
        request.tail = choice(fields.at("tail"), {"prefix", "continue", "none"});
    }
    if (fields.count("thinking")) {
        request.thinking = choice(fields.at("thinking"), {"auto", "on", "off"});
    }
    if (fields.count("parallelTools")) {
        int flag = 0;
        if (Tcl_GetBooleanFromObj(nullptr, fields.at("parallelTools"), &flag) != TCL_OK) {
            throw Error("INPUT", "parallelTools must be a Tcl boolean");
        }
        input.parallel_tool_calls = flag != 0;
    }

    if (fields.count("rejectSpecialData")) {
        int flag = 0;
        if (Tcl_GetBooleanFromObj(nullptr, fields.at("rejectSpecialData"), &flag) != TCL_OK) {
            throw Error("INPUT", "rejectSpecialData must be a Tcl boolean");
        }
        request.reject_special_data = flag != 0;
    }

    // --- P2. Validate typed documents and catalogue entries
    if (fields.count("tools")) {
        std::set<std::string> named;
        for (auto *item : read_list(fields.at("tools"), tool_limit)) {
            const auto tool = read_fields(item, {"name", "description", "parametersJson"});
            auto name = identifier(required(tool, "name"));
            if (!named.insert(name).second) {
                throw Error("INPUT", "the tool catalogue contains a duplicate name");
            }
            input.tools.push_back({std::move(name),
                read_text(required(tool, "description"), request_limit),
                read_json(required(tool, "parametersJson"))});
        }
    }
    if (fields.count("responseSchemaJson")) {
        input.json_schema = read_json(fields.at("responseSchemaJson"));
        if (common_json::parse(input.json_schema).empty()) {
            throw Error("JSON", "responseSchemaJson must be a nonempty object");
        }
    }

    // --- P3. Resolve tool choice and incompatible restrictions
    const std::string tool_choice = fields.count("toolChoice")
        ? choice(fields.at("toolChoice"), {"none", "auto", "required"})
        : input.tools.empty() ? "none" : "auto";
    if ((tool_choice != "none" && input.tools.empty()) ||
        (input.parallel_tool_calls && tool_choice == "none") ||
        (!input.json_schema.empty() && !input.tools.empty())) {
        throw Error("INPUT", "incompatible tool catalogue, tool choice, or response schema");
    }
    input.tool_choice = tool_choice == "none" ? COMMON_CHAT_TOOL_CHOICE_NONE
        : tool_choice == "required" ? COMMON_CHAT_TOOL_CHOICE_REQUIRED
        : COMMON_CHAT_TOOL_CHOICE_AUTO;
}

/**
 * @brief Validate roles, content, and tool correlation through the ordered history.
 * @param[in,out] interp Interpreter used to resolve image commands.
 * @param[in] messages Tcl message list.
 * @param[in,out] request Request receiving validated messages and history flags.
 * @throws Error An incompatible role, field, quota, or correlation sequence.
 *
 * @par Processing flow
 * - P1. Read the role and text representation and validate role-specific fields.
 * - P2. Associate an assistant call batch or consume an ordered tool result.
 * - P3. Reject an incomplete batch and enforce the aggregate call count.
 */
static void read_messages(Tcl_Interp *interp, Tcl_Obj *messages, Request &request) {
    const auto list = read_list(messages, message_limit);
    if (list.empty()) {
        throw Error("INPUT", "messages must be nonempty");
    }
    std::set<std::string> seen;
    std::vector<common_chat_tool_call> pending;
    size_t next = 0;

    for (auto *value : list) {
        // --- P1. Validate role-specific fields and copy text
        const auto fields = read_fields(value,
            {"role", "content", "parts", "reasoning", "toolCalls", "toolCallId"});
        common_chat_msg message;
        message.role = choice(required(fields, "role"),
            {"system", "developer", "user", "assistant", "tool"});
        if (message.role == "system" || message.role == "developer") {
            if (!request.inputs.messages.empty()) {
                throw Error("INPUT", "a system or developer message must be first");
            }
            request.has_instruction = true;
            request.has_developer = message.role == "developer";
        }
        read_content(interp, fields, request, message);
        if ((message.role != "assistant" && (fields.count("reasoning") || fields.count("toolCalls")))
            || (message.role != "tool" && fields.count("toolCallId"))) {
            throw Error("INPUT", "chat message fields do not match its role");
        }
        if (fields.count("reasoning")) {
            message.reasoning_content = read_text(fields.at("reasoning"), request_limit);
            request.has_reasoning = request.has_reasoning || !message.reasoning_content.empty();
        }

        // --- P2. Match each tool result or start one new batch
        if (message.role == "tool") {
            if (fields.count("parts")) {
                throw Error("INPUT", "tool results require textual content");
            }
            message.tool_call_id = identifier(required(fields, "toolCallId"));
            if (next == pending.size() || pending[next].id != message.tool_call_id) {
                throw Error("INPUT", "tool result does not match the next pending call");
            }
            message.tool_name = pending[next++].name;
        } else if (next != pending.size()) {
            throw Error("INPUT", "all tool calls must receive results before another turn");
        }

        if (fields.count("toolCalls")) {
            const auto calls = read_list(fields.at("toolCalls"), tool_limit);
            if (calls.empty()) {
                throw Error("INPUT", "toolCalls must be nonempty when present");
            }
            pending.clear();
            next = 0;
            for (auto *call : calls) {
                const auto entry = read_fields(call, {"id", "name", "argumentsJson"});
                auto id = identifier(required(entry, "id"));
                if (!seen.insert(id).second) {
                    throw Error("INPUT", "tool call IDs must be unique in the conversation");
                }
                if (seen.size() > 128) {
                    throw Error("LIMIT", "the conversation exceeds 128 tool calls");
                }
                pending.push_back({identifier(required(entry, "name")),
                    read_json(required(entry, "argumentsJson")), std::move(id)});
            }
            message.tool_calls = pending;
            request.has_history = true;
            request.has_parallel_history = request.has_parallel_history || calls.size() > 1;
        }
        request.inputs.messages.push_back(std::move(message));
    }

    // --- P3. Check that the last call batch is complete
    if (next != pending.size()) {
        throw Error("INPUT", "the conversation ends with unresolved tool calls");
    }
}

/*
 * Function: read_request
 * Contract: chat_input.h, tclllama_chat::read_request.
 * Description: Validate the request budget, conversation, and final assistant shape.
 * Processing flow:
 * - P1. Bound the serialized Tcl input before interpreting lists.
 * - P2. Copy the structured values and select the tail behavior.
 */
Request read_request(Tcl_Interp *interp, Tcl_Obj *messages, Tcl_Obj *options) {
    // --- P1. Bound serialized Tcl input before expanding lists
    int message_bytes = 0;
    int option_bytes = 0;
    Tcl_GetStringFromObj(messages, &message_bytes);
    if (options) {
        Tcl_GetStringFromObj(options, &option_bytes);
    }
    if (static_cast<size_t>(message_bytes) + option_bytes > request_limit) {
        throw Error("LIMIT", "serialized Tcl chat request exceeds 128 KiB");
    }

    // --- P2. Validate the native input and continuation mode
    Request request;
    read_options(options, request);
    read_messages(interp, messages, request);
    auto &input = request.inputs;
    input.add_generation_prompt = request.tail == "prefix";
    input.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    input.enable_thinking = request.thinking != "off";
    if (request.tail == "continue") {
        const auto &last = input.messages.back();
        if (last.role != "assistant" || !last.tool_calls.empty() ||
            (last.content_parts.empty() && last.content.empty() && last.reasoning_content.empty())) {
            throw Error("INPUT", "continue requires a final assistant text or reasoning prefix");
        }
        input.continue_final_message = COMMON_CHAT_CONTINUATION_AUTO;
    }
    return request;
}

} // namespace tclllama_chat
