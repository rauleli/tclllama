/**
 * ========================================================================
 * @file chat_render.cpp
 * @brief Render chat and publish immutable model-owned Tcl plans.
 * Project: Tcl-Llama
 * Module: Advanced text chat
 * License: MIT (repository LICENSE).
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Description:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Apply the selected Jinja source and keep the bounded diagnostic and
 *     byte ranges, native PEG arena, and parser policy for the plan command.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     llama::chat_render, plan info, tokenize, parse, parser, close, and parser
 *     feed, finish, close.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Tcl Stubs, C++17, OpenSSL libcrypto, and pinned common/chat.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     See the advanced text chat section of API.md.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Sessions retain the plan and model until the last command releases them.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Synchronous, on the model's interpreter thread. Visual plans require MTMD.
 *
 * ========================================================================
 */
#include "stream_buffer.h"
#include "chat_render.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <openssl/sha.h>

#include "chat_input.h"
#include "chat_parser.h"
#include "sampling.h"

#ifdef TCLLLAMA_STATIC_MTMD
#include "jinja/parser.h"
#include "vision_media.h"
#endif

/* ========================================================================
 * Namespace: tclllama_chat
 * Description: Pin render results, tokenize prompts, and parse response suffixes.
 * Public API: Tcl callbacks reached through the bridge in chat_render.h.
 * Internal groups: Templates, token policies, parser sessions, and command lifecycle.
 * State: Interpreter-local quotas, command name counters, and session buffers.
 * Dependencies: Tcl, common/chat, and the native vocabulary C API.
 * Lifecycle: A plan outlives its command while a session holds it.
 * Restrictions: Structured mode requires a characterized source and vocabulary.
 * ========================================================================
 */
namespace tclllama_chat {

constexpr size_t plan_limit = 32;
constexpr size_t parser_limit = 32;
constexpr size_t feed_limit = 64 * 1024;
constexpr size_t run_limit = 4096;
constexpr size_t token_limit = 256 * 1024;

/** @brief A maximal run of one provenance in the canonical UTF-8 prompt. */
struct Run {
    bool input;
    size_t start;
    size_t end;
    int slot = -1; ///< Image occurrence, or -1 for text.
};

/* ========================================================================
 * Module: TclValue
 * Description: Own a temporary or persistent Tcl value by reference count.
 * Public API: Constructor and destructor.
 * Internal groups: Value ownership.
 * State: One retained Tcl object.
 * Dependencies: Tcl object reference counting.
 * Lifecycle: Created and destroyed on the owning Tcl interpreter thread.
 * Restrictions: Instances are noncopyable and must not outlive the Tcl runtime.
 * ========================================================================
 */
struct TclValue {
    Tcl_Obj *const value;

    /**
     * @brief Retain a Tcl value until scope exit.
     * @param[in] object Live Tcl value, possibly with an initial count of zero.
     */
    explicit TclValue(Tcl_Obj *object) : value(object) { Tcl_IncrRefCount(value); }

    /** @brief Release this reference to the value. */
    ~TclValue() { Tcl_DecrRefCount(value); }

    /** @brief Disable copying of a unique reference guard. */
    TclValue(const TclValue &) = delete;
    /** @brief Disable assignment of a unique reference guard. */
    TclValue &operator=(const TclValue &) = delete;
};

/** @brief Interpreter-local quotas shared by assoc data and retained native owners. */
struct PlanRegistry {
    size_t live = 0;
    size_t parsers = 0;
};

/**
 * @brief Native snapshot of one plan and its Tcl ownership.
 * The diagnostics, prompt and parser stay pinned to the retained model.
 */
struct Plan {
    struct Owner {
        std::shared_ptr<const llama_model> model;
        LlamaModelOwner *identity; ///< Owner retained by the shared model reference.
        std::shared_ptr<PlanRegistry> registry;
        Tcl_Interp *interp;
        Tcl_ThreadId thread;
        bool counted;
        Tcl_Command command = nullptr; ///< Live public command token, cleared on deletion.
    } owner;
    std::string prompt;
    std::vector<Run> runs;
    bool structured;
    TclValue info;
    ParserPolicy parser;
    /** @brief Preserve the native sampler and stop policy independently of diagnostics. */
    struct Restrictions {
        std::string grammar; ///< GBNF with the root rule expected by the pinned sampler.
        bool lazy; ///< Delay enforcement until a generation trigger fires.
        std::vector<common_grammar_trigger> triggers; ///< Native trigger specifications.
        std::vector<std::string> preserved; ///< Spellings resolvable as parser-visible IDs.
        std::vector<std::string> stops; ///< Native transport markers.
    } restrictions;
#ifdef TCLLLAMA_STATIC_MTMD
    std::vector<std::shared_ptr<const mtmd_bitmap>> images{}; ///< Retained in occurrence order.
#endif

    /** @brief Release the plan quota only when the last owner drops the plan. */
    ~Plan() {
        if (owner.counted) {
            --owner.registry->live;
        }
    }
};

/** @brief Tcl command token and its reference to the shared native plan. */
struct PlanCommand {
    std::shared_ptr<Plan> plan;
};

/** @brief Mutable response state owned by one Tcl parser command. */
struct ParserSession {
    std::shared_ptr<const Plan> plan;
    Tcl_Command command = nullptr;
    std::string bytes;
    size_t valid = 0;
    size_t sequence = 0;
    bool done = false;
};


// ---------- Tcl result construction ----------

/**
 * @brief Insert a value into a newly created, unshared dictionary.
 * @param[in,out] dict Private writable Tcl object.
 * @param[in] key Static field name.
 * @param[in] value Value whose reference is retained by the dictionary.
 */
static void put(Tcl_Obj *dict, const char *key, Tcl_Obj *value) {
    Tcl_DictObjPut(nullptr, dict, Tcl_NewStringObj(key, -1), value);
}

/**
 * @brief Copy a byte or token index into a Tcl dictionary.
 * @param[in,out] dict Private writable Tcl object.
 * @param[in] key Static field name.
 * @param[in] value Index bounded by the render and token quotas.
 */
static void put_index(Tcl_Obj *dict, const char *key, size_t value) {
    put(dict, key, Tcl_NewWideIntObj(static_cast<Tcl_WideInt>(value)));
}

/**
 * @brief Append a referenced item to a new, unshared Tcl list.
 * @param[in,out] list Private writable Tcl list.
 * @param[in] item Item whose reference is retained by the list.
 */
static void append(Tcl_Obj *list, Tcl_Obj *item) {
    Tcl_ListObjAppendElement(nullptr, list, item);
}

/**
 * @brief Copy a bounded diagnostic to Tcl with the operation's structured error code.
 * @param[in,out] interp Result destination.
 * @param[in] stage Static operation name.
 * @param[in] reason Static failure classification.
 * @param[in] message UTF-8 diagnostic, truncated at a byte boundary of a scalar.
 * @retval TCL_ERROR The diagnostic was installed.
 */
static int fail(Tcl_Interp *interp, const char *stage, const char *reason,
    std::string_view message) {
    Tcl_SetErrorCode(interp, "TCLLLAMA", "ADVANCED", stage, reason, nullptr);
    size_t length = std::min<size_t>(message.size(), 1024);
    while (length > 0 && length < message.size() &&
        (static_cast<unsigned char>(message[length]) & 0xc0) == 0x80) {
        --length;
    }
    try {
        Tcl_SetObjResult(interp, new_text(message.substr(0, length)));
    } catch (...) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid native chat diagnostic", -1));
    }
    return TCL_ERROR;
}


// ---------- Template selection and render restrictions ----------

/**
 * @brief Identify an exact characterized Jinja source.
 * @param[in] source Effective source as supplied to common/chat.
 * @return The matching family, or unknown for every other source.
 * @note Hashes cover the pinned Llama 3.2 and Qwen3 fixtures and local GGUF sources.
 */
static TemplateFamily family_for(std::string_view source) {
    constexpr std::string_view reference =
        "{{ bos_token }}{% for message in messages %}"
        "{{ message.role }}: {{ message.content }}{{ eos_token }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}";
    constexpr std::string_view boundary =
        "{% for m in messages %}<|im_start|>{{m.role}}\n"
        "{{m.content}}<|im_end|>{% endfor %}{% if add_generation_prompt %}assistant{% endif %}";
    constexpr std::string_view edges =
        "{{bos_token}}{{bos_token}}{% for m in messages %}{{m.content}}{% endfor %}"
        "{{eos_token}}{{eos_token}}";
    if (source == reference || source == boundary || source == edges) {
        return TemplateFamily::reference_text;
    }

    unsigned char digest[SHA256_DIGEST_LENGTH];
    if (!SHA256(reinterpret_cast<const unsigned char *>(source.data()), source.size(), digest)) {
        throw Error("NATIVE", "cannot fingerprint the chat template");
    }
    char hash[2 * SHA256_DIGEST_LENGTH + 1];
    const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
        hash[2 * i] = hex[digest[i] >> 4];
        hash[2 * i + 1] = hex[digest[i] & 15];
    }
    hash[sizeof(hash) - 1] = '\0';
    if (std::string_view(hash) ==
        "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4") {
        return TemplateFamily::llama_3;
    }
    if (std::string_view(hash) ==
        "87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5") {
        return TemplateFamily::qwen_3;
    }
    return TemplateFamily::unknown;
}

/**
 * @brief Copy precisely the requested GGUF or application template.
 * @param[in] model Retained native model.
 * @param[in] request Validated template selector.
 * @return Owned Jinja source without a silent fallback to another variant.
 * @throws Error Missing, unsupported, or oversized template.
 */
static std::string select_source(const llama_model *model, const Request &request) {
    const char *source = request.template_source.c_str();
    if (request.template_source.empty()) {
        const char *variant = request.variant == "default" ? nullptr : request.variant.c_str();
        source = llama_model_chat_template(model, variant);
    }
    if (!source || !*source) {
        throw Error("TEMPLATE", "the selected GGUF chat template is absent or empty");
    }
    const size_t size = strnlen(source, template_limit + 1);
    if (size > template_limit) {
        throw Error("LIMIT", "chat template exceeds 64 KiB");
    }
    const std::string_view text(source, size);
    if (text.find("{{") == std::string_view::npos &&
        text.find("{%") == std::string_view::npos) {
        throw Error("TEMPLATE", "the selected template must contain Jinja syntax");
    }
    const TclValue validated(new_text(text));
    return std::string(text);
}

/**
 * @brief Enforce characterized combinations before invoking common/chat.
 * @param[in] request Validated scalar options and conversation.
 * @param[in] family Exact selected source classification.
 * @param[in] caps Differential capabilities of the selected template.
 * @throws Error The template cannot represent a requested combination.
 */
static void check_capabilities(const Request &request, TemplateFamily family,
    const common_json &caps) {
    const auto &input = request.inputs;
    const bool llama = family == TemplateFamily::llama_3;
    const bool qwen = family == TemplateFamily::qwen_3;
    const bool tools = !input.tools.empty();
    if ((request.has_instruction && !caps.value("supports_system_role", false)) ||
        (request.has_developer && family == TemplateFamily::unknown)) {
        throw Error("UNSUPPORTED", "the template cannot represent the leading instruction role");
    }
    if ((tools && (!(llama || qwen) || !caps.value("supports_tools", false))) ||
        (request.has_history &&
            (!(llama || qwen) || !caps.value("supports_tool_calls", false))) ||
        ((input.parallel_tool_calls || request.has_parallel_history) &&
            (!qwen || !caps.value("supports_parallel_tool_calls", false)))) {
        throw Error("UNSUPPORTED", "the template cannot represent the tool configuration");
    }
    if ((request.has_reasoning || request.thinking != "auto" || request.tail == "continue") &&
        !qwen) {
        throw Error("UNSUPPORTED", "thinking, reasoning history, or continuation is unverified");
    }
    bool reasoning_can_survive = true;
    for (auto it = input.messages.rbegin(); it != input.messages.rend(); ++it) {
        const auto &msg = *it;
        if (msg.role == "user") {
            reasoning_can_survive = false;
        }
        if (qwen && msg.role == "assistant" &&
            (msg.render_content().find("</think>") != std::string::npos ||
                (!msg.reasoning_content.empty() && !reasoning_can_survive))) {
            throw Error("UNSUPPORTED", "the Qwen template would reinterpret or drop reasoning");
        }
        if (llama && !msg.tool_calls.empty() && !msg.render_content().empty()) {
            throw Error("UNSUPPORTED", "the Llama template drops assistant text beside tool calls");
        }
    }
}

/**
 * @brief Append a nonempty UTF-8 run, merging adjacent equal provenance.
 * @param[in,out] runs Destination ranges within the same prompt.
 * @param[in] input Whether the bytes are derived from the conversation.
 * @param[in] start Inclusive UTF-8 byte offset.
 * @param[in] end Exclusive UTF-8 byte offset.
 */
static void run(std::vector<Run> &runs, bool input, size_t start, size_t end) {
    if (start == end) {
        return;
    }
    if (!runs.empty() && runs.back().slot == -1 && runs.back().input == input && runs.back().end == start) {
        runs.back().end = end;
    } else {
        runs.push_back({input, start, end});
    }
}

/**
 * @brief Restore provenance of the Qwen continuation explicitly appended by upstream.
 * @param[in] request Text or reasoning continuation, already validated.
 * @param[in] native Rendered common/chat result.
 * @param[in] prompt Flattened canonical prompt.
 * @param[in,out] runs Classified runs, including upstream's flattened final run.
 * @throws Error The exact audited continuation layout does not match.
 *
 * @par Processing flow
 * - P1. Compare the exact suffix and check that it lies in the final template run.
 * - P2. Split that suffix using the original reasoning and text byte lengths.
 */
static void restore_continuation(const Request &request, const common_chat_params &native,
    const std::string &prompt, std::vector<Run> &runs) {
    constexpr std::string_view opening = "<|im_start|>assistant\n<think>\n";
    constexpr std::string_view closing = "\n</think>\n\n";
    const auto &last = request.inputs.messages.back();
    const auto content = last.render_content();
    const auto &reasoning = last.reasoning_content;
    const bool reasoning_only = !reasoning.empty() && last.content.empty() &&
        last.content_parts.empty();
    const auto suffix = std::string(opening) + reasoning +
        (reasoning_only ? "" : std::string(closing) + content);

    // --- P1. Check the audited suffix before reassigning any byte
    if (suffix != native.generation_prompt || suffix.size() > prompt.size() ||
        prompt.compare(prompt.size() - suffix.size(), suffix.size(), suffix) != 0 ||
        runs.empty() || runs.back().input ||
        runs.back().start > prompt.size() - suffix.size()) {
        throw Error("INTEGRITY", "Qwen assistant continuation has unverified framing");
    }

    // --- P2. Restore classification of only the caller-supplied suffix bytes
    size_t at = prompt.size() - suffix.size() + opening.size();
    runs.back().end = at;
    run(runs, true, at, at + reasoning.size());
    at += reasoning.size();
    if (!reasoning_only) {
        run(runs, false, at, at + closing.size());
        at += closing.size();
        run(runs, true, at, at + content.size());
    }
}

/**
 * @brief Collect the prompt, bound native diagnostics, and classify accredited runs.
 * @param[in] request Validated render input.
 * @param[in] native Result from the selected pinned common/chat provider.
 * @param[in] verified Whether the input combination has accredited provenance.
 * @param[out] prompt Canonical UTF-8 prompt.
 * @param[out] runs Contiguous byte ranges when provenance is verified.
 * @throws Error The prompt exceeds diagnostic quotas or disagrees with its native framing.
 */
static void collect_prompt(const Request &request, const common_chat_params &native,
    bool verified, std::string &prompt, std::vector<Run> &runs) {
    size_t bytes = native.grammar.size() + native.generation_prompt.size() +
        native.thinking_start_tag.size();
    for (const auto &trigger : native.grammar_triggers) {
        bytes += trigger.value.size();
    }
    for (const auto *items : {&native.additional_stops, &native.preserved_tokens,
             &native.thinking_end_tags}) {
        if (items->size() > run_limit) {
            throw Error("LIMIT", "render diagnostic contains too many items");
        }
        for (const auto &item : *items) {
            bytes += item.size();
        }
    }
    if (native.prompt.parts.size() > run_limit || native.grammar_triggers.size() > run_limit) {
        throw Error("LIMIT", "render diagnostic contains too many parts or triggers");
    }
    for (const auto &part : native.prompt.parts) {
        bytes += part.text.size();
        if (bytes > diagnostic_limit) {
            throw Error("LIMIT", "render diagnostics exceed 1 MiB");
        }
        const size_t start = prompt.size();
        prompt += part.text;
        if (verified) {
            run(runs, part.is_input, start, prompt.size());
        }
    }
    if (bytes > diagnostic_limit) {
        throw Error("LIMIT", "render diagnostics exceed 1 MiB");
    }
    if (verified && request.tail == "continue") {
        restore_continuation(request, native, prompt, runs);
    }
    if (runs.size() > run_limit) {
        throw Error("LIMIT", "verified provenance exceeds 4096 runs");
    }
}



#ifdef TCLLLAMA_STATIC_MTMD
/**
 * @brief Run the original SmolVLM Jinja program over typed messages.
 * @param[in] source Exact accredited GGUF template.
 * @param[in] messages JSON messages with typed arrays, already normalized for this source.
 * @param[in] prefix True to append the assistant generation prefix.
 * @return Original rendered UTF-8 bytes.
 * @throws Error If the pinned Jinja provider cannot render.
 */
static std::string render_smolvlm(const std::string &source, const common_json &messages,
    bool prefix) {
    try {
        jinja::lexer lexer;
        auto parsed = lexer.tokenize(source);
        const auto program = jinja::parse_from_tokens(parsed);
        jinja::context ctx(parsed.source);
        jinja::global_from_json(ctx,
            common_json{{"messages", messages}, {"add_generation_prompt", prefix}}, true);
        jinja::runtime runtime(ctx);
        return jinja::render_string_parts(jinja::runtime::gather_string_parts(runtime.execute(program)));
    } catch (const std::exception &error) {
        throw Error("TEMPLATE", error.what());
    }
}

/**
 * @brief Validate visual provenance and associate exact template output with image slots.
 * @param[in,out] plan Unpublished plan receiving the verified prompt and shared bitmaps.
 * @param[in,out] request Validated conversation whose images transfer to the plan.
 * @param[in] source Effective GGUF template source.
 * @throws Error Unaccredited template, unsupported options, or disagreement with Jinja.
 * @par Processing flow
 * - P1. Admit only the original SmolVLM template and supported conversation features.
 * - P2. Build typed Jinja input and the expected prompt ranges independently.
 * - P3. Execute the original template and compare output, then retain the images.
 */
static void collect_visual_prompt(Plan &plan, Request &request, const std::string &source) {
    // --- P1. Verify the original template and supported invocation
    constexpr std::string_view original =
        "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}"
        "{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}"
        "{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}"
        "{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n"
        "{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";
    if (source != original || request.variant != "default") {
        throw Error("UNSUPPORTED", "visual rendering requires the accredited original SmolVLM GGUF template");
    }
    const auto &input = request.inputs;
    if (request.has_instruction || request.has_history || request.has_reasoning ||
            request.tail == "continue" || request.thinking == "on" || !input.tools.empty() ||
            !input.json_schema.empty()) {
        throw Error("UNSUPPORTED", "visual rendering admits user and assistant messages without tools, reasoning, schema or continuation");
    }

    // --- P2. Build a sidecar from the audited template, not by searching its output
    /** @brief Append bytes and record their verified template or input origin. */
    const auto text = [&](std::string_view bytes, bool from_input) {
        const auto start = plan.prompt.size();
        plan.prompt.append(bytes);
        run(plan.runs, from_input, start, plan.prompt.size());
    };
    auto messages = common_json::array();
    size_t slot = 0;
    text("<|im_start|>", false);
    for (const auto &message : input.messages) {
        auto content = common_json::array();
        if (message.content_parts.empty()) {
            content.push_back({{"type", "text"}, {"text", message.content}});
        } else {
            for (const auto &part : message.content_parts) {
                if (part.type == "image") {
                    content.push_back({{"type", "image"}});
                } else {
                    content.push_back({{"type", "text"}, {"text", part.text}});
                }
            }
        }
        text(message.role == "user" ? "User" : "Assistant", false);
        text(content[0]["type"] == "image" ? ":" : ": ", false);
        for (const auto &part : content) {
            if (part["type"] == "image") {
                const size_t start = plan.prompt.size();
                plan.prompt += "<image>";
                plan.runs.push_back({false, start, plan.prompt.size(), static_cast<int>(slot++)});
            } else {
                text(part["text"].get<std::string>(), true);
            }
        }
        text("<end_of_utterance>\n", false);
        messages.push_back({{"role", message.role}, {"content", std::move(content)}});
    }
    if (input.add_generation_prompt) {
        text("Assistant:", false);
    }

    // --- P3. Check the original render and publish its verified ranges
    if (plan.prompt.size() > diagnostic_limit || plan.runs.size() > run_limit) {
        throw Error("LIMIT", "visual render exceeds the prompt diagnostic budget");
    }
    if (slot != request.images.size() ||
            render_smolvlm(source, messages, input.add_generation_prompt) != plan.prompt) {
        throw Error("INTEGRITY", "SmolVLM rendered bytes differ from their verified typed ranges");
    }
    plan.images = std::move(request.images);
}

/**
 * @brief Assemble borrowed descriptors from the immutable prompt and retained images.
 * @param[in] plan Live plan with verified visual ranges.
 * @return Descriptors valid for the lifetime of the plan.
 */
static std::vector<VisionPart> visual_parts(const Plan &plan) {
    std::vector<VisionPart> parts;
    parts.reserve(plan.runs.size());
    for (const auto &range : plan.runs) {
        if (range.slot >= 0) {
            parts.push_back({nullptr, 0, false, plan.images.at(range.slot).get()});
        } else {
            parts.push_back({plan.prompt.data() + range.start, range.end - range.start,
                !range.input, nullptr});
        }
    }
    return parts;
}
#endif


// ---------- Diagnostic values ----------

/**
 * @brief Copy a native string list into a dictionary field.
 * @param[in,out] dict Private Tcl dictionary.
 * @param[in] key Static field name.
 * @param[in] strings Bounded native text values.
 */
static void put_strings(Tcl_Obj *dict, const char *key, const std::vector<std::string> &strings) {
    const TclValue list(Tcl_NewListObj(0, nullptr));
    for (const auto &text : strings) {
        append(list.value, new_text(text));
    }
    put(dict, key, list.value);
}

/**
 * @brief Return the support state for an observed or uncharacterized capability.
 * @param[in] supported Positive observation for the selected variant.
 * @param[in] known Whether an absent observation establishes unsupported.
 * @return Static Tcl capability spelling.
 */
static const char *status(bool supported, bool known) {
    return supported ? "supported" : known ? "unsupported" : "unknown";
}

/**
 * @brief Attach the bounded render result and restrictions to a plan snapshot.
 * @param[in,out] plan New private plan.
 * @param[in] request Validated options used for the render.
 * @param[in] family Characterized template family.
 * @param[in] verified Whether the prompt's ranges have accredited provenance.
 * @param[in] caps Native capability probe for the selected source.
 * @param[in] native Rendered prompt and constraints.
 *
 * @par Processing flow
 * - P1. Copy the prompt, provenance ranges and selected template metadata.
 * - P2. Attach support states and native render restrictions.
 */
static void describe(Plan &plan, const Request &request, TemplateFamily family, bool verified,
    const common_json &caps, const common_chat_params &native) {
    // --- P1. Describe the prompt and its byte ranges
    auto *info = plan.info.value;
    put(info, "prompt", new_text(plan.prompt));
    put_index(info, "byteCount", plan.prompt.size());
#ifdef TCLLLAMA_STATIC_MTMD
    const bool visual = !plan.images.empty();
    if (visual) {
        put_index(info, "imageCount", plan.images.size());
    }
#else
    constexpr bool visual = false;
#endif
    put(info, "modality", Tcl_NewStringObj(visual ? "image" : "text", -1));
    put(info, "template", new_text(request.variant));
    put(info, "tail", new_text(request.tail));
    put(info, "thinking", new_text(request.thinking));
    put(info, "provenance", Tcl_NewStringObj(verified ? "verified" : "unknown", -1));
    const TclValue parts(Tcl_NewListObj(0, nullptr));
    for (const auto &part : plan.runs) {
        const TclValue dict(Tcl_NewDictObj());
        put(dict.value, "origin", Tcl_NewStringObj(
            part.slot >= 0 ? "image" : part.input ? "input" : "template", -1));
        if (part.slot >= 0) {
            put_index(dict.value, "slot", part.slot);
        }
        put_index(dict.value, "byteStart", part.start);
        put_index(dict.value, "byteEnd", part.end);
        put(dict.value, "text", new_text(std::string_view(plan.prompt).substr(
            part.start, part.end - part.start)));
        append(parts.value, dict.value);
    }
    put(info, "parts", parts.value);

    // --- P2. Report availability and bounded render restrictions
    const bool known = visual || family != TemplateFamily::unknown;
    const bool tool_family = family == TemplateFamily::llama_3 || family == TemplateFamily::qwen_3;
    const bool qwen = family == TemplateFamily::qwen_3;
    const TclValue capabilities(Tcl_NewDictObj());
    put(capabilities.value, "systemRole", Tcl_NewStringObj(
        status(caps.value("supports_system_role", false), known), -1));
    put(capabilities.value, "developerAsSystem", Tcl_NewStringObj(
        status(known && caps.value("supports_system_role", false), known), -1));
    put(capabilities.value, "tools", Tcl_NewStringObj(
        status(tool_family && caps.value("supports_tools", false), known), -1));
    put(capabilities.value, "toolHistory", Tcl_NewStringObj(
        status(tool_family && caps.value("supports_tool_calls", false), known), -1));
    put(capabilities.value, "parallelTools", Tcl_NewStringObj(
        status(qwen && caps.value("supports_parallel_tool_calls", false), known), -1));
    put(capabilities.value, "thinking", Tcl_NewStringObj(
        status(qwen && native.supports_thinking, known), -1));
    put(capabilities.value, "continuation", Tcl_NewStringObj(status(qwen, known), -1));
    put(capabilities.value, "structured", Tcl_NewStringObj(
        status(plan.structured, known), -1));
    put(capabilities.value, "images", Tcl_NewStringObj(visual ? "supported" : "unsupported", -1));
    put(info, "capabilities", capabilities.value);

    const TclValue restrictions(Tcl_NewDictObj());
    const auto tool_choice = request.inputs.tool_choice;
    put(restrictions.value, "toolChoice", Tcl_NewStringObj(
        tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO ? "auto" :
        tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? "required" : "none", -1));
    put(restrictions.value, "parallelTools", Tcl_NewBooleanObj(request.inputs.parallel_tool_calls));
    put(restrictions.value, "format", Tcl_NewStringObj(common_chat_format_name(native.format), -1));
    put(restrictions.value, "grammar", new_text(native.grammar));
    put(restrictions.value, "grammarLazy", Tcl_NewBooleanObj(native.grammar_lazy));
    put(restrictions.value, "parserAvailable", Tcl_NewBooleanObj(!native.parser.empty()));
    put(restrictions.value, "thinkingStart", new_text(native.thinking_start_tag));
    put_strings(restrictions.value, "thinkingEnds", native.thinking_end_tags);
    put_strings(restrictions.value, "stops", native.additional_stops);
    put_strings(restrictions.value, "preservedTokens", native.preserved_tokens);
    const TclValue triggers(Tcl_NewListObj(0, nullptr));
    for (const auto &trigger : native.grammar_triggers) {
        const TclValue entry(Tcl_NewDictObj());
        const char *kind = trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN ? "token"
            : trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD ? "word"
            : trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN ? "pattern" : "fullPattern";
        put(entry.value, "type", Tcl_NewStringObj(kind, -1));
        put(entry.value, "value", new_text(trigger.value));
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
            put(entry.value, "tokenId", Tcl_NewIntObj(trigger.token));
        }
        append(triggers.value, entry.value);
    }
    put(restrictions.value, "grammarTriggers", triggers.value);
    put(info, "restrictions", restrictions.value);
}


// ---------- Token policies ----------

/**
 * @brief Append the native tokens for one bounded byte sequence.
 * @param[in] vocab Vocabulary borrowed through the plan's model reference.
 * @param[in] text Canonical UTF-8 bytes.
 * @param[in] add_special Whether to use the vocabulary's automatic tokens.
 * @param[in] parse_special Whether to recognize control spellings.
 * @param[in,out] ids Destination, capped across all calls in one operation.
 * @throws Error Native sizing inconsistency or a token quota violation.
 */
static void tokenize(const llama_vocab *vocab, std::string_view text, bool add_special,
    bool parse_special, std::vector<llama_token> &ids) {
    const auto length = static_cast<int32_t>(text.size());
    const int32_t needed = llama_tokenize(vocab, text.data(), length, nullptr, 0,
        add_special, parse_special);
    if (needed == 0) {
        return;
    }
    if (needed > 0 || needed == std::numeric_limits<int32_t>::min()) {
        throw Error("NATIVE", "invalid size from native tokenizer");
    }
    const auto count = static_cast<size_t>(-needed);
    const auto start = ids.size();
    if (count > token_limit - start) {
        throw Error("LIMIT", "retokenized prompt exceeds 262144 tokens");
    }
    ids.resize(start + count);
    const int32_t actual = llama_tokenize(vocab, text.data(), length, ids.data() + start,
        -needed, add_special, parse_special);
    if (actual != -needed) {
        throw Error("NATIVE", "native tokenizer returned inconsistent token counts");
    }
}

/**
 * @brief Enforce literal data before rendering a flat textual prompt.
 * @param[in] request Validated messages and tools for the selected template.
 * @param[in] vocab Borrowed model vocabulary.
 * @throws Error Parsing special spellings changes the tokenization of a data field.
 *
 * JSON objects are serialized after decoding so escaped control spellings
 * are checked in the same Unicode representation the template can render.
 */
static void check_special_data(const Request &request, const llama_vocab *vocab) {
    // Compare both tokenization modes without inserting vocabulary BOS or EOS.
    const auto check = [vocab](std::string_view text) {
        std::vector<llama_token> literal;
        std::vector<llama_token> special;
        tokenize(vocab, text, false, false, literal);
        tokenize(vocab, text, false, true, special);
        if (literal != special) {
            throw Error("INPUT", "chat data contains special token text");
        }
    };
    for (const auto &message : request.inputs.messages) {
        check(message.render_content());
        check(message.reasoning_content);
        for (const auto &call : message.tool_calls) {
            check(common_json::parse(call.arguments).dump());
        }
    }
    for (const auto &tool : request.inputs.tools) {
        check(tool.description);
        check(common_json::parse(tool.parameters).dump());
    }
}

/**
 * @brief Describe one token interval and its source byte interval.
 * @param[in,out] spans Private mutable Tcl list of spans.
 * @param[in] origin Static origin label.
 * @param[in] run Source byte interval, zero-width for automatic tokens.
 * @param[in] start Inclusive token index.
 * @param[in] end Exclusive token index.
 * @param[in] boundary Static BOS/EOS label for automatic tokens, or null.
 */
static void append_span(Tcl_Obj *spans, const char *origin, const Run &run,
    size_t start, size_t end, const char *boundary = nullptr) {
    const TclValue span(Tcl_NewDictObj());
    put(span.value, "origin", Tcl_NewStringObj(origin, -1));
    put_index(span.value, "byteStart", run.start);
    put_index(span.value, "byteEnd", run.end);
    put_index(span.value, "tokenStart", start);
    put_index(span.value, "tokenEnd", end);
    if (boundary) {
        put(span.value, "boundary", Tcl_NewStringObj(boundary, -1));
    }
    append(spans, span.value);
}

/**
 * @brief Tokenize maximal provenance runs and apply the vocabulary edge flags.
 * @param[in] plan Verified plan with BPE or SPM vocabulary.
 * @param[in] vocab Vocabulary borrowed through the plan.
 * @param[out] ids Token sequence.
 * @param[in,out] spans Optional private Tcl list for correlated byte and token ranges.
 * @throws Error The vocabulary reports a missing configured edge token or exceeds quota.
 *
 * @par Processing flow
 * - P1. Tokenize each run with recognition enabled on template bytes only.
 * - P2. Add missing vocabulary BOS and EOS and map the final token indices.
 */
static void tokenize_structured(const Plan &plan, const llama_vocab *vocab,
    std::vector<llama_token> &ids, Tcl_Obj *spans) {
    // --- P1. Gather per-run tokens and their intervals
    std::vector<size_t> ends;
    for (const auto &part : plan.runs) {
        tokenize(vocab, std::string_view(plan.prompt).substr(part.start, part.end - part.start),
            false, !part.input, ids);
        ends.push_back(ids.size());
    }

    // --- P2. Apply only the outside flags and map final token intervals
    const auto bos = llama_vocab_bos(vocab);
    const auto eos = llama_vocab_eos(vocab);
    const bool add_bos = llama_vocab_get_add_bos(vocab) &&
        (ends.empty() || plan.runs.front().input || ends.front() == 0 || ids.front() != bos);
    const bool add_eos = llama_vocab_get_add_eos(vocab) &&
        (ends.empty() || plan.runs.back().input ||
            ends.back() == (ends.size() == 1 ? 0 : ends[ends.size() - 2]) || ids.back() != eos);
    if ((add_bos && bos == LLAMA_TOKEN_NULL) || (add_eos && eos == LLAMA_TOKEN_NULL)) {
        throw Error("NATIVE", "vocabulary lacks a configured BOS or EOS token");
    }
    if (ids.size() + add_bos + add_eos > token_limit) {
        throw Error("LIMIT", "retokenized prompt exceeds 262144 tokens");
    }
    size_t start = 0;
    if (add_bos) {
        ids.insert(ids.begin(), bos);
        if (spans) {
            append_span(spans, "automatic", {false, 0, 0}, 0, 1, "bos");
        }
    }
    if (spans) {
        for (size_t i = 0; i < ends.size(); ++i) {
            const auto &part = plan.runs[i];
            append_span(spans, part.input ? "input" : "template", part, start + add_bos,
                ends[i] + add_bos);
            start = ends[i];
        }
    }
    if (add_eos) {
        const size_t bytes = plan.prompt.size();
        if (spans) {
            append_span(spans, "automatic", {false, bytes, bytes}, ids.size(),
                ids.size() + 1, "eos");
        }
        ids.push_back(eos);
    }
}

/**
 * @brief Materialize only the native IDs and optional spans for a token policy.
 * @param[in] plan Immutable render plan.
 * @param[in] policy Exact policy name.
 * @param[in,out] spans Optional private Tcl list for structured provenance.
 * @return Native token IDs in position order.
 * @throws Error Unknown policy, unverified provenance, or tokenizer failure.
 */
static std::vector<llama_token> plan_token_ids(const Plan &plan, const std::string &policy,
    Tcl_Obj *spans) {
    if (policy != "structured" && policy != "literal" && policy != "flatSpecial") {
        throw Error("INPUT", "unknown chat tokenization policy");
    }
    if (policy == "structured" && !plan.structured) {
        throw Error("UNSUPPORTED", "structured tokenization lacks accredited provenance or vocabulary");
    }
    const auto *vocab = llama_model_get_vocab(plan.owner.model.get());
    std::vector<llama_token> ids;
    if (policy == "structured") {
        tokenize_structured(plan, vocab, ids, spans);
    } else {
        const bool special = policy == "flatSpecial";
        tokenize(vocab, plan.prompt, special, special, ids);
    }
    return ids;
}

/**
 * @brief Return the selected token policy's diagnostic without mutating the plan.
 * @param[in,out] interp Tcl result destination.
 * @param[in] plan Immutable render plan.
 * @param[in] policy Exact policy name.
 * @retval TCL_OK The result contains tokenIds, policy, and spans.
 * @throws Error Unknown policy, unverified provenance, or tokenizer failure.
 */
static int plan_tokenize(Tcl_Interp *interp, const Plan &plan, const std::string &policy) {
    const TclValue spans(Tcl_NewListObj(0, nullptr));
    const auto ids = plan_token_ids(plan, policy, spans.value);
    const TclValue tokens(Tcl_NewListObj(0, nullptr));
    for (const auto token : ids) {
        append(tokens.value, Tcl_NewIntObj(token));
    }
    const TclValue result(Tcl_NewDictObj());
    put(result.value, "policy", new_text(policy));
    put(result.value, "tokenIds", tokens.value);
    put(result.value, "spans", spans.value);
    Tcl_SetObjResult(interp, result.value);
    return TCL_OK;
}


// ---------- Response observations ----------

/**
 * @brief Borrow a bounded ByteArray without converting Tcl text into bytes.
 * @param[in] value Borrowed Tcl ByteArray, or the empty Tcl value.
 * @param[in] remaining Remaining response quota in bytes.
 * @return View valid for the duration of this synchronous command.
 * @throws Error A non-byte input or a response above the byte quota.
 */
static std::string_view response_bytes(Tcl_Obj *value, size_t remaining) {
    int length = 0;
    if (value->typePtr != Tcl_GetObjType("bytearray")) {
        Tcl_GetStringFromObj(value, &length);
        if (length == 0) {
            return "";
        }
        throw Error("INPUT", "responseBytes must be a Tcl ByteArray");
    }
    const auto *bytes = Tcl_GetByteArrayFromObj(value, &length);
    if (static_cast<size_t>(length) > remaining) {
        throw Error("LIMIT", "response exceeds 64 KiB");
    }
    return {reinterpret_cast<const char *>(bytes), static_cast<size_t>(length)};
}

/**
 * @brief Serialize a native assistant message in its provisional or final form.
 * @param[in] dict Private result dictionary.
 * @param[in] message Owned native projection.
 * @param[in] complete Whether tool data passed final integrity checks.
 */
static void put_message(Tcl_Obj *dict, const common_chat_msg &message, bool complete) {
    const TclValue value(Tcl_NewDictObj());
    put(value.value, "role", Tcl_NewStringObj("assistant", -1));
    put(value.value, "content", new_text(message.content));
    put(value.value, "reasoning", new_text(message.reasoning_content));
    const TclValue calls(Tcl_NewListObj(0, nullptr));
    for (size_t index = 0; index < message.tool_calls.size(); ++index) {
        const auto &call = message.tool_calls[index];
        const TclValue entry(Tcl_NewDictObj());
        put(entry.value, "name", new_text(call.name));
        put_index(entry.value, "index", index);
        put(entry.value, complete ? "argumentsJson" : "argumentsRaw",
            Tcl_NewByteArrayObj(reinterpret_cast<const unsigned char *>(call.arguments.data()),
                static_cast<int>(call.arguments.size())));
        if (complete && !call.id.empty()) {
            put(entry.value, "id", new_text(call.id));
        }
        append(calls.value, entry.value);
    }
    put(value.value, complete ? "toolCalls" : "toolCandidates", calls.value);
    put(dict, "message", value.value);
}

/**
 * @brief Produce a complete parse result independently of parser sessions.
 * @param[in,out] interp Interpreter receiving the result.
 * @param[in] policy Native snapshot of the live plan.
 * @param[in] value Borrowed response bytes.
 * @retval TCL_OK The consolidated message was installed.
 * @throws Error The bytes or their structure are incomplete or invalid.
 */
static int parse_response(Tcl_Interp *interp, const ParserPolicy &policy, Tcl_Obj *value) {
    const auto bytes = response_bytes(value, response_limit);
    if (complete_utf8_prefix(bytes, 0) != bytes.size()) {
        throw Error("UTF8", "complete response ends inside a UTF-8 scalar");
    }
    const auto message = project_response(policy, bytes, true);
    const TclValue result(Tcl_NewDictObj());
    put(result.value, "status", Tcl_NewStringObj("complete", -1));
    put_message(result.value, message, true);
    Tcl_SetObjResult(interp, result.value);
    return TCL_OK;
}

/**
 * @brief Emit a numbered observation and commit state only after successful projection.
 * @param[in,out] interp Interpreter receiving the event.
 * @param[in,out] session Open parser session.
 * @param[in] status Preview or final transport status.
 * @param[in] value Borrowed feed ByteArray, or null on finish.
 * @retval TCL_OK One replacement or terminal event was installed.
 * @throws Error Invalid input or failed parsing, without committing state.
 *
 * @par Processing flow
 * - P1. Validate the proposed bytes or finish against the current scalar boundary.
 * - P2. Project a view and build the full Tcl event.
 * - P3. Commit the new observation or release the buffer on the terminal event.
 */
static int observe(Tcl_Interp *interp, ParserSession &session, const std::string &status,
    Tcl_Obj *value) {
    // --- P1. Validate bytes and retain at most the suffix of one scalar
    std::string candidate;
    auto valid = session.valid;
    std::string_view bytes = session.bytes;
    const bool complete = status == "complete";
    if (value) {
        if (session.sequence == feed_limit) {
            throw Error("LIMIT", "response exceeds 65536 feeds");
        }
        const auto chunk = response_bytes(value, response_limit - bytes.size());
        candidate = session.bytes;
        candidate.append(chunk);
        bytes = candidate;
        valid = complete_utf8_prefix(bytes, valid);
    } else if (complete && valid != bytes.size()) {
        throw Error("UTF8", "complete response ends inside a UTF-8 scalar");
    }

    // --- P2. Construct the event and its replacement message
    const auto message = project_response(session.plan->parser, bytes.substr(0, valid), complete);
    const TclValue event(Tcl_NewDictObj());
    put(event.value, "event", Tcl_NewStringObj(value ? "replace" : "done", -1));
    put(event.value, "status", new_text(status));
    put_index(event.value, "sequence", session.sequence + 1);
    put_index(event.value, "pendingUtf8", bytes.size() - valid);
    put_message(event.value, message, complete);

    // --- P3. Publish one observation and advance its sequence
    if (value) {
        session.bytes.swap(candidate);
        session.valid = valid;
    } else {
        session.done = true;
        session.bytes.swap(candidate);
    }
    ++session.sequence;
    Tcl_SetObjResult(interp, event.value);
    return TCL_OK;
}


// ---------- Tcl command lifecycle ----------


// ---------- Command ownership ----------

/**
 * @brief Drop the interpreter's reference to its quota record.
 * @param[in] data Heap-allocated shared pointer installed as Tcl assoc data.
 * @par Execution cycle
 * Tcl calls this during interpreter deletion. The interpreter argument is
 * unused. Plans retain their own references.
 */
static void delete_registry(ClientData data, Tcl_Interp * /* interp */) {
    delete static_cast<std::shared_ptr<PlanRegistry> *>(data);
}

/**
 * @brief Retrieve or install the interpreter-local plan quota.
 * @param[in,out] interp Owning interpreter.
 * @return Shared quota record, independent of Tcl deletion order.
 */
static std::shared_ptr<PlanRegistry> registry_for(Tcl_Interp *interp) {
    constexpr const char *key = "tclllama::advanced_text_plans";
    const auto *existing = static_cast<std::shared_ptr<PlanRegistry> *>(
        Tcl_GetAssocData(interp, key, nullptr));
    if (existing) {
        return *existing;
    }
    auto registry = std::make_shared<PlanRegistry>();
    Tcl_SetAssocData(interp, key, delete_registry, new std::shared_ptr<PlanRegistry>(registry));
    return registry;
}

/**
 * @brief Release the public command's plan reference.
 * @param[in] data Tcl command record containing the plan reference.
 * @par Execution cycle
 * Invoked once by Tcl on close, command removal or interpreter teardown.
 */
static void delete_plan(ClientData data) {
    std::unique_ptr<PlanCommand> entry(static_cast<PlanCommand *>(data));
    entry->plan->owner.command = nullptr;
}

/**
 * @brief Release a parser session, its quota and its plan reference.
 * @param[in] data Session owned by the command being deleted.
 */
static void delete_parser(ClientData data) {
    auto *session = static_cast<ParserSession *>(data);
    --session->plan->owner.registry->parsers;
    delete session;
}

/**
 * @brief Allocate a fresh fully qualified command name without replacing Tcl commands.
 * @param[in] interp Interpreter in which to check command availability.
 * @param[in] kind Static Tcl command stem.
 * @return Unused fully qualified name.
 * @throws Error The command identity space is exhausted.
 */
static std::string command_name(Tcl_Interp *interp, const char *kind) {
    static std::atomic<uint64_t> next_id{1};
    char name[64];
    for (;;) {
        auto id = next_id.load();
        if (id == std::numeric_limits<uint64_t>::max()) {
            throw Error("LIMIT", "chat command identity space exhausted");
        }
        if (!next_id.compare_exchange_weak(id, id + 1)) {
            continue;
        }
        std::snprintf(name, sizeof(name), "::llama%s%llu", kind,
            static_cast<unsigned long long>(id));
        if (!Tcl_FindCommand(interp, name, nullptr, TCL_GLOBAL_ONLY)) {
            return name;
        }
    }
}

/**
 * @brief Dispatch $parser feed responseBytes, finish status, and close.
 * @param[in] data Session attached to the invoked Tcl command.
 * @param[in,out] interp Owning interpreter and result destination.
 * @param[in] objc Number of borrowed Tcl words.
 * @param[in] objv Command, exact method and optional argument.
 * @retval TCL_OK One event or the empty close result.
 * @retval TCL_ERROR Structured PARSER failure or Tcl arity error.
 * @par Execution cycle
 * Synchronous on the owning thread, with borrowed arguments. Feed and finish
 * invoke no Tcl scripts. Close uses Tcl command deletion. A successful finish
 * emits one event and keeps the command live for explicit cleanup.
 */
static int parser_cmd(ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    auto &session = *static_cast<ParserSession *>(data);
    try {
        if (interp != session.plan->owner.interp ||
            Tcl_GetCurrentThread() != session.plan->owner.thread) {
            throw Error("HANDLE", "chat parser belongs to another interpreter or thread");
        }
        if (objc < 2) {
            Tcl_WrongNumArgs(interp, 1, objv, "feed|finish|close ?arg ...?");
            return TCL_ERROR;
        }
        const auto method = read_text(objv[1], 32);
        if (method == "close") {
            if (objc != 2) {
                Tcl_WrongNumArgs(interp, 2, objv, "");
                return TCL_ERROR;
            }
            if (Tcl_DeleteCommandFromToken(interp, session.command) != TCL_OK) {
                throw Error("HANDLE", "cannot resolve the current chat parser command");
            }
            Tcl_ResetResult(interp);
            return TCL_OK;
        }
        if (method != "feed" && method != "finish") {
            throw Error("INPUT", "expected feed, finish or close");
        }
        if (objc != 3) {
            Tcl_WrongNumArgs(interp, 2, objv,
                method == "feed" ? "responseBytes" : "complete|truncated|cancelled");
            return TCL_ERROR;
        }
        if (session.done) {
            throw Error("STATE", "chat parser has already emitted its terminal event");
        }
        if (method == "feed") {
            return observe(interp, session, "preview", objv[2]);
        }
        const auto status = read_text(objv[2], 32);
        if (status != "complete" && status != "truncated" && status != "cancelled") {
            throw Error("INPUT", "expected complete, truncated or cancelled");
        }
        return observe(interp, session, status, nullptr);
    } catch (const Error &error) {
        return fail(interp, "PARSER", error.reason, error.what());
    } catch (const std::exception &error) {
        return fail(interp, "PARSER", "NATIVE", error.what());
    } catch (...) {
        return fail(interp, "PARSER", "NATIVE", "unknown chat parser failure");
    }
}

/**
 * @brief Publish an empty session that retains its native plan.
 * @param[in,out] interp Owning interpreter and result destination.
 * @param[in] plan Reference to the native plan, retained by the session.
 * @retval TCL_OK New session command name.
 * @throws Error Session quota or command publication failed.
 */
static int publish_parser(Tcl_Interp *interp, const std::shared_ptr<const Plan> &plan) {
    if (plan->owner.registry->parsers >= parser_limit) {
        throw Error("LIMIT", "the interpreter already owns 32 live chat parsers");
    }
    auto session = std::make_unique<ParserSession>();
    session->plan = plan;
    const auto name = command_name(interp, "Parser");
    const TclValue result(new_text(name));
    session->command = Tcl_CreateObjCommand(interp, name.c_str(), parser_cmd,
        session.get(), delete_parser);
    if (!session->command) {
        throw Error("HANDLE", "could not publish the chat parser command");
    }
    ++plan->owner.registry->parsers;
    session.release();
    Tcl_SetObjResult(interp, result.value);
    return TCL_OK;
}

/**
 * @brief Dispatch textual plan methods and MTMD profile visual prepare.
 * @param[in] data Tcl command record containing the plan reference.
 * @param[in,out] interp Owning interpreter and result destination.
 * @param[in] objc Number of borrowed Tcl words.
 * @param[in] objv Command, exact subcommand, and method arguments.
 * @retval TCL_OK Diagnostic, tokens, parse result, session name or empty close result.
 * @retval TCL_ERROR Structured advanced failure or Tcl arity error.
 * @par Processing flow
 * - P1. Check command affinity and resolve the exact method name.
 * - P2. Dispatch against the retained plan and its requested policy.
 * @par Execution cycle
 * Synchronous Tcl dispatch on the owning thread. Close releases the command's
 * reference. A session can keep the plan and model live afterwards.
 */
static int plan_cmd(ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    const auto &entry = *static_cast<PlanCommand *>(data);
    const auto retained = entry.plan;
    const auto &plan = *retained;
    const char *stage = "PLAN";
    try {
        // --- P1. Validate affinity and method syntax
        if (interp != plan.owner.interp || Tcl_GetCurrentThread() != plan.owner.thread) {
            throw Error("HANDLE", "chat plan belongs to another interpreter or thread");
        }
        if (objc < 2) {
            Tcl_WrongNumArgs(interp, 1, objv, "info|tokenize|parse|parser|close ?arg ...?");
            return TCL_ERROR;
        }
        const auto command = read_text(objv[1], 32);

        // --- P2. Dispatch the validated method and its options
        if (command == "info" || command == "close") {
            if (objc != 2) {
                Tcl_WrongNumArgs(interp, 2, objv, "");
                return TCL_ERROR;
            }
            if (command == "info") {
                Tcl_SetObjResult(interp, Tcl_DuplicateObj(plan.info.value));
                return TCL_OK;
            }
            if (Tcl_DeleteCommandFromToken(interp, plan.owner.command) != TCL_OK) {
                throw Error("HANDLE", "cannot resolve the current chat plan command");
            }
            Tcl_ResetResult(interp);
            return TCL_OK;
        }
#ifdef TCLLLAMA_STATIC_MTMD
        if (command == "prepare") {
            stage = "PREPARE";
            if (objc != 3) {
                Tcl_WrongNumArgs(interp, 2, objv, "projector");
                return TCL_ERROR;
            }
            if (plan.images.empty()) {
                throw Error("MODALITY", "prepare requires a visual plan");
            }
            return tclllama_vision_prepare(interp, objv[2], plan.owner.identity, visual_parts(plan));
        }
        if (!plan.images.empty()) {
            throw Error("MODALITY", "visual plans support info, prepare and close");
        }
#endif
        if (command == "tokenize") {
            stage = "TOKENIZE";
            if (objc != 2 && objc != 4) {
                Tcl_WrongNumArgs(interp, 2, objv, "?-policy structured|literal|flatSpecial?");
                return TCL_ERROR;
            }
            if (objc == 4 && read_text(objv[2], 32) != "-policy") {
                throw Error("INPUT", "expected -policy");
            }
            return plan_tokenize(interp, plan, objc == 4 ? read_text(objv[3], 32) : "structured");
        }
        if (command == "parse") {
            stage = "PARSE";
            if (objc != 3) {
                Tcl_WrongNumArgs(interp, 2, objv, "responseBytes");
                return TCL_ERROR;
            }
            return parse_response(interp, plan.parser, objv[2]);
        }
        if (command == "parser") {
            stage = "PARSER";
            if (objc != 2) {
                Tcl_WrongNumArgs(interp, 2, objv, "");
                return TCL_ERROR;
            }
            return publish_parser(interp, retained);
        }
        throw Error("INPUT", "expected info, tokenize, parse, parser or close");
    } catch (const Error &error) {
        return fail(interp, stage, error.reason, error.what());
    } catch (const std::exception &error) {
        return fail(interp, stage, "NATIVE", error.what());
    } catch (...) {
        return fail(interp, stage, "NATIVE", "unknown chat plan failure");
    }
}

/**
 * @brief Transfer a complete plan to a fresh command and return its snapshot.
 * @param[in,out] interp Owning interpreter and result destination.
 * @param[in,out] plan Complete plan to register in Tcl.
 * @retval TCL_OK The diagnostic includes the new command name.
 * @throws Error No free identity or failed command publication.
 */
static int publish(Tcl_Interp *interp, const std::shared_ptr<Plan> &plan) {
    auto entry = std::make_unique<PlanCommand>();
    entry->plan = plan;
    const auto name = command_name(interp, "Plan");
    const TclValue result(Tcl_DuplicateObj(plan->info.value));
    put(result.value, "plan", new_text(name));
    plan->owner.command = Tcl_CreateObjCommand(interp, name.c_str(), plan_cmd,
        entry.get(), delete_plan);
    if (!plan->owner.command) {
        throw Error("HANDLE", "could not publish the chat plan command");
    }
    ++plan->owner.registry->live;
    plan->owner.counted = true;
    entry.release();
    Tcl_SetObjResult(interp, result.value);
    return TCL_OK;
}


// ---------- Disposable plan generation ----------

/** @brief Bound the token, context, stop-list and preview costs of one invocation. */
struct GenerateOptions {
    TextGenerationOptions native;
    std::string policy = "structured";
    bool report_requested_stop = false;
    bool policy_explicit = false;
    std::vector<std::string> stops;
    std::vector<llama_token> stop_ids;
};

/**
 * @brief Decode the advanced option dictionary and keep legacy sampling separate.
 * @param[in,out] interp Interpreter for Tcl numeric and list conversion.
 * @param[in] dict Borrowed option dictionary. It must supply max_tokens.
 * @param[in] vocab Borrowed vocabulary for validating explicit stop IDs.
 * @return Validated bound and stop settings plus a borrowed sampler dictionary.
 * @throws Error Unknown, repeated, incompatible or out-of-range options.
 */
static GenerateOptions generation_options(Tcl_Interp *interp, Tcl_Obj *dict,
    const llama_vocab *vocab) {
    GenerateOptions options;
    Tcl_Obj **items = nullptr;
    int length = 0;
    if (dict && (Tcl_ListObjGetElements(interp, dict, &length, &items) != TCL_OK ||
                    length % 2 != 0)) {
        throw Error("INPUT", "-options requires a key-value dictionary");
    }
    std::set<std::string> seen;
    for (int i = 0; i < length; i += 2) {
        const auto key = read_text(items[i], 32);
        auto *value = items[i + 1];
        if (!seen.insert(key).second) {
            throw Error("INPUT", "duplicate generation option: " + key);
        }
        if (key == "tokenization") {
            options.policy = read_text(value, 32);
            options.policy_explicit = true;
        } else if (key == "diagnostics") {
            int enabled = 0;
            if (Tcl_GetBooleanFromObj(interp, value, &enabled) != TCL_OK) {
                throw Error("INPUT", "diagnostics must be a Tcl boolean");
            }
            options.native.diagnostics = enabled != 0;
        } else if (key == "sampling") {
            int count = 0;
            Tcl_Obj **pairs = nullptr;
            if (Tcl_ListObjGetElements(interp, value, &count, &pairs) != TCL_OK ||
                count % 2 != 0) {
                throw Error("INPUT", "sampling requires a key-value dictionary");
            }
            for (int j = 0; j < count; j += 2) {
                const auto name = read_text(pairs[j], 48);
                if (name == "grammar" || name == "json_schema" || name == "num_predict") {
                    throw Error("INPUT", "sampling cannot override the plan or token budget");
                }
            }
            options.native.sampling = value;
        } else if (key == "fit_context" || key == "report_requested_stop") {
            int enabled = 0;
            if (Tcl_GetBooleanFromObj(interp, value, &enabled) != TCL_OK) {
                throw Error("INPUT", key + " requires a boolean");
            }
            if (key == "fit_context") {
                options.native.fit_context = enabled;
            } else {
                options.report_requested_stop = enabled;
            }
        } else if (key == "stops" || key == "stop_ids") {
            int count = 0;
            Tcl_Obj **entries = nullptr;
            if (Tcl_ListObjGetElements(interp, value, &count, &entries) != TCL_OK || count > 32) {
                throw Error("INPUT", "stops and stop_ids each take a list of at most 32 entries");
            }
            for (int j = 0; j < count; ++j) {
                if (key == "stops") {
                    auto marker = read_text(entries[j], 256);
                    if (marker.empty()) {
                        throw Error("INPUT", "a textual stop cannot be empty");
                    }
                    options.stops.push_back(std::move(marker));
                } else {
                    int id = 0;
                    if (Tcl_GetIntFromObj(interp, entries[j], &id) != TCL_OK ||
                        id < 0 || id >= llama_vocab_n_tokens(vocab)) {
                        throw Error("INPUT", "stop_ids must contain vocabulary IDs");
                    }
                    options.stop_ids.push_back(id);
                }
            }
        } else {
            int *target = nullptr;
            int maximum = 0;
            if (key == "n_ctx") {
                target = &options.native.context;
                maximum = static_cast<int>(token_limit);
            } else if (key == "n_batch" || key == "n_ubatch") {
                target = key == "n_batch" ? &options.native.batch : &options.native.ubatch;
                maximum = 2048;
            } else if (key == "n_threads" || key == "n_threads_batch") {
                target = key == "n_threads" ? &options.native.threads : &options.native.batch_threads;
                maximum = 256;
            } else if (key == "max_tokens") {
                target = &options.native.max_tokens;
                maximum = static_cast<int>(response_limit);
            } else {
                throw Error("INPUT", "unknown generation option: " + key);
            }
            if (Tcl_GetIntFromObj(interp, value, target) != TCL_OK || *target <= 0 ||
                *target > maximum) {
                throw Error("INPUT", key + " must be a positive integer within its allowed range");
            }
        }
    }
    if (!options.native.max_tokens) {
        throw Error("INPUT", "max_tokens is required");
    }
    if (options.native.ubatch > options.native.batch) {
        throw Error("INPUT", "n_ubatch cannot exceed n_batch");
    }
    return options;
}

/**
 * @brief Build the plan grammar using the pinned trigger and grammar interfaces.
 * @param[in] plan Source of grammar, triggers and exact assistant generation prefix.
 * @param[in] vocab Vocabulary pinned by the plan.
 * @param[in,out] resolved Preserved IDs and resolved grammar trigger list.
 * @return Owned grammar or null when the plan is unrestricted.
 * @throws Error Incompatible restriction, unrepresentable prefix or native failure.
 * @note Only active grammars advance through the template's assistant prefix.
 * Lazy grammars do not accept any prompt IDs before the first generated token.
 */
static std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>
make_plan_grammar(const Plan &plan, const llama_vocab *vocab, common_params_sampling &resolved) {
    const auto &restriction = plan.restrictions;
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> grammar(
        nullptr, llama_sampler_free);
    if (restriction.grammar.empty()) {
        if (restriction.lazy || !restriction.triggers.empty()) {
            throw Error("UNSUPPORTED", "grammar triggers require a grammar");
        }
        return grammar;
    }
    if (!restriction.lazy) {
        if (!restriction.triggers.empty()) {
            throw Error("UNSUPPORTED", "active grammar cannot have lazy triggers");
        }
        grammar.reset(llama_sampler_init_grammar(vocab, restriction.grammar.c_str(), "root"));
        if (!grammar) {
            throw Error("NATIVE", "could not initialize active plan grammar");
        }
        const auto &prefix = plan.parser.native.generation_prompt.text;
        if (!prefix.empty()) {
            const auto input = common_chat_input_tokenize(vocab, prefix);
            if (input.tokens.front() == LLAMA_TOKEN_NULL) {
                throw Error("UNSUPPORTED", "cannot advance active grammar through assistant prefix");
            }
            for (const auto id : input.tokens) {
                if (id != LLAMA_TOKEN_NULL) {
                    if (llama_vocab_is_eog(vocab, id)) {
                        throw Error("UNSUPPORTED", "active grammar prefix contains an end token");
                    }
                    llama_sampler_accept(grammar.get(), id);
                }
            }
        }
        return grammar;
    }

    resolved.grammar_lazy = true;
    common_sampling_add_grammar_triggers(resolved, vocab, restriction.triggers);
    std::set<llama_token> ids;
    std::vector<std::string> patterns;
    for (const auto &trigger : resolved.grammar_triggers) {
        switch (trigger.type) {
            case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                if (trigger.token < 0 || trigger.token >= llama_vocab_n_tokens(vocab) ||
                    llama_vocab_is_eog(vocab, trigger.token) ||
                    !resolved.preserved_tokens.count(trigger.token)) {
                    throw Error("UNSUPPORTED", "grammar trigger ID must be a preserved token");
                }
                ids.insert(trigger.token);
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                patterns.push_back(regex_escape(trigger.value));
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                patterns.push_back(trigger.value);
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: {
                std::string pattern = trigger.value;
                if (pattern.empty() || pattern.front() != '^') {
                    pattern.insert(0, "^");
                }
                if (pattern.back() != '$') {
                    pattern += '$';
                }
                patterns.push_back(std::move(pattern));
                break;
            }
            default:
                throw Error("UNSUPPORTED", "unknown lazy grammar trigger type");
        }
    }
    const std::vector<llama_token> tokens(ids.begin(), ids.end());
    std::vector<const char *> views;
    for (const auto &pattern : patterns) {
        views.push_back(pattern.c_str());
    }
    grammar.reset(llama_sampler_init_grammar_lazy_patterns(vocab, restriction.grammar.c_str(),
        "root", views.data(), views.size(), tokens.data(), tokens.size()));
    if (!grammar) {
        throw Error("NATIVE", "could not initialize lazy plan grammar");
    }
    return grammar;
}

/**
 * @brief Exclude controls that cannot reach the parser in a required tool plan.
 * @param[in] plan Retained tool and grammar policy.
 * @param[in] vocab Vocabulary of the model retained by the plan.
 * @param[in] resolved Native preserved-token policy.
 * @param[in] stops Explicit terminal IDs selected by the caller.
 * @return Vocabulary IDs to mask before selection.
 * @note An active grammar can admit a control's spelling as ordinary text
 * even when the transport cannot pass that ID to the parser. EOG, preserved
 * IDs and explicit stops retain their existing handling.
 */
static std::vector<llama_token> excluded_tool_controls(const Plan &plan,
    const llama_vocab *vocab, const common_params_sampling &resolved,
    const std::vector<llama_token> &stops) {
    if (plan.parser.tool_choice != COMMON_CHAT_TOOL_CHOICE_REQUIRED ||
        plan.restrictions.lazy || plan.restrictions.grammar.empty()) {
        return {};
    }
    std::vector<llama_token> excluded;
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        if (llama_vocab_is_control(vocab, id) && !llama_vocab_is_eog(vocab, id) &&
            !resolved.preserved_tokens.count(id) &&
            std::find(stops.begin(), stops.end(), id) == stops.end()) {
            excluded.push_back(id);
        }
    }
    return excluded;
}

/* ========================================================================
 * Module: GeneratedResponse
 * Description: Bound native response bytes and distinguish transport stops from parser framing.
 * Public API: Constructor, push, scan, and project.
 * Internal groups: Stop matching, JSON lexical boundary, and PEG projection.
 * State: Owned response, native token map, and monotonic scan and UTF-8 offsets.
 * Dependencies: Native vocabulary and strict N3A response parser.
 * Lifecycle: Local to one invocation, with at most 64 KiB of response bytes.
 * Restrictions: JSON suppression applies to catalogued tool and schema plans.
 * ========================================================================
 */
/** @brief Match transport stops while retaining the parser's exact UTF-8 input. */
class GeneratedResponse {
    const ParserPolicy &policy; ///< Parser borrowed from the retained plan.
    common_chat_input wire; ///< Native bytes and byte-indexed token identities.
    std::vector<std::string> stops; ///< Sorted unique transport markers.
    const std::vector<std::string> &requested_stops; ///< Stops requested for this call.
    size_t cursor = 0; ///< Byte boundary before pending or hidden transport.
    size_t valid = 0; ///< Last UTF-8 scalar boundary at or before cursor.
    size_t depth = 0; ///< JSON container nesting while filtering stops.
    bool quoted = false; ///< Inside a JSON string.
    bool escaped = false; ///< Next byte is escaped within that string.
    bool stopped = false; ///< A full marker ended the response.
    bool requested_stop = false; ///< A caller stop ended the response outside framing.
    bool structured_json; ///< JSON lexical regions apply to the response.
    bool thinking = false; ///< Inside Qwen thinking framing.
    bool schema_start = true; ///< A quoted or container schema root may start.
    bool in_tool = false; ///< Inside a Qwen tool envelope.

    /**
     * @brief Return true for a terminator that must stay in the parser input.
     * @param[in] marker Exact stop spelling.
     * @return True for an accredited, response-internal closing tag.
     */
    bool keep_closer(std::string_view marker) const {
        return policy.family == TemplateFamily::qwen_3 &&
            (marker == "</think>" || (in_tool && marker == "</tool_call>"));
    }

  public:
    /**
     * @brief Build a bounded matcher for the union of native and explicit stop strings.
     * @param[in] parser Retained parser determining JSON and framing rules.
     * @param[in] native Template-declared transport markers.
     * @param[in] explicit_stops Caller markers, copied for this invocation.
     * @throws Error A stop exceeds the matcher limits or overlaps protected framing.
     * @note Each parallel Qwen closing tag is response framing, including
     * when the caller lists that exact spelling as a stop.
     */
    GeneratedResponse(const ParserPolicy &parser, const std::vector<std::string> &native,
        const std::vector<std::string> &explicit_stops)
        : policy(parser), stops(native), requested_stops(explicit_stops),
          structured_json(parser.response_schema || !parser.tool_names.empty()) {
        stops.insert(stops.end(), explicit_stops.begin(), explicit_stops.end());
        std::sort(stops.begin(), stops.end());
        stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
        if (stops.size() > 32) {
            throw Error("LIMIT", "the combined stop list exceeds 32 markers");
        }
        for (const auto &marker : stops) {
            if (marker.empty() || marker.size() > 256) {
                throw Error("INPUT", "textual stops require 1..256 UTF-8 bytes");
            }
            if (policy.family == TemplateFamily::qwen_3) {
                for (const std::string_view tag : {"<think>", "</think>", "<tool_call>",
                         "</tool_call>"}) {
                    if ((tag.substr(0, marker.size()) == marker ||
                            marker.find(tag) != std::string::npos) &&
                        !(marker == tag && (tag == "</think>" || tag == "</tool_call>"))) {
                        throw Error("INPUT", "textual stop overlaps Qwen response framing");
                    }
                }
            }
            if (policy.response_schema &&
                (std::string_view("```json").find(marker) != std::string_view::npos ||
                    marker.find("```") != std::string_view::npos)) {
                throw Error("INPUT", "textual stop overlaps a JSON code fence");
            }
        }
        if (policy.family == TemplateFamily::qwen_3 && policy.parallel_tools) {
            stops.erase(std::remove(stops.begin(), stops.end(), "</tool_call>"), stops.end());
        }
        const auto &prefix = policy.native.generation_prompt.text;
        const auto open = prefix.rfind("<think>");
        const auto close = prefix.rfind("</think>");
        thinking = policy.family == TemplateFamily::qwen_3 && open != std::string::npos &&
            (close == std::string::npos || open > close);
    }

    /**
     * @brief Append the bounded native spelling of a decoded token.
     * @param[in] vocab Vocabulary retained by the plan.
     * @param[in] id Decoded token.
     * @param[in] preserved Whether its special spelling belongs to parser input.
     * @return True if the piece fit in full.
     */
    bool push(const llama_vocab *vocab, llama_token id, bool preserved) {
        const auto piece = common_token_to_piece(vocab, id, preserved);
        if (piece.size() > response_limit - wire.size()) {
            return false;
        }
        wire.append(piece, id);
        return true;
    }

    /**
     * @brief Advance a byte boundary with earliest, then longest, stop selection.
     * @param[in] final Resolve tentative marker prefixes at end of input.
     * @return True when a full marker terminates the response.
     * @throws Error Malformed UTF-8 before the parser boundary.
     *
     * @par Processing flow
     * - P1. Protect structural JSON and track its strings and escapes.
     * - P2. Hold a possible longer stop at the same start until it resolves.
     * - P3. Record the Unicode boundary of what can be shown or parsed.
     */
    bool scan(bool final) {
        const std::string_view bytes(wire.text);
        if (stops.empty()) {
            cursor = bytes.size();
            valid = complete_utf8_prefix(bytes, valid);
            return false;
        }
        while (!stopped && cursor < bytes.size()) {
            const auto rest = bytes.substr(cursor);
            const char ch = rest.front();
            // --- P1. Recognize framing before opening a JSON lexical region
            std::string_view frame;
            if (ch == '<' && policy.family == TemplateFamily::qwen_3 && !quoted && depth == 0) {
                for (const std::string_view tag : {"<think>", "</think>", "<tool_call>",
                         "</tool_call>"}) {
                    if (rest.substr(0, tag.size()) == tag) {
                        frame = tag;
                        break;
                    }
                    if (!final && rest.size() < tag.size() && tag.substr(0, rest.size()) == rest) {
                        valid = complete_utf8_prefix(bytes.substr(0, cursor), valid);
                        return false;
                    }
                }
            }
            if (!quoted && depth == 0 && structured_json && !thinking &&
                ((policy.response_schema && schema_start) || in_tool ||
                    policy.family == TemplateFamily::llama_3)) {
                if (ch == '{' || ch == '[') {
                    depth = 1;
                    ++cursor;
                    continue;
                }
                if (policy.response_schema && schema_start && ch == '"') {
                    quoted = true;
                    ++cursor;
                    continue;
                }
            } else if (quoted || depth) {
                if (quoted) {
                    if (escaped) {
                        escaped = false;
                    } else if (ch == '\\') {
                        escaped = true;
                    } else if (ch == '"') {
                        quoted = false;
                        if (!depth) {
                            schema_start = false;
                        }
                    }
                } else if (ch == '"') {
                    quoted = true;
                } else if (ch == '{' || ch == '[') {
                    ++depth;
                } else if (ch == '}' || ch == ']') {
                    --depth;
                    if (!depth) {
                        schema_start = false;
                    }
                }
                ++cursor;
                continue;
            }

            // --- P2. Resolve stops only outside JSON documents
            const auto stop = match_text_stop(rest.data(), rest.size(), stops, final);
            if (stop.pending) {
                break;
            }
            const auto match = stop.full;
            if (match) {
                if (keep_closer(*match)) {
                    cursor += match->size();
                } else {
                    requested_stop = std::find(requested_stops.begin(), requested_stops.end(),
                        *match) != requested_stops.end();
                }
                stopped = true;
                break;
            }

            if (!frame.empty()) {
                if (frame == "<think>" || frame == "</think>") {
                    thinking = frame == "<think>";
                } else {
                    in_tool = frame == "<tool_call>";
                }
                cursor += frame.size();
            } else {
                ++cursor;
            }
        }

        // --- P3. Commit only complete, observable UTF-8
        valid = complete_utf8_prefix(bytes.substr(0, cursor), valid);
        return stopped;
    }

    /** @brief Report whether an explicit stop ended the response. */
    bool stopped_by_request() const {
        return requested_stop;
    }

    /**
     * @brief Parse a snapshot at the current observable boundary.
     * @param[in] complete Require strict EOF and full structural integrity.
     * @return Owned assistant message.
     */
    common_chat_msg project(bool complete) const {
        size_t mapped = valid;
        if (mapped < wire.size() && wire.tokens[mapped] == LLAMA_TOKEN_NULL) {
            while (mapped && wire.tokens[--mapped] == LLAMA_TOKEN_NULL) {
            }
        }
        return project_response(policy, std::string_view(wire.text).substr(0, valid),
            complete, wire.tokens.data(), mapped);
    }

    /**
     * @brief Measure the parser-visible portion of the current response.
     * @return Number of complete UTF-8 bytes available to the parser.
     */
    size_t visible() const { return valid; }

    /**
     * @brief Measure the retained native pieces before transport filtering.
     * @return Number of buffered bytes, including any hidden stop marker or lookahead.
     */
    size_t buffered() const { return wire.size(); }

    /**
     * @brief Measure the unfinished UTF-8 suffix of the current parser boundary.
     * @return Length in bytes, from zero to three.
     */
    size_t pending_utf8() const { return cursor - valid; }
};

/**
 * @brief Evaluate one callback and check that its successful return permits resumption.
 * @param[in,out] interp Owning Tcl interpreter.
 * @param[in] plan Retained plan whose public command must remain live.
 * @param[in] prefix Borrowed nonempty prefix, or null to skip.
 * @param[in] argument Borrowed callback argument.
 * @return Original Tcl completion code and options, or a handle error on successful deletion.
 */
static int generation_callback(Tcl_Interp *interp, const Plan &plan, Tcl_Obj *prefix,
    Tcl_Obj *argument) {
    if (!prefix) {
        return TCL_OK;
    }
    const TclValue words(Tcl_DuplicateObj(prefix));
    Tcl_ListObjAppendElement(nullptr, words.value, argument);
    Tcl_AllowExceptions(interp);
    const int code = Tcl_EvalObjEx(interp, words.value, TCL_EVAL_DIRECT);
    if (code != TCL_OK) {
        return code;
    }
    if (Tcl_InterpDeleted(interp)) {
        return TCL_ERROR;
    }
    if (!plan.owner.command || !tclllama_chat_model_busy(interp, plan.owner.identity,
                                   plan.owner.model.get())) {
        return fail(interp, "GENERATE", "HANDLE", "plan or model deleted in generation callback");
    }
    return TCL_OK;
}

} // namespace tclllama_chat

/*
 * Function: tclllama_chat_render
 * Contract: chat_render.h, tclllama_chat_render.
 * Description: Use a selected source to render an immutable text or visual plan.
 * Processing flow:
 * - P1. Validate quota, Tcl values and the selected template.
 * - P2. Render with common/chat and check that the requested restrictions survived.
 * - P3. Copy bounded diagnostics, retain native parser state and publish the command.
 */
int tclllama_chat_render(Tcl_Interp *interp, Tcl_Obj *messages, Tcl_Obj *options,
    std::shared_ptr<const llama_model> model, LlamaModelOwner *owner) {
    using namespace tclllama_chat;
    try {
        // --- P1. Check the quota and resolve the effective source
        auto registry = registry_for(interp);
        if (registry->live >= plan_limit) {
            throw Error("LIMIT", "the interpreter already owns 32 live chat plans");
        }
        auto request = read_request(interp, messages, options);
        const auto *vocab = llama_model_get_vocab(model.get());
        if (!vocab || llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE ||
            llama_vocab_n_tokens(vocab) <= 0) {
            throw Error("MODEL", "the selected model has no usable text vocabulary");
        }
        const auto source = select_source(model.get(), request);
#ifdef TCLLLAMA_STATIC_MTMD
        if (!request.images.empty()) {
            common_chat_params native;
            ParserPolicy parser{TemplateFamily::unknown, common_chat_parser_params(native), {},
                COMMON_CHAT_TOOL_CHOICE_NONE, false, false, true};
            std::shared_ptr<Plan> plan(new Plan{{std::move(model), owner, std::move(registry), interp,
                Tcl_GetCurrentThread(), false}, {}, {}, false, TclValue(Tcl_NewDictObj()),
                std::move(parser), {}});
            collect_visual_prompt(*plan, request, source);
            describe(*plan, request, TemplateFamily::unknown, true, common_json::object(), native);
            return publish(interp, plan);
        }
#endif
        const auto family = family_for(source);
        common_chat_templates_ptr templates;
        try {
            templates = common_chat_templates_init(model.get(), source);
        } catch (const std::exception &error) {
            throw Error("TEMPLATE", error.what());
        }
        const auto caps = common_chat_templates_get_caps(templates.get());
        check_capabilities(request, family, caps);
        request.inputs.force_pure_content =
            (family == TemplateFamily::reference_text || family == TemplateFamily::unknown) &&
            request.inputs.json_schema.empty();

        // --- P2. Render once with the selected upstream policy
        if (request.reject_special_data) {
            check_special_data(request, vocab);
        }
        common_chat_params native;
        try {
            native = common_chat_templates_apply(templates.get(), request.inputs);
        } catch (const std::exception &error) {
            throw Error("TEMPLATE", error.what());
        }
        if ((request.thinking != "auto" && !native.supports_thinking) ||
            ((request.inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ||
                !request.inputs.json_schema.empty()) && native.grammar.empty())) {
            throw Error("UNSUPPORTED", "the template did not produce the requested restriction");
        }

        // --- P3. Bound and copy the render into an immutable snapshot
        const bool reasoning_in_continuation = family == TemplateFamily::qwen_3 &&
            request.tail == "continue" &&
            std::none_of(request.inputs.messages.begin(), request.inputs.messages.end() - 1,
                [](const common_chat_msg &message) { return !message.reasoning_content.empty(); });
        const bool provenance = family != TemplateFamily::unknown &&
            request.inputs.tools.empty() && !request.has_history &&
            (!request.has_reasoning || reasoning_in_continuation);
        const auto vocab_type = llama_vocab_type(vocab);
        const bool structured = provenance &&
            (vocab_type == LLAMA_VOCAB_TYPE_BPE || vocab_type == LLAMA_VOCAB_TYPE_SPM);
        ParserPolicy parser{family, common_chat_parser_params(native), {},
            request.inputs.tool_choice, request.inputs.parallel_tool_calls,
            !request.inputs.json_schema.empty(), request.inputs.force_pure_content};
        for (const auto &tool : request.inputs.tools) {
            parser.tool_names.push_back(tool.name);
        }
        std::shared_ptr<Plan> plan(new Plan{{std::move(model), owner, std::move(registry), interp,
            Tcl_GetCurrentThread(), false}, {}, {}, structured, TclValue(Tcl_NewDictObj()),
            std::move(parser), {}});
        collect_prompt(request, native, provenance, plan->prompt, plan->runs);
        describe(*plan, request, family, provenance, caps, native);
        plan->parser.native.parser = std::move(native.parser);
        plan->restrictions = {std::move(native.grammar), native.grammar_lazy,
            std::move(native.grammar_triggers), std::move(native.preserved_tokens),
            std::move(native.additional_stops)};
        return publish(interp, plan);
    } catch (const Error &error) {
        return fail(interp, "RENDER", error.reason, error.what());
    } catch (const std::exception &error) {
        return fail(interp, "RENDER", "NATIVE", error.what());
    } catch (...) {
        return fail(interp, "RENDER", "NATIVE", "unknown chat render failure");
    }
}

/*
 * Function: tclllama_generate_plan
 * Contract: chat_render.h, tclllama_generate_plan.
 * Description: Drive the retained plan and its parser from native tokens.
 * Processing flow:
 * - P1. Resolve exact Tcl command identity, model ownership and options.
 * - P2. Prepare native restrictions and run the disposable decoder.
 * - P3. Check transport and integrity separately, then emit one terminal event.
 * Execution cycle: Callbacks run on the owning Tcl thread. It is safe to rename
 * either handle. Deleting either handle aborts before another native operation.
 */
int tclllama_generate_plan(ClientData data, Tcl_Interp *interp, int objc,
    Tcl_Obj *const objv[]) {
    using namespace tclllama_chat;
    (void)data;
    if (objc < 2 || objc % 2 != 0) {
        Tcl_WrongNumArgs(interp, 1, objv, "plan ?-projector handle? ?-options dict? ?-control prefix? ?-events prefix?");
        return TCL_ERROR;
    }
    try {
        // --- P1. Resolve and retain the plan, then take the model's busy flag
        Tcl_CmdInfo info{};
        const auto token = Tcl_GetCommandFromObj(interp, objv[1]);
        if (!token || !Tcl_GetCommandInfoFromToken(token, &info) || !info.isNativeObjectProc ||
            info.objProc != plan_cmd || !info.objClientData) {
            throw Error("HANDLE", "invalid or foreign chat plan command");
        }
        const std::shared_ptr<const Plan> retained =
            static_cast<PlanCommand *>(info.objClientData)->plan;
        const auto &plan = *retained;
        if (token != plan.owner.command || plan.owner.interp != interp ||
            plan.owner.thread != Tcl_GetCurrentThread()) {
            throw Error("HANDLE", "chat plan belongs to another command, interpreter or thread");
        }
#ifdef TCLLLAMA_STATIC_MTMD
        const bool visual = !plan.images.empty();
        std::shared_ptr<VisionExecution> vision;
#else
        constexpr bool visual = false;
#endif
        const auto *model = plan.owner.model.get();
        auto *busy = tclllama_chat_model_busy(interp, plan.owner.identity, model);
        if (!busy) {
            throw Error("MODEL", "the plan's model command is unavailable");
        }
        if (*busy) {
            throw Error("BUSY", "the plan's model is in use");
        }
        // Release the retained model's busy reservation on scope exit.
        const auto release = [](bool *flag) { *flag = false; };
        const std::unique_ptr<bool, decltype(release)> operation(busy, release);
        *busy = true;

        const int64_t started = ggml_time_us();
        int64_t cancelled_at = 0;
        Tcl_Obj *projector = nullptr;
        Tcl_Obj *dict = nullptr;
        Tcl_Obj *control = nullptr;
        Tcl_Obj *events = nullptr;
        for (int i = 2; i < objc; i += 2) {
            const auto key = read_text(objv[i], 32);
            Tcl_Obj **target = nullptr;
            if (key == "-options") {
                target = &dict;
            } else if (key == "-projector") {
                target = &projector;
            } else if (key == "-control" || key == "-events") {
                int count = 0;
                if (Tcl_ListObjLength(interp, objv[i + 1], &count) != TCL_OK || !count) {
                    throw Error("INPUT", key + " requires a nonempty command prefix");
                }
                target = key == "-control" ? &control : &events;
            } else {
                throw Error("INPUT", "unknown generate_plan switch: " + key);
            }
            if (*target) {
                throw Error("INPUT", "duplicate generate_plan switch: " + key);
            }
            *target = objv[i + 1];
        }
        if (visual != (projector != nullptr)) {
            throw Error("MODALITY", visual ? "visual plans require -projector" :
                "textual plans do not accept -projector");
        }
#ifdef TCLLLAMA_STATIC_MTMD
        if (visual) {
            vision = tclllama_vision_acquire(interp, projector, plan.owner.identity);
            if (!vision) {
                return TCL_ERROR;
            }
        }
#endif
        const auto *vocab = llama_model_get_vocab(model);
        auto options = generation_options(interp, dict, vocab);
        const TclValue sampling(options.native.sampling ? options.native.sampling : Tcl_NewObj());
        options.native.sampling = sampling.value;
        if (options.policy != "structured" && options.policy != "literal" &&
            options.policy != "flatSpecial") {
            throw Error("INPUT", "unknown chat tokenization policy");
        }
        if (visual) {
            if (options.policy_explicit) {
                throw Error("MODALITY", "visual plans use their typed MTMD tokenization policy");
            }
            options.policy = "mtmd";
            options.native.diagnostics = true;
        }
        if (options.policy == "structured" && !plan.structured) {
            throw Error("UNSUPPORTED", "choose an explicit flat tokenization policy for this plan");
        }
        if (options.policy == "literal" &&
            (!plan.parser.tool_names.empty() || !plan.restrictions.grammar.empty())) {
            throw Error("UNSUPPORTED", "literal tokenization cannot carry this plan's constraints");
        }
        if (!llama_model_has_decoder(model) || llama_model_has_encoder(model) ||
            (plan.parser.family == TemplateFamily::unknown && !plan.parser.pure_content)) {
            throw Error("UNSUPPORTED", "the plan requires a decoder-only model and known parser");
        }

        // --- P2. Prepare native restrictions and execute the generation loop
        GeneratedResponse response(plan.parser, plan.restrictions.stops, options.stops);
        TextGenerationProgress progress;
        size_t sequence = 0;
        size_t last_view = 0;
        const int view_interval = std::max(8, (options.native.max_tokens + 15) / 16);
        std::unique_ptr<TclValue> prepared;
        /** @brief Invoke a Tcl callback and verify all public operation handles before resuming. */
        const auto callback = [&](Tcl_Obj *prefix, Tcl_Obj *argument) {
            const int code = generation_callback(interp, plan, prefix, argument);
#ifdef TCLLLAMA_STATIC_MTMD
            if (code == TCL_OK && !tclllama_vision_alive(vision.get())) {
                return fail(interp, "GENERATE", "HANDLE", "projector deleted in generation callback");
            }
#endif
            return code;
        };
        // Pass the decoded output count to Tcl and preserve the callback completion code.
        // A successful false reply clears keep. A malformed Boolean is a control error.
        const auto poll = [&](int generated, bool &keep) {
            keep = true;
            if (!control) {
                return TCL_OK;
            }
            const TclValue count(Tcl_NewIntObj(generated));
            const int code = callback(control, count.value);
            if (code != TCL_OK) {
                return code;
            }
            int decision = 0;
            if (Tcl_GetBooleanFromObj(interp, Tcl_GetObjResult(interp), &decision) != TCL_OK) {
                return fail(interp, "GENERATE", "CONTROL", "control must return a Tcl boolean");
            }
            keep = decision != 0;
            if (!keep) {
                cancelled_at = ggml_time_us();
            }
            return TCL_OK;
        };
        bool keep = true;
        const int ready = poll(0, keep);
        if (ready != TCL_OK) {
            return ready;
        }
        if (!keep) {
            progress.reason = "cancelled";
        } else {
            const int64_t start_prepare = ggml_time_us();
            std::vector<llama_token> ids;
            int visual_rows = 0;
            std::function<int(llama_context *)> native_prefill;
#ifdef TCLLLAMA_STATIC_MTMD
            if (vision) {
                const int code = tclllama_vision_build(interp, *vision, visual_parts(plan));
                if (code != TCL_OK) {
                    return code;
                }
                visual_rows = tclllama_vision_rows(*vision);
                prepared.reset(new TclValue(tclllama_vision_diagnostics(*vision)));
                /** @brief Use the same prepared native chunks to fill the disposable decoder. */
                native_prefill = [&](llama_context *context) {
                    return tclllama_vision_prefill(interp, *vision, context, poll, progress);
                };
            } else
#endif
            {
                ids = plan_token_ids(plan, options.policy, nullptr);
            }
            common_params_sampling resolved;
            common_sampling_add_preserved_tokens(resolved, vocab, plan.restrictions.preserved);
            for (const auto id : options.stop_ids) {
                if (resolved.preserved_tokens.count(id) && !llama_vocab_is_eog(vocab, id)) {
                    throw Error("INPUT", "stop_ids cannot suppress a preserved parser token");
                }
            }
            auto grammar = make_plan_grammar(plan, vocab, resolved);
            options.native.excluded_controls =
                excluded_tool_controls(plan, vocab, resolved, options.stop_ids);
            // Return the terminal reason for a sampled ID, or null to decode it.
            const auto classify = [&](llama_token id) -> const char * {
                if (llama_vocab_is_eog(vocab, id)) {
                    return "eog";
                }
                if (std::find(options.stop_ids.begin(), options.stop_ids.end(), id) !=
                    options.stop_ids.end()) {
                    return "stop_id";
                }
                if (llama_vocab_is_control(vocab, id) && !resolved.preserved_tokens.count(id)) {
                    return "control_token";
                }
                return nullptr;
            };
            // Track one decoded piece. Deliver a preview at a coalescing boundary and
            // return the callback completion code. Otherwise return TCL_OK.
            const auto observe = [&](llama_token id) {
                if (!response.push(vocab, id, resolved.preserved_tokens.count(id) != 0)) {
                    progress.reason = "byte_limit";
                } else if (response.scan(false)) {
                    progress.reason = "text_marker";
                }
                if (!events || progress.reason || progress.generated % view_interval != 0 ||
                    response.visible() == last_view) {
                    return TCL_OK;
                }
                const TclValue event(Tcl_NewDictObj());
                put(event.value, "event", Tcl_NewStringObj("replace", -1));
                put(event.value, "status", Tcl_NewStringObj("preview", -1));
                put_index(event.value, "sequence", ++sequence);
                put_index(event.value, "generated_tokens", progress.generated);
                put_index(event.value, "pendingUtf8", response.pending_utf8());
                put_message(event.value, response.project(false), false);
                last_view = response.visible();
                return callback(events, event.value);
            };
            progress.prepare_us = ggml_time_us() - start_prepare;
            const int code = tclllama_decode_plan(interp, model, ids, visual_rows, native_prefill, options.native,
                std::move(grammar), classify, poll, observe, progress);
            if (code != TCL_OK) {
                return code;
            }
        }

#ifdef TCLLLAMA_STATIC_MTMD
        if (vision) {
            const auto release_start = ggml_time_us();
            tclllama_vision_release_chunks(*vision);
            progress.release_us += ggml_time_us() - release_start;
        }
#endif
        // --- P3. Finalize the parser after disposable native resources were released
        response.scan(true);
        if (options.report_requested_stop && response.stopped_by_request() &&
            std::string_view(progress.reason) != "cancelled") {
            progress.reason = "requested_stop";
        }
        const std::string_view reason(progress.reason);
        const bool cancelled = reason == "cancelled";
        bool complete = !response.pending_utf8() &&
            (reason == "eog" || reason == "stop_id" || reason == "text_marker" || reason == "requested_stop");
        common_chat_msg message;
        if (complete) {
            try {
                message = response.project(true);
            } catch (const Error &error) {
                if (std::string_view(error.reason) != "INTEGRITY") {
                    throw;
                }
                complete = false;
            }
        }
        if (!complete) {
            message = response.project(false);
        }
        const TclValue result(Tcl_NewDictObj());
        const TclValue prefill(Tcl_NewDictObj());
        put_index(prefill.value, "rows", progress.rows);
        put_index(prefill.value, "text_tokens", progress.rows - progress.image_rows);
        put_index(prefill.value, "image_rows", progress.image_rows);
        put_index(prefill.value, "positions", progress.positions);
        put_index(prefill.value, "batches", progress.batches);
        put_index(prefill.value, "n_ctx", progress.context);
        put_index(prefill.value, "n_batch", progress.batch);
        put_index(prefill.value, "n_ubatch", progress.ubatch);
        if (progress.context > 0) {
            put_index(prefill.value, "n_threads", progress.threads);
            put_index(prefill.value, "n_threads_batch", progress.batch_threads);
        }
        put_index(prefill.value, "reserved", options.native.max_tokens);
        put(prefill.value, "policy", new_text(options.policy));
        put(result.value, "prefill", prefill.value);
        put(result.value, "status",
            Tcl_NewStringObj(complete ? "complete" : cancelled ? "cancelled" : "truncated", -1));
        put(result.value, "reason", new_text(reason));
        if (progress.sampled_stop_id != LLAMA_TOKEN_NULL) {
            put(result.value, "sampled_stop_id", Tcl_NewIntObj(progress.sampled_stop_id));
        }
        put_index(result.value, "generated_tokens", progress.generated);
        put_index(result.value, "buffered_bytes", response.buffered());
        put_index(result.value, "parser_bytes", response.visible());
        put_message(result.value, message, complete);
        if (options.native.diagnostics) {
            const TclValue metrics(Tcl_NewDictObj());
            put(metrics.value, "prepare_us", Tcl_NewWideIntObj(progress.prepare_us));
            put(metrics.value, "context_create_us", Tcl_NewWideIntObj(progress.context_create_us));
            put(metrics.value, "encode_us", Tcl_NewWideIntObj(progress.encode_us));
            put(metrics.value, "prefill_us", Tcl_NewWideIntObj(progress.prefill_us));
            put(metrics.value, "generation_us", Tcl_NewWideIntObj(progress.generation_us));
            put(metrics.value, "release_us", Tcl_NewWideIntObj(progress.release_us));
            if (cancelled_at) {
                put(metrics.value, "cancelObserved_us", Tcl_NewWideIntObj(cancelled_at - started));
                put(metrics.value, "cancelToResult_us", Tcl_NewWideIntObj(ggml_time_us() - cancelled_at));
            }
            put(metrics.value, "logitsSha256", new_text(progress.logits_sha256));
            const TclValue generated(Tcl_NewListObj(0, nullptr));
            for (const auto id : progress.generated_ids) {
                append(generated.value, Tcl_NewIntObj(id));
            }
            put(metrics.value, "generatedIds", generated.value);
            if (visual) {
                const TclValue slots(Tcl_NewListObj(0, nullptr));
                for (const auto slot : progress.image_slots) {
                    append(slots.value, Tcl_NewIntObj(slot));
                }
                put(metrics.value, "imageSlots", slots.value);
                if (prepared) {
                    put(metrics.value, "prepared", prepared->value);
                }
            }
            put(result.value, "diagnostics", metrics.value);
        }
        if (events) {
            const TclValue event(Tcl_DuplicateObj(result.value));
            put(event.value, "event", Tcl_NewStringObj("done", -1));
            put_index(event.value, "sequence", ++sequence);
            put_index(event.value, "pendingUtf8", response.pending_utf8());
            const int code = callback(events, event.value);
            if (code != TCL_OK) {
                return code;
            }
        }
        Tcl_SetObjResult(interp, result.value);
        return TCL_OK;
    } catch (const Error &error) {
        return fail(interp, "GENERATE", error.reason, error.what());
    } catch (const std::exception &error) {
        return fail(interp, "GENERATE", "NATIVE", error.what());
    } catch (...) {
        return fail(interp, "GENERATE", "NATIVE", "unknown plan generation failure");
    }
}
