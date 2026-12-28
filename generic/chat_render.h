/**
 * ========================================================================
 * @file chat_render.h
 * @brief Bridge the model owner and the opt-in Tcl render implementation.
 * Project: Tcl-Llama
 * Module: Advanced text chat
 * License: MIT (repository LICENSE).
 * Public API: Internal to the binding.
 * Dependencies: Tcl Stubs, C++11, and the pinned model ABI.
 * Lifecycle: Plan and parser commands keep their shared native plan and model live.
 * Restrictions: Use on the owning interpreter thread.
 * ========================================================================
 */
#ifndef TCLLLAMA_CHAT_RENDER_H
#define TCLLLAMA_CHAT_RENDER_H

#include <cstdint>
#include <functional>
#include <string>
#include <memory>
#include <vector>

#include <tcl.h>

#include "llama.h"

struct LlamaModelOwner;

/**
 * @brief Validate and render a conversation into a new immutable text plan.
 * @param[in,out] interp Owning Tcl interpreter and result destination.
 * @param[in] messages Borrowed conversation list.
 * @param[in] options Borrowed options dictionary, or null for defaults.
 * @param[in] model Retained native model whose lifetime covers the render and plan.
 * @param[in,out] owner Identity kept live by the model reference.
 * @retval TCL_OK The result describes the render and contains the new plan command.
 * @retval TCL_ERROR The structured RENDER error leaves no plan command live.
 */
int tclllama_chat_render(Tcl_Interp *interp, Tcl_Obj *messages, Tcl_Obj *options,
    std::shared_ptr<const llama_model> model, LlamaModelOwner *owner);

/** @brief Requested bounds and borrowed call-local sampler options. */
struct TextGenerationOptions {
    int context = 4096;
    int batch = 512;
    int ubatch = 0;
    int threads = 0;
    int batch_threads = 0;
    int max_tokens = 0;
    bool fit_context = false; ///< Reduce the output cap to the space after prefill.
    Tcl_Obj *sampling = nullptr;
    bool diagnostics = false; ///< Copy native IDs and the final prefill logits digest.
    bool infill = false; ///< Add the validated FIM sampler before final selection.
    const char *error_stage = "GENERATE"; ///< Constant Tcl error category.
    std::vector<llama_token> excluded_controls; ///< Controls incompatible with parser delivery.
};

/** @brief Effective capacity and successful native work on sequence zero. */
struct TextGenerationProgress {
    int context = 0;
    int batch = 0;
    int ubatch = 0;
    int threads = 0;
    int batch_threads = 0;
    int image_rows = 0;
    int rows = 0;
    int batches = 0;
    int generated = 0;
    llama_token sampled_stop_id = LLAMA_TOKEN_NULL;
    const char *reason = nullptr;
    int positions = 0;
    std::vector<llama_token> generated_ids;
    std::vector<int> image_slots;
    std::string logits_sha256;
    int64_t prepare_us = 0;
    int64_t context_create_us = 0;
    int64_t encode_us = 0;
    int64_t prefill_us = 0;
    int64_t generation_us = 0;
    int64_t release_us = 0;
};

/**
 * @brief Resolve the retained native model and the flag used by sibling operations.
 * @param[in] interp Owning interpreter.
 * @param[in,out] owner Identity kept live by the caller.
 * @param[in] model Expected native model of that owner.
 * @return Borrowed busy flag for a live matching model, or null otherwise.
 */
bool *tclllama_chat_model_busy(Tcl_Interp *interp, LlamaModelOwner *owner,
    const llama_model *model);

#ifdef TCLLLAMA_STATIC_COMMON
/**
 * @brief Execute one disposable text, FIM or visual decoder invocation.
 * @param[in,out] interp Owning Tcl interpreter and diagnostic destination.
 * @param[in] model Retained decoder-only model locked by the caller.
 * @param[in] prompt Native token IDs for a textual plan.
 * @param[in] visual_rows Validated row and position count for a visual plan.
 * @param[in] prefill Optional visual prefill using already prepared native chunks.
 * @param[in] options Validated numeric options and borrowed sampling dictionary.
 * @param[in] grammar Owned native grammar to consume, or null.
 * @param[in] classify Set a terminal reason for an ID to skip its decode.
 * @param[in] checkpoint Poll between safe stages and before sampling. False cancels.
 * @param[in] observe Consume an ID after decode. Can set a terminal reason.
 * @param[in,out] progress Counters updated before the respective callbacks.
 * @return Tcl completion code, propagating callback return options unchanged.
 * @throws std::exception Allocation failures. Owned native resources are released
 * before returning or unwinding, including if a callback deletes a command.
 */
int tclllama_decode_plan(Tcl_Interp *interp, const llama_model *model,
    const std::vector<llama_token> &prompt, int visual_rows,
    const std::function<int(llama_context *)> &prefill, const TextGenerationOptions &options,
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> grammar,
    const std::function<const char *(llama_token)> &classify,
    const std::function<int(int, bool &)> &checkpoint,
    const std::function<int(llama_token)> &observe, TextGenerationProgress &progress);
#endif

/**
 * @brief Run llama::generate_plan plan ?-projector handle? ?-options dict? ?-control prefix? ?-events prefix?.
 * @param[in] data Unused Tcl client data.
 * @param[in,out] interp Owning interpreter and result destination.
 * @param[in] objc Number of command words.
 * @param[in] objv Borrowed Tcl command words.
 * @retval TCL_OK Result with message, integrity status, termination reason and counters.
 * @retval TCL_ERROR An invalid invocation, resource, native operation or callback.
 * Other callback return codes and their Tcl options can propagate. Callbacks run
 * synchronously while the retained model is busy. Native state is disposable.
 */
int tclllama_generate_plan(ClientData data, Tcl_Interp *interp, int objc,
    Tcl_Obj *const objv[]);

/**
 * @brief Poll the trusted checkpoint of a disposable native invocation.
 * @param[in,out] interp Interpreter that owns the operation.
 * @param[in] phase Static engine boundary name.
 * @return Whether execution may continue.
 * Call only on the owning interpreter thread.
 */
extern "C" bool tclllama_execution_checkpoint(Tcl_Interp *interp, const char *phase);

#endif
