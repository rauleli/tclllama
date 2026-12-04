/**
 * ========================================================================
 * @file vision_media.h
 * @brief Declare the native media handle boundary of the MTMD profile.
 * Project: Tcl-Llama
 * Module: Vision media
 * License: MIT (repository LICENSE).
 * Public API: Internal to the binding.
 * Dependencies: Tcl Stubs and the pinned MTMD ABI.
 * Lifecycle: Commands and retained references jointly own native media.
 * Restrictions: Use on the interpreter's owning thread.
 * ========================================================================
 */
#ifndef TCLLLAMA_VISION_MEDIA_H
#define TCLLLAMA_VISION_MEDIA_H

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include <tcl.h>

struct llama_context;
struct llama_model;
struct TextGenerationProgress;
struct VisionExecution;
struct mtmd_bitmap;
struct LlamaModelOwner;

constexpr size_t vision_image_limit = 4;

/** @brief Borrow one verified prompt range or one image appearance during prepare. */
struct VisionPart {
    const char *text;
    size_t length;
    bool parse_special;
    const mtmd_bitmap *image;
};

/**
 * @brief Prepare an ordered visual plan without creating a decoder context.
 * @param[in,out] interp Owner interpreter and destination for copied diagnostics.
 * @param[in] name Local projector command name.
 * @param[in] owner Model owner retained by the plan.
 * @param[in] parts Plan-owned text ranges and immutable images in prompt order.
 * @retval TCL_OK Copied chunk, token, row, and position diagnostics.
 * @retval TCL_ERROR Structured TCLLLAMA ADVANCED PREPARE diagnostic.
 * @par Ownership
 * The call borrows plan data synchronously and releases all native chunks.
 */
int tclllama_vision_prepare(Tcl_Interp *interp, Tcl_Obj *name, LlamaModelOwner *owner,
    const std::vector<VisionPart> &parts);

/**
 * @brief Keep a live projector through generation, including its Tcl callbacks.
 * @param[in,out] interp Owner interpreter.
 * @param[in] name Local projector command name.
 * @param[in] owner Model identity already busy on behalf of generation.
 * @return Reserved execution or empty with a Tcl generation diagnostic.
 */
std::shared_ptr<VisionExecution> tclllama_vision_acquire(Tcl_Interp *interp, Tcl_Obj *name,
    LlamaModelOwner *owner);

/**
 * @brief Query whether a generation callback left the projector command live.
 * @param[in] execution Reserved projector, or null for a textual operation.
 * @return True for a live projector or a textual operation.
 */
bool tclllama_vision_alive(const VisionExecution *execution);

/**
 * @brief Build and validate an owned set of native chunks for one invocation.
 * @param[in,out] interp Owner interpreter and error destination.
 * @param[in,out] execution Reserved projector and destination for owned chunks.
 * @param[in] parts Verified ordered prompt ranges and bitmaps.
 * @retval TCL_OK Prepare completed with validated chunks.
 * @retval TCL_ERROR A structured diagnostic is available.
 */
int tclllama_vision_build(Tcl_Interp *interp, VisionExecution &execution,
    const std::vector<VisionPart> &parts);

/**
 * @brief Get the validated projected and textual row count.
 * @param[in] execution Successfully prepared invocation.
 * @return Prompt rows, also equal to positions for the admitted causal layout.
 */
int tclllama_vision_rows(const VisionExecution &execution);

/**
 * @brief Copy all preparation diagnostics for generation telemetry.
 * @param[in] execution Successfully prepared invocation.
 * @return New unreferenced Tcl dictionary.
 */
Tcl_Obj *tclllama_vision_diagnostics(const VisionExecution &execution);

/**
 * @brief Encode and decode the validated chunks into a fresh causal context.
 * @param[in,out] interp Interpreter receiving native or callback errors.
 * @param[in,out] execution Prepared projector and owned chunks.
 * @param[in,out] context Disposable decoder with budget already validated.
 * @param[in] checkpoint Poll at safe boundaries, carrying Tcl return options.
 * @param[in,out] progress Prefill counters, timings and consumed slots.
 * @return Tcl completion code. A false checkpoint records cancellation.
 */
int tclllama_vision_prefill(Tcl_Interp *interp, VisionExecution &execution,
    llama_context *context, const std::function<int(int, bool &)> &checkpoint,
    TextGenerationProgress &progress);

/**
 * @brief Release temporary native chunks before the terminal event.
 * @param[in,out] execution Reserved projector. Its guard remains live.
 */
void tclllama_vision_release_chunks(VisionExecution &execution);

/**
 * @brief Consume a test-only fault at a safe native boundary.
 * @param[in,out] interp Interpreter owning the private selector.
 * @param[in] point Constant fault point.
 * @return True only when a test build consumes this matching selector.
 */
bool tclllama_vision_fault(Tcl_Interp *interp, const char *point);

/** @brief Retained model and its stable owner identity and exclusion flag. */
struct VisionModel {
    std::shared_ptr<const llama_model> model;
    LlamaModelOwner *identity = nullptr;
    bool *busy = nullptr;
};

/**
 * @brief Retain a live local model for a projector.
 * @param[in,out] interp Interpreter used to resolve the command.
 * @param[in] name Model command name.
 * @return Retained model and owner identity, or an empty model on failure.
 * @throws std::bad_alloc If allocation of the shared reference fails.
 */
VisionModel tclllama_vision_model(Tcl_Interp *interp, Tcl_Obj *name);

/**
 * @brief Reserve a binding-wide handle ID.
 * @param[out] id Receives the unique ID on success.
 * @return True on success, false at exhaustion.
 */
bool tclllama_vision_handle_id(unsigned long long &id);

/**
 * @brief Retain an image independently of its Tcl command.
 * @param[in,out] interp Owning interpreter.
 * @param[in] name Image command name, including its current renamed form.
 * @return Shared immutable bitmap, or an empty reference on identity failure.
 * @par Ownership
 * The reservation survives until the last reference is released on the owner
 * thread. Close or rename of the Tcl command cannot invalidate a retained image.
 */
std::shared_ptr<const mtmd_bitmap> tclllama_vision_image(Tcl_Interp *interp, Tcl_Obj *name);

/**
 * @brief Implement llama::image_create rgb24 width height bytes or encoded bytes.
 * @param[in] data Unused.
 * @param[in,out] interp Interpreter receiving the command name or error.
 * @param[in] objc Command word count.
 * @param[in] objv Borrowed arguments. Input bytes must have Tcl ByteArray type.
 * @retval TCL_OK The returned command owns an independent RGB24 copy.
 * @retval TCL_ERROR No image is published. Validation errors use TCLLLAMA VISION.
 */
int tclllama_image_create(ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]);

/**
 * @brief Implement llama::projector_open modelHandle path ?-options dict?.
 * @param[in] data Unused.
 * @param[in,out] interp Interpreter receiving the command name or error.
 * @param[in] objc Command word count.
 * @param[in] objv Borrowed arguments. The native GGUF path must be trusted.
 * @retval TCL_OK The created CPU projector command retains its model owner.
 * @retval TCL_ERROR No projector is published. Errors use TCLLLAMA VISION.
 * @par Concurrency
 * Opening holds the model's busy flag on the owner thread.
 */
int tclllama_projector_open(ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]);

#endif
