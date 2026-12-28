/**
 * ========================================================================
 * @file tclllama.c
 * @brief Implement the Tcl binding for llama.cpp.
 * Project: Tcl-Llama
 * Module: Native Tcl binding
 * License: MIT
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Description:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Bind model loading, generation, chat, embeddings, tokenization, state
 *     management, and model and GGUF inspection to Tcl commands.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Tclllama_Init registers the tclllama package and its llama::* commands.
 *     See API.md for Tcl command signatures, results, and handle rules.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Tcl 8.6 headers and runtime. The local recipe uses direct Tcl API
 *     references resolved by the host Tcl runtime at load time. The TEA
 *     recipe defines USE_TCL_STUBS and links the configured Tcl stub library.
 *     Both use a C++11 compiler for this file and the project-selected
 *     llama.cpp, GGML, and GGUF headers and libraries. The binding also uses
 *     the stream buffer, sampling guard, and schema adapter.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Files:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Reads models, adapters, GGUF metadata, and saved native state from
 *     caller-selected files. State export can write to a caller-selected file.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Configuration:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     The generated tclllama_version.h supplies the package version.
 *     TCLLLAMA_TESTING enables private probes and fault injection.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Use package require tclllama after installing the package.
 *     Pass the returned handles to llama::* operations documented in API.md.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Initialization brings up the backend and registers commands in one Tcl
 *     interpreter. Model and context commands represent separate resources.
 *     Contexts retain their model owner until their native context is freed.
 *     Deleting a context command invalidates its handle immediately and defers
 *     state destruction while the state is preserved by an active operation.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Model and context handles belong to the interpreter that registered them.
 *     Use them on that interpreter's thread. Busy checks govern reentrancy.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Changelog:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     See CHANGELOG.md for the package history, including the native binding.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par References:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     API.md and BUILDING.md.
 *
 * ========================================================================
 */

#include <tcl.h>
#include <tclTomMath.h>
#include <cerrno>
#include <algorithm>
#include "tclllama_version.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <string>
#include <openssl/sha.h>
#include <atomic>
#include <limits>
#include <cmath>
#include <new>
#include <memory>
#include <mutex>
#include <map>
#include <stdexcept>

#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "stream_buffer.h"
#include "sampling_guard.h"
#include "token_logprobs.h"
#include "schema_adapter.h"
#ifdef TCLLLAMA_STATIC_MTMD
#include "vision_media.h"
#endif
#include "chat_render.h"

#ifdef __cplusplus
extern "C" {
#endif


#ifdef TCLLLAMA_TESTING
/**
 * @brief Own the fault selector and counters for one loaded Tcl interpreter.
 * The selector borrows an immutable registered name. All access takes place
 * on the interpreter's owning thread, including during command callbacks.
 */
struct TestProbeState {
    const char *failure = nullptr; ///< Pending one-shot failure or null.
    Tcl_WideInt embedding_calls = 0; ///< Native embedding evaluations.
    Tcl_WideInt batch_blocks = 0; ///< Live batch allocations.
    Tcl_WideInt batch_calls = 0; ///< Calls to encode or decode.
    Tcl_WideInt scoped_refs = 0; ///< Live scoped Tcl references.
};

static const char test_probe_key[] = "tclllama::test::probes";

/**
 * @brief Borrow private probes associated with the current interpreter.
 * @param[in] interp Tcl interpreter on its owning thread.
 * @return State owned by the interpreter, or null before registration.
 */
static TestProbeState *GetTestProbeState(Tcl_Interp *interp) {
    return static_cast<TestProbeState *>(Tcl_GetAssocData(interp, test_probe_key, nullptr));
}

/**
 * @brief Destroy the private probes when Tcl tears down the interpreter.
 * @param[in] data Owned probe state.
 * The interpreter argument is unused.
 */
static void DeleteTestProbeState(ClientData data, Tcl_Interp *) {
    delete static_cast<TestProbeState *>(data);
}
#endif

/**
 * @brief Hold one Tcl object reference for the lifetime of a local scope.
 * Callers can publish the object to Tcl while the guard retains its own
 * reference. The guard also releases it when C++ stack unwinding occurs.
 */
struct ScopedTclValue {
    Tcl_Obj *obj; ///< Object held by the guard reference.
#ifdef TCLLLAMA_TESTING
    TestProbeState *probes; ///< Borrowed probes for the interpreter invoking this command.
#endif
    /**
     * @brief Acquire one reference to an existing Tcl object.
     * @param[in] interp Interpreter owning this operation and its private counters.
     * @param[in,out] value Live non-null Tcl object.
     */
    ScopedTclValue(Tcl_Interp *interp, Tcl_Obj *value) : obj(value) {
        Tcl_IncrRefCount(obj);
#ifdef TCLLLAMA_TESTING
        probes = GetTestProbeState(interp);
        if (probes)
            ++probes->scoped_refs;
#else
        (void)interp;
#endif
    }
    ScopedTclValue(const ScopedTclValue &) = delete;
    ScopedTclValue &operator=(const ScopedTclValue &) = delete;
    /**
     * @brief Release the guard reference and let Tcl destroy an unreferenced object.
     */
    ~ScopedTclValue() {
        Tcl_DecrRefCount(obj);
#ifdef TCLLLAMA_TESTING
        if (probes)
            --probes->scoped_refs;
#endif
    }
};


// ---------- Sampling and inference snapshots ----------

/**
 * @brief Copyable configuration used to build sampler chains.
 * String and vector members own their contents. Scalar fields are populated
 * by the caller before use. The configuration carries no native sampler.
 */
struct SamplingOptions {
    float temp, ///< Sampling temperature.
        top_p, ///< Cumulative probability cutoff.
        min_p, ///< Minimum probability relative to the most likely token.
        repeat_penalty; ///< Repetition penalty factor.
    float presence_penalty, ///< Penalty for previously seen tokens.
        frequency_penalty, ///< Penalty weighted by token frequency.
        mirostat_tau, ///< Target surprise for Mirostat.
        mirostat_eta; ///< Learning rate for Mirostat.
    float typical_p, ///< Probability cutoff for locally typical sampling.
        dry_multiplier, ///< Strength of the DRY repetition penalty.
        dry_base, ///< Exponential base of the DRY penalty.
        xtc_probability, ///< Probability of applying XTC.
        xtc_threshold; ///< Candidate probability threshold for XTC.
    float temperature_delta, ///< Range adjustment for dynamic temperature.
        temperature_exponent, ///< Entropy exponent for dynamic temperature.
        top_n_sigma; ///< Number of standard deviations used by top-n-sigma.
    float adaptive_p_target, ///< Target probability for Adaptive-P.
        adaptive_p_decay; ///< Adaptation decay for Adaptive-P.
    int32_t top_k, ///< Candidate count for top-k sampling.
        repeat_last_n, ///< Token history window for repetition penalties.
        n_predict, ///< Requested generation token limit.
        mirostat, ///< Mirostat mode selector.
        seed; ///< Requested sampling seed.
    int32_t dry_allowed_length, ///< Allowed repeated sequence length in tokens.
        dry_penalty_last_n; ///< Token history window for DRY.
    std::string grammar; ///< Grammar text.
    std::string json_schema; ///< JSON schema text.
    std::vector<llama_logit_bias> logit_bias; ///< Token-specific logit adjustments.
    std::vector<std::string> dry_sequence_breakers; ///< Text fragments that break DRY matching.
};

/**
 * @brief Live sampling state associated with one sequence.
 * Owns its sampler, copied options, and cached logits. The sequence start
 * and finish flags track generation independently of the main context sampler.
 */
struct SequenceSampling {
    SamplingOptions options; ///< Copied sequence sampling configuration.
    llama_sampler *sampler; ///< Owned sampler, if installed.
    std::vector<float> logits; ///< Cached logits for sequence-local sampling.
    bool started, ///< Whether sequence generation has started.
        finished; ///< Whether sequence generation has finished.
    /**
     * @brief Copy the requested options and initialize an idle sequence.
     * @param[in] o Options copied into this sequence.
     * @throws std::bad_alloc If allocation is required and fails during the copy.
     * @post No sampler is installed, the logits are empty, and both flags are false.
     */
    explicit SequenceSampling(const SamplingOptions &o)
        : options(o), sampler(NULL), started(false), finished(false) {
    }
    /**
     * @brief Release the installed sampler if present.
     * The options and logits are destroyed with the sequence.
     */
    ~SequenceSampling() {
        if (sampler)
            llama_sampler_free(sampler);
    }
};

/**
 * @brief Saved sampling state for one sequence slot.
 * When populated, owns copied options and logits and any cloned sampler.
 * The presence flag distinguishes a captured sequence from an empty slot.
 */
struct SequenceSnapshot {
    bool present; ///< Whether a sequence was captured.
    bool started; ///< Whether sequence generation has started.
    bool finished; ///< Whether sequence generation has finished.
    SamplingOptions options; ///< Copied sequence sampling configuration.
    std::vector<float> logits; ///< Cached logits for sequence-local sampling.
    llama_sampler *sampler; ///< Owned clone of the sequence sampler, if captured.

    /**
     * @brief Initialize an absent sequence snapshot.
     * @post The presence and generation flags are false and the sampler is null.
     * Scalar options have no saved values until a sequence is captured.
     */
    SequenceSnapshot() : present(false), started(false), finished(false), sampler(NULL) {
    }
    /**
     * @brief Free the cloned sampler if present and destroy the saved values.
     */
    ~SequenceSnapshot() {
        if (sampler)
            llama_sampler_free(sampler);
    }
};

/**
 * @brief Native state bytes and logical inference state saved for one handle.
 * The native bytes use malloc-compatible storage. The main sampler clone
 * and byte buffer are released by FreeSnapshot. Sequence snapshots own their
 * own sampler clones and are managed by unique pointers.
 */
struct InferenceSnapshot {
    uint8_t *data; ///< Owned serialized native state.
    size_t size; ///< Length of the native state buffer in bytes.
    int n_past; ///< Saved main-context token position.
    bool multisequence; ///< Whether multisequence state was captured.
    bool sequence_generation; ///< Saved sequence-local generation mode.
    bool fork_pending; ///< Saved pending-fork flag.
    SamplingOptions options; ///< Saved context sampling configuration.
    struct llama_sampler *sampler; ///< Owned clone of the context sampler.
    std::vector<int> sequence_positions; ///< Saved sequence-local token positions.
    /** @brief Owned snapshots of individual sequence slots. */
    std::vector<std::unique_ptr<SequenceSnapshot> > sequences;

    /**
     * @brief Initialize an empty snapshot.
     * @post The native storage and sampler are null, counts are zero, and the
     *       sequence mode flags are false. Saved options are filled at capture.
     */
    InferenceSnapshot()
        : data(NULL), size(0), n_past(0), multisequence(false), sequence_generation(false),
          fork_pending(false), sampler(NULL) {
    }
};

/**
 * @brief Destroy an inference snapshot and the resources it owns.
 * @param[in] snapshot Snapshot to consume, or null for a no-op.
 * Releases the main sampler and native byte buffer before deleting the
 * snapshot. Deletion also releases the saved sequence snapshots.
 */
static void FreeSnapshot(InferenceSnapshot *snapshot) {
    if (!snapshot) {
        return;
    }
    if (snapshot->sampler) {
        llama_sampler_free(snapshot->sampler);
    }
    free(snapshot->data);
    delete snapshot;
}


// ---------- Model and metadata ownership ----------

/**
 * @brief Shared owner of a native model and its load-option storage.
 * A model command, each retained context, and each live LoRA owner can hold
 * a reference. The context count tracks only contexts. The load vectors keep
 * memory for native device selection, tensor splits, and metadata overrides.
 * The command and interpreter identify the Tcl handle while it exists.
 * The closing flag invalidates that handle. The busy flag tracks operations
 * on the shared model. References and flags are managed on the owning Tcl thread.
 */
struct LlamaModelOwner {
    Tcl_Interp *interp; ///< Interpreter that owns the Tcl command.
    Tcl_Command command; ///< Tcl command token, null when no command is installed.
    struct llama_model *model; ///< Owned native model, if loaded.
    std::vector<ggml_backend_dev_t> load_devices; ///< Backing storage for the native device list.
    std::vector<float> load_tensor_split; ///< Backing storage for the tensor split array.
    /** @brief Backing storage for native metadata overrides. */
    std::vector<llama_model_kv_override> load_overrides;
    size_t references; ///< Number of retained ownership references.
    size_t context_count; ///< Number of retained context references.
    int64_t load_us = 0; ///< Elapsed native model-load wall time in microseconds.
#ifdef TCLLLAMA_STATIC_COMMON
    size_t plan_count = 0; ///< Number of advanced render references.
    Tcl_ThreadId thread = Tcl_GetCurrentThread(); ///< Thread associated with the interpreter.
#endif
#ifdef TCLLLAMA_STATIC_MTMD
    size_t projector_count = 0; ///< Number of projectors retaining this model.
#endif
    bool closing; ///< Whether the model command has been invalidated.
    bool busy; ///< Whether an operation is using the shared model.

    /**
     * @brief Start model ownership with one reference and no registered command.
     * @param[in] owner_interp Interpreter associated with this owner.
     * @param[in] native_model Native model to own, or null pending model load.
     * @post No context is retained and neither closing nor busy is set.
     * Release the initial reference through ModelOwnerRelease.
     */
    LlamaModelOwner(Tcl_Interp *owner_interp, struct llama_model *native_model)
        : interp(owner_interp), command(NULL), model(native_model), references(1), context_count(0),
          closing(false), busy(false) {
    }
};

/**
 * @brief Own parsed GGUF metadata for an inspection command.
 * The interpreter and command identify the Tcl handle. Metadata inspection
 * opens the file without allocating storage for tensor data.
 */
struct GgufOwner {
    Tcl_Interp *interp; ///< Interpreter that owns the Tcl command.
    Tcl_Command command; ///< Tcl command token, null when no command is installed.
    struct gguf_context *gguf; ///< Owned parsed GGUF metadata context.
    /**
     * @brief Free the parsed GGUF context if present.
     */
    ~GgufOwner() {
        if (gguf)
            gguf_free(gguf);
    }
};

/**
 * @brief Retain a model on behalf of another context.
 * @param[in,out] owner Live, non-null model owner.
 * Increments both the reference count and the context count.
 */
static void ModelOwnerRetainContext(LlamaModelOwner *owner) {
    ++owner->references;
    ++owner->context_count;
}

/**
 * @brief Release one reference and destroy the model at the last release.
 * @param[in,out] owner Non-null owner with a live reference to consume.
 * @post At zero references the native model, if present, is freed before
 *       the owner and its load-option storage are destroyed.
 */
static void ModelOwnerRelease(LlamaModelOwner *owner) {
    if (--owner->references != 0) {
        return;
    }
    if (owner->model) {
        llama_model_free(owner->model);
    }
    delete owner;
}

/**
 * @brief Release the model reference held for a context.
 * @param[in,out] owner Live owner with a context reference to consume.
 * @pre The context's native object has already been freed if it was created.
 * Decrements the context count if nonzero, then releases the reference.
 */
static void ModelOwnerReleaseContext(LlamaModelOwner *owner) {
    if (owner->context_count > 0) {
        --owner->context_count;
    }
    ModelOwnerRelease(owner);
}


// ---------- LoRA adapter ownership ----------

/**
 * @brief Share a native LoRA adapter among its Tcl command and attached contexts.
 * The owner retains one model reference for the adapter's native lifetime.
 * Each command or attachment that retains this owner contributes to refs.
 */
struct LoraOwner {
    Tcl_Interp *interp; ///< Interpreter that owns the command.
    Tcl_Command command; ///< Live command token, or null before publication or after deletion.
    LlamaModelOwner *model; ///< Retained model owner for the native adapter.
    llama_adapter_lora *adapter; ///< Owned native LoRA adapter.
    size_t refs; ///< Number of references held by the command and attachments.
};
/**
 * @brief Release one adapter reference.
 * @param[in,out] a Non-null adapter owner with a live reference to consume.
 * The final release frees the adapter, releases its model reference, and
 * deletes the owner, in that order.
 */
static void ReleaseLora(LoraOwner *a) {
    if (--a->refs) {
        return;
    }
    if (a->adapter)
        llama_adapter_lora_free(a->adapter);
    ModelOwnerRelease(a->model);
    delete a;
}
/**
 * @brief Release the adapter reference held by the Tcl command.
 * @param[in] p Non-null LoRA owner supplied when the command was registered.
 *
 * @par Execution cycle
 * Tcl calls this once when the command is deleted. The command token is
 * cleared. Context attachments can outlive the command with their references.
 */
static void DeleteLora(ClientData p) {
    LoraOwner *owner = static_cast<LoraOwner *>(p);
    owner->command = nullptr;
    ReleaseLora(owner);
}
/**
 * @brief Reject direct calls to an adapter handle.
 * @param[in,out] i Interpreter that receives the diagnostic.
 * @retval TCL_ERROR The result directs the caller to llama::lora.
 * The unnamed ClientData carries the LoRA owner. This callback ignores it,
 * the word count, and the command words. DeleteLora receives the owner on deletion.
 *
 * @par Execution cycle
 * Tcl invokes this synchronously when the registered ::llama::lora_N command
 * is called directly. The callback sets an error and leaves the handle live.
 */
static int LoraHandleCmd(ClientData, Tcl_Interp *i, int, Tcl_Obj *const[]) {
    Tcl_SetObjResult(i, Tcl_NewStringObj("use llama::lora with this adapter handle", -1));
    return TCL_ERROR;
}


// ---------- Context state and construction ----------

/**
 * @brief State owned by one Tcl context handle.
 * The interpreter and command identify the handle. Closing marks command
 * deletion, and busy marks an active operation. The state retains its model
 * owner and borrows the native model and vocabulary from it. The native
 * context, main sampler, snapshot, and sequence storage belong to the state.
 * The adapter list retains LoRA owners and stores context-local scales.
 * The control vector and layer bounds describe the control applied to this
 * context. Sampling options include owned grammar, schema, bias, and breaker
 * storage. Position and token counters describe the current inference state.
 * The embedding flag selects the restricted embedding context interface.
 * Use LlamaStateFree to tear down the resources and release Tcl-allocated storage.
 */
typedef struct {
    Tcl_Interp *interp; ///< Interpreter that owns the Tcl command.
    Tcl_Command command; ///< Tcl command token, null when no command is installed.
    int closing; ///< Whether the context command has been invalidated.
    int busy; ///< Whether an operation is using this context.
    LlamaModelOwner *model_owner; ///< Retained owner of the underlying model.
    struct llama_model *model; ///< Borrowed native model.
    struct llama_context *ctx; ///< Owned native inference or embedding context.
    struct llama_sampler *sampler; ///< Owned context sampler, if installed.
    const struct llama_vocab *vocab; ///< Vocabulary borrowed from the native model.
    struct llama_context_params context_params; ///< Parameters used to recreate the native context.
    /** @brief Retained LoRA owners and their local scales. */
    std::vector<std::pair<LoraOwner *,float> > *adapters;
    std::vector<float> *control_vector; ///< Owned context-local control coefficients.
    int control_start, ///< First layer bound passed to the control API.
        control_end; ///< Last layer bound passed to the control API.
    InferenceSnapshot *snapshot; ///< Owned inference snapshot, if saved.
    std::vector<int> *sequence_positions; ///< Sequence-local positions, with -1 for an unregistered slot.
    /** @brief Owned sequence slots and their sampling states. */
    std::vector<SequenceSampling *> *sequence_sampling;
    bool sequence_generation; ///< Whether sequence-local generation is enabled.
    bool sequence_fork_pending; ///< Whether a fork is pending in this context.
    std::string *grammar; ///< Owned grammar text, when allocated.
    std::string *json_schema; ///< Owned JSON schema text, when allocated.
    std::vector<llama_logit_bias> *logit_bias; ///< Owned token-specific biases, when allocated.
    std::vector<std::string> *dry_sequence_breakers; ///< Owned DRY breaker strings, when allocated.

    float temp; ///< Sampling temperature.
    float typical_p; ///< Probability cutoff for locally typical sampling.
    float dry_multiplier; ///< Strength of the DRY repetition penalty.
    float dry_base; ///< Exponential base of the DRY penalty.
    float xtc_probability; ///< Probability of applying XTC.
    float xtc_threshold; ///< Candidate probability threshold for XTC.
    float temperature_delta; ///< Range adjustment for dynamic temperature.
    float temperature_exponent; ///< Entropy exponent for dynamic temperature.
    float top_n_sigma; ///< Number of standard deviations used by top-n-sigma.
    float adaptive_p_target; ///< Target probability for Adaptive-P.
    float adaptive_p_decay; ///< Adaptation decay for Adaptive-P.
    int32_t top_k; ///< Candidate count for top-k sampling.
    float top_p; ///< Cumulative probability cutoff.
    float min_p; ///< Minimum probability relative to the most likely token.
    float repeat_penalty; ///< Repetition penalty factor.
    int32_t repeat_last_n; ///< Token history window for repetition penalties.
    float presence_penalty; ///< Penalty for previously seen tokens.
    float frequency_penalty; ///< Penalty weighted by token frequency.
    int32_t mirostat; ///< Mirostat mode selector.
    float mirostat_tau; ///< Target surprise for Mirostat.
    float mirostat_eta; ///< Learning rate for Mirostat.
    int32_t seed; ///< Requested sampling seed.
    int32_t dry_allowed_length; ///< Allowed repeated sequence length in tokens.
    int32_t dry_penalty_last_n; ///< Token history window for DRY.

    int32_t n_predict; ///< Requested generation token limit.
    int32_t n_ctx; ///< Configured context size in tokens.
    int n_past; ///< Current main-context token position.
    int verbose; ///< Whether binding diagnostics are enabled.
    int native_state_only; ///< Whether logical state is out of sync with native state.
    bool embedding_context; ///< Whether the context was created for embeddings.

    // --- Inference telemetry
    int64_t prepare_us; ///< Prompt preparation wall time in microseconds.
    double t_eval_ms; ///< Prompt ingestion time in milliseconds.
    double t_gen_ms;  ///< Token generation time in milliseconds.
    int n_eval;       ///< Prompt tokens evaluated.
    int n_gen;        ///< Tokens generated.
} LlamaState;

/**
 * @brief Next identity candidate shared by context and model handle creation.
 * The creation paths reserve an ID atomically and check for Tcl name collisions.
 * This counter does not synchronize the resources represented by a handle.
 */
static std::atomic<unsigned long long> next_handle_id(1);
static std::atomic<unsigned long long> next_lora_handle_id(1);

/**
 * @brief Reserve a process-wide monotonically increasing ID without wrapping.
 * @param[in,out] counter Next candidate ID, shared across interpreter threads.
 * @param[out] id Assigned candidate on success. Its value is unspecified on failure.
 * @return True when an ID was reserved, false at the permanent exhaustion sentinel.
 * Only uniqueness matters. Publication of the Tcl handle happens on its owning thread.
 */
static bool ReserveHandleId(std::atomic<unsigned long long> &counter, unsigned long long &id) {
    id = counter.load(std::memory_order_relaxed);
    const auto limit = std::numeric_limits<unsigned long long>::max();
    while (id != limit) {
        if (counter.compare_exchange_weak(
                id, id + 1, std::memory_order_relaxed, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}


/**
 * @brief Create a replacement native context with the handle's controls.
 * @param[in] state Live context state supplying the borrowed model, context
 *                  parameters, control vector, and attached adapter references.
 * @return The new context owned by the caller, or null on creation failure,
 *         control or adapter failure, or an exception.
 *
 * @par Ownership
 * Free a successful result with llama_free before releasing its model.
 * The source context remains installed throughout this call.
 *
 * @par Processing flow
 * - P1. Allocate a temporary context or return null.
 * - P2. Apply a nonempty control vector or release the temporary on failure.
 * - P3. Apply attached adapters and scales if present, then transfer ownership.
 */
static llama_context *CreateConfiguredContext(LlamaState *state) {
    try {
    // --- P1. Allocate a temporary context
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(state->model, state->context_params), llama_free);
    if (!ctx) return NULL;
    // --- P2. Apply context control
    if (state->control_vector && !state->control_vector->empty() &&
        llama_set_adapter_cvec(ctx.get(), state->control_vector->data(),
            state->control_vector->size(), llama_model_n_embd(state->model),
            state->control_start, state->control_end) != 0) return NULL;
    // --- P3. Apply adapters and transfer ownership
    if (state->adapters && !state->adapters->empty()) {
        std::vector<llama_adapter_lora *> adapters;
        std::vector<float> scales;
        for (const auto &a : *state->adapters) {
            adapters.push_back(a.first->adapter);
            scales.push_back(a.second);
        }
        if (llama_set_adapters_lora(ctx.get(), adapters.data(), adapters.size(), scales.data()) != 0) return NULL;
    }
    return ctx.release();
    } catch (...) { return NULL; }
}

/* GetLlamaState: see the contract at the definition below. */
static LlamaState *GetLlamaState(
    Tcl_Interp *interp, Tcl_Obj *name, bool allow_busy = false, bool allow_embedding = false);


// ---------- Test-only probes and fault selection ----------

#ifdef TCLLLAMA_TESTING
/**
 * @brief Verify that an isolated handle counter saturates at its sentinel.
 * @param[in,out] interp Interpreter receiving the Boolean result.
 * @param[in] objc Exactly one argument, the command name.
 * @param[in] objv Borrowed Tcl command words.
 * @return TCL_OK with the verification result, or TCL_ERROR for extra arguments.
 * The check does not alter any production handle counter.
 */
static int Llama_Test_HandleIdentity_Cmd(
    ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }
    const auto limit = std::numeric_limits<unsigned long long>::max();
    std::atomic<unsigned long long> counter(limit - 1);
    unsigned long long id;
    const bool verified = ReserveHandleId(counter, id) && id == limit - 1 &&
        !ReserveHandleId(counter, id) && !ReserveHandleId(counter, id) && counter.load() == limit;
    Tcl_SetObjResult(interp, Tcl_NewBooleanObj(verified));
    return TCL_OK;
}

/**
 * @brief Report token-batch allocations and actual engine evaluations in a test build.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter receiving the counters.
 * @param[in] objc Exactly one command word.
 * @param[in] objv Borrowed Tcl command words.
 * @return TCL_OK with a dictionary, or TCL_ERROR for invalid arity.
 */
static int Llama_Test_BatchResources_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }
    const TestProbeState &probes = *GetTestProbeState(interp);
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("blocks", -1),
        Tcl_NewWideIntObj(probes.batch_blocks));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("evaluations", -1),
        Tcl_NewWideIntObj(probes.batch_calls));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("tcl_refs", -1),
        Tcl_NewWideIntObj(probes.scoped_refs));
    Tcl_SetObjResult(interp, result);
    return TCL_OK;
}

/**
 * @brief Read or reset the native embedding evaluation count.
 * @param[in] cd Unused Tcl command client data.
 * @param[in,out] interp Interpreter that receives the count or diagnostic.
 * @param[in] objc Number of Tcl words including the command name.
 * @param[in] objv Command words with an optional reset argument.
 * @retval TCL_OK Result is the count as a Tcl wide integer, zero after reset.
 * @retval TCL_ERROR The supplied argument list is invalid.
 * Argument objects are borrowed for the invocation.
 *
 * @par Execution cycle
 * Tcl calls ::tclllama::test::embedding_eval_calls ?reset? synchronously
 * in test builds. Only the receiving interpreter's counter is read or reset.
 */
static int Llama_Test_EmbeddingEvalCalls_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc > 2 || (objc == 2 && strcmp(Tcl_GetString(objv[1]), "reset") != 0)) {
        Tcl_WrongNumArgs(interp, 1, objv, "?reset?");
        return TCL_ERROR;
    }
    TestProbeState &probes = *GetTestProbeState(interp);
    if (objc == 2)
        probes.embedding_calls = 0;
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj(probes.embedding_calls));
    return TCL_OK;
}

/**
 * @brief Consume the pending failure if it matches the named point.
 * @param[in] interp Interpreter that owns the pending selector.
 * @param[in] point Non-null, NUL-terminated failure point name.
 * @retval true The pending selector matched and has been cleared.
 * @retval false The selector did not match and remains unchanged.
 */
static bool ConsumeTestFailure(Tcl_Interp *interp, const char *point) {
    TestProbeState *probes = GetTestProbeState(interp);
    if (probes && probes->failure && strcmp(probes->failure, point) == 0) {
        probes->failure = nullptr;
        return true;
    }
    return false;
}

/**
 * @brief Arm one of the supported one-shot fault injection points.
 * @param[in] cd Unused Tcl command client data.
 * @param[in,out] interp Interpreter that receives the point or diagnostic.
 * @param[in] objc Number of Tcl words including the command name.
 * @param[in] objv Command words containing exactly one point name after the command.
 * @retval TCL_OK Result is the selected name, replacing any previously armed point.
 * @retval TCL_ERROR Incorrect arity or unknown point. The selector is unchanged.
 *
 * @par Processing flow
 * - P1. Require one argument and reject names outside the supported set.
 * - P2. Store the accepted selector and return its name to Tcl.
 *
 * @par Execution cycle
 * Tcl calls ::tclllama::test::fail_next point synchronously in test builds.
 * The selector borrows a constant name and stays armed in this interpreter
 * until replaced, consumed at a matching point, or destroyed with the interpreter.
 */
static int Llama_Test_FailNext_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    // --- P1. Validate the requested fault point
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "point");
        return TCL_ERROR;
    }
    int length;
    const char *point = Tcl_GetStringFromObj(objv[1], &length);
    static const char *const allowed[] = {"fork_sampler_clone",
        "fork_after_kv_copy",
        "fork_native_exception",
        "sequence_decode",
#ifdef TCLLLAMA_STATIC_MTMD
        "vision_before_prefill",
        "vision_after_prefill",
        "vision_after_encode",
#endif
        "batch_step_decode",
        "snapshot_state_restore",
        "snapshot_before_swap",
        "batch_outer_arrays",
        "batch_row_storage",
        "sampling_before_install",
        "sequence_resume_options",
        "snapshot_options",
        "chat_message_copy",
        "chat_render_length",
        "context_dry_options",
        "embed_batch_result",
        "lora_publish",
        "gguf_publish"};
    for (const char *candidate : allowed) {
        if ((size_t)length == strlen(candidate) && memcmp(point, candidate, (size_t)length) == 0) {
            // --- P2. Arm the selector
            GetTestProbeState(interp)->failure = candidate;
            Tcl_SetObjResult(interp, objv[1]);
            return TCL_OK;
        }
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Unknown test-only failure point", -1));
    return TCL_ERROR;
}

/**
 * @brief Test whether two eligible contexts share a model owner and native model.
 * @param[in] cd Unused Tcl command client data.
 * @param[in,out] interp Interpreter that resolves the handles and receives the result.
 * @param[in] objc Number of Tcl words including the command name.
 * @param[in,out] objv Command words containing two context handles. Tcl may cache lookups.
 * @retval TCL_OK Boolean result comparing both owner and native model identity.
 * @retval TCL_ERROR Incorrect arity or failed context lookup, including busy
 *                   and embedding restrictions from the default lookup.
 * Only borrows its Tcl objects and context states during the call.
 *
 * @par Execution cycle
 * Tcl calls ::tclllama::test::same_model context_a context_b synchronously
 * in test builds.
 */
static int Llama_Test_SameModel_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "context_a context_b");
        return TCL_ERROR;
    }
    LlamaState *first = GetLlamaState(interp, objv[1]);
    if (!first)
        return TCL_ERROR;
    LlamaState *second = GetLlamaState(interp, objv[2]);
    if (!second)
        return TCL_ERROR;
    Tcl_SetObjResult(interp,
        Tcl_NewBooleanObj(
            first->model_owner == second->model_owner && first->model == second->model));
    return TCL_OK;
}
#endif


// ---------- Context handle teardown and lookup ----------

/**
 * @brief Destroy context state and consume its retained references.
 * @param[in] data Non-null pointer to Tcl-allocated LlamaState storage.
 * @pre No operation may still use the state. Unacquired resource slots are null.
 * This function handles both fully constructed and partially initialized states.
 *
 * @par Execution cycle
 * Setup failure can call cleanup directly. After handle deletion, Tcl invokes
 * cleanup immediately or once the last preserve is released.
 *
 * @par Processing flow
 * - P1. Dispose of snapshots, sequence state, and context-local data.
 * - P2. Free the main sampler and native context.
 * - P3. Release adapter and model references, then free the Tcl allocation.
 */
static void LlamaStateFree(char *data) {
    LlamaState *state = (LlamaState *)data;
    // --- P1. Release local inference state
    FreeSnapshot(state->snapshot);
    if (state->sequence_sampling) {
        for (SequenceSampling *sampling : *state->sequence_sampling)
            delete sampling;
        delete state->sequence_sampling;
    }
    delete state->control_vector;
    delete state->sequence_positions;
    delete state->grammar;
    delete state->json_schema;
    delete state->logit_bias;
    delete state->dry_sequence_breakers;
    // --- P2. Destroy the main sampler and native context
    if (state->sampler)
        llama_sampler_free(state->sampler);
    if (state->ctx)
        llama_free(state->ctx);
    // --- P3. Release shared references and state storage
    if (state->adapters) {
        for (auto &a : *state->adapters)
            ReleaseLora(a.first);
        delete state->adapters;
    }
    if (state->model_owner)
        ModelOwnerReleaseContext(state->model_owner);
    ckfree(data);
}

/**
 * @brief Invalidate a deleted context command and schedule state destruction.
 * @param[in] data Non-null context state owned by the Tcl command.
 * Clears the command token and sets closing before calling Tcl_EventuallyFree.
 *
 *
 * @par Execution cycle
 * Tcl invokes this once at command deletion. Tcl can free the state
 * immediately if it has no outstanding preserve calls.
 */
static void LlamaHandleDelete(ClientData data) {
    LlamaState *state = (LlamaState *)data;
    state->closing = 1;
    state->command = NULL;
    Tcl_EventuallyFree((ClientData)state, LlamaStateFree);
}

/**
 * @brief Reject direct calls to a context handle.
 * @param[in] data Unused Tcl command client data.
 * @param[in,out] interp Interpreter that receives the diagnostic.
 * @param[in] objc Unused count of Tcl words.
 * @param[in] objv Unused Tcl command words.
 * @retval TCL_ERROR The interpreter reports that the handle is not directly callable.
 * No argument object is retained.
 *
 * @par Execution cycle
 * Tcl invokes this synchronously when the registered ::llamaN command
 * is called directly. The callback sets an error and leaves the handle live.
 */
static int LlamaHandleCmd(ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)data;
    (void)objc;
    (void)objv;
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle is not directly callable", -1));
    return TCL_ERROR;
}

/**
 * @brief Resolve an eligible context handle in the given interpreter.
 * @param[in,out] interp Interpreter used for lookup and error reporting.
 * @param[in,out] name Tcl object naming the command. Tcl may cache its resolution.
 * @param[in] allow_busy Permit an already busy context when true. This does
 *                       not permit an idle context whose model is busy elsewhere.
 * @param[in] allow_embedding Permit an embedding context when true.
 * @return Borrowed live state on success, or null with a Tcl diagnostic.
 *
 * @par Ownership
 * The lookup does not preserve the state or add a model reference.
 *
 * @par Processing flow
 * - P1. Resolve the command and verify its callbacks, client data, and identity.
 * - P2. Reject disallowed embedding contexts or busy states, then borrow the state.
 */
static LlamaState *GetLlamaState(
    Tcl_Interp *interp, Tcl_Obj *name, bool allow_busy, bool allow_embedding) {
    // --- P1. Validate the command and context identity
    Tcl_Command command = Tcl_GetCommandFromObj(interp, name);
    Tcl_CmdInfo info;
    if (command && Tcl_GetCommandInfoFromToken(command, &info) && info.isNativeObjectProc &&
        info.objProc == LlamaHandleCmd && info.deleteProc == LlamaHandleDelete &&
        info.objClientData && info.deleteData == info.objClientData) {
        LlamaState *state = (LlamaState *)info.objClientData;
        if (state->interp == interp && state->command == command && !state->closing) {
            // --- P2. Check embedding and busy restrictions
            if (state->embedding_context && !allow_embedding) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
                    "embedding context supports llama::embed, llama::info, read-only vocabulary/tokenization queries, and free", -1));
                return NULL;
            }
            if (state->busy && !allow_busy) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle is busy", -1));
                return NULL;
            }
            if (state->model_owner && state->model_owner->busy && !state->busy) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Model is busy in another context", -1));
                return NULL;
            }
            return state;
        }
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid handle", -1));
    return NULL;
}


// ---------- Model handle callbacks and lookup ----------

/**
 * @brief Reject direct calls to a model handle.
 * @param[in] data Unused Tcl command client data.
 * @param[in,out] interp Interpreter that receives the diagnostic.
 * @param[in] objc Unused count of Tcl words.
 * @param[in] objv Unused Tcl command words.
 * @retval TCL_ERROR The interpreter reports that the handle is not directly callable.
 * No argument object is retained.
 *
 * @par Execution cycle
 * Tcl invokes this synchronously when the registered ::llamaModelN command
 * is called directly. The callback sets an error and leaves the handle live.
 */
static int LlamaModelHandleCmd(
    ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)data;
    (void)objc;
    (void)objv;
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Model handle is not directly callable", -1));
    return TCL_ERROR;
}

/**
 * @brief Invalidate a deleted model command and release its reference.
 * @param[in] data Non-null model owner held by the Tcl command.
 * Clears the token and marks the owner closing before release.
 *
 * @par Execution cycle
 * Tcl invokes this once at command deletion. Contexts and
 * LoRA owners, advanced chat plans, and vision projectors can keep the model alive independently.
 */
static void LlamaModelHandleDelete(ClientData data) {
    LlamaModelOwner *owner = (LlamaModelOwner *)data;
    owner->closing = true;
    owner->command = NULL;
    ModelOwnerRelease(owner);
}

/**
 * @brief Resolve an eligible model handle in the given interpreter.
 * @param[in,out] interp Interpreter used for lookup and error reporting.
 * @param[in,out] name Tcl object naming the command. Tcl may cache its resolution.
 * @param[in] allow_busy Permit a busy model when true.
 * @return Borrowed model owner on success, or null with a Tcl diagnostic.
 *
 * @par Ownership
 * The lookup adds no reference and requires a live registered model command.
 *
 * @par Processing flow
 * - P1. Resolve the command and verify its callbacks, client data, and identity.
 * - P2. Reject a busy model unless explicitly allowed, then borrow the owner.
 */
static LlamaModelOwner *GetLlamaModelOwner(
    Tcl_Interp *interp, Tcl_Obj *name, bool allow_busy = false) {
    // --- P1. Validate the command and model identity
    Tcl_Command command = Tcl_GetCommandFromObj(interp, name);
    Tcl_CmdInfo info;
    if (command && Tcl_GetCommandInfoFromToken(command, &info) && info.isNativeObjectProc &&
        info.objProc == LlamaModelHandleCmd && info.deleteProc == LlamaModelHandleDelete &&
        info.objClientData && info.deleteData == info.objClientData) {
        LlamaModelOwner *owner = (LlamaModelOwner *)info.objClientData;
        if (owner->interp == interp && owner->command == command && !owner->closing) {
            // --- P2. Check the model busy restriction
            if (owner->busy && !allow_busy) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Model is busy", -1));
                return NULL;
            }
            return owner;
        }
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid model handle", -1));
    return NULL;
}

#ifdef TCLLLAMA_STATIC_MTMD
extern "C++" {

/*
 * Function: tclllama_vision_model
 * Contract: vision_media.h, tclllama_vision_model.
 * Description: Keep native model storage and its owner live in one reference.
 */
VisionModel tclllama_vision_model(Tcl_Interp *interp, Tcl_Obj *name) {
    auto *owner = GetLlamaModelOwner(interp, name, true);
    if (!owner || owner->thread != Tcl_GetCurrentThread() || !owner->model) {
        return {};
    }
    ++owner->references;
    ++owner->projector_count;
    VisionModel result;
    result.model = std::shared_ptr<const llama_model>(owner->model,
        [owner](const llama_model *) {
            --owner->projector_count;
            ModelOwnerRelease(owner);
        });
    result.identity = owner;
    result.busy = &owner->busy;
    return result;
}

/*
 * Function: tclllama_vision_handle_id
 * Contract: vision_media.h, tclllama_vision_handle_id.
 * Description: Use the same monotonic identity space as native model handles.
 */
bool tclllama_vision_handle_id(unsigned long long &id) {
    return ReserveHandleId(next_handle_id, id);
}

}
#endif

#ifdef TCLLLAMA_STATIC_COMMON
/**
 * @brief Implement llama::chat_render model_handle messages ?-options dict?.
 * @param[in] data Unused Tcl client data.
 * @param[in,out] interp Interpreter associated with the model and new plan.
 * @param[in] objc Three or five Tcl words.
 * @param[in] objv Borrowed command arguments.
 * @retval TCL_OK A render dictionary and immutable plan command.
 * @retval TCL_ERROR Invalid arity, option, model, or failed render.
 * @par Ownership
 * A native reference keeps the owning model alive through the render and, on
 * success, through plan command deletion. Tcl words are borrowed for this call.
 * @par Execution cycle
 * Tcl invokes the command synchronously. A busy model or a model belonging to
 * another interpreter or thread is rejected before reservation. No Tcl scripts
 * are evaluated by the renderer.
 */
static int Llama_ChatRender_Cmd(ClientData data, Tcl_Interp *interp, int objc,
    Tcl_Obj *const objv[]) {
    (void)data;
    if (objc != 3 && objc != 5) {
        Tcl_WrongNumArgs(interp, 1, objv, "model_handle messages ?-options dict?");
        return TCL_ERROR;
    }
    if (objc == 5) {
        int size = 0;
        const char *word = Tcl_GetStringFromObj(objv[3], &size);
        if (size != 8 || memcmp(word, "-options", 8) != 0) {
            Tcl_SetErrorCode(interp, "TCLLLAMA", "ADVANCED", "RENDER", "INPUT", NULL);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("expected -options", -1));
            return TCL_ERROR;
        }
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1], true);
    if (!owner || owner->thread != Tcl_GetCurrentThread()) {
        Tcl_SetErrorCode(interp, "TCLLLAMA", "ADVANCED", "RENDER", "HANDLE", NULL);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("invalid or foreign model handle", -1));
        return TCL_ERROR;
    }
    if (owner->busy) {
        Tcl_SetErrorCode(interp, "TCLLLAMA", "ADVANCED", "RENDER", "BUSY", NULL);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("model is busy", -1));
        return TCL_ERROR;
    }
    try {
        ++owner->references;
        ++owner->plan_count;
        /** @brief Release the render or plan reservation on the owning Tcl thread. */
        const auto release = [owner](const llama_model *) {
            --owner->plan_count;
            ModelOwnerRelease(owner);
        };
        auto model = std::shared_ptr<const llama_model>(owner->model, release);
        return tclllama_chat_render(interp, objv[2], objc == 5 ? objv[4] : NULL,
            std::move(model), owner);
    } catch (...) {
        Tcl_SetErrorCode(interp, "TCLLLAMA", "ADVANCED", "RENDER", "NATIVE", NULL);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("could not retain the model for render", -1));
        return TCL_ERROR;
    }
}
#endif

/* ========================================================================
 * Module: LlamaOperation
 * Description: Scope guard for context and model use during Tcl operations.
 * Public API: Internal constructor and destructor.
 * Internal groups: Acquire and release a Tcl preservation.
 * State: One preserved context and its retained model owner, if any.
 * Dependencies: Tcl_Preserve, Tcl_Release, and the handle busy flags.
 * Lifecycle: Set busy on entry and clear busy before releasing on scope exit.
 * Restrictions: Use one guard per operation on the owning interpreter thread.
 * ========================================================================
 */
/**
 * @brief Keep native state alive and mark it busy for one synchronous operation.
 * The flags let handle lookup reject reentrant operations on this context
 * and sibling contexts of the same model. Commands can delete their own
 * handles during a callback. Tcl defers state teardown until release.
 */
class LlamaOperation {
    LlamaState *state; ///< Context state preserved for this scope.

  public:
    /**
     * @brief Preserve the context and set its operation flags.
     * @param[in,out] value Live context state to preserve for the scope.
     * @pre The caller has passed handle validation and no overlapping guard
     *      holds either the context or its model busy.
     * @post The context and its model owner, if present, are marked busy.
     */
    explicit LlamaOperation(LlamaState *value) : state(value) {
        Tcl_Preserve((ClientData)state);
        state->busy = 1;
        if (state->model_owner)
            state->model_owner->busy = true;
    }
    /**
     * @brief Clear both busy flags before releasing the context preservation.
     * @post Tcl may destroy a context previously scheduled for release.
     *       No access to the state is permitted after that release.
     */
    ~LlamaOperation() {
        if (state->model_owner)
            state->model_owner->busy = false;
        state->busy = 0;
        Tcl_Release((ClientData)state);
    }
};


// ---------- Tcl callbacks and generation control ----------

/**
 * @brief Verify that execution can resume after a Tcl callback.
 * @param[in,out] interp Interpreter used for evaluation and diagnostics.
 * @param[in] state Context state preserved by the enclosing operation.
 * @retval TCL_OK The interpreter and handle are still live.
 * @retval TCL_ERROR The interpreter is deleted, or the handle is closing.
 * A deleted interpreter is checked first and receives no new diagnostic.
 * A closing handle in a live interpreter gets a handle-deletion diagnostic.
 */
static int CheckHandleAfterCallback(Tcl_Interp *interp, LlamaState *state) {
    if (Tcl_InterpDeleted(interp))
        return TCL_ERROR;
    if (!state->closing)
        return TCL_OK;
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle was deleted during callback", -1));
    return TCL_ERROR;
}

/**
 * @brief Invoke a streaming command with one generated text fragment.
 * @param[in,out] interp Interpreter that evaluates the callback.
 * @param[in] state Context state preserved by the enclosing operation.
 * @param[in] name Borrowed, NUL-terminated Tcl command name supplied by -callback.
 * @param[in] text Borrowed fragment copied into a new Tcl string.
 * @param[in] length Fragment length in bytes.
 * @return Evaluation status if the handle and interpreter remain live,
 *         or TCL_ERROR when the post-callback check fails.
 * @pre The command name and text buffer are readable on entry.
 *
 * @par Execution cycle
 * Delivery calls this synchronously for each nonempty buffered fragment,
 * including any final flush. A temporary Tcl list owns both command words
 * and holds one reference until evaluation finishes. The enclosing operation
 * stays busy across evaluation and detects deletion before continuing.
 * The generation caller handles a non-OK status as a streaming error.
 */
static int InvokeCallback(
    Tcl_Interp *interp, LlamaState *state, const char *name, const char *text, int length) {
    Tcl_Obj *cmd = Tcl_NewListObj(0, NULL);
    Tcl_IncrRefCount(cmd);
    Tcl_ListObjAppendElement(interp, cmd, Tcl_NewStringObj(name, -1));
    Tcl_ListObjAppendElement(interp, cmd, Tcl_NewStringObj(text, length));
    int result = Tcl_EvalObjEx(interp, cmd, TCL_EVAL_DIRECT);
    Tcl_DecrRefCount(cmd);
    if (CheckHandleAfterCallback(interp, state) != TCL_OK)
        return TCL_ERROR;
    return result;
}

/**
 * @brief Cooperative control settings for the current generation call.
 * The caller keeps the argument objects alive through synchronous evaluation.
 * Default construction disables polling and selects the legacy result.
 */
/**
 * @brief Parse caller-provided stop strings for a native text decoder.
 * @param[in,out] interp Interpreter used for Tcl list conversion and errors.
 * @param[in] value Borrowed stop list.
 * @param[out] stops Call-local destination.
 * @return TCL_OK on success, otherwise TCL_ERROR with a Tcl diagnostic.
 */
static int ParseTextStops(Tcl_Interp *interp, Tcl_Obj *value, std::vector<std::string> &stops) {
    int count = 0;
    Tcl_Obj **elements = nullptr;
    if (Tcl_ListObjGetElements(interp, value, &count, &elements) != TCL_OK || count > 8) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("expected at most eight text stops", -1));
        return TCL_ERROR;
    }
    for (int index = 0; index < count; ++index) {
        int size = 0;
        const char *bytes = Tcl_GetStringFromObj(elements[index], &size);
        if (size < 1 || size > 128 || std::memchr(bytes, 0, size) ||
                std::string(bytes, size).find("\xc0\x80") != std::string::npos) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("invalid text stop", -1));
            return TCL_ERROR;
        }
        Tcl_DString utf8;
        Tcl_Encoding encoding = Tcl_GetEncoding(interp, "utf-8");
        const char *external = Tcl_UtfToExternalDString(encoding, bytes, size, &utf8);
        stops.emplace_back(external, Tcl_DStringLength(&utf8));
        Tcl_DStringFree(&utf8);
        Tcl_FreeEncoding(encoding);
    }
    return TCL_OK;
}

struct GenerationControl {
    bool fit_context = false; ///< Clamp the output budget after prompt tokenization.
    std::vector<std::string> stops; ///< Caller-defined text termination markers.
    Tcl_Obj *prefix = NULL; ///< Borrowed nonempty command prefix, or null.
    bool detailed = false; ///< Whether to return an output and status dictionary.
    bool logprobs = false; ///< Whether to observe preselection log probabilities.
    int top_logprobs = 0; ///< Number of ranked candidates per observation.
    Tcl_Obj *logprob_callback = nullptr; ///< Borrowed nonempty prefix or null.
};

/**
 * @brief Populate one cooperative-generation switch.
 * @param[in,out] interp Interpreter used for Tcl conversion and diagnostics.
 * @param[in] key NUL-terminated switch name, -details or -control.
 * @param[in,out] value Borrowed Tcl argument that may acquire a parsed representation.
 * @param[in,out] control Call-local destination.
 * @retval TCL_OK One member was set. The other retains its previous value.
 * @retval TCL_ERROR Boolean conversion, list conversion, or nonempty-prefix check failed.
 * @pre The caller has dispatched only the two supported keys.
 * -details takes a Tcl boolean. -control stores a borrowed reference to a nonempty
 * Tcl list. Keep the object alive until the generation call returns.
 */
static int ParseGenerationControl(
    Tcl_Interp *interp, const char *key, Tcl_Obj *value, GenerationControl *control) {
    if (!strcmp(key, "-details")) {
        int enabled;
        if (Tcl_GetBooleanFromObj(interp, value, &enabled) != TCL_OK)
            return TCL_ERROR;
        control->detailed = enabled != 0;
    } else {
        int count;
        if (Tcl_ListObjLength(interp, value, &count) != TCL_OK)
            return TCL_ERROR;
        if (!count) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("-control requires a nonempty command prefix", -1));
            return TCL_ERROR;
        }
        control->prefix = value;
    }
    return TCL_OK;
}

/**
 * @brief Attach the structured error category to a generation failure.
 * @param[in,out] interp Interpreter carrying the original diagnostic.
 * @param[in] reason NUL-terminated category word for the Tcl error code.
 * @retval TCL_ERROR The error code is {TCLLLAMA GENERATION reason}.
 * The existing Tcl result is retained.
 */
static int GenerationError(Tcl_Interp *interp, const char *reason) {
    Tcl_SetErrorCode(interp, "TCLLLAMA", "GENERATION", reason, NULL);
    return TCL_ERROR;
}

/**
 * @brief Ask the optional cooperative callback whether generation may continue.
 * @param[in,out] interp Interpreter used to evaluate and report errors.
 * @param[in] state Context state preserved by the enclosing operation.
 * @param[in] control Call-local settings with a live borrowed prefix, if enabled.
 * @param[in] generated Number of ordinary tokens successfully decoded this call.
 * @param[out] cancelled Non-null output. Starts false and becomes true on a false reply.
 * @retval TCL_OK Polling was disabled or the callback supplied a valid Boolean.
 * @retval TCL_ERROR Evaluation, validity check, or Boolean conversion failed.
 *                   Sets {TCLLLAMA GENERATION control_error} and leaves cancelled false.
 *
 * @par Processing flow
 * - P1. Skip polling when disabled. Otherwise duplicate the prefix, append the count,
 *   and evaluate the temporary command.
 * - P2. Verify handle and interpreter validity, then convert a successful reply.
 *
 * @par Execution cycle
 * The generation loop calls this synchronously before sampling each eligible token.
 * The first count is zero. Polling runs outside native decode while the operation
 * remains busy. A false reply stops cooperatively before sampling. Callers reset
 * inference state after a polling error. No callback is scheduled after return.
 *
 * For a live context handle in ctx, a prefix can use the count to stop
 * before sampling a third token:
 * @code{.tcl}
 * proc continueFor {limit decoded} {
 *     return [expr {$decoded < $limit}]
 * }
 * llama::generate $ctx Hello -control [list continueFor 2] -details true
 * @endcode
 */
static int PollGenerationControl(Tcl_Interp *interp,
    LlamaState *state,
    const GenerationControl &control,
    int generated,
    bool *cancelled) {
    // --- P1. Evaluate the optional control prefix
    *cancelled = false;
    if (!control.prefix)
        return TCL_OK;
    Tcl_Obj *command = Tcl_DuplicateObj(control.prefix);
    Tcl_IncrRefCount(command);
    Tcl_ListObjAppendElement(interp, command, Tcl_NewIntObj(generated));
    int code = Tcl_EvalObjEx(interp, command, TCL_EVAL_DIRECT);
    Tcl_DecrRefCount(command);
    // --- P2. Verify the handle and interpret the reply
    if (CheckHandleAfterCallback(interp, state) != TCL_OK)
        code = TCL_ERROR;
    int keep_going = 0;
    if (code == TCL_OK)
        code = Tcl_GetBooleanFromObj(interp, Tcl_GetObjResult(interp), &keep_going);
    if (code != TCL_OK)
        return GenerationError(interp, "control_error");
    *cancelled = !keep_going;
    return TCL_OK;
}

/**
 * @brief Publish generated output in its legacy form or a detail dictionary.
 * @param[in,out] interp Interpreter that takes a reference to the result.
 * @param[in] output Tcl object containing output text or a list of token IDs.
 * @param[in] control Call-local settings selecting the result form.
 * @param[in] reason NUL-terminated stop reason, copied for a detailed result.
 * @param[in] generated Count of ordinary tokens successfully decoded this call.
 * @param[in] logprobs Optional observation list, borrowed until result publication.
 * The detailed dictionary contains output, reason, and generated_tokens.
 * Tcl retains output directly or as a dictionary value. The caller keeps
 * responsibility for any reference it already owns.
 */
static void SetGenerationResult(Tcl_Interp *interp,
    Tcl_Obj *output,
    const GenerationControl &control,
    const char *reason,
    int generated,
    Tcl_Obj *logprobs = nullptr) {
    if (!control.detailed && !logprobs) {
        Tcl_SetObjResult(interp, output);
        return;
    }
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("output", -1), output);
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("reason", -1), Tcl_NewStringObj(reason, -1));
    Tcl_DictObjPut(
        interp, result, Tcl_NewStringObj("generated_tokens", -1), Tcl_NewIntObj(generated));
    if (logprobs) {
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("logprobs", -1), logprobs);
    }
    Tcl_SetObjResult(interp, result);
}


// ---------- Sampling defaults and state ----------

/**
 * @brief Set the scalar defaults of a newly allocated context state.
 * @param[in,out] state Writable context state being initialized.
 * Defaults are temperature 0.80, top_k 40, top_p 0.95, min_p 0.05, repetition
 * penalty 1.10 over 64 tokens, and zero frequency and presence penalties.
 * Mirostat is disabled with tau 5.00 and eta 0.10. Typical probability is 1.00.
 * DRY is disabled with multiplier 0.00, base 1.75, allowed length 2 and history
 * window 64 tokens. XTC is disabled with probability 0.00 and threshold 0.10.
 * Dynamic temperature delta is 0.00 and exponent 1.00. Top-n-sigma is 0.00.
 * Adaptive-P target is -1 (disabled) and decay is 0.90.
 * Seed and prediction count use the -1 sentinels. The default context size is
 * 4096 tokens. Position, verbosity, timings in milliseconds, and token counters
 * start at zero. The caller initializes owned storage and builds the sampler.
 * Context creation installs newline, colon, double quote, and asterisk as DRY
 * breakers. The main generation loop uses a 4096-token cap for the -1 sentinel.
 */
static void set_defaults(LlamaState *state) {
    state->temp = 0.80f;
    state->top_k = 40;
    state->top_p = 0.95f;
    state->min_p = 0.05f;
    state->repeat_penalty = 1.10f;
    state->repeat_last_n = 64;
    state->presence_penalty = 0.00f;
    state->frequency_penalty = 0.00f;
    state->mirostat = 0;
    state->mirostat_tau = 5.00f;
    state->mirostat_eta = 0.10f;
    state->typical_p = 1.00f;
    state->dry_multiplier = 0.00f;
    state->dry_base = 1.75f;
    state->dry_allowed_length = 2;
    state->dry_penalty_last_n = 64;
    state->xtc_probability = 0.00f;
    state->xtc_threshold = 0.10f;
    state->temperature_delta = 0.00f;
    state->temperature_exponent = 1.00f;
    state->top_n_sigma = 0.00f;
    state->adaptive_p_target = -1.00f;
    state->adaptive_p_decay = 0.90f;
    state->n_predict = -1;
    state->seed = -1;
    state->n_past = 0;
    state->n_ctx = 4096;
    state->verbose = 0;

    // --- Inference telemetry
    state->prepare_us = 0;
    state->t_eval_ms = 0.0;
    state->t_gen_ms = 0.0;
    state->n_eval = 0;
    state->n_gen = 0;
}

/**
 * @brief Copy persistent sampler settings into a detached value.
 * @param[in] state Live state with initialized scalar sampling options.
 * @return An independent copy with empty strings or vectors for absent storage.
 * @throws std::exception If copying a string or vector fails.
 * The native sampler and its mutable history are untouched.
 */
static SamplingOptions SamplingOptionsFromState(const LlamaState *state) {
    SamplingOptions options;
    options.temp = state->temp;
    options.top_p = state->top_p;
    options.min_p = state->min_p;
    options.repeat_penalty = state->repeat_penalty;
    options.presence_penalty = state->presence_penalty;
    options.frequency_penalty = state->frequency_penalty;
    options.mirostat_tau = state->mirostat_tau;
    options.mirostat_eta = state->mirostat_eta;
    options.typical_p = state->typical_p;
    options.dry_multiplier = state->dry_multiplier;
    options.dry_base = state->dry_base;
    options.xtc_probability = state->xtc_probability;
    options.xtc_threshold = state->xtc_threshold;
    options.temperature_delta = state->temperature_delta;
    options.temperature_exponent = state->temperature_exponent;
    options.top_n_sigma = state->top_n_sigma;
    options.adaptive_p_target = state->adaptive_p_target;
    options.adaptive_p_decay = state->adaptive_p_decay;
    options.top_k = state->top_k;
    options.repeat_last_n = state->repeat_last_n;
    options.n_predict = state->n_predict;
    options.mirostat = state->mirostat;
    options.seed = state->seed;
    options.dry_allowed_length = state->dry_allowed_length;
    options.dry_penalty_last_n = state->dry_penalty_last_n;
    options.grammar = state->grammar ? *state->grammar : std::string();
    options.json_schema = state->json_schema ? *state->json_schema : std::string();
    options.logit_bias = state->logit_bias ? *state->logit_bias : std::vector<llama_logit_bias>();
    options.dry_sequence_breakers =
        state->dry_sequence_breakers ? *state->dry_sequence_breakers : std::vector<std::string>();
    return options;
}

/**
 * @brief Install prepared settings by copying scalars and exchanging containers.
 * @param[in,out] state Destination with allocated grammar, schema, bias, and breaker storage.
 * @param[in,out] o Candidate settings. Receives the previous container contents.
 * The scalar fields of o are unchanged. Both callers publish prebuilt state
 * without allocating during commit.
 */
static void SwapSamplingOptions(LlamaState *state, SamplingOptions *o) noexcept {
    state->temp = o->temp;
    state->top_k = o->top_k;
    state->top_p = o->top_p;
    state->min_p = o->min_p;
    state->repeat_penalty = o->repeat_penalty;
    state->repeat_last_n = o->repeat_last_n;
    state->frequency_penalty = o->frequency_penalty;
    state->presence_penalty = o->presence_penalty;
    state->n_predict = o->n_predict;
    state->mirostat = o->mirostat;
    state->mirostat_tau = o->mirostat_tau;
    state->mirostat_eta = o->mirostat_eta;
    state->seed = o->seed;
    state->typical_p = o->typical_p;
    state->dry_multiplier = o->dry_multiplier;
    state->dry_base = o->dry_base;
    state->dry_allowed_length = o->dry_allowed_length;
    state->dry_penalty_last_n = o->dry_penalty_last_n;
    state->xtc_probability = o->xtc_probability;
    state->xtc_threshold = o->xtc_threshold;
    state->temperature_delta = o->temperature_delta;
    state->temperature_exponent = o->temperature_exponent;
    state->top_n_sigma = o->top_n_sigma;
    state->adaptive_p_target = o->adaptive_p_target;
    state->adaptive_p_decay = o->adaptive_p_decay;
    state->grammar->swap(o->grammar);
    state->json_schema->swap(o->json_schema);
    state->logit_bias->swap(o->logit_bias);
    state->dry_sequence_breakers->swap(o->dry_sequence_breakers);
}

/**
 * @brief Compare ordered logit-bias lists using exact token and float equality.
 * @param[in] left First borrowed list.
 * @param[in] right Second borrowed list.
 * @return True for equal lengths and identical token and bias pairs in the same order.
 */
static bool SameLogitBias(
    const std::vector<llama_logit_bias> &left, const std::vector<llama_logit_bias> &right) {
    if (left.size() != right.size())
        return false;
    for (size_t i = 0; i < left.size(); ++i) {
        if (left[i].token != right[i].token || left[i].bias != right[i].bias)
            return false;
    }
    return true;
}

/**
 * @brief Compare ordered string lists by exact string equality.
 * @param[in] left First borrowed list.
 * @param[in] right Second borrowed list.
 * @return True when the lists have the same strings in the same order.
 */
static bool SameStrings(
    const std::vector<std::string> &left, const std::vector<std::string> &right) {
    return left == right;
}

extern "C++" {
/**
 * @brief Check whether DRY is enabled.
 * @tparam Settings Detached options or live state with scalar sampler settings.
 * @param[in] o Sampling options to inspect.
 * @return True for a positive multiplier and positive history window.
 */
template <typename Settings>
static bool DryEnabled(const Settings &o) {
    return o.dry_multiplier > 0.0f && o.dry_penalty_last_n > 0;
}

/**
 * @brief Check whether XTC is enabled.
 * @tparam Settings Detached options or live state with scalar sampler settings.
 * @param[in] o Sampling options to inspect.
 * @return True for a positive activation probability.
 */
template <typename Settings>
static bool XtcEnabled(const Settings &o) {
    return o.xtc_probability > 0.0f;
}

/**
 * @brief Check for extra stages incompatible with Mirostat.
 * @tparam Settings Detached options or live state with scalar sampler settings.
 * @param[in] o Sampling options to inspect.
 * @return True for typical_p below one, enabled DRY or XTC, or positive top_n_sigma.
 */
template <typename Settings>
static bool ExtraSamplersEnabled(const Settings &o) {
    return o.typical_p < 1.0f || DryEnabled(o) || XtcEnabled(o) || o.top_n_sigma > 0.0f;
}

} // extern "C++"

/**
 * @brief Check whether the Adaptive-P selector is enabled.
 * @param[in] o Sampling options to inspect.
 * @return True for a nonnegative target. The validated disabled value is -1.
 */
static bool AdaptivePEnabled(const SamplingOptions &o) {
    return o.adaptive_p_target >= 0.0f;
}


// ---------- Sampling option conversion and validation ----------

/**
 * @brief Convert a Tcl integer without the signed-wide modulo conversion.
 * @param[in,out] interp Interpreter receiving Tcl conversion or overflow diagnostics.
 * @param[in,out] value Borrowed operand. Tcl may cache its integer representation.
 * @param[out] result Exact signed-wide value, written only on success.
 * @return TCL_OK for a representable integer, otherwise TCL_ERROR.
 * Short spellings cannot overflow even in hexadecimal. For other spellings,
 * Tcl parses the full integer in its original radix. A temporary Tcl object
 * takes ownership of the bignum and supplies its canonical decimal magnitude.
 */
static int GetExactWideIntFromObj(Tcl_Interp *interp, Tcl_Obj *value, Tcl_WideInt *result) {
    int length;
    Tcl_GetStringFromObj(value, &length);
    if (length <= 16)
        return Tcl_GetWideIntFromObj(interp, value, result);

    mp_int integer;
    if (Tcl_GetBignumFromObj(interp, value, &integer) != TCL_OK)
        return TCL_ERROR;
    const ScopedTclValue canonical(interp, Tcl_NewBignumObj(&integer));
    const char *decimal = Tcl_GetString(canonical.obj);
    char *end;
    errno = 0;
    const long long number = strtoll(decimal, &end, 10);
    if (errno == ERANGE || end == decimal || *end ||
        number < std::numeric_limits<Tcl_WideInt>::min() ||
        number > std::numeric_limits<Tcl_WideInt>::max()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("integer value does not fit in a signed wide integer", -1));
        Tcl_SetErrorCode(interp, "ARITH", "IOVERFLOW", "integer value too large to represent", NULL);
        return TCL_ERROR;
    }
    *result = static_cast<Tcl_WideInt>(number);
    return TCL_OK;
}

/**
 * @brief Convert a Tcl integer before narrowing to signed int.
 * @param[in,out] interp Interpreter receiving conversion diagnostics.
 * @param[in,out] value Borrowed Tcl operand.
 * @param[out] result Exact int, written only on success.
 * @return TCL_OK on success, or TCL_ERROR for malformed or overflowing input.
 */
static int GetExactIntFromObj(Tcl_Interp *interp, Tcl_Obj *value, int *result) {
    Tcl_WideInt number;
    if (GetExactWideIntFromObj(interp, value, &number) != TCL_OK)
        return TCL_ERROR;
    if (number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("integer value does not fit in a signed int", -1));
        Tcl_SetErrorCode(interp, "ARITH", "IOVERFLOW", "integer value too large to represent", NULL);
        return TCL_ERROR;
    }
    *result = static_cast<int>(number);
    return TCL_OK;
}

/**
 * @brief Detect U+0000 in a Tcl argument before passing it to a native string API.
 * @param[in,out] obj Borrowed Tcl value that may acquire a Unicode representation.
 * @return True if any Tcl Unicode code unit is zero.
 */
static bool TclObjectHasNul(Tcl_Obj *obj) {
    int length = 0;
    const Tcl_UniChar *characters = Tcl_GetUnicodeFromObj(obj, &length);
    for (int i = 0; i < length; ++i) {
        if (characters[i] == 0)
            return true;
    }
    return false;
}

/**
 * @brief Read a bounded floating-point option from Tcl.
 * @param[in,out] interp Interpreter used for conversion and diagnostics.
 * @param[in] name NUL-terminated option name used for range errors.
 * @param[in,out] value Borrowed object that may acquire a parsed representation.
 * @param[out] target Non-null destination in the option's native units.
 * @param[in] minimum Inclusive lower bound.
 * @param[in] maximum Inclusive upper bound.
 * @retval TCL_OK The converted value was stored.
 * @retval TCL_ERROR Conversion or range validation failed. Target is unchanged.
 * @pre Bounds are ordered and fit the destination type.
 * Checks the finite double before conversion to float.
 */
static int ParseOptionFloat(Tcl_Interp *interp,
    const char *name,
    Tcl_Obj *value,
    float *target,
    double minimum,
    double maximum) {
    double number;
    if (Tcl_GetDoubleFromObj(interp, value, &number) != TCL_OK)
        return TCL_ERROR;
    if (!std::isfinite(number) || number < minimum || number > maximum) {
        Tcl_SetObjResult(interp,
            Tcl_ObjPrintf("option \"%s\" must be between %.6g and %.6g", name, minimum, maximum));
        return TCL_ERROR;
    }
    *target = (float)number;
    return TCL_OK;
}

/**
 * @brief Read a bounded integer option from Tcl.
 * @param[in,out] interp Interpreter used for conversion and diagnostics.
 * @param[in] name NUL-terminated option name used for range errors.
 * @param[in,out] value Borrowed object that may acquire a parsed representation.
 * @param[out] target Non-null destination in the option's native units.
 * @param[in] minimum Inclusive lower bound.
 * @param[in] maximum Inclusive upper bound.
 * @retval TCL_OK The converted value was stored.
 * @retval TCL_ERROR Conversion or range validation failed. Target is unchanged.
 * @pre Bounds are ordered and fit the destination type.
 * Checks the exact signed-wide value against the option domain before narrowing.
 */
static int ParseOptionInt(Tcl_Interp *interp,
    const char *name,
    Tcl_Obj *value,
    int32_t *target,
    int minimum,
    int maximum) {
    Tcl_WideInt number;
    if (GetExactWideIntFromObj(interp, value, &number) != TCL_OK)
        return TCL_ERROR;
    if (number < minimum || number > maximum) {
        Tcl_SetObjResult(interp,
            Tcl_ObjPrintf("option \"%s\" must be between %d and %d", name, minimum, maximum));
        return TCL_ERROR;
    }
    *target = (int32_t)number;
    return TCL_OK;
}

/**
 * @brief Parse ordered token ID and logit adjustment pairs.
 * @param[in,out] interp Interpreter used for Tcl conversions and diagnostics.
 * @param[in,out] dict Borrowed Tcl list of alternating IDs and adjustment values.
 * @param[in] n_vocab Size of the active model vocabulary in tokens.
 * @param[out] biases Replacement bias vector, written after successful validation.
 * @retval TCL_OK The vector contains all pairs in input order, or is empty.
 * @retval TCL_ERROR A Tcl diagnostic was set. The destination was left unchanged.
 * @throws std::exception If vector allocation or assignment fails.
 *
 * @par Processing flow
 * - P1. Check the list shape and cap the number of pairs at min(4096, n_vocab).
 * - P2. Require unique integer IDs from 0 through n_vocab minus one. Accept
 *   finite additive logit adjustments in [-100, 100], or suppress for
 *   negative infinity.
 * - P3. Copy the completed vector into the destination.
 */
static int ParseLogitBias(
    Tcl_Interp *interp, Tcl_Obj *dict, int n_vocab, std::vector<llama_logit_bias> *biases) {
    int count;
    Tcl_Obj **elements;
    // --- P1. Check the shape and entry limit
    std::vector<llama_logit_bias> parsed;
    if (Tcl_ListObjGetElements(interp, dict, &count, &elements) != TCL_OK)
        return TCL_ERROR;
    if (count % 2 != 0) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("logit_bias must be a dictionary of token IDs and values", -1));
        return TCL_ERROR;
    }
    if (count / 2 > 4096 || count / 2 > n_vocab) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("logit_bias has too many entries", -1));
        return TCL_ERROR;
    }
    // --- P2. Validate token IDs and adjustments
    for (int i = 0; i < count; i += 2) {
        int token;
        if (GetExactIntFromObj(interp, elements[i], &token) != TCL_OK) {
            Tcl_SetObjResult(interp,
                Tcl_ObjPrintf(
                    "logit_bias token ID \"%s\" must be an integer", Tcl_GetString(elements[i])));
            return TCL_ERROR;
        }
        if (token < 0 || token >= n_vocab) {
            Tcl_SetObjResult(
                interp, Tcl_ObjPrintf("logit_bias token ID must be between 0 and %d", n_vocab - 1));
            return TCL_ERROR;
        }
        for (size_t j = 0; j < parsed.size(); ++j) {
            if (parsed[j].token == token) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate logit_bias token ID %d", token));
                return TCL_ERROR;
            }
        }
        float bias;
        if (strcmp(Tcl_GetString(elements[i + 1]), "suppress") == 0) {
            bias = -std::numeric_limits<float>::infinity();
        } else {
            double value;
            if (Tcl_GetDoubleFromObj(interp, elements[i + 1], &value) != TCL_OK) {
                Tcl_SetObjResult(interp,
                    Tcl_ObjPrintf(
                        "logit_bias for token %d must be a finite number or suppress", token));
                return TCL_ERROR;
            }
            if (!std::isfinite(value) || value < -100.0 || value > 100.0) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj("finite logit_bias values must be between -100 and 100", -1));
                return TCL_ERROR;
            }
            bias = (float)value;
        }
        parsed.push_back({token, bias});
    }
    // --- P3. Store the validated vector
    *biases = parsed;
    return TCL_OK;
}

/**
 * @brief Overlay validated sampling keys on a caller-owned candidate.
 * @param[in,out] interp Interpreter used for Tcl conversions and diagnostics.
 * @param[in,out] dict Borrowed Tcl list of alternating key and value objects.
 * @param[in] n_vocab Vocabulary size for validation of logit bias token IDs.
 * @param[in,out] options Initialized candidate containing defaults or inherited values.
 * @retval TCL_OK The updated candidate satisfies the parser's range and combination checks.
 * @retval TCL_ERROR Invalid input. Earlier keys may already have changed the candidate.
 * @throws std::exception If allocation or copying fails.
 * @pre Use a disposable candidate and discard it on failure. This function
 *      leaves native context and sampler state alone.
 *
 * @par Accepted values
 * Numeric ranges are inclusive. Temperature is 0 to 2; top_k is 1 to 1000
 * candidates; top_p, min_p, typical_p and xtc_probability are 0 to 1.
 * Repeat penalty is 0.000001 to 2. Frequency and presence penalties are -2 to 2.
 * Repeat and DRY history windows and DRY allowed length are 0 to 2048 tokens.
 * DRY multiplier is 0 to 100; its base is 1 to 100. XTC threshold is 0 to 0.5.
 * Temperature delta and top_n_sigma range from 0 to the maximum finite float.
 * Temperature exponent starts at 0.000001 and has the same upper bound.
 * Adaptive-P target is -1 (disabled) or 0 to 1; decay is 0 to 0.99.
 * Mirostat mode is 0 to 2, tau is 0 to 10, and eta is 0 to 1.
 * Seed is -1 or a nonnegative int32; num_predict is -1 or a positive int32 token count.
 * Grammar and schema use Tcl string bytes and reject an early C string terminator.
 * DRY accepts up to 64 distinct nonempty breakers of 1 to 40 Tcl string bytes
 * with no early C string terminator. Logit bias follows ParseLogitBias.
 *
 * @par Processing flow
 * - P1. Validate the shape of the key-value list.
 * - P2. Reject unknown or duplicate keys and apply each checked value.
 * - P3. Reject mutually exclusive grammar and schema, DRY without history,
 *   Mirostat with extra stages, dynamic temperature or Adaptive-P, and
 *   dynamic temperature or Adaptive-P with zero base temperature. Check the
 *   float32 temperature sum, the Adaptive-P sentinel, and the prediction limit.
 */
static int ParseSamplingDict(
    Tcl_Interp *interp, Tcl_Obj *dict, int n_vocab, SamplingOptions *options) {
    int count;
    Tcl_Obj **elements;
    // --- P1. Validate the key-value list
    std::vector<std::string> seen;
    if (Tcl_ListObjGetElements(interp, dict, &count, &elements) != TCL_OK)
        return TCL_ERROR;
    if (count % 2 != 0) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("-options value must be a key-value dictionary", -1));
        return TCL_ERROR;
    }
    // --- P2. Validate and apply individual keys
    for (int i = 0; i < count; i += 2) {
        Tcl_Obj *key = elements[i];
        Tcl_Obj *value = elements[i + 1];
        const char *name = Tcl_GetString(key);
        for (size_t i = 0; i < seen.size(); ++i) {
            if (seen[i] == name) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate option key \"%s\"", name));
                return TCL_ERROR;
            }
        }
        seen.push_back(name);
        int code = TCL_OK;
        if (strcmp(name, "grammar") == 0 || strcmp(name, "json_schema") == 0) {
            int length;
            const char *text = Tcl_GetStringFromObj(value, &length);
            if (TclObjectHasNul(value)) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("%s must not contain NUL", name));
                return TCL_ERROR;
            }
            if (strcmp(name, "grammar") == 0)
                options->grammar.assign(text, length);
            else
                options->json_schema.assign(text, length);
        } else if (strcmp(name, "logit_bias") == 0) {
            code = ParseLogitBias(interp, value, n_vocab, &options->logit_bias);
        } else if (strcmp(name, "typical_p") == 0)
            code = ParseOptionFloat(interp, name, value, &options->typical_p, 0.0, 1.0);
        else if (strcmp(name, "dry_multiplier") == 0)
            code = ParseOptionFloat(interp, name, value, &options->dry_multiplier, 0.0, 100.0);
        else if (strcmp(name, "dry_base") == 0)
            code = ParseOptionFloat(interp, name, value, &options->dry_base, 1.0, 100.0);
        else if (strcmp(name, "dry_allowed_length") == 0)
            code = ParseOptionInt(interp, name, value, &options->dry_allowed_length, 0, 2048);
        else if (strcmp(name, "dry_penalty_last_n") == 0)
            code = ParseOptionInt(interp, name, value, &options->dry_penalty_last_n, 0, 2048);
        else if (strcmp(name, "dry_sequence_breakers") == 0) {
            int breaker_count;
            Tcl_Obj **breaker_objects;
            std::vector<std::string> breakers;
            if (Tcl_ListObjGetElements(interp, value, &breaker_count, &breaker_objects) != TCL_OK) {
                return TCL_ERROR;
            }
            if (breaker_count > 64) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj("dry_sequence_breakers accepts at most 64 entries", -1));
                return TCL_ERROR;
            }
            for (int j = 0; j < breaker_count; ++j) {
                int length;
                const char *text = Tcl_GetStringFromObj(breaker_objects[j], &length);
                if (length == 0 || length > 40 || TclObjectHasNul(breaker_objects[j])) {
                    Tcl_SetObjResult(interp,
                        Tcl_NewStringObj(
                            "each dry_sequence_breaker must contain 1 to 40 bytes and no NUL", -1));
                    return TCL_ERROR;
                }
                std::string breaker(text, (size_t)length);
                for (size_t k = 0; k < breakers.size(); ++k) {
                    if (breakers[k] == breaker) {
                        Tcl_SetObjResult(
                            interp, Tcl_ObjPrintf("duplicate dry_sequence_breaker at index %d", j));
                        return TCL_ERROR;
                    }
                }
                breakers.push_back(breaker);
            }
            options->dry_sequence_breakers = breakers;
        } else if (strcmp(name, "xtc_probability") == 0)
            code = ParseOptionFloat(interp, name, value, &options->xtc_probability, 0.0, 1.0);
        else if (strcmp(name, "xtc_threshold") == 0)
            code = ParseOptionFloat(interp, name, value, &options->xtc_threshold, 0.0, 0.5);
        else if (strcmp(name, "temperature_delta") == 0)
            code = ParseOptionFloat(interp,
                name,
                value,
                &options->temperature_delta,
                0.0,
                std::numeric_limits<float>::max());
        else if (strcmp(name, "temperature_exponent") == 0)
            code = ParseOptionFloat(interp,
                name,
                value,
                &options->temperature_exponent,
                0.000001,
                std::numeric_limits<float>::max());
        else if (strcmp(name, "top_n_sigma") == 0)
            code = ParseOptionFloat(
                interp, name, value, &options->top_n_sigma, 0.0, std::numeric_limits<float>::max());
        else if (strcmp(name, "adaptive_p_target") == 0)
            code = ParseOptionFloat(interp, name, value, &options->adaptive_p_target, -1.0, 1.0);
        else if (strcmp(name, "adaptive_p_decay") == 0)
            code = ParseOptionFloat(interp, name, value, &options->adaptive_p_decay, 0.0, 0.99);
        else if (strcmp(name, "temperature") == 0)
            code = ParseOptionFloat(interp, name, value, &options->temp, 0.0, 2.0);
        else if (strcmp(name, "top_k") == 0)
            code = ParseOptionInt(interp, name, value, &options->top_k, 1, 1000);
        else if (strcmp(name, "top_p") == 0)
            code = ParseOptionFloat(interp, name, value, &options->top_p, 0.0, 1.0);
        else if (strcmp(name, "min_p") == 0)
            code = ParseOptionFloat(interp, name, value, &options->min_p, 0.0, 1.0);
        else if (strcmp(name, "repeat_penalty") == 0)
            code = ParseOptionFloat(interp, name, value, &options->repeat_penalty, 0.000001, 2.0);
        else if (strcmp(name, "repeat_last_n") == 0)
            code = ParseOptionInt(interp, name, value, &options->repeat_last_n, 0, 2048);
        else if (strcmp(name, "frequency_penalty") == 0)
            code = ParseOptionFloat(interp, name, value, &options->frequency_penalty, -2.0, 2.0);
        else if (strcmp(name, "presence_penalty") == 0)
            code = ParseOptionFloat(interp, name, value, &options->presence_penalty, -2.0, 2.0);
        else if (strcmp(name, "num_predict") == 0)
            code = ParseOptionInt(interp, name, value, &options->n_predict, -1, INT32_MAX);
        else if (strcmp(name, "mirostat") == 0)
            code = ParseOptionInt(interp, name, value, &options->mirostat, 0, 2);
        else if (strcmp(name, "mirostat_tau") == 0)
            code = ParseOptionFloat(interp, name, value, &options->mirostat_tau, 0.0, 10.0);
        else if (strcmp(name, "mirostat_eta") == 0)
            code = ParseOptionFloat(interp, name, value, &options->mirostat_eta, 0.0, 1.0);
        else if (strcmp(name, "seed") == 0)
            code = ParseOptionInt(interp, name, value, &options->seed, -1, INT32_MAX);
        else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown sampling option \"%s\"", name));
            code = TCL_ERROR;
        }
        if (code != TCL_OK)
            return TCL_ERROR;
    }
    // --- P3. Check the resulting combination
    if (!options->grammar.empty() && !options->json_schema.empty()) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("grammar and json_schema are mutually exclusive", -1));
        return TCL_ERROR;
    }
    if (options->dry_multiplier > 0.0f && options->dry_penalty_last_n == 0) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("dry_multiplier requires dry_penalty_last_n greater than zero", -1));
        return TCL_ERROR;
    }
    if (options->mirostat != 0 && ExtraSamplersEnabled(*options)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "typical_p, DRY, XTC and top_n_sigma cannot be combined with Mirostat; disable them or set mirostat 0", -1));
        return TCL_ERROR;
    }
    if (options->mirostat != 0 &&
        (options->temperature_delta > 0.0f || AdaptivePEnabled(*options))) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "dynamic temperature and adaptive_p cannot be combined with Mirostat", -1));
        return TCL_ERROR;
    }
    if (options->temperature_delta > 0.0f && options->temp <= 0.0f) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("temperature_delta requires temperature greater than zero", -1));
        return TCL_ERROR;
    }
    if (options->temperature_delta > 0.0f &&
        (double)options->temp + (double)options->temperature_delta >
            (double)std::numeric_limits<float>::max()) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("temperature plus temperature_delta must fit in finite float32", -1));
        return TCL_ERROR;
    }
    if (options->adaptive_p_target < 0.0f && options->adaptive_p_target != -1.0f) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("adaptive_p_target must be -1 (disabled) or between 0 and 1", -1));
        return TCL_ERROR;
    }
    if (AdaptivePEnabled(*options) && options->temp <= 0.0f) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("adaptive_p requires temperature greater than zero", -1));
        return TCL_ERROR;
    }
    if (options->n_predict == 0) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("option \"num_predict\" must be -1 or a positive integer", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}


// ---------- Native sampler chain construction ----------

/**
 * @brief Transfer a native component to an existing sampler chain.
 * @param[in,out] chain Live native chain that will own the component.
 * @param[in] sampler Owned component to consume, or null if construction failed.
 * @retval 1 The chain now owns the component.
 * @retval 0 No component was provided and the chain was not changed.
 * @throws std::exception If adding to the chain throws. The guard frees the
 *                        component before propagation.
 */
static int AddSampler(struct llama_sampler *chain, struct llama_sampler *sampler) {
    if (!sampler)
        return 0;
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> pending(
        sampler, llama_sampler_free);
    llama_sampler_chain_add(chain, sampler);
    pending.release();
    return 1;
}

/**
 * @brief Build a new native sampler chain from validated options.
 * @param[in] state Live context state supplying the borrowed model vocabulary.
 * @param[in] o Validated sampler settings, including Mirostat mode 0, 1, or 2.
 * @param[in] restriction Owned plan grammar, or null to use the call's grammar.
 * @param[in] infill Add the validated FIM candidate filter before final selection.
 * @return An owned native chain on success, or null if native construction fails.
 * @throws std::exception If schema conversion, allocation or chain construction throws.
 *
 * @par Ownership
 * Free a successful chain with llama_sampler_free before releasing its model.
 * Before transfer, the guard owns the chain and any attached components.
 * The current context and its installed sampler are unchanged.
 *
 * @par Processing flow
 * - P1. Convert JSON Schema to grammar when present and initialize the chain.
 * - P2. Add grammar at rule root when present, optional logit bias, mandatory
 *   penalties, and optional DRY, in that order.
 * - P3. In mode 0, add optional top-n-sigma, top-k, optional typical, top-p,
 *   min-p, optional XTC, optional infill and fixed or extended temperature. Finish with
 *   Adaptive-P when enabled, greedy at zero temperature, or distribution
 *   sampling otherwise. In mode 1 or 2 add fixed temperature and the selected
 *   Mirostat implementation. Transfer the completed chain.
 */
static struct llama_sampler *CreateSampler(const LlamaState *state, const SamplingOptions &o,
    llama_sampler *restriction = nullptr, bool infill = false) {
    // --- P1. Resolve grammar and allocate the chain
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> plan_grammar(
        restriction, llama_sampler_free);
    std::string effective_grammar =
        o.json_schema.empty() ? o.grammar : ConvertJsonSchema(o.json_schema);
    struct llama_sampler_chain_params params = llama_sampler_chain_default_params();
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(params), llama_sampler_free);
    if (!sampler)
        return NULL;
    // --- P2. Attach restrictions and history penalties
    if (plan_grammar) {
        AddSampler(sampler.get(), plan_grammar.release());
    } else if (!effective_grammar.empty() &&
        !AddSampler(sampler.get(),
            llama_sampler_init_grammar(state->vocab, effective_grammar.c_str(), "root"))) {
        return NULL;
    }
    if (!o.logit_bias.empty() &&
        !AddSampler(sampler.get(),
            llama_sampler_init_logit_bias(llama_vocab_n_tokens(state->vocab),
                (int32_t)o.logit_bias.size(),
                o.logit_bias.data()))) {
        return NULL;
    }
    if (!AddSampler(sampler.get(),
            llama_sampler_init_penalties(llama_vocab_n_tokens(state->vocab),
                o.repeat_last_n,
                o.repeat_penalty,
                o.frequency_penalty,
                o.presence_penalty))) {
        return NULL;
    }
    if (DryEnabled(o)) {
        std::vector<const char *> breakers;
        breakers.reserve(o.dry_sequence_breakers.size());
        for (size_t i = 0; i < o.dry_sequence_breakers.size(); ++i) {
            breakers.push_back(o.dry_sequence_breakers[i].c_str());
        }
        const char **breaker_data = breakers.empty() ? NULL : breakers.data();
        if (!AddSampler(sampler.get(),
                llama_sampler_init_dry(state->vocab,
                    o.dry_multiplier,
                    o.dry_base,
                    o.dry_allowed_length,
                    o.dry_penalty_last_n,
                    breaker_data,
                    breakers.size()))) {
            return NULL;
        }
    }
    // --- P3. Configure selection and transfer the chain
    if (o.mirostat == 0) {
        if ((o.top_n_sigma > 0.0f &&
                !AddSampler(sampler.get(), llama_sampler_init_top_n_sigma(o.top_n_sigma))) ||
            !AddSampler(sampler.get(), llama_sampler_init_top_k(o.top_k)) ||
            (o.typical_p < 1.0f &&
                !AddSampler(sampler.get(), llama_sampler_init_typical(o.typical_p, 1))) ||
            !AddSampler(sampler.get(), llama_sampler_init_top_p(o.top_p, 1)) ||
            !AddSampler(sampler.get(), llama_sampler_init_min_p(o.min_p, 1)) ||
            (XtcEnabled(o) &&
                !AddSampler(sampler.get(),
                    llama_sampler_init_xtc(o.xtc_probability, o.xtc_threshold, 1, o.seed))) ||
            (infill && !AddSampler(sampler.get(), llama_sampler_init_infill(state->vocab))) ||
            !AddSampler(sampler.get(),
                o.temperature_delta > 0.0f
                    ? llama_sampler_init_temp_ext(
                          o.temp, o.temperature_delta, o.temperature_exponent)
                    : llama_sampler_init_temp(o.temp)) ||
            !AddSampler(sampler.get(),
                AdaptivePEnabled(o) ? llama_sampler_init_adaptive_p(
                                          o.adaptive_p_target, o.adaptive_p_decay, (uint32_t)o.seed)
                                    : (o.temp == 0.0f ? llama_sampler_init_greedy()
                                                      : llama_sampler_init_dist(o.seed)))) {
            return NULL;
        }
    } else if (o.mirostat == 1) {
        if (!AddSampler(sampler.get(), llama_sampler_init_temp(o.temp))) {
            return NULL;
        }
        if (!AddSampler(sampler.get(),
                llama_sampler_init_mirostat(llama_vocab_n_tokens(state->vocab),
                    o.seed,
                    o.mirostat_tau,
                    o.mirostat_eta,
                    100))) {
            return NULL;
        }
    } else if (o.mirostat == 2) {
        if (!AddSampler(sampler.get(), llama_sampler_init_temp(o.temp))) {
            return NULL;
        }
        if (!AddSampler(sampler.get(),
                llama_sampler_init_mirostat_v2(o.seed, o.mirostat_tau, o.mirostat_eta))) {
            return NULL;
        }
    }
    return sampler.release();
}


// ---------- Call-local parsing and sampler updates ----------

/**
 * @brief Hold generate or chat options until they can be applied.
 * The callback and system pointers borrow Tcl argument bytes for the current
 * call. Sampling and stop IDs are owned by this value.
 */
struct ParsedCallOptions {
    GenerationControl control; ///< Optional polling and result detail settings.
    SamplingOptions sampling; ///< Candidate persistent sampling settings.
    const char *callback; ///< One Tcl command name, or null when absent.
    const char *system; ///< System prompt text for generate, or null.
    Tcl_Obj *prompt_ids; ///< Borrowed pretokenized prompt for generate, or null.
    int reset; ///< Whether generate requests inference reset.
    int has_sampling; ///< Whether options or a token limit were supplied.
    std::vector<llama_token> stop_ids; ///< Vocabulary IDs that stop this call.
};

/**
 * @brief Parse generate or chat switches without modifying the handle.
 * @param[in,out] interp Interpreter used for Tcl conversions and diagnostics.
 * @param[in] objc Number of words, including the command, handle and payload.
 * @param[in,out] objv Borrowed words. Tcl may cache parsed representations.
 * @param[in] state Live handle supplying persistent options and vocabulary.
 * @param[in] chat Zero for llama::generate, nonzero for llama::chat.
 * @param[out] parsed Fresh call-local destination, discarded on failure.
 * @retval TCL_OK All switches and cross-option constraints passed.
 * @retval TCL_ERROR Invalid switch or value. The candidate may be partially filled.
 * @throws std::exception If copying or allocating parsed settings fails.
 * @pre objc is at least three and the caller keeps the arguments live.
 *
 * @par Processing flow
 * - P1. Copy persistent sampling defaults. Initialize optional switches as absent.
 * - P2. Read name-value pairs once each. Both modes accept a nonempty -callback
 *   command name, -control prefix, -details boolean, -options dictionary,
 *   -max_tokens (converted value -1 or a positive int32 count), and -stop_ids from the
 *   vocabulary. Both accept -logprobs, -top_logprobs and -logprob_callback.
 *   Only generate accepts -reset boolean, -system text and -prompt_ids list.
 * - P3. Enforce one token limit and validate observation dependencies and bounds.
 */
static int ParseCallOptions(Tcl_Interp *interp,
    int objc,
    Tcl_Obj *const objv[],
    LlamaState *state,
    int chat,
    ParsedCallOptions *parsed) {
    // --- P1. Seed the call-local options
    parsed->sampling = SamplingOptionsFromState(state);
    parsed->callback = NULL;
    parsed->system = NULL;
    parsed->prompt_ids = NULL;
    parsed->reset = 0;
    parsed->has_sampling = 0;
    std::vector<std::string> seen;
    int saw_max_tokens = 0;
    // --- P2. Parse each supplied switch
    for (int i = 3; i < objc; i += 2) {
        const char *name = Tcl_GetString(objv[i]);
        if (i + 1 >= objc) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("option \"%s\" requires a value", name));
            return TCL_ERROR;
        }
        for (size_t j = 0; j < seen.size(); ++j) {
            if (seen[j] == name) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate option \"%s\"", name));
                return TCL_ERROR;
            }
        }
        seen.push_back(name);
        if (!strcmp(name, "-control") || !strcmp(name, "-details")) {
            if (ParseGenerationControl(interp, name, objv[i + 1], &parsed->control) != TCL_OK)
                return TCL_ERROR;
        } else if (strcmp(name, "-fit_context") == 0) {
            int enabled = 0;
            if (Tcl_GetBooleanFromObj(interp, objv[i + 1], &enabled) != TCL_OK) {
                return TCL_ERROR;
            }
            parsed->control.fit_context = enabled;
        } else if (strcmp(name, "-stops") == 0) {
            if (ParseTextStops(interp, objv[i + 1], parsed->control.stops) != TCL_OK) {
                return TCL_ERROR;
            }
        } else if (strcmp(name, "-logprobs") == 0) {
            int enabled;
            if (Tcl_GetBooleanFromObj(interp, objv[i + 1], &enabled) != TCL_OK) {
                return TCL_ERROR;
            }
            parsed->control.logprobs = enabled != 0;
        } else if (strcmp(name, "-top_logprobs") == 0) {
            int32_t top;
            if (ParseOptionInt(interp, name, objv[i + 1], &top, 0, max_top_logprobs) != TCL_OK) {
                return TCL_ERROR;
            }
            parsed->control.top_logprobs = top;
        } else if (strcmp(name, "-logprob_callback") == 0) {
            int count;
            if (Tcl_ListObjLength(interp, objv[i + 1], &count) != TCL_OK) {
                return TCL_ERROR;
            }
            if (!count) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
                    "-logprob_callback requires a nonempty command prefix", -1));
                return TCL_ERROR;
            }
            parsed->control.logprob_callback = objv[i + 1];
        } else if (strcmp(name, "-callback") == 0) {
            parsed->callback = Tcl_GetString(objv[i + 1]);
            if (!parsed->callback[0]) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("option \"-callback\" must not be empty", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(name, "-options") == 0) {
            if (ParseSamplingDict(
                    interp, objv[i + 1], llama_vocab_n_tokens(state->vocab), &parsed->sampling) !=
                TCL_OK) {
                return TCL_ERROR;
            }
            parsed->has_sampling = 1;
        } else if (strcmp(name, "-reset") == 0 && !chat) {
            if (Tcl_GetBooleanFromObj(interp, objv[i + 1], &parsed->reset) != TCL_OK) {
                return TCL_ERROR;
            }
        } else if (strcmp(name, "-system") == 0 && !chat) {
            parsed->system = Tcl_GetString(objv[i + 1]);
        } else if (strcmp(name, "-prompt_ids") == 0 && !chat) {
            parsed->prompt_ids = objv[i + 1];
        } else if (strcmp(name, "-max_tokens") == 0) {
            int32_t max_tokens = parsed->sampling.n_predict;
            if (ParseOptionInt(interp, name, objv[i + 1], &max_tokens, -1, INT32_MAX) != TCL_OK) {
                return TCL_ERROR;
            }
            if (max_tokens == 0) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj(
                        "option \"-max_tokens\" must be -1 or a positive integer", -1));
                return TCL_ERROR;
            }
            parsed->sampling.n_predict = max_tokens;
            parsed->has_sampling = 1;
            saw_max_tokens = 1;
        } else if (strcmp(name, "-stop_ids") == 0) {
            int count;
            Tcl_Obj **elements;
            if (Tcl_ListObjGetElements(interp, objv[i + 1], &count, &elements) != TCL_OK) {
                return TCL_ERROR;
            }
            int vocab_size = llama_vocab_n_tokens(state->vocab);
            for (int j = 0; j < count; ++j) {
                int id;
                if (GetExactIntFromObj(interp, elements[j], &id) != TCL_OK)
                    return TCL_ERROR;
                if (id < 0 || id >= vocab_size) {
                    Tcl_SetObjResult(interp,
                        Tcl_ObjPrintf("stop token ID must be between 0 and %d", vocab_size - 1));
                    return TCL_ERROR;
                }
                parsed->stop_ids.push_back((llama_token)id);
            }
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown option \"%s\"", name));
            return TCL_ERROR;
        }
    }
    // --- P3. Enforce one token limit and validate observation bounds
    if (saw_max_tokens) {
        for (int i = 3; i < objc; i += 2) {
            if (strcmp(Tcl_GetString(objv[i]), "-options") == 0) {
                Tcl_Obj *value = NULL;
                Tcl_Obj *key = Tcl_NewStringObj("num_predict", -1);
                Tcl_IncrRefCount(key);
                int code = Tcl_DictObjGet(interp, objv[i + 1], key, &value);
                Tcl_DecrRefCount(key);
                if (code != TCL_OK)
                    return TCL_ERROR;
                if (value) {
                    Tcl_SetObjResult(interp,
                        Tcl_NewStringObj(
                            "-max_tokens and -options num_predict cannot be used together", -1));
                    return TCL_ERROR;
                }
            }
        }
    }
    const GenerationControl &control = parsed->control;
    if (!control.logprobs && (control.top_logprobs || control.logprob_callback)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "positive -top_logprobs or -logprob_callback requires -logprobs true", -1));
        return GenerationError(interp, "logprob_input");
    }
    if (control.logprobs && (parsed->sampling.n_predict > max_logprob_tokens ||
            llama_vocab_n_tokens(state->vocab) > max_logprob_vocab)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "logprobs requires at most 4096 output tokens and 1048576 vocabulary IDs", -1));
        return GenerationError(interp, "logprob_limit");
    }
    return TCL_OK;
}

/**
 * @brief Apply validated per-call settings to the persistent sampler configuration.
 * @param[in,out] interp Interpreter that receives construction failure diagnostics.
 * @param[in,out] state Live context with allocated persistent sampling storage.
 * @param[in,out] parsed Validated candidate. On replacement its containers receive
 *                       the retired settings and its scalar fields remain unchanged.
 * @retval TCL_OK No update was needed, scalar settings were updated in place,
 *                or a newly built sampler replaced the old one.
 * @retval TCL_ERROR Construction returned null or raised a standard exception.
 *                   The installed sampler and options remain unchanged in these cases.
 * @pre The enclosing operation protects the handle. Generate and chat call this
 *      after input preparation and capacity checks, before reset or prompt decode.
 *
 * @par Processing flow
 * - P1. Skip absent updates. If equivalent for the sampler, keep its history and
 *   store the token limit and inactive temperature exponent and Adaptive-P decay.
 * - P2. Build a replacement before touching state. Report construction failure.
 * - P3. Exchange persistent options, transfer the replacement, and free the old chain.
 */
static int CommitCallSampling(
    Tcl_Interp *interp, LlamaState *state, ParsedCallOptions &parsed) {
    // --- P1. Skip absent updates or keep an equivalent sampler
    if (!parsed.has_sampling)
        return TCL_OK;
    const SamplingOptions &o = parsed.sampling;
    const bool same_temperature =
        state->temperature_delta == o.temperature_delta &&
        (o.temperature_delta == 0.0f || state->temperature_exponent == o.temperature_exponent);
    const bool same_adaptive_p =
        state->adaptive_p_target == o.adaptive_p_target &&
        (!AdaptivePEnabled(o) || state->adaptive_p_decay == o.adaptive_p_decay);
    if (state->temp == o.temp && state->top_k == o.top_k && state->top_p == o.top_p &&
        state->min_p == o.min_p && state->repeat_penalty == o.repeat_penalty &&
        state->repeat_last_n == o.repeat_last_n &&
        state->frequency_penalty == o.frequency_penalty &&
        state->presence_penalty == o.presence_penalty && state->mirostat == o.mirostat &&
        state->mirostat_tau == o.mirostat_tau && state->mirostat_eta == o.mirostat_eta &&
        same_temperature && state->top_n_sigma == o.top_n_sigma && same_adaptive_p &&
        state->seed == o.seed && *state->grammar == o.grammar &&
        *state->json_schema == o.json_schema && SameLogitBias(*state->logit_bias, o.logit_bias) &&
        state->typical_p == o.typical_p && state->dry_multiplier == o.dry_multiplier &&
        state->dry_base == o.dry_base && state->dry_allowed_length == o.dry_allowed_length &&
        state->dry_penalty_last_n == o.dry_penalty_last_n &&
        state->xtc_probability == o.xtc_probability && state->xtc_threshold == o.xtc_threshold &&
        SameStrings(*state->dry_sequence_breakers, o.dry_sequence_breakers)) {
        state->n_predict = o.n_predict;
        state->temperature_exponent = o.temperature_exponent;
        state->adaptive_p_decay = o.adaptive_p_decay;
        return TCL_OK;
    }
    // --- P2. Construct a replacement chain while the previous configuration stays live
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        nullptr, llama_sampler_free);
    try {
        sampler.reset(CreateSampler(state, parsed.sampling));
#ifdef TCLLLAMA_TESTING
        if (sampler && ConsumeTestFailure(interp, "sampling_before_install"))
            throw std::bad_alloc();
#endif
    } catch (const std::invalid_argument &error) {
        if (!parsed.sampling.json_schema.empty()) {
            Tcl_SetErrorCode(interp, "TCLLLAMA", "GENERATION", "SCHEMA", nullptr);
        }
        Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
        return TCL_ERROR;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
        return TCL_ERROR;
    }
    if (!sampler) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Failed to create sampler or invalid grammar", -1));
        return TCL_ERROR;
    }
    // --- P3. Publish options and sampler together without allocating
    llama_sampler *previous = state->sampler;
    SwapSamplingOptions(state, &parsed.sampling);
    state->sampler = sampler.release();
    if (previous)
        llama_sampler_free(previous);
    return TCL_OK;
}

// ---------- Batch preparation and inference reset ----------

extern "C++" {
/**
 * @brief Own all arrays for a variable-length native token batch.
 * The engine borrows the batch and its arrays for encode/decode. Each row has
 * one sequence ID in a flat backing array. Cleanup frees entire allocations
 * even when preparation fails partway through, independently of n_tokens.
 */
struct TokenBatch {
    llama_batch batch = {}; ///< Native view whose array pointers are owned here.
    llama_seq_id *row_ids = NULL; ///< Backing storage for all sequence-ID rows.

#ifdef TCLLLAMA_TESTING
    TestProbeState *probes = nullptr; ///< Borrowed from the allocating interpreter.
#endif

    /**
     * @brief Allocate an array and record successful acquisition for the test interpreter.
     * @tparam T Native batch element type.
     * @param[in] count Element count with a checked allocation size.
     * @return Owned storage, or null on allocation failure.
     */
    template <typename T>
    T *Acquire(size_t count) {
        T *data = static_cast<T *>(malloc(count * sizeof(T)));
#ifdef TCLLLAMA_TESTING
        if (probes && data)
            ++probes->batch_blocks;
#endif
        return data;
    }

    /**
     * @brief Release one array owned by this batch.
     * @param[in] data Owned storage or null.
     */
    void Release(void *data) {
#ifdef TCLLLAMA_TESTING
        if (probes && data)
            --probes->batch_blocks;
#endif
        free(data);
    }

    /** @brief Initialize an empty owner. */
    TokenBatch() = default;
    TokenBatch(const TokenBatch &) = delete;
    TokenBatch &operator=(const TokenBatch &) = delete;

    /**
     * @brief Allocate the arrays and wire each row to its sequence ID.
     * @param[in,out] interp Interpreter receiving an allocation diagnostic.
     * @param[in] count Number of rows to allocate, within native int32 range.
     * @return TCL_OK on success, or TCL_ERROR with storage still owned by this guard.
     * @pre Call once on an empty owner. The caller supplies the rows before evaluation.
     */
    int Allocate(Tcl_Interp *interp, int32_t count) {
#ifdef TCLLLAMA_TESTING
        probes = GetTestProbeState(interp);
#endif
        const size_t size = (size_t)count;
        if (count <= 0 || size > std::numeric_limits<size_t>::max() / sizeof(llama_seq_id *)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid native token batch size", -1));
            return TCL_ERROR;
        }
        batch.token = Acquire<llama_token>(size);
        if (batch.token)
            batch.pos = Acquire<llama_pos>(size);
        if (batch.pos)
            batch.n_seq_id = Acquire<int32_t>(size);
        if (batch.n_seq_id)
            batch.logits = Acquire<int8_t>(size);
        if (batch.logits) {
#ifdef TCLLLAMA_TESTING
            if (!ConsumeTestFailure(interp, "batch_outer_arrays"))
#endif
                batch.seq_id = Acquire<llama_seq_id *>(size);
        }
        if (!batch.seq_id) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Failed to allocate native token batch", -1));
            return TCL_ERROR;
        }
#ifdef TCLLLAMA_TESTING
        if (!ConsumeTestFailure(interp, "batch_row_storage"))
#endif
            row_ids = Acquire<llama_seq_id>(size);
        if (!row_ids) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Failed to allocate native batch sequence IDs", -1));
            return TCL_ERROR;
        }
        for (size_t i = 0; i < size; ++i)
            batch.seq_id[i] = &row_ids[i];
        return TCL_OK;
    }

    /** @brief Destroy the owned arrays in reverse acquisition order. */
    ~TokenBatch() {
        Release(row_ids);
        Release(batch.seq_id);
        Release(batch.logits);
        Release(batch.n_seq_id);
        Release(batch.pos);
        Release(batch.token);
    }
};
} // extern "C++"


/**
 * @brief Job cancellation state shared by the submitting interpreter and engine.
 * The registry is keyed by a copied transport correlation value. Neither Tcl nor
 * the transport receives an address. Engine callbacks touch only the atomics.
 */
struct ExecutionSignal {
    Tcl_Interp *creator; ///< Submitting interpreter, compared under the registry lock.
    std::atomic<int64_t> requested{0}; ///< First request in ggml monotonic microseconds.
    std::atomic<int64_t> observed{0}; ///< First CPU graph abort observation.
    std::atomic<int64_t> returned{0}; ///< Return from the observed graph and synchronization.
    std::atomic<int64_t> load_observed{0}; ///< Loader progress hook declined more work.
    std::atomic<int64_t> load_returned{0}; ///< Model-load return after observation.
};

static std::mutex execution_signals_mutex;
static std::map<std::string, std::shared_ptr<ExecutionSignal>> execution_signals;
static const char execution_signal_owner_key[] = "tclllama.execution.signalOwner";

/**
 * @brief Erase active registry entries when their creator interpreter is deleted.
 * @param[in] cd Unused.
 * @param[in] interp Registry entry creator.
 * Attached work retains its own reference until its native operation has unwound.
 */
static void DeleteExecutionSignals(ClientData, Tcl_Interp *interp) {
    std::lock_guard<std::mutex> lock(execution_signals_mutex);
    for (auto it = execution_signals.begin(); it != execution_signals.end();) {
        if (it->second->creator == interp) {
            it = execution_signals.erase(it);
        } else {
            ++it;
        }
    }
}

/**
 * @brief Manage an internal cancellation cell using a copied correlation key.
 * @param[in] cd Unused.
 * @param[in,out] interp Creator or caller of a lifecycle operation.
 * @param[in] objc Three words.
 * @param[in,out] objv Command, operation and correlation key.
 * @retval TCL_OK Create, request, or release succeeded. Release returns timing values.
 * @retval TCL_ERROR Invalid arguments, unknown key, conflicting key or foreign creator.
 * Only the creator can request or release the signal. Release removes the registry
 * reference. It can race with engine observation because attached scopes retain it.
 */
static int Llama_ExecutionSignal_Cmd(
    ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "create|request|release correlation");
        return TCL_ERROR;
    }
    int length = 0;
    const char *key_bytes = Tcl_GetStringFromObj(objv[2], &length);
    const std::string action(Tcl_GetString(objv[1]));
    if (length <= 0 || length > 256) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid signal correlation", -1));
        return TCL_ERROR;
    }
    const std::string key(key_bytes, length);
    std::lock_guard<std::mutex> lock(execution_signals_mutex);
    const auto it = execution_signals.find(key);
    if (action == "create" && it == execution_signals.end() &&
        execution_signals.size() < 1024) {
        auto signal = std::make_shared<ExecutionSignal>();
        signal->creator = interp;
        execution_signals.emplace(key, std::move(signal));
        if (!Tcl_GetAssocData(interp, execution_signal_owner_key, nullptr)) {
            Tcl_SetAssocData(interp, execution_signal_owner_key, DeleteExecutionSignals, interp);
        }
        return TCL_OK;
    }
    if (it != execution_signals.end() && it->second->creator == interp) {
        auto &signal = *it->second;
        if (action == "request") {
            int64_t unset = 0;
            signal.requested.compare_exchange_strong(unset, ggml_time_us());
            return TCL_OK;
        }
        if (action == "release") {
            Tcl_Obj *times[] = {Tcl_NewWideIntObj(signal.requested.load()),
                Tcl_NewWideIntObj(signal.observed.load()), Tcl_NewWideIntObj(signal.returned.load()),
                Tcl_NewWideIntObj(signal.load_observed.load()),
                Tcl_NewWideIntObj(signal.load_returned.load())};
            Tcl_SetObjResult(interp, Tcl_NewListObj(5, times));
            execution_signals.erase(it);
            return TCL_OK;
        }
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid signal action, owner or state", -1));
    Tcl_SetErrorCode(interp, "TCLLLAMA", "EXECUTION", "SIGNAL", nullptr);
    return TCL_ERROR;
} catch (const std::exception &) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not manage execution signal", -1));
    return TCL_ERROR;
}

/**
 * @brief Observe cancellation on a CPU graph thread using atomics only.
 * @param[in,out] data Borrowed cell retained by the invoking scope.
 * @return Whether the engine should abort its graph.
 */
static bool AbortExecutionGraph(void *data) {
    auto *signal = static_cast<ExecutionSignal *>(data);
    if (!signal->requested.load()) {
        return false;
    }
    int64_t unset = 0;
    signal->observed.compare_exchange_strong(unset, ggml_time_us());
    return true;
}

/**
 * @brief Stack-owned checkpoint policy for a trusted disposable invocation.
 * The interpreter association borrows this frame only during command evaluation.
 * The loader callback borrows it synchronously for the pinned CPU load path.
 */
struct ExecutionCheckpoint {
    Tcl_Interp *interp; ///< Owning interpreter.
    Tcl_ThreadId thread; ///< Interpreter thread allowed to call Tcl.
    Tcl_Obj *prefix; ///< Borrowed command prefix, retained by the outer Tcl invocation.
    bool stopped; ///< Sticky false or failed callback.
    bool polling; ///< Prevent recursive callback execution.
    std::shared_ptr<ExecutionSignal> signal; ///< Keeps engine callback data alive.
};

static const char execution_checkpoint_key[] = "tclllama.execution.checkpoint";

/**
 * @brief Poll a trusted callback at a synchronous engine boundary.
 * @param[in,out] scope Scoped policy, or null for ordinary binding calls.
 * @param[in] phase Static stage name supplied by the binding.
 * @return Whether the native operation may continue.
 * The callback receives the phase and returns a boolean. Tcl result and options
 * from the native invocation survive the poll. An off-thread call fails closed
 * without accessing Tcl or mutating the scope.
 */
static bool PollExecutionCheckpoint(ExecutionCheckpoint *scope, const char *phase) {
    if (!scope) {
        return true;
    }
    if (Tcl_GetCurrentThread() != scope->thread) {
        return false;
    }
    if (scope->stopped || scope->polling || Tcl_InterpDeleted(scope->interp)) {
        return false;
    }
    Tcl_Interp *interp = scope->interp;
    Tcl_InterpState saved = Tcl_SaveInterpState(interp, TCL_OK);
    Tcl_Obj *command = Tcl_DuplicateObj(scope->prefix);
    Tcl_IncrRefCount(command);
    scope->polling = true;
    Tcl_ListObjAppendElement(interp, command, Tcl_NewStringObj(phase, -1));
    int count = 0;
    Tcl_Obj **words = nullptr;
    int keep = 0;
    if (Tcl_ListObjGetElements(interp, command, &count, &words) == TCL_OK &&
        Tcl_EvalObjv(interp, count, words, TCL_EVAL_GLOBAL) == TCL_OK) {
        if (Tcl_GetBooleanFromObj(interp, Tcl_GetObjResult(interp), &keep) != TCL_OK) {
            keep = 0;
        }
    }
    scope->polling = false;
    scope->stopped = !keep || Tcl_InterpDeleted(interp);
    Tcl_DecrRefCount(command);
    Tcl_RestoreInterpState(interp, saved);
    return !scope->stopped;
}

/**
 * @brief Poll the current interpreter's disposable invocation, if any.
 * @param[in,out] interp Owning Tcl interpreter on its original thread.
 * @param[in] phase Static stage name.
 * @return Whether evaluation may continue.
 */
bool tclllama_execution_checkpoint(Tcl_Interp *interp, const char *phase) {
    auto *scope = static_cast<ExecutionCheckpoint *>(
        Tcl_GetAssocData(interp, execution_checkpoint_key, nullptr));
    return PollExecutionCheckpoint(scope, phase);
}

/**
 * @brief Bridge the pinned synchronous model loader progress hook.
 * @param[in] progress Tensor-loading fraction (unused).
 * @param[in,out] data Borrowed ExecutionCheckpoint for this load.
 * @return False to request loader cancellation.
 */
static bool ExecutionLoadProgress(float, void *data) {
    auto *scope = static_cast<ExecutionCheckpoint *>(data);
    const bool keep = PollExecutionCheckpoint(scope, "loadPoll");
    if (!keep && Tcl_GetCurrentThread() == scope->thread && scope->signal) {
        int64_t unset = 0;
        scope->signal->load_observed.compare_exchange_strong(unset, ggml_time_us());
    }
    return keep;
}

/**
 * @brief Invoke trusted command words with temporary engine checkpoints.
 * @param[in] cd Unused.
 * @param[in,out] interp Owner of the invocation and checkpoint.
 * @param[in] objc Three or four command words.
 * @param[in,out] objv Command, checkpoint prefix, invocation prefix and optional correlation.
 * @retval TCL_OK Forwarded result when the invocation succeeds.
 * @retval TCL_ERROR Invalid or nested scope, cancelled scope, or forwarded error.
 * @pre The caller uses only disposable native resources in the invocation.
 * A checkpoint must avoid reentering the binding and must return a boolean.
 */
static int Llama_ExecutionScope_Cmd(
    ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    if (objc != 3 && objc != 4) {
        Tcl_WrongNumArgs(interp, 1, objv, "checkpointPrefix invocation ?correlation?");
        return TCL_ERROR;
    }
    int prefix_size = 0;
    int count = 0;
    Tcl_Obj **words = nullptr;
    if (Tcl_ListObjLength(interp, objv[1], &prefix_size) != TCL_OK ||
        Tcl_ListObjGetElements(interp, objv[2], &count, &words) != TCL_OK) {
        return TCL_ERROR;
    }
    if (!prefix_size || !count || Tcl_GetAssocData(interp, execution_checkpoint_key, nullptr)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid or nested execution scope", -1));
        Tcl_SetErrorCode(interp, "TCLLLAMA", "EXECUTION", "SCOPE", nullptr);
        return TCL_ERROR;
    }
    ExecutionCheckpoint scope{interp, Tcl_GetCurrentThread(), objv[1], false, false, {}};
    if (objc == 4) {
        int length = 0;
        const char *key = Tcl_GetStringFromObj(objv[3], &length);
        if (length <= 0 || length > 256) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid signal correlation", -1));
            return TCL_ERROR;
        }
        std::lock_guard<std::mutex> lock(execution_signals_mutex);
        const auto it = execution_signals.find(std::string(key, length));
        if (it == execution_signals.end()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Execution signal is unavailable", -1));
            return TCL_ERROR;
        }
        scope.signal = it->second;
    }
    Tcl_Preserve(interp);
    Tcl_SetAssocData(interp, execution_checkpoint_key, nullptr, &scope);
    const int code = Tcl_EvalObjv(interp, count, words, TCL_EVAL_GLOBAL);
    Tcl_DeleteAssocData(interp, execution_checkpoint_key);
    if (scope.stopped) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Native execution checkpoint stopped", -1));
        Tcl_SetErrorCode(interp, "TCLLLAMA", "EXECUTION", "STOPPED", nullptr);
    }
    Tcl_Release(interp);
    return scope.stopped ? TCL_ERROR : code;
} catch (const std::exception &) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not prepare execution scope", -1));
    return TCL_ERROR;
}

/**
 * @brief Submit a borrowed batch to the selected native evaluator.
 * @param[in,out] state Live handle supplying the context and owning interpreter.
 * @param[in] batch Prepared native batch, whose arrays stay live during the call.
 * @param[in] encode Use the encoder when true, otherwise the decoder.
 * @param[in] phase Stage name for plan, prompt and token evaluations.
 * @return Native status, or a negative status if evaluation fails or is stopped.
 * Each caller applies its existing recovery policy for a failed evaluation.
 */
static int EvaluateBatch(
    LlamaState *state, llama_batch batch, bool encode = false, const char *phase = "prefill") {
    const char *enter = encode ? "embeddingEncodeEnter" : phase;
    if (!tclllama_execution_checkpoint(state->interp, enter)) {
        return -1;
    }
#ifdef TCLLLAMA_TESTING
    if (TestProbeState *probes = GetTestProbeState(state->interp))
        ++probes->batch_calls;
#endif
    auto *scope = static_cast<ExecutionCheckpoint *>(
        Tcl_GetAssocData(state->interp, execution_checkpoint_key, nullptr));
    ExecutionSignal *signal = scope && scope->signal ? scope->signal.get() : nullptr;
    if (signal) {
        llama_set_abort_callback(state->ctx, AbortExecutionGraph, signal);
    }
    int status = -1;
    try {
        status = encode ? llama_encode(state->ctx, batch) : llama_decode(state->ctx, batch);
        if (signal) {
            llama_synchronize(state->ctx);
        }
    } catch (const std::exception &) {
        status = -1;
    }
    if (signal) {
        llama_set_abort_callback(state->ctx, nullptr, nullptr);
        if (signal->observed.load()) {
            int64_t unset = 0;
            signal->returned.compare_exchange_strong(unset, ggml_time_us());
        }
    }
    return tclllama_execution_checkpoint(state->interp, "batchReturn") ? status : -1;
}

/**
 * @brief Decode one ordinary token with native row storage on the stack.
 * @param[in,out] state Live handle supplying the context and owning interpreter.
 * @param[in] token Vocabulary ID to evaluate.
 * @param[in] position Native position of this token.
 * @param[in] sequence Native destination sequence ID.
 * @return Native decode status, as in EvaluateBatch.
 */
static int DecodeToken(
    LlamaState *state, llama_token token, llama_pos position, llama_seq_id sequence) {
    int32_t count = 1;
    llama_seq_id *row = &sequence;
    int8_t output = 1;
    llama_batch batch = {1, &token, NULL, &position, &count, &row, &output};
    return EvaluateBatch(state, batch, false, "decodeEnter");
}

/**
 * @brief Append a token at an explicit position in sequence zero.
 * @param[in,out] batch Token batch with writable arrays and one free row.
 * @param[in] id Vocabulary token ID.
 * @param[in] pos Context position in tokens for this row.
 * @param[in] logits Whether to request native output for this token.
 * @pre The row has storage for at least one sequence ID.
 * @post The batch count is incremented and the new row identifies sequence zero.
 * No allocation, decoding, or validation is performed.
 */
static void fill_batch(struct llama_batch &batch, llama_token id, int pos, bool logits) {
    batch.token[batch.n_tokens] = id;
    batch.pos[batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = 1;
    batch.seq_id[batch.n_tokens][0] = 0;
    batch.logits[batch.n_tokens] = logits;
    batch.n_tokens++;
}

/**
 * @brief Clear active inference history and reset logical continuation state.
 * @param[in,out] state Live handle with an initialized native context.
 * Clears native memory including its data and resets the main sampler.
 * Sets the main position to zero and clears the native-only and pending-fork flags.
 * Each registered sequence position becomes zero. Absent registrations remain
 * absent. Existing per-sequence objects keep their options but reset their samplers,
 * clear cached logits, and clear generation flags.
 * Model ownership, persistent options, saved snapshots, and telemetry are retained.
 *
 * @par Processing flow
 * - P1. Clear native memory, main sampler history, and binding flags.
 * - P2. Reset registered sequence positions and sampling state.
 */
static void ResetInferenceState(LlamaState *state) {
    // --- P1. Clear native memory, main sampler history, and binding flags
    llama_memory_clear(llama_get_memory(state->ctx), true);
    llama_sampler_reset(state->sampler);
    state->n_past = 0;
    state->sequence_fork_pending = false;
    state->native_state_only = 0;
    // --- P2. Reset registered sequence positions and sampling state
    if (state->sequence_positions) {
        for (int &position : *state->sequence_positions)
            if (position >= 0)
                position = 0;
    }
    if (state->sequence_sampling) {
        for (SequenceSampling *s : *state->sequence_sampling)
            if (s) {
                if (s->sampler)
                    llama_sampler_reset(s->sampler);
                s->logits.clear();
                s->started = s->finished = false;
            }
    }
}

/**
 * @brief Require a handle without a multi-sequence position registry.
 * @param[in,out] interp Interpreter that receives the rejection diagnostic.
 * @param[in] state Live handle to inspect. No state is changed.
 * @retval TCL_OK The registry pointer is null.
 * @retval TCL_ERROR A registry is present, even if only sequence zero is active.
 */
static int RequireSingleSequence(Tcl_Interp *interp, LlamaState *state) {
    if (state->sequence_positions) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Operation unavailable in multi-sequence prefill mode", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

/**
 * @brief Require binding state that can participate in logical inference.
 * @param[in,out] interp Interpreter that receives the rejection diagnostic.
 * @param[in] state Live handle to inspect. No state is changed.
 * @retval TCL_OK The native-only flag is clear.
 * @retval TCL_ERROR The flag is set. The diagnostic directs the caller to
 *                   clear the cache or restore a tclllama snapshot.
 * This helper trusts the stored flag and does not inspect native positions.
 */
static int RequireSynchronizedBindingState(Tcl_Interp *interp,
                                           const LlamaState *state) {
    if (!state->native_state_only) return TCL_OK;
    Tcl_SetObjResult(interp, Tcl_NewStringObj(
        "Native state cannot be continued safely by this handle; use llama::clear_cache or restore a tclllama snapshot", -1));
    return TCL_ERROR;
}


// ---------- Native state continuation ----------

/**
 * @brief Identify models with the pinned conventional scalar-position KV layout.
 * @param[in] model Borrowed live model.
 * @return Whether the loaded architecture and memory capabilities are supported.
 * The pinned model description starts with the effective architecture name.
 */
static bool SupportsConventionalSequenceMemory(const llama_model *model) {
    if (!model || llama_model_is_recurrent(model) || llama_model_is_hybrid(model) ||
        llama_model_n_swa(model) != 0) {
        return false;
    }
    const llama_rope_type rope = llama_model_rope_type(model);
    if (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE)
        return false;
    char description[16];
    try {
        const int length = llama_model_desc(model, description, sizeof(description));
        return length > 0 &&
               (strncmp(description, "llama ", 6) == 0 ||
                   strncmp(description, "qwen3 ", 6) == 0);
    } catch (const std::exception &) {
        return false;
    }
}

/**
 * @brief Check that every position in a zero-based native sequence prefix is occupied.
 * @param[in,out] context Borrowed live context, synchronized by native serialization.
 * @param[in] sequence_id Valid native sequence ID.
 * @param[in] length Positive length derived from validated native bounds.
 * @return Whether serialization proved coverage of the entire prefix. Repeated
 *         positions from native division count once.
 * @pre The model uses the pinned conventional scalar-position KV layout.
 *      No deferred native KV update is pending.
 *
 * @par Ownership
 * The byte buffer is produced by the current engine from live native memory.
 * It is temporary and includes tensors, although only metadata is inspected.
 *
 * @par Processing flow
 * - P1. Serialize the selected sequence and check its native header.
 * - P2. Locate its sole stream, with no tensor data in the preceding streams.
 * - P3. Verify position coverage using the selected stream's cell metadata.
 */
static bool NativeSequenceCoversPrefix(
    llama_context *context, llama_seq_id sequence_id, uint32_t length) {
    try {
        // --- P1. Serialize and validate the native sequence header
        // llama-context.cpp writes magic and ID; llama-kv-cache.cpp writes the streams.
        constexpr uint32_t native_magic = 0xaf143cd8;
        const size_t size = llama_state_seq_get_size(context, sequence_id);
        uint32_t header[3]; // magic, serialized sequence ID, stream count
        if (size < sizeof(header))
            return false;
        std::unique_ptr<uint8_t[]> bytes(new uint8_t[size]);
        if (llama_state_seq_get_data(context, bytes.get(), size, sequence_id) != size)
            return false;
        memcpy(header, bytes.get(), sizeof(header));
        const uint32_t streams = header[2];
        if (header[0] != native_magic || header[1] != (uint32_t)sequence_id ||
            (streams != 1 && streams != llama_n_seq_max(context))) {
            return false;
        }

        // --- P2. Locate the stream owned by the selected sequence
        const uint32_t stream = streams == 1 ? 0 : (uint32_t)sequence_id;
        size_t offset = sizeof(header);
        uint32_t cell_count = 0;
        for (uint32_t i = 0; i <= stream; ++i) {
            if (size - offset < sizeof(cell_count))
                return false;
            memcpy(&cell_count, bytes.get() + offset, sizeof(cell_count));
            offset += sizeof(cell_count);
            if (i < stream && cell_count != 0)
                return false;
        }

        // --- P3. Verify the serialized scalar positions
        uint32_t cell[3]; // position, sequence ID count, sole sequence ID
        if (cell_count < length || cell_count > (size - offset) / sizeof(cell))
            return false;
        std::vector<bool> seen(length, false);
        uint32_t covered = 0;
        for (uint32_t i = 0; i < cell_count; ++i) {
            memcpy(cell, bytes.get() + offset, sizeof(cell));
            offset += sizeof(cell);
            if (cell[0] >= length || cell[1] != 1 || cell[2] != (uint32_t)sequence_id)
                return false;
            if (!seen[cell[0]]) {
                seen[cell[0]] = true;
                ++covered;
            }
        }
        return covered == length;
    } catch (const std::exception &) {
        return false;
    }
}

/**
 * @brief Prove a native sequence's zero-based continuation position.
 * @param[in] model Borrowed model used by the context.
 * @param[in,out] context Borrowed live context with no deferred KV updates.
 * @param[in] sequence_id Native sequence to inspect.
 * @param[out] position Writable logical next position.
 * @retval true The sequence is empty or every position through its maximum
 *              is present, starting at zero and within sequence capacity.
 * @retval false The native layout or coverage could not be confirmed.
 *               Leaves position unchanged.
 */
static bool NativeContinuationPosition(const llama_model *model,
    llama_context *context, llama_seq_id sequence_id, int *position) {
    if (sequence_id < 0 || (uint32_t)sequence_id >= llama_n_seq_max(context))
        return false;
    llama_memory_t memory = llama_get_memory(context);
    if (!memory)
        return false;
    const llama_pos minimum = llama_memory_seq_pos_min(memory, sequence_id);
    const llama_pos maximum = llama_memory_seq_pos_max(memory, sequence_id);
    if (minimum == -1 && maximum == -1) {
        *position = 0;
        return true;
    }
    if (minimum != 0 || maximum < 0 || maximum >= std::numeric_limits<int>::max() ||
        (uint32_t)maximum >= llama_n_ctx_seq(context) ||
        !SupportsConventionalSequenceMemory(model) ||
        !NativeSequenceCoversPrefix(context, sequence_id, (uint32_t)maximum + 1)) {
        return false;
    }
    *position = maximum + 1;
    return true;
}

/**
 * @brief Build a fresh chain for native state continuation.
 * @param[in] state Live model and vocabulary supplied by the handle.
 * @param[in] options Validated persistent options to apply to the new chain.
 * @return Owned chain on success, or null on native construction failure.
 * @throws std::exception If CreateSampler propagates a construction exception.
 * The chain has no prior sampler history. The caller installs it or frees it.
 */
static llama_sampler *CreateContinuationSampler(LlamaState *state, const SamplingOptions &options) {
    return CreateSampler(state, options);
}

/**
 * @brief Prepare logical metadata and fresh sampling for a restored sequence.
 * @param[in] state Borrowed source handle with live model and sequence tables.
 * @param[in] context Borrowed replacement context after native restoration.
 * @param[in] sequence_id Previously validated destination sequence ID.
 * @param[in] flags Native state flags. Only LLAMA_STATE_SEQ_FLAGS_NONE is eligible.
 * @param[in] token_count File token count used only when check_token_count is true.
 * @param[in] check_token_count Require the file token count to match the next position.
 * @param[out] position Candidate next position. May be written before later rejection.
 * @param[out] handle_sampler Non-null output slot, initially null. Receives ownership
 *                            only on a successful single-sequence preparation.
 * @param[in,out] sequence_sampler Non-null empty owner for fresh per-sequence sampling.
 * @retval 1 The caller may install synchronized metadata. The relevant sampler is
 *           prepared if that handle mode uses one.
 * @retval 0 Use native state only. No sampler is prepared.
 * @retval -1 Copying options or constructing a sampler failed.
 * @pre If sequence tables are present, sequence_id names a validated destination
 *      within those tables. This helper does not install any result in state.
 *
 * @par Processing flow
 * - P1. Check eligibility and the optional token count.
 * - P2. Prepare the main sampler for single-sequence restoration.
 * - P3. Prepare optional independent sampling for the destination.
 */
static int PrepareSequenceContinuation(LlamaState *state,
    llama_context *context,
    int sequence_id,
    llama_state_seq_flags flags,
    size_t token_count,
    bool check_token_count,
    int *position,
    llama_sampler **handle_sampler,
    std::unique_ptr<SequenceSampling> *sequence_sampler) {
    // --- P1. Check eligibility and the optional token count
    if (!state || !context || !position || !handle_sampler || !sequence_sampler ||
        flags != LLAMA_STATE_SEQ_FLAGS_NONE || state->native_state_only ||
        !SupportsConventionalSequenceMemory(state->model) ||
        !NativeContinuationPosition(state->model, context, (llama_seq_id)sequence_id, position)) {
        return 0;
    }
    if (check_token_count && token_count != (size_t)*position)
        return 0;

    // --- P2. Prepare the main sampler for single-sequence restoration
    if (!state->sequence_positions) {
        if (sequence_id != 0 || llama_n_seq_max(context) != 1)
            return 0;
        try {
            *handle_sampler = CreateContinuationSampler(state, SamplingOptionsFromState(state));
        } catch (...) {
            return -1;
        }
        return *handle_sampler != NULL ? 1 : -1;
    }

    // --- P3. Prepare optional independent sampling for the destination
    if (!state->sequence_sampling)
        return 1;
    SequenceSampling *current = (*state->sequence_sampling)[sequence_id];
    try {
#ifdef TCLLLAMA_TESTING
        if (ConsumeTestFailure(state->interp, "sequence_resume_options"))
            throw std::bad_alloc();
#endif
        sequence_sampler->reset(current ? new SequenceSampling(current->options)
                                        : new SequenceSampling(SamplingOptionsFromState(state)));
        SequenceSampling *prepared = sequence_sampler->get();
        prepared->sampler = CreateContinuationSampler(state, prepared->options);
    } catch (...) {
        sequence_sampler->reset();
        return -1;
    }
    if (!sequence_sampler->get()->sampler) {
        sequence_sampler->reset();
        return -1;
    }
    return 1;
}

/**
 * @brief Install a prepared native context and refresh the destination metadata.
 * @param[in,out] state Live handle that will own the replacement.
 * @param[in] replacement Owned restored context to transfer, distinct from the current one.
 * @param[in] synchronized Whether continuation metadata was prepared successfully.
 * @param[in] sequence_id Validated destination sequence ID.
 * @param[in] next_position Next token position for a synchronized destination.
 * @param[in] fresh_handle_sampler Owned main sampler transferred on the synchronized
 *                                single-sequence path. Otherwise unused.
 * @param[in,out] fresh_sequence_sampler Owner released on the synchronized independent
 *                                      sampling path. Otherwise untouched.
 * @pre The caller has a prepared resource for the chosen mode, if required.
 * The old native context is freed. Telemetry and the pending-fork flag are cleared.
 * Unsynchronized replacement sets the native-only flag and retains logical positions
 * and samplers. Synchronized replacement updates the destination position and its
 * sampler where applicable. Sequence zero also updates the shared main position.
 * No saved snapshot or model reference is replaced.
 *
 * @par Processing flow
 * - P1. Transfer the context and reset reporting fields.
 * - P2. Install usable position and sampler metadata.
 * - P3. Destroy the old context.
 */
static void ReplaceContextWithNativeSequenceState(LlamaState *state,
    llama_context *replacement,
    bool synchronized,
    int sequence_id,
    int next_position,
    llama_sampler *fresh_handle_sampler,
    std::unique_ptr<SequenceSampling> *fresh_sequence_sampler) {
    // --- P1. Transfer the context and reset reporting fields
    llama_context *old_context = state->ctx;
    state->ctx = replacement;
    state->native_state_only = !synchronized;
    state->sequence_fork_pending = false;
    state->prepare_us = 0;
    state->t_eval_ms = state->t_gen_ms = 0.0;
    state->n_eval = state->n_gen = 0;
    // --- P2. Install usable position and sampler metadata
    if (synchronized) {
        if (!state->sequence_positions) {
            llama_sampler *old_sampler = state->sampler;
            state->sampler = fresh_handle_sampler;
            state->n_past = next_position;
            if (old_sampler)
                llama_sampler_free(old_sampler);
        } else {
            (*state->sequence_positions)[sequence_id] = next_position;
            if (sequence_id == 0)
                state->n_past = next_position;
            if (state->sequence_sampling) {
                SequenceSampling *old_sampling = (*state->sequence_sampling)[sequence_id];
                (*state->sequence_sampling)[sequence_id] = fresh_sequence_sampler->release();
                delete old_sampling;
            }
        }
    }
    // --- P3. Destroy the old context
    llama_free(old_context);
}


// ---------- Prompt decoding and token prefill ----------

/**
 * @brief Translate native tokenizer exceptions at the Tcl boundary.
 * @param[in,out] interp Interpreter that receives the diagnostic.
 * @param[in] vocab Borrowed native vocabulary.
 * @param[in] text Borrowed byte span of length bytes.
 * @param[in] length Text size in bytes.
 * @param[in,out] tokens Caller-owned writable buffer, sized for the native output.
 * @param[in] add_special Whether to insert model-configured special tokens.
 * @param[in] parse_special Whether to recognize literal special tokens.
 * @param[out] count Native result on success, including negative sizing results.
 * @retval TCL_OK The native tokenizer returned normally.
 * @retval TCL_ERROR The byte or buffer length exceeds int32, or the native call threw.
 * Does not change inference state. The caller interprets the signed count and owns any retry.
 */
static int TokenizeForTcl(Tcl_Interp *interp,
    const llama_vocab *vocab,
    const char *text,
    size_t length,
    std::vector<llama_token> &tokens,
    bool add_special,
    bool parse_special,
    int32_t &count) {
    if (length > INT32_MAX || tokens.size() > INT32_MAX) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Tokenization length exceeds native limit", -1));
        return TCL_ERROR;
    }
    try {
        count = llama_tokenize(vocab, text, static_cast<int32_t>(length),
            tokens.data(), static_cast<int32_t>(tokens.size()), add_special, parse_special);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed during tokenization", -1));
        return TCL_ERROR;
    } catch (const std::exception &error) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Native tokenization failed: %s", error.what()));
        return TCL_ERROR;
    } catch (...) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Native tokenization failed", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}


/**
 * @brief Prepare a positional prompt batch for sequence zero.
 * @param[in,out] interp Interpreter receiving an allocation diagnostic.
 * @param[in,out] batch Empty token-batch owner.
 * @param[in] tokens Array of count validated token IDs.
 * @param[in] count Number of prompt tokens.
 * @param[in] past Starting position.
 * @return TCL_OK when all rows are ready, TCL_ERROR on allocation failure.
 * This step does not decode or modify inference state.
 */
static int PreparePromptBatch(Tcl_Interp *interp,
    TokenBatch &batch, const llama_token *tokens, int count, int past) {
    if (batch.Allocate(interp, count) != TCL_OK)
        return TCL_ERROR;
    for (int i = 0; i < count; ++i)
        fill_batch(batch.batch, tokens[i], past + i, i == count - 1);
    return TCL_OK;
}

/**
 * @brief Decode prepared prompt rows for sequence zero in native batches.
 * @param[in,out] state Live generation handle.
 * @param[in] batch Nonempty prompt batch borrowed from PreparePromptBatch.
 * @return Zero on success, the first decode failure status, or -1 if noncausal
 *     attention would require splitting the prompt.
 * Each view preserves the prepared token order, absolute positions and output
 * flags. Only the final prompt token requests logits. For causal attention,
 * llama.cpp subdivides each batch as needed using the effective n_ubatch.
 * No sampler or binding position is changed here. Success clears the pending KV
 * flag. On failure, the caller resets inference, including any decoded prefix.
 */
static int DecodePromptBatch(LlamaState *state, const llama_batch &batch) {
    const int32_t batch_limit = llama_n_batch(state->ctx);
    if (!llama_get_causal_attn(state->ctx) &&
        static_cast<uint32_t>(batch.n_tokens) > llama_n_ubatch(state->ctx)) {
        return -1;
    }

    for (int32_t offset = 0; offset < batch.n_tokens;) {
        const int32_t count = std::min(batch_limit, batch.n_tokens - offset);
        const llama_batch view = {count,
            batch.token + offset,
            nullptr,
            batch.pos + offset,
            batch.n_seq_id + offset,
            batch.seq_id + offset,
            batch.logits + offset};
        const int status = EvaluateBatch(state, view);
        if (status != 0) {
            return status;
        }
        offset += count;
    }
    state->sequence_fork_pending = false;
    return 0;
}

/**
 * @brief Check the exact prompt and completion reservation for scoped text work.
 * @param[in,out] interp Interpreter carrying the worker checkpoint and error result.
 * @param[in] state Live single-sequence context before prompt decode.
 * @param[in] rows Tokenized prompt including inserted specials and framing.
 * @param[in] past Prefix retained by the current call.
 * @param[in] maximum Requested completion tokens, positive in the native producer.
 * @retval TCL_OK The reservation fits or the caller uses ordinary binding semantics.
 * @retval TCL_ERROR The scoped request exceeds the requested or effective capacity.
 * Standalone generate and chat retain their context-limit termination policy.
 */
static int CheckScopedTextBudget(Tcl_Interp *interp, const LlamaState *state,
    int rows, int past, int &maximum, bool fit_context) {
    if (!fit_context && !Tcl_GetAssocData(interp, execution_checkpoint_key, nullptr)) {
        return TCL_OK;
    }
    const int capacity = std::min<int>(state->n_ctx, llama_n_ctx_seq(state->ctx));
    if (fit_context) {
        maximum = std::min(maximum, capacity - past - rows);
    }
    if (rows <= 0 || maximum <= 0 || maximum > capacity - past || rows > capacity - past - maximum) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("prompt and output exceed text context", -1));
        Tcl_SetErrorCode(interp, "TCLLLAMA", "GENERATION", "BUDGET", nullptr);
        return TCL_ERROR;
    }
    return TCL_OK;
}


/**
 * @brief Implement llama::prefill handle tokenIds for sequence zero.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and result reporting.
 * @param[in] objc Number of Tcl words. Exactly three are required.
 * @param[in,out] objv Borrowed command words, which may gain parsed representations.
 * @retval TCL_OK The result is the new main token position.
 * @retval TCL_ERROR Invalid arity, handle, mode, list, token, or capacity, or native decode failed.
 * A valid handle is idle, non-embedding, synchronized, and has no sequence registry.
 * The Tcl list contains 1 through effective n_batch vocabulary IDs and leaves at least
 * one free context position. No sampling or text callback is performed. A decode failure
 * clears active inference history. Validation and allocation failures are Tcl
 * errors before decode and preserve the active context.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl parses the token list and converts its IDs. A converted ID outside the vocabulary is a
 * separate validation error. A conversion failure retains the error code supplied by Tcl, if
 * set. Tcl error codes on these paths include {TCL VALUE INTEGER} for a noninteger passed to
 * Tcl_GetIntFromObj; {TCL VALUE LIST BRACE} for an unmatched opening brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Validate the command, handle, and limits.
 * - P2. Convert the borrowed Tcl list to owned native IDs.
 * - P3. Prepare the batch, decode under the operation guard and publish the position.
 */
static int Llama_Prefill_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    // --- P1. Validate the command, handle, and limits
    (void)cd;
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle tokenIds");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK)
        return TCL_ERROR;
    if (RequireSingleSequence(interp, state) != TCL_OK)
        return TCL_ERROR;
    int count = 0;
    Tcl_Obj **items = NULL;
    if (Tcl_ListObjGetElements(interp, objv[2], &count, &items) != TCL_OK)
        return TCL_ERROR;
    if (count <= 0 || (uint32_t)count > llama_n_batch(state->ctx)) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("token list must contain between 1 and n_batch tokens", -1));
        return TCL_ERROR;
    }
    if (count >= state->n_ctx - state->n_past) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("token list exceeds remaining context capacity", -1));
        return TCL_ERROR;
    }
    // --- P2. Convert the borrowed Tcl list to owned native IDs
    std::vector<llama_token> tokens;
    tokens.reserve(count);
    for (int i = 0; i < count; ++i) {
        int id;
        if (GetExactIntFromObj(interp, items[i], &id) != TCL_OK)
            return TCL_ERROR;
        if (id < 0 || id >= llama_vocab_n_tokens(state->vocab)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token ID", -1));
            return TCL_ERROR;
        }
        tokens.push_back(id);
    }
    // --- P3. Prepare the batch, decode under the guard and publish the position
    TokenBatch batch;
    if (PreparePromptBatch(interp, batch, tokens.data(), count, state->n_past) != TCL_OK)
        return TCL_ERROR;
    LlamaOperation operation(state);
    if (DecodePromptBatch(state, batch.batch) != 0) {
        ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed; inference state reset", -1));
        return TCL_ERROR;
    }
    state->n_past += count;
    Tcl_SetObjResult(interp, Tcl_NewIntObj(state->n_past));
    return TCL_OK;
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Prefill failed: %s", error.what()));
    return TCL_ERROR;
}


/**
 * @brief Own the Tcl dynamic string used to collect a sequence response.
 * Keep this guard at its original address and use the buffer only within its lifetime.
 */
struct SequenceResponseBuffer {
    Tcl_DString value; ///< Owned, initialized dynamic string.
    /**
     * @brief Initialize an empty response buffer.
     */
    SequenceResponseBuffer() {
        Tcl_DStringInit(&value);
    }
    /**
     * @brief Free the dynamic string and its allocated storage.
     */
    ~SequenceResponseBuffer() {
        Tcl_DStringFree(&value);
    }
};


// ---------- Text delivery and token sampling ----------

/**
 * @brief Append one buffered fragment and optionally deliver it to Tcl.
 * @param[in,out] interp Interpreter used for evaluation and diagnostics.
 * @param[in,out] state Context preserved by the current operation.
 * @param[in] callback Borrowed Tcl command name, or null to disable delivery.
 * @param[in,out] response Caller-owned, initialized Tcl_DString.
 * @param[in] text Borrowed text fragment. Its length must fit a Tcl int.
 * @retval TCL_OK The fragment was appended and any callback succeeded, or it was empty.
 * @retval TCL_ERROR Evaluation or handle validity failed. Sets
 *                   {TCLLLAMA GENERATION callback_error} and resets inference.
 * Bytes already appended or delivered are not rolled back.
 *
 * @par Execution cycle
 * Called synchronously by main generation and independent sequence text generation.
 * Empty fragments cause no callback. Nonempty fragments are appended before evaluation.
 * The enclosing operation stays busy, and InvokeCallback checks handle and
 * interpreter validity before inference can resume.
 */
static int DeliverText(Tcl_Interp *interp,
    LlamaState *state,
    const char *callback,
    Tcl_DString *response,
    const std::string &text) {
    if (text.empty())
        return TCL_OK;
    Tcl_DStringAppend(response, text.data(), (int)text.size());
    if (callback &&
        InvokeCallback(interp, state, callback, text.data(), (int)text.size()) != TCL_OK) {
        ResetInferenceState(state);
        return GenerationError(interp, "callback_error");
    }
    return TCL_OK;
}

/**
 * @brief Validate and apply a native sampler chain to copied logits.
 * @param[in,out] interp Interpreter receiving diagnostics.
 * @param[in,out] sampler Live sampler chain. Applying stages can change its mutable state.
 * @param[in] n Vocabulary size and number of readable logits when positive.
 * @param[in] logits Borrowed native scores, or null if unavailable.
 * @param[out] out Writable token ID. Assigned before native acceptance.
 * @param[out] grammar_scores Optional vocabulary-order copy after the first grammar stage.
 * @retval TCL_OK The chosen token has finite score and probability and was accepted.
 * @retval TCL_ERROR Missing scores, no finite candidate, invalid selection,
 *                   or standard exception. Stage effects are not rolled back.
 * The native logits are not modified. A standard exception during acceptance
 * can occur after out was assigned. No decode is performed here.
 *
 * @par Processing flow
 * - P1. Validate input and copy scores into candidate storage.
 * - P2. Sanitize NaN and positive infinity before each stage and require a finite candidate.
 * - P3. Check the selected entry and accept the token.
 */
static int SampleFromLogits(
    Tcl_Interp *interp, llama_sampler *sampler, int n, const float *logits, llama_token *out,
    std::vector<float> *grammar_scores = nullptr) {
    // --- P1. Validate input and copy scores into candidate storage
    if (!logits || n <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Sampling logits unavailable", -1));
        return TCL_ERROR;
    }
    try {
        std::vector<llama_token_data> data;
        data.reserve(n);
        for (int i = 0; i < n; ++i)
            data.push_back({i, logits[i], 0.0f});
        llama_token_data_array candidates = {data.data(), data.size(), -1, false};
        // --- P2. Sanitize NaN and positive infinity before each stage and require a finite candidate
        int count = llama_sampler_chain_n(sampler);
        for (int i = 0; i < count; ++i) {
            for (size_t j = 0; j < candidates.size; ++j) {
                if (std::isnan(candidates.data[j].logit) ||
                    candidates.data[j].logit == std::numeric_limits<float>::infinity()) {
                    candidates.data[j].logit = -std::numeric_limits<float>::infinity();
                    candidates.sorted = false;
                }
            }
            auto *stage = llama_sampler_chain_get(sampler, i);
            llama_sampler_apply(stage, &candidates);
            if (!HasSelectableCandidate(candidates)) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("Sampling has no selectable candidates", -1));
                return TCL_ERROR;
            }
            if (i == 0 && grammar_scores) {
                if (strcmp(llama_sampler_name(stage), "grammar") != 0 ||
                    candidates.size != static_cast<size_t>(n)) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj(
                        "grammar logprob stage is unavailable", -1));
                    return GenerationError(interp, "logprob_distribution");
                }
                grammar_scores->resize(static_cast<size_t>(n));
                for (int id = 0; id < n; ++id) {
                    if (candidates.data[id].id != id) {
                        Tcl_SetObjResult(interp, Tcl_NewStringObj(
                            "grammar logprob candidates are out of vocabulary order", -1));
                        return GenerationError(interp, "logprob_distribution");
                    }
                    (*grammar_scores)[id] = candidates.data[id].logit;
                }
            }
        }
        // --- P3. Check the selected entry and accept the token
        if (!HasValidSelection(candidates)) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Sampling selected an invalid candidate", -1));
            return TCL_ERROR;
        }
        *out = candidates.data[candidates.selected].id;
        llama_sampler_accept(sampler, *out);
        return TCL_OK;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Sampling failed: %s", e.what()));
        return TCL_ERROR;
    }
}

/**
 * @brief Sample from the last native logits using the handle's guarded chain.
 * @param[in,out] interp Interpreter receiving sampling diagnostics.
 * @param[in,out] state Live handle with context, vocabulary, and sampler.
 * @param[out] out Writable chosen token ID, as in SampleFromLogits.
 * @param[out] grammar_scores Optional owned copy of the grammar-stage scores.
 * @return Tcl status from SampleFromLogits. Unavailable last logits are an error.
 */
static int SampleWithValidatedChain(Tcl_Interp *interp, LlamaState *state, llama_token *out,
    std::vector<float> *grammar_scores = nullptr) {
    return SampleFromLogits(interp,
        state->sampler,
        llama_vocab_n_tokens(state->vocab),
        llama_get_logits_ith(state->ctx, -1),
        out, grammar_scores);
}

extern "C++" {

#ifdef TCLLLAMA_STATIC_COMMON
/*
 * Function: tclllama_chat_model_busy
 * Contract: chat_render.h, tclllama_chat_model_busy.
 * Description: Recheck the live model identity without resolving a Tcl name.
 */
bool *tclllama_chat_model_busy(Tcl_Interp *interp, LlamaModelOwner *owner,
    const llama_model *model) {
    if (!owner || owner->interp != interp || owner->thread != Tcl_GetCurrentThread() ||
        owner->closing || !owner->command || !model || owner->model != model) {
        return nullptr;
    }
    return &owner->busy;
}
#endif

/**
 * @brief Set the advanced execution error code and optionally a native diagnostic.
 * @param[in,out] interp Owning Tcl interpreter.
 * @param[in] reason Constant structured category.
 * @param[in] message Diagnostic, or null to retain the current Tcl result.
 * @param[in] stage Operation category, defaulting to chat plan generation.
 * @return TCL_ERROR.
 */
static int plan_decode_error(Tcl_Interp *interp, const char *reason,
    const char *message = nullptr, const char *stage = "GENERATE") {
    if (message) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(message, -1));
    }
    Tcl_SetErrorCode(interp, "TCLLLAMA", "ADVANCED", stage, reason, nullptr);
    return TCL_ERROR;
}

#ifdef TCLLLAMA_STATIC_MTMD
/*
 * Function: tclllama_vision_fault
 * Contract: vision_media.h, tclllama_vision_fault.
 * Description: Use native binding fault selectors only in test builds.
 */
bool tclllama_vision_fault(Tcl_Interp *interp, const char *point) {
#ifdef TCLLLAMA_TESTING
    return ConsumeTestFailure(interp, point);
#else
    (void)interp;
    (void)point;
    return false;
#endif
}
#endif

/** @brief Add elapsed monotonic microseconds to a phase counter on scope exit. */
struct PlanTimer {
    int64_t &elapsed;
    int64_t start = ggml_time_us();

    /**
     * @brief Record a phase's start.
     * @param[in,out] counter Destination counter, which outlives the timer.
     */
    explicit PlanTimer(int64_t &counter) : elapsed(counter) {}

    /** @brief Accumulate elapsed time, including on error or cancellation. */
    ~PlanTimer() { elapsed += ggml_time_us() - start; }
};

#ifdef TCLLLAMA_STATIC_COMMON
/**
 * @brief Verify and fingerprint the final prefill logits before sampling.
 * @param[in,out] interp Interpreter receiving a native error, when applicable.
 * @param[in] ctx Decoder whose final row requested logits.
 * @param[in] vocab Live vocabulary, determining the row length.
 * @param[out] digest Lowercase SHA-256 over native float bytes on success.
 * @retval TCL_OK A valid logits row was fingerprinted.
 * @retval TCL_ERROR Final logits are unavailable or invalid.
 */
static int plan_logits(Tcl_Interp *interp, llama_context *ctx, const llama_vocab *vocab,
    std::string &digest) {
    const float *logits = llama_get_logits_ith(ctx, -1);
    const auto count = llama_vocab_n_tokens(vocab);
    if (!logits || count <= 0) {
        return plan_decode_error(interp, "LOGITS", "final prefill logits are unavailable");
    }
    bool finite = false;
    for (int i = 0; i < count; ++i) {
        if (std::isnan(logits[i]) || logits[i] == std::numeric_limits<float>::infinity()) {
            return plan_decode_error(interp, "LOGITS", "final prefill logits contain invalid values");
        }
        finite = finite || std::isfinite(logits[i]);
    }
    unsigned char hash[SHA256_DIGEST_LENGTH];
    if (!finite || !SHA256(reinterpret_cast<const unsigned char *>(logits),
            static_cast<size_t>(count) * sizeof(float), hash)) {
        return plan_decode_error(interp, "LOGITS", "final prefill logits cannot be fingerprinted");
    }
    constexpr char hex[] = "0123456789abcdef";
    digest.reserve(2 * sizeof(hash));
    for (const auto byte : hash) {
        digest += hex[byte >> 4];
        digest += hex[byte & 15];
    }
    return TCL_OK;
}
#endif

/*
 * Function: tclllama_decode_plan
 * Contract: chat_render.h, tclllama_decode_plan.
 * Description: Reuse native batch, sampling and token decode for textual, visual and
 * FIM calls in a disposable context.
 * Processing flow:
 * - P1. Validate sampling and reserve the output budget against both context bounds.
 * - P2. Prefill sequence zero and request logits on the last prompt row only.
 * - P3. Sample, classify, decode and observe until stopped or the budget is exhausted.
 * Execution cycle: This function releases the sampler and context before the caller
 * emits its terminal event. Checkpoints run on the Tcl thread, outside native calls.
 */
#ifndef TCLLLAMA_STATIC_COMMON
static
#endif
int tclllama_decode_plan(Tcl_Interp *interp, const llama_model *model,
    const std::vector<llama_token> &prompt, int visual_rows,
    const std::function<int(llama_context *)> &prefill, const TextGenerationOptions &options,
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> grammar,
    const std::function<const char *(llama_token)> &classify,
    const std::function<int(int, bool &)> &checkpoint,
    const std::function<int(llama_token)> &observe, TextGenerationProgress &progress) {
    // --- P1. Validate options and allocate the disposable context
    const int64_t start_prepare = ggml_time_us();
    /* Report the specified reason in the calling operation's Tcl category.
     * A null message keeps the current result. Returns TCL_ERROR.
     */
    const auto fail = [&](const char *reason, const char *message) {
        return plan_decode_error(interp, reason, message, options.error_stage);
    };
    const int rows = prefill ? visual_rows : static_cast<int>(prompt.size());
    if (rows <= 0) {
        return fail("INPUT", "prompt must produce at least one token");
    }
    if (rows >= options.context || (!options.fit_context &&
            rows > options.context - options.max_tokens)) {
        return fail("LIMIT", "prompt and output exceed requested n_ctx");
    }
    LlamaState state{};
    state.interp = interp;
    state.model = const_cast<llama_model *>(model);
    state.vocab = llama_model_get_vocab(model);
    set_defaults(&state);
    auto sampling = SamplingOptionsFromState(&state);
    sampling.dry_sequence_breakers = {"\n", ":", "\"", "*"};
    if (options.sampling &&
        ParseSamplingDict(interp, options.sampling, llama_vocab_n_tokens(state.vocab),
            &sampling) != TCL_OK) {
        return fail("INPUT", nullptr);
    }
    if (options.infill && (sampling.mirostat != 0 || AdaptivePEnabled(sampling) ||
            sampling.top_k < 1 || sampling.top_k > 128)) {
        return fail("INPUT", "infill requires top_k 1..128 and standard selection");
    }
    // The plan's framing restriction takes precedence over application logit bias.
    for (const auto id : options.excluded_controls) {
        const llama_logit_bias exclusion{id, -std::numeric_limits<float>::infinity()};
        const auto bias = std::find_if(sampling.logit_bias.begin(), sampling.logit_bias.end(),
            [&exclusion](const llama_logit_bias &entry) { return entry.token == exclusion.token; });
        if (bias == sampling.logit_bias.end()) {
            sampling.logit_bias.push_back(exclusion);
        } else {
            *bias = exclusion;
        }
    }
    /** @brief Release the disposable decoder and account for teardown. */
    const auto release_context = [&](llama_context *owned) {
        PlanTimer timer(progress.release_us);
        llama_free(owned);
    };
    /** @brief Release the disposable sampler before its decoder. */
    const auto release_sampler = [&](llama_sampler *owned) {
        PlanTimer timer(progress.release_us);
        llama_sampler_free(owned);
    };
    std::unique_ptr<llama_context, decltype(release_context)> context(nullptr, release_context);
    std::unique_ptr<llama_sampler, decltype(release_sampler)> sampler(
        CreateSampler(&state, sampling, grammar.release(), options.infill), release_sampler);
    if (!sampler) {
        return fail("NATIVE", "could not create the plan sampler");
    }
    progress.prepare_us += ggml_time_us() - start_prepare;
    bool keep = true;
    int code = checkpoint(0, keep);
    if (code != TCL_OK || !keep) {
        progress.reason = "cancelled";
        return code;
    }
    auto params = llama_context_default_params();
    params.n_ctx = options.context;
    params.n_batch = options.batch;
    params.n_ubatch = options.ubatch ? options.ubatch : std::min(params.n_ubatch, params.n_batch);
    params.n_seq_max = 1;
    if (options.threads) {
        params.n_threads = options.threads;
    }
    if (options.batch_threads) {
        params.n_threads_batch = options.batch_threads;
    } else if (options.threads) {
        params.n_threads_batch = options.threads;
    }
    const int64_t start_context = ggml_time_us();
    context.reset(llama_init_from_model(state.model, params));
    progress.context_create_us = ggml_time_us() - start_context;
    if (!context) {
        return fail("NATIVE", "could not create the plan context");
    }
    state.ctx = context.get();
    state.sampler = sampler.get();
    progress.context = llama_n_ctx_seq(state.ctx);
    progress.batch = llama_n_batch(state.ctx);
    progress.ubatch = llama_n_ubatch(state.ctx);
    progress.threads = llama_n_threads(state.ctx);
    progress.batch_threads = llama_n_threads_batch(state.ctx);
    if (!llama_get_causal_attn(state.ctx) || progress.batch <= 0 || progress.ubatch <= 0) {
        return fail("UNSUPPORTED", "the plan requires a causal decoder");
    }
    const int available = std::min(progress.context, options.context) - rows;
    const int budget = options.fit_context ? std::min(options.max_tokens, available) : options.max_tokens;
    if (budget <= 0 || budget > available) {
        return fail("LIMIT", "prompt and output exceed effective context");
    }

    // --- P2. Decode the prompt without advancing the sampler or its triggers
    if (prefill) {
        code = prefill(state.ctx);
        if (code != TCL_OK || progress.reason) {
            return code;
        }
    } else {
        PlanTimer timer(progress.prefill_us);
        TokenBatch batch;
        if (batch.Allocate(interp, std::min(progress.batch, rows)) != TCL_OK) {
            return fail("NATIVE", nullptr);
        }
        while (progress.rows < rows) {
            code = checkpoint(0, keep);
            if (code != TCL_OK || !keep) {
                progress.reason = "cancelled";
                return code;
            }
            batch.batch.n_tokens = 0;
            const int end = progress.rows + std::min(progress.batch, rows - progress.rows);
            for (int pos = progress.rows; pos < end; ++pos) {
                fill_batch(batch.batch, prompt[pos], pos, pos == rows - 1);
            }
            if (EvaluateBatch(&state, batch.batch) != 0) {
                return fail("PREFILL", "native plan prefill failed");
            }
            progress.rows = end;
            progress.positions = end;
            ++progress.batches;
        }
    }

#ifdef TCLLLAMA_STATIC_COMMON
    if (options.diagnostics) {
        code = plan_logits(interp, state.ctx, state.vocab, progress.logits_sha256);
        if (code != TCL_OK) {
            return code;
        }
    }
#endif

    // --- P3. Decode one generated token per safe checkpoint
    PlanTimer generation(progress.generation_us);
    while (progress.generated < budget && !progress.reason) {
        code = checkpoint(progress.generated, keep);
        if (code != TCL_OK || !keep) {
            progress.reason = "cancelled";
            return code;
        }
        llama_token id = LLAMA_TOKEN_NULL;
        if (SampleWithValidatedChain(interp, &state, &id) != TCL_OK) {
            return fail("SAMPLING", nullptr);
        }
        progress.reason = classify(id);
        if (progress.reason) {
            progress.sampled_stop_id = id;
            break;
        }
#ifdef TCLLLAMA_TESTING
        if (ConsumeTestFailure(interp, "sequence_decode")) {
            return fail("DECODE", "injected plan token decode failure");
        }
#endif
        if (DecodeToken(&state, id, rows + progress.generated, 0) != 0) {
            return fail("DECODE", "native plan token decode failed");
        }
        ++progress.generated;
        if (options.diagnostics) {
            progress.generated_ids.push_back(id);
        }
        code = observe(id);
        if (code != TCL_OK) {
            return code;
        }
    }
    if (!progress.reason) {
        progress.reason = options.fit_context && budget == available ? "context_limit" : "token_limit";
    }
    return TCL_OK;
}

} // extern "C++"


// ---------- StarCoder2 fill-in-the-middle ----------

/** @brief Native controls and independently tokenized content for one PSM prompt. */
struct FimPrompt {
    llama_token bos = LLAMA_TOKEN_NULL;
    llama_token pre = LLAMA_TOKEN_NULL;
    llama_token suf = LLAMA_TOKEN_NULL;
    llama_token mid = LLAMA_TOKEN_NULL;
    size_t prefix_tokens = 0;
    size_t suffix_tokens = 0;
    std::vector<llama_token> ids;
};

/**
 * @brief Check whether a loaded model metadata string equals the policy value.
 * @param[in] model Borrowed live model.
 * @param[in] key Borrowed metadata key.
 * @param[in] expected Borrowed expected value shorter than the local buffer.
 * @return True only for an exact match.
 */
static bool fim_metadata(const llama_model *model, const char *key, const char *expected) {
    char value[32];
    const int length = llama_model_meta_val_str(model, key, value, sizeof(value));
    return length >= 0 && static_cast<size_t>(length) == strlen(expected) &&
        strcmp(value, expected) == 0;
}

/**
 * @brief Check a native control against its canonical StarCoder2 spelling.
 * @param[in] vocab Borrowed loaded vocabulary.
 * @param[in] id Native ID to check, possibly the missing-ID sentinel.
 * @param[in] spelling Borrowed, NUL-terminated canonical spelling.
 * @return True for an in-range native control of the given spelling.
 */
static bool fim_marker(const llama_vocab *vocab, llama_token id, const char *spelling) {
    if (id < 0 || id >= llama_vocab_n_tokens(vocab) || !llama_vocab_is_control(vocab, id)) {
        return false;
    }
    const char *text = llama_vocab_get_text(vocab, id);
    return text && strcmp(text, spelling) == 0;
}

/**
 * @brief Identify an ID that must stay outside FIM content and output.
 * @param[in] vocab Borrowed vocabulary of the admitted family.
 * @param[in] id Valid native token ID.
 * @return True for control, EOG and auxiliary repository IDs.
 * The StarCoder2 vocabulary can contain auxiliary spellings even when the
 * engine does not assign them to its generic repository roles.
 */
static bool fim_control_id(const llama_vocab *vocab, llama_token id) {
    if (llama_vocab_is_control(vocab, id) || llama_vocab_is_eog(vocab, id) ||
        id == llama_vocab_fim_pad(vocab) || id == llama_vocab_fim_rep(vocab) ||
        id == llama_vocab_fim_sep(vocab)) {
        return true;
    }
    const char *text = llama_vocab_get_text(vocab, id);
    return text && (strcmp(text, "<repo_name>") == 0 || strcmp(text, "<file_sep>") == 0 ||
        strcmp(text, "<fim_pad>") == 0);
}

/**
 * @brief Tokenize one independent Tcl literal as canonical UTF-8.
 * @param[in,out] interp Interpreter for encoding and error reporting.
 * @param[in] vocab Borrowed native vocabulary.
 * @param[in] value Borrowed Tcl string, at most 64 KiB in standard UTF-8.
 * @param[out] ids Receives ordinary IDs, with no framing or automatic specials.
 * @retval TCL_OK Tokenization completed, including the empty-string case.
 * @retval TCL_ERROR Invalid Unicode, bounds, native conversion or reserved token.
 * @throws std::exception If native token storage cannot be allocated.
 *
 * @par Processing flow
 * - P1. Validate Tcl Unicode and convert it to standard UTF-8.
 * - P2. Tokenize with both special switches disabled and check the resulting IDs.
 */
static int fim_literal(Tcl_Interp *interp, const llama_vocab *vocab, Tcl_Obj *value,
    std::vector<llama_token> &ids) {
    // --- P1. Validate Tcl Unicode and convert it to standard UTF-8
    constexpr size_t byte_limit = 64 * 1024;
    int count = 0;
    const Tcl_UniChar *units = Tcl_GetUnicodeFromObj(value, &count);
    if (static_cast<size_t>(count) > byte_limit) {
        return plan_decode_error(interp, "LIMIT", "FIM literal exceeds 64 KiB", "FIM");
    }
    for (int i = 0; i < count; ++i) {
        const uint32_t unit = units[i];
        if (unit >= 0xd800 && unit <= 0xdbff && i + 1 < count &&
            units[i + 1] >= 0xdc00 && units[i + 1] <= 0xdfff) {
            ++i;
        } else if (unit == 0 || (unit >= 0xd800 && unit <= 0xdfff) || unit > 0x10ffff) {
            return plan_decode_error(interp, "INPUT", "invalid Unicode in FIM literal", "FIM");
        }
    }
    const auto encoding = Tcl_GetEncoding(interp, "utf-8");
    if (!encoding) {
        return plan_decode_error(interp, "NATIVE", nullptr, "FIM");
    }
    SequenceResponseBuffer text;
    int length = 0;
    const char *bytes = Tcl_GetStringFromObj(value, &length);
    Tcl_UtfToExternalDString(encoding, bytes, length, &text.value);
    Tcl_FreeEncoding(encoding);
    const int size = Tcl_DStringLength(&text.value);
    if (static_cast<size_t>(size) > byte_limit) {
        return plan_decode_error(interp, "LIMIT", "FIM literal exceeds 64 KiB", "FIM");
    }

    // --- P2. Tokenize and require ordinary IDs
    ids.resize(static_cast<size_t>(size));
    int32_t tokens = 0;
    if (TokenizeForTcl(interp, vocab, Tcl_DStringValue(&text.value), size, ids,
            false, false, tokens) != TCL_OK) {
        return plan_decode_error(interp, "NATIVE", nullptr, "FIM");
    }
    if (tokens < 0 || static_cast<size_t>(tokens) > ids.size()) {
        return plan_decode_error(interp, "NATIVE", "FIM tokenization exceeds byte capacity", "FIM");
    }
    ids.resize(static_cast<size_t>(tokens));
    for (const auto id : ids) {
        if (id < 0 || id >= llama_vocab_n_tokens(vocab) || fim_control_id(vocab, id)) {
            return plan_decode_error(interp, "INPUT", "FIM literal produced a reserved ID", "FIM");
        }
    }
    return TCL_OK;
}

/**
 * @brief Accept the characterized single-file StarCoder2 PSM policy.
 * @param[in,out] interp Owning interpreter and error destination.
 * @param[in] model Borrowed decoder model.
 * @param[in] vocab Borrowed vocabulary of model.
 * @param[in,out] prompt Receives the family framing IDs after validation.
 * @retval TCL_OK The model and vocabulary satisfy the exact framing policy.
 * @retval TCL_ERROR A different family, tokenizer, marker or special-token policy.
 */
static int fim_policy(Tcl_Interp *interp, const llama_model *model, const llama_vocab *vocab,
    FimPrompt &prompt) {
    if (!llama_model_has_decoder(model) || llama_model_has_encoder(model) ||
        !fim_metadata(model, "general.architecture", "starcoder2") ||
        !fim_metadata(model, "tokenizer.ggml.model", "gpt2") ||
        !fim_metadata(model, "tokenizer.ggml.pre", "starcoder") ||
        llama_vocab_get_add_eos(vocab) || llama_vocab_fim_rep(vocab) != LLAMA_TOKEN_NULL ||
        llama_vocab_fim_sep(vocab) != LLAMA_TOKEN_NULL) {
        return plan_decode_error(interp, "UNSUPPORTED", "expected single-file StarCoder2 PSM", "FIM");
    }
    prompt.pre = llama_vocab_fim_pre(vocab);
    prompt.suf = llama_vocab_fim_suf(vocab);
    prompt.mid = llama_vocab_fim_mid(vocab);
    const llama_token eos = llama_vocab_eos(vocab);
    if (!fim_marker(vocab, prompt.pre, "<fim_prefix>") ||
        !fim_marker(vocab, prompt.suf, "<fim_suffix>") ||
        !fim_marker(vocab, prompt.mid, "<fim_middle>") ||
        !fim_marker(vocab, llama_vocab_fim_pad(vocab), "<fim_pad>") ||
        !fim_marker(vocab, eos, "<|endoftext|>") || !llama_vocab_is_eog(vocab, eos)) {
        return plan_decode_error(interp, "UNSUPPORTED", "unexpected StarCoder2 control IDs", "FIM");
    }
    if (llama_vocab_get_add_bos(vocab)) {
        prompt.bos = llama_vocab_bos(vocab);
        if (prompt.bos != eos) {
            return plan_decode_error(interp, "UNSUPPORTED", "unexpected StarCoder2 BOS", "FIM");
        }
    }
    return TCL_OK;
}

/**
 * @brief Add a copied value to a new, writable FIM result dictionary.
 * @param[in,out] dict Writable result dictionary.
 * @param[in] key Borrowed field name.
 * @param[in] value Tcl value whose reference the dictionary takes.
 */
static void fim_put(Tcl_Obj *dict, const char *key, Tcl_Obj *value) {
    Tcl_DictObjPut(nullptr, dict, Tcl_NewStringObj(key, -1), value);
}

/**
 * @brief Copy native IDs into a new Tcl list.
 * @param[in] ids Borrowed native vector.
 * @return Unreferenced Tcl list with independent integer elements.
 */
static Tcl_Obj *fim_ids(const std::vector<llama_token> &ids) {
    Tcl_Obj *list = Tcl_NewListObj(0, nullptr);
    for (const auto id : ids) {
        Tcl_ListObjAppendElement(nullptr, list, Tcl_NewIntObj(id));
    }
    return list;
}

/**
 * @brief Copy framing provenance and the exact assembled input.
 * @param[in] prompt Completed PSM prompt and content counts.
 * @return New Tcl dictionary independent of the model owner.
 */
static Tcl_Obj *fim_prompt_result(const FimPrompt &prompt) {
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_Obj *framing = Tcl_NewDictObj();
    if (prompt.bos != LLAMA_TOKEN_NULL) {
        fim_put(framing, "bos", Tcl_NewIntObj(prompt.bos));
    }
    fim_put(framing, "prefix", Tcl_NewIntObj(prompt.pre));
    fim_put(framing, "suffix", Tcl_NewIntObj(prompt.suf));
    fim_put(framing, "middle", Tcl_NewIntObj(prompt.mid));
    fim_put(result, "policy", Tcl_NewStringObj("starcoder2-psm", -1));
    fim_put(result, "framing", framing);
    fim_put(result, "prefix_tokens", Tcl_NewWideIntObj(prompt.prefix_tokens));
    fim_put(result, "suffix_tokens", Tcl_NewWideIntObj(prompt.suffix_tokens));
    fim_put(result, "prompt_ids", fim_ids(prompt.ids));
    return result;
}

/**
 * @brief Parse FIM generation controls without changing a model or context.
 * @param[in,out] interp Tcl conversion and error destination.
 * @param[in] value Borrowed dictionary, or null for defaults.
 * @param[in] capacity Maximum training capacity admitted by the binding.
 * @param[in,out] options Decoder settings; sampling remains borrowed.
 * @retval TCL_OK All specified settings were accepted.
 * @retval TCL_ERROR An unsupported, duplicate or invalid setting.
 *
 * @par Processing flow
 * - P1. Validate the dictionary and assign named numeric and Boolean controls.
 * - P2. Reject sampling options that could change the operation's contract.
 */
static int fim_options(Tcl_Interp *interp, Tcl_Obj *value, int capacity,
    TextGenerationOptions &options, std::vector<std::string> &stops) {
    options.context = std::min(capacity, 4096);
    options.max_tokens = 64;
    options.error_stage = "FIM";
    if (!value) {
        return TCL_OK;
    }
    // --- P1. Validate dictionary and bounded values
    int count = 0;
    Tcl_Obj **words = nullptr;
    if (Tcl_ListObjGetElements(interp, value, &count, &words) != TCL_OK || count % 2) {
        return plan_decode_error(interp, "INPUT", "FIM options require a key-value dictionary", "FIM");
    }
    const struct NumericOption {
        const char *key;
        int TextGenerationOptions::*field;
        int maximum;
    } numeric[] = {
        {"n_ctx", &TextGenerationOptions::context, capacity},
        {"n_batch", &TextGenerationOptions::batch, 2048},
        {"n_ubatch", &TextGenerationOptions::ubatch, 2048},
        {"n_threads", &TextGenerationOptions::threads, 256},
        {"n_threads_batch", &TextGenerationOptions::batch_threads, 256},
        {"max_tokens", &TextGenerationOptions::max_tokens, 4096},
    };
    std::map<std::string, bool> seen;
    for (int i = 0; i < count; i += 2) {
        const std::string key = Tcl_GetString(words[i]);
        if (!seen.emplace(key, true).second) {
            return plan_decode_error(interp, "INPUT", "duplicate FIM option", "FIM");
        }
        if (key == "sampling") {
            options.sampling = words[i + 1];
        } else if (key == "stops") {
            if (ParseTextStops(interp, words[i + 1], stops) != TCL_OK) {
                return plan_decode_error(interp, "INPUT", nullptr, "FIM");
            }
        } else if (key == "fit_context") {
            int enabled = 0;
            if (Tcl_GetBooleanFromObj(interp, words[i + 1], &enabled) != TCL_OK) {
                return plan_decode_error(interp, "INPUT", nullptr, "FIM");
            }
            options.fit_context = enabled;
        } else if (key == "infill") {
            int enabled = 0;
            if (Tcl_GetBooleanFromObj(interp, words[i + 1], &enabled) != TCL_OK) {
                return plan_decode_error(interp, "INPUT", nullptr, "FIM");
            }
            options.infill = enabled != 0;
        } else {
            const auto *option = std::find_if(std::begin(numeric), std::end(numeric),
                [&key](const NumericOption &item) { return key == item.key; });
            int number = 0;
            if (option == std::end(numeric) ||
                GetExactIntFromObj(interp, words[i + 1], &number) != TCL_OK ||
                number < 1 || number > option->maximum) {
                return plan_decode_error(interp, "INPUT", "unknown or out-of-range FIM option", "FIM");
            }
            options.*(option->field) = number;
        }
    }
    if (options.ubatch > options.batch) {
        return plan_decode_error(interp, "INPUT", "FIM n_ubatch exceeds n_batch", "FIM");
    }

    // --- P2. Protect raw text and the reserved output budget
    if (options.sampling) {
        if (Tcl_ListObjGetElements(interp, options.sampling, &count, &words) != TCL_OK || count % 2) {
            return plan_decode_error(interp, "INPUT", "FIM sampling requires a dictionary", "FIM");
        }
        for (int i = 0; i < count; i += 2) {
            const std::string key = Tcl_GetString(words[i]);
            if (key == "grammar" || key == "json_schema" || key == "num_predict") {
                return plan_decode_error(interp, "INPUT", "sampling cannot override FIM output policy",
                    "FIM");
            }
        }
    }
    return TCL_OK;
}

/**
 * @brief Report one FIM call's completed work without retaining native state.
 * @param[in] options Decoder configuration for the completed call.
 * @param[in] prompt Exact framed prompt and content counts.
 * @param[in] progress Decoder work recorded across cancellation and termination.
 * @param[in] insertion Borrowed model-generated bytes.
 * @param[in] generated Decoded IDs corresponding to insertion.
 * @param[in] cancel_us Microseconds until cancellation, or -1 if absent.
 * @param[in] cancelled_at Monotonic time of cancellation, when present.
 * @return A new Tcl dictionary including independent diagnostics and output bytes.
 */
static Tcl_Obj *fim_result(const TextGenerationOptions &options, const FimPrompt &prompt,
    const TextGenerationProgress &progress, const std::string &insertion,
    const std::vector<llama_token> &generated, int64_t cancel_us, int64_t cancelled_at) {
    Tcl_Obj *result = Tcl_NewDictObj();
    fim_put(result, "insertion", Tcl_NewByteArrayObj(
        reinterpret_cast<const unsigned char *>(insertion.data()), static_cast<int>(insertion.size())));
    fim_put(result, "generated_ids", fim_ids(generated));
    fim_put(result, "generated_tokens", Tcl_NewIntObj(progress.generated));
    fim_put(result, "reason", Tcl_NewStringObj(progress.reason, -1));
    if (progress.sampled_stop_id != LLAMA_TOKEN_NULL) {
        fim_put(result, "sampled_stop_id", Tcl_NewIntObj(progress.sampled_stop_id));
    }
    fim_put(result, "prepared", fim_prompt_result(prompt));
    fim_put(result, "sampler", Tcl_NewStringObj(options.infill ? "infill" : "standard", -1));
    Tcl_Obj *prefill = Tcl_NewDictObj();
    fim_put(prefill, "rows", Tcl_NewIntObj(progress.rows));
    fim_put(prefill, "requested_n_ctx", Tcl_NewIntObj(options.context));
    fim_put(prefill, "reserved", Tcl_NewIntObj(options.max_tokens));
    if (progress.context > 0) {
        fim_put(prefill, "n_ctx", Tcl_NewIntObj(progress.context));
        fim_put(prefill, "n_batch", Tcl_NewIntObj(progress.batch));
        fim_put(prefill, "n_ubatch", Tcl_NewIntObj(progress.ubatch));
        fim_put(prefill, "n_threads", Tcl_NewIntObj(progress.threads));
        fim_put(prefill, "n_threads_batch", Tcl_NewIntObj(progress.batch_threads));
    }
    fim_put(result, "prefill", prefill);
    Tcl_Obj *telemetry = Tcl_NewDictObj();
    fim_put(telemetry, "prepare_us", Tcl_NewWideIntObj(progress.prepare_us));
    fim_put(telemetry, "context_create_us", Tcl_NewWideIntObj(progress.context_create_us));
    fim_put(telemetry, "prefill_us", Tcl_NewWideIntObj(progress.prefill_us));
    fim_put(telemetry, "generation_us", Tcl_NewWideIntObj(progress.generation_us));
    fim_put(telemetry, "release_us", Tcl_NewWideIntObj(progress.release_us));
    if (cancel_us >= 0) {
        fim_put(telemetry, "cancelObserved_us", Tcl_NewWideIntObj(cancel_us));
        fim_put(telemetry, "cancelToResult_us", Tcl_NewWideIntObj(ggml_time_us() - cancelled_at));
    }
    fim_put(result, "telemetry", telemetry);
    return result;
}

/**
 * @brief Implement llama::fim prepare|generate modelHandle prefix suffix.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Owning Tcl interpreter and output destination.
 * @param[in] objc Five words plus optional switch pairs for generate.
 * @param[in] objv Borrowed Tcl words. Generate accepts -options dict and -control commandPrefix.
 * @retval TCL_OK A copied prompt description or the insertion and diagnostics.
 * @retval TCL_ERROR Invalid arguments, owner, policy, capacity or native work.
 * Errors use {TCLLLAMA ADVANCED FIM REASON} except Tcl arity and callback completions.
 * Other callback completion codes and options propagate. Prepare allocates no
 * context. Generate locks and retains the model until native cleanup ends.
 *
 * @par Processing flow
 * - P1. Resolve the model, mode and options.
 * - P2. Frame independent literal content and validate requested capacity.
 * - P3. Run the shared disposable decoder and copy its insertion and metrics.
 *
 * @par Execution cycle
 * Runs on the owning Tcl thread. Successful callbacks may rename the model.
 * Deletion aborts before further native work. A false control result cancels
 * at a checkpoint and returns successfully after disposable resources are freed.
 */
static int Llama_Fim_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    (void)cd;
    // --- P1. Resolve the model, mode and options
    if (objc < 5 || objc % 2 == 0) {
        Tcl_WrongNumArgs(interp, 1, objv,
            "prepare|generate modelHandle prefix suffix ?-options dict? ?-control commandPrefix?");
        return TCL_ERROR;
    }
    const std::string mode = Tcl_GetString(objv[1]);
    if ((mode != "prepare" && mode != "generate") || (mode == "prepare" && objc != 5)) {
        return plan_decode_error(interp, "INPUT", "invalid FIM mode or switches", "FIM");
    }
    auto *owner = GetLlamaModelOwner(interp, objv[2], true);
    if (!owner) {
        return plan_decode_error(interp, "HANDLE", nullptr, "FIM");
    }
    if (owner->busy) {
        return plan_decode_error(interp, "BUSY", "model is in use", "FIM");
    }
    auto *model = owner->model;
    const auto *vocab = llama_model_get_vocab(model);
    FimPrompt prompt;
    if (fim_policy(interp, model, vocab, prompt) != TCL_OK) {
        return TCL_ERROR;
    }
    Tcl_Obj *control = nullptr;
    Tcl_Obj *dict = nullptr;
    for (int i = 5; i < objc; i += 2) {
        const std::string key = Tcl_GetString(objv[i]);
        if (key == "-control" && !control) {
            int length = 0;
            if (Tcl_ListObjLength(interp, objv[i + 1], &length) != TCL_OK || !length) {
                return plan_decode_error(interp, "INPUT", "-control requires a nonempty Tcl prefix", "FIM");
            }
            control = objv[i + 1];
        } else if (key == "-options" && !dict) {
            dict = objv[i + 1];
        } else {
            return plan_decode_error(interp, "INPUT", "unknown or duplicate FIM switch", "FIM");
        }
    }
    TextGenerationOptions options;
    std::vector<std::string> stops;
    if (mode == "generate" &&
        fim_options(interp, dict, std::min(32768, llama_model_n_ctx_train(model)), options, stops) != TCL_OK) {
        return TCL_ERROR;
    }

    // --- P2. Frame independent literal content and validate requested capacity
    const int64_t started = ggml_time_us();
    std::vector<llama_token> prefix;
    std::vector<llama_token> suffix;
    if (fim_literal(interp, vocab, objv[3], prefix) != TCL_OK ||
        fim_literal(interp, vocab, objv[4], suffix) != TCL_OK) {
        return TCL_ERROR;
    }
    prompt.prefix_tokens = prefix.size();
    prompt.suffix_tokens = suffix.size();
    if (prompt.bos != LLAMA_TOKEN_NULL) {
        prompt.ids.push_back(prompt.bos);
    }
    prompt.ids.push_back(prompt.pre);
    prompt.ids.insert(prompt.ids.end(), prefix.begin(), prefix.end());
    prompt.ids.push_back(prompt.suf);
    prompt.ids.insert(prompt.ids.end(), suffix.begin(), suffix.end());
    prompt.ids.push_back(prompt.mid);
    if (mode == "prepare") {
        Tcl_SetObjResult(interp, fim_prompt_result(prompt));
        return TCL_OK;
    }

    // --- P3. Run the shared disposable decoder and copy insertion and metrics
    ++owner->references;
    owner->busy = true;
    /** @brief Clear exclusivity and release the model after any callback-driven deletion. */
    const auto release = [](LlamaModelOwner *held) {
        held->busy = false;
        ModelOwnerRelease(held);
    };
    const std::unique_ptr<LlamaModelOwner, decltype(release)> operation(owner, release);
    TextGenerationProgress progress;
    progress.prepare_us = ggml_time_us() - started;
    int64_t cancelled_at = -1;
    std::vector<llama_token> generated;
    std::string insertion;
    size_t stop_cursor = 0;
    /** @brief Invoke the optional control prefix and verify the retained command identity. */
    const auto poll = [&](int decoded, bool &keep) {
        keep = true;
        if (!control) {
            return TCL_OK;
        }
        const ScopedTclValue words(interp, Tcl_DuplicateObj(control));
        Tcl_ListObjAppendElement(nullptr, words.obj, Tcl_NewIntObj(decoded));
        Tcl_AllowExceptions(interp);
        const int result = Tcl_EvalObjEx(interp, words.obj, TCL_EVAL_DIRECT);
        if (result != TCL_OK) {
            return result;
        }
        if (Tcl_InterpDeleted(interp)) {
            return TCL_ERROR;
        }
        if (owner->closing || !owner->command) {
            return plan_decode_error(interp, "HANDLE", "model deleted during FIM control", "FIM");
        }
        int decision = 0;
        if (Tcl_GetBooleanFromObj(interp, Tcl_GetObjResult(interp), &decision) != TCL_OK) {
            return plan_decode_error(interp, "CONTROL", nullptr, "FIM");
        }
        keep = decision != 0;
        if (!keep) {
            cancelled_at = ggml_time_us();
        }
        return TCL_OK;
    };
    /** @brief Stop on a reserved token before its piece is appended or decoded. */
    const auto classify = [&](llama_token id) -> const char * {
        if (llama_vocab_is_eog(vocab, id)) {
            return "eog";
        }
        return fim_control_id(vocab, id) ? "control_token" : nullptr;
    };
    /** @brief Copy one successfully decoded piece into the bounded binary insertion. */
    const auto observe = [&](llama_token id) {
        constexpr size_t output_limit = 256 * 1024;
        char small[256];
        std::vector<char> large;
        const char *bytes = small;
        size_t capacity = sizeof(small);
        const size_t remaining = output_limit - insertion.size();
        int32_t size = llama_token_to_piece(vocab, id, small, capacity, 0, false);
        if (size < 0 && -static_cast<int64_t>(size) <= static_cast<int64_t>(remaining)) {
            capacity = static_cast<size_t>(-size);
            large.resize(capacity);
            size = llama_token_to_piece(vocab, id, large.data(), capacity, 0, false);
            bytes = large.data();
        }
        if (size < 0 || static_cast<size_t>(size) > std::min(capacity, remaining)) {
            return plan_decode_error(interp, "LIMIT", "FIM insertion exceeds its byte bound", "FIM");
        }
        insertion.append(bytes, static_cast<size_t>(size));
        while (!stops.empty() && stop_cursor < insertion.size()) {
            const auto match = match_text_stop(insertion.data() + stop_cursor,
                insertion.size() - stop_cursor, stops, false);
            if (match.pending) {
                break;
            }
            if (match.full) {
                insertion.resize(stop_cursor);
                progress.reason = "text_marker";
                break;
            }
            ++stop_cursor;
        }
        generated.push_back(id);
        return TCL_OK;
    };
    const int code = tclllama_decode_plan(interp, model, prompt.ids, 0, {}, options,
        {nullptr, llama_sampler_free}, classify, poll, observe, progress);
    if (code != TCL_OK) {
        return code;
    }
    if (!stops.empty() && strcmp(progress.reason, "cancelled") != 0) {
        for (; stop_cursor < insertion.size(); ++stop_cursor) {
            if (match_text_stop(insertion.data() + stop_cursor,
                    insertion.size() - stop_cursor, stops, true).full) {
                insertion.resize(stop_cursor);
                progress.reason = "text_marker";
                break;
            }
        }
    }
    const int64_t cancel_us = cancelled_at < 0 ? -1 : cancelled_at - started;
    Tcl_SetObjResult(interp, fim_result(options, prompt, progress, insertion, generated,
        cancel_us, cancelled_at));
    return TCL_OK;
} catch (const std::exception &error) {
    return plan_decode_error(interp, "NATIVE", error.what(), "FIM");
} catch (...) {
    return plan_decode_error(interp, "NATIVE", "unknown FIM failure", "FIM");
}


// ---------- Text generation and chat ----------

/** @brief Hold completed prompt work until generation publishes a result. */
struct PromptTelemetry {
    int tokens;
    int64_t prepare_us;
    int64_t prefill_us;
};

// ---------- Generation logprob records ----------

/**
 * @brief Convert one ranked entry to a copied Tcl dictionary.
 * @param[in,out] interp Tcl error destination.
 * @param[in] vocab Borrowed vocabulary under the caller's operation guard.
 * @param[in] entry ID and its natural log probability.
 * @param[in,out] remaining Payload bytes available in this call's quota.
 * @return New unreferenced dictionary, or null with a structured Tcl error.
 * @throws std::exception A bounded piece buffer could not be allocated.
 * Special IDs use their native spelling. Ordinary pieces need not be valid UTF-8.
 */
static Tcl_Obj *logprob_token_obj(Tcl_Interp *interp, const llama_vocab *vocab,
    const TokenLogprob &entry, size_t &remaining) {
    constexpr size_t piece_limit = 4096;
    char small[512];
    std::vector<char> large;
    const char *bytes = small;
    size_t capacity = sizeof(small);
    int32_t size = llama_token_to_piece(vocab, entry.id, small, capacity, 0, true);
    const size_t allowed = std::min(piece_limit, remaining);
    if (size < 0 && -static_cast<int64_t>(size) <= static_cast<int64_t>(allowed)) {
        capacity = static_cast<size_t>(-size);
        large.resize(capacity);
        bytes = large.data();
        size = llama_token_to_piece(vocab, entry.id, large.data(), capacity, 0, true);
    }
    if (size < 0 || static_cast<size_t>(size) > std::min(capacity, allowed)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "logprob token piece exceeds its conversion or byte budget", -1));
        GenerationError(interp, "logprob_limit");
        return nullptr;
    }
    remaining -= static_cast<size_t>(size);
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_DictObjPut(nullptr, result, Tcl_NewStringObj("id", -1), Tcl_NewIntObj(entry.id));
    Tcl_DictObjPut(nullptr, result, Tcl_NewStringObj("bytes", -1),
        Tcl_NewByteArrayObj(reinterpret_cast<const unsigned char *>(bytes), size));
    Tcl_DictObjPut(nullptr, result, Tcl_NewStringObj("probability", -1),
        Tcl_NewDoubleObj(std::exp(entry.logprob)));
    Tcl_DictObjPut(nullptr, result, Tcl_NewStringObj("logprob", -1),
        Tcl_NewDoubleObj(entry.logprob));
    return result;
}

/**
 * @brief Publish a completed sample record and optionally notify one Tcl callback.
 * @param[in,out] interp Owning interpreter and error destination.
 * @param[in] state Context and model kept live by the enclosing operation.
 * @param[in,out] records Private result list retaining completed records.
 * @param[in] control Call-local settings with a borrowed callback prefix.
 * @param[in] scores Owned vocabulary-order copy of the observed stage.
 * @param[in] stage Constant name of the copied score stage.
 * @param[in] index Zero-based sample ordinal for the invocation.
 * @param[in] id Native sample corresponding to the copied score row.
 * @param[in] terminal Stopping reason, or null when this sample decoded successfully.
 * @param[in,out] remaining Payload bytes available in this call's quota.
 * @return Tcl completion code. Observer callback completion options propagate.
 * @throws std::exception Allocation of bounded ranking or piece storage failed.
 *
 * @par Processing flow
 * - P1. Normalize and rank the copied scores.
 * - P2. Copy the selected token, alternatives and sample classification.
 * - P3. Append the record and invoke the optional token observer.
 *
 * @par Execution cycle
 * The callback runs synchronously on the owner thread after decode or terminal
 * classification. The legacy text callback has its own independent boundaries.
 * A successful token callback cannot resume if it deleted the active handle.
 */
static int append_logprob_record(Tcl_Interp *interp, LlamaState *state, Tcl_Obj *records,
    const GenerationControl &control, const std::vector<float> &scores, const char *stage,
    int index, llama_token id, const char *terminal, size_t &remaining) {
    // --- P1. Normalize and rank the copied scores
    TokenLogprob selected{};
    std::vector<TokenLogprob> ranked;
    const int vocabulary = llama_vocab_n_tokens(state->vocab);
    if (scores.size() != static_cast<size_t>(vocabulary) ||
        !rank_token_logprobs(scores.data(), vocabulary, id, control.top_logprobs,
            selected, ranked)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("invalid logprob distribution or selection", -1));
        return GenerationError(interp, "logprob_distribution");
    }

    // --- P2. Copy token pieces and classify the sample
    const ScopedTclValue record(interp, Tcl_NewDictObj());
    const ScopedTclValue alternatives(interp, Tcl_NewListObj(0, nullptr));
    Tcl_Obj *token = logprob_token_obj(interp, state->vocab, selected, remaining);
    if (!token) {
        return TCL_ERROR;
    }
    Tcl_DictObjPut(nullptr, record.obj, Tcl_NewStringObj("token", -1), token);
    for (const auto &candidate : ranked) {
        Tcl_Obj *entry = logprob_token_obj(interp, state->vocab, candidate, remaining);
        if (!entry) {
            return TCL_ERROR;
        }
        Tcl_ListObjAppendElement(nullptr, alternatives.obj, entry);
    }
    Tcl_DictObjPut(nullptr, record.obj, Tcl_NewStringObj("alternatives", -1), alternatives.obj);
    Tcl_DictObjPut(nullptr, record.obj, Tcl_NewStringObj("index", -1), Tcl_NewIntObj(index));
    Tcl_DictObjPut(nullptr, record.obj, Tcl_NewStringObj("stage", -1), Tcl_NewStringObj(stage, -1));
    Tcl_DictObjPut(nullptr, record.obj, Tcl_NewStringObj("decoded", -1),
        Tcl_NewBooleanObj(!terminal));
    if (terminal) {
        Tcl_DictObjPut(nullptr, record.obj, Tcl_NewStringObj("reason", -1),
            Tcl_NewStringObj(terminal, -1));
    }

    // --- P3. Retain the record and invoke a separate token observer
    Tcl_ListObjAppendElement(nullptr, records, record.obj);
    if (!control.logprob_callback) {
        return TCL_OK;
    }
    const ScopedTclValue command(interp, Tcl_DuplicateObj(control.logprob_callback));
    Tcl_ListObjAppendElement(nullptr, command.obj, record.obj);
    Tcl_AllowExceptions(interp);
    const int code = Tcl_EvalObjEx(interp, command.obj, TCL_EVAL_DIRECT);
    if (code != TCL_OK) {
        return code;
    }
    if (CheckHandleAfterCallback(interp, state) != TCL_OK) {
        return GenerationError(interp, "logprob_callback_error");
    }
    return TCL_OK;
}


/**
 * @brief Generate text from a prepared sequence-zero context.
 * @param[in,out] interp Interpreter receiving output or errors.
 * @param[in,out] state Live single-sequence handle with usable last logits.
 * @param[in] cb_name Borrowed streaming command name, or null.
 * @param[in] stop_ids Borrowed vocabulary IDs that terminate generation.
 * @param[in] control Borrowed per-call polling and result settings.
 * @param[in] prompt Completed preparation and prefill measurements for this call.
 * @retval TCL_OK Returns text or the detail dictionary, including normal cancellation.
 * @retval TCL_ERROR Control, sampling, conversion, callback, or decode failed.
 *                   The explicit error paths reset active inference state.
 * @pre The enclosing operation preserves the handle and marks it busy.
 *
 * @par Termination and accounting
 * A positive n_predict sets the local decoded-token cap. Otherwise it is 4096.
 * Context capacity is checked before polling and sampling. EOG takes precedence
 * over control-token attributes and explicit stop IDs. These terminal tokens
 * have already passed through sampler acceptance. A textual stop marker
 * terminates before decoding the token that completes it. Marker filtering is
 * disabled when grammar or JSON Schema is active. Only successfully decoded
 * ordinary tokens advance n_past and the generated-token count. On success,
 * telemetry publishes preparation, prefill and generation together. Errors
 * retain the previous reported sample.
 *
 * @par Errors
 * Explicit loop failures use {TCLLLAMA GENERATION reason}, where reason is
 * control_error, sampling_error, conversion_error, callback_error, or
 * decode_error. Observation errors use logprob_distribution, logprob_limit,
 * or logprob_callback_error. A token callback's own Tcl error propagates.
 * The caller owns failures before entering the loop.
 *
 * @par Processing flow
 * - P1. Initialize the response, text buffer, and sampling path.
 * - P2. Check capacity and poll cooperative control at the start of each iteration.
 * - P3. Copy optional observation scores and apply the original sampler once.
 * - P4. Classify terminal IDs before piece conversion or decode.
 * - P5. Deliver buffered text and decode eligible tokens.
 * - P6. Publish each optional sample record independently of text delivery.
 * - P7. Flush buffered text, report telemetry, and release the response.
 *
 * @par Execution cycle
 * The caller invokes the loop synchronously after prompt decode. Polling runs
 * before sampling each eligible token and never interrupts an in-flight decode.
 * A false control reply stops without sampling again and preserves decoded state.
 * The optional logprob callback sees only classified samples. Text
 * fragments can reach the stream before their token is decoded. A normal
 * stop flushes pending bytes. Explicit errors preserve their diagnostic and
 * structured category, even though streamed bytes cannot be retracted.
 */
static int run_inference(Tcl_Interp *interp,
    LlamaState *state,
    const char *cb_name,
    std::vector<llama_token> &stop_ids,
    const GenerationControl &control,
    const PromptTelemetry &prompt) try {
    // --- P1. Initialize the response, text buffer, and sampling path
    SequenceResponseBuffer response;

    const bool grammar = !state->grammar->empty() || !state->json_schema->empty();
    const bool restricted_sampling = grammar || !state->logit_bias->empty() ||
                                     ExtraSamplersEnabled(*state);
    TextBuffer text_buffer(!grammar, control.stops);
    std::unique_ptr<ScopedTclValue> observations;
    std::vector<float> scores;
    size_t piece_budget = 2 * 1024 * 1024;
    if (control.logprobs) {
        observations.reset(new ScopedTclValue(interp, Tcl_NewListObj(0, nullptr)));
    }

    const int64_t start_gen = ggml_time_us();

    int max_tokens = (state->n_predict > 0) ? state->n_predict : 4096;
    int p_cnt = 0;
    const char *reason = "token_limit";

    // --- P2. Check capacity and poll cooperative control at the start of each iteration
    while (p_cnt < max_tokens) {
        if (state->n_past >= state->n_ctx) {
            reason = "context_limit";
            break;
        }
        bool cancelled;
        if (PollGenerationControl(interp, state, control, p_cnt, &cancelled) != TCL_OK) {
            ResetInferenceState(state);
            return TCL_ERROR;
        }
        if (cancelled) {
            reason = "cancelled";
            break;
        }

        // --- P3. Copy the observed stage and use the original sampler path once
        if (observations && !grammar) {
            const int vocabulary = llama_vocab_n_tokens(state->vocab);
            const float *logits = llama_get_logits_ith(state->ctx, -1);
            float maximum;
            if (!logprob_maximum(logits, vocabulary, maximum)) {
                ResetInferenceState(state);
                Tcl_SetObjResult(interp, Tcl_NewStringObj("invalid model logprob scores", -1));
                return GenerationError(interp, "logprob_distribution");
            }
            scores.assign(logits, logits + vocabulary);
        }
        llama_token id;
        if (!restricted_sampling) {
            id = llama_sampler_sample(state->sampler, state->ctx, -1);
        } else if (SampleWithValidatedChain(interp, state, &id,
                observations && grammar ? &scores : nullptr) != TCL_OK) {
            ResetInferenceState(state);
            return GenerationError(interp, "sampling_error");
        }

        if (state->verbose) {
            enum llama_token_attr attr = llama_vocab_get_attr(state->vocab, id);
            char debug_piece[64];
            int debug_n = llama_token_to_piece(state->vocab, id, debug_piece, 63, 0, false);
            if (debug_n > 0)
                debug_piece[debug_n] = 0;
            else
                debug_piece[0] = 0;

            fprintf(stderr,
                "[tclllama DEBUG] token=%d, attr=%d, piece='%s', is_eog=%d, is_control=%d\n",
                id,
                attr,
                debug_piece,
                llama_vocab_is_eog(state->vocab, id),
                (attr & LLAMA_TOKEN_ATTR_CONTROL) ? 1 : 0);
        }


        // --- P4. Classify terminal IDs before piece conversion or decode
        const char *terminal = nullptr;
        if (llama_vocab_is_eog(state->vocab, id)) {
            terminal = "eog";
        } else if (llama_vocab_get_attr(state->vocab, id) & LLAMA_TOKEN_ATTR_CONTROL) {
            terminal = "control_token";
        } else if (std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end()) {
            terminal = "stop_id";
        }

        // --- P5. Convert and deliver buffered text, then decode if still eligible
        const int index = p_cnt;
        if (!terminal) {
            char small_piece[512];
            int n = llama_token_to_piece(state->vocab, id, small_piece, sizeof(small_piece), 0, false);
            std::vector<char> large_piece;
            const char *piece = small_piece;
            if (n < 0) {
                large_piece.resize((size_t)-n);
                n = llama_token_to_piece(
                    state->vocab, id, large_piece.data(), large_piece.size(), 0, false);
                piece = large_piece.data();
            }
            if (n < 0) {
                ResetInferenceState(state);
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Token conversion failed", -1));
                return GenerationError(interp, "conversion_error");
            }
            if (n > 0 &&
                DeliverText(interp, state, cb_name, &response.value, text_buffer.push(piece, (size_t)n)) !=
                    TCL_OK) {
                return TCL_ERROR;
            }
            if (text_buffer.stopped()) {
                terminal = "text_marker";
            } else {
                if (DecodeToken(state, id, state->n_past, 0) != 0) {
                    ResetInferenceState(state);
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed during generation", -1));
                    return GenerationError(interp, "decode_error");
                }
                state->n_past++;
                p_cnt++;
            }
        }

        // --- P6. Report this sample separately from its streamed text
        if (observations) {
            const char *stage = grammar ? "grammar_masked_logits" : "model_logits";
            const int code = append_logprob_record(interp, state, observations->obj, control,
                scores, stage, index, id, terminal, piece_budget);
            if (code != TCL_OK) {
                ResetInferenceState(state);
                return code;
            }
        }
        if (terminal) {
            reason = terminal;
            break;
        }
    }

    // --- P7. Flush buffered text, report telemetry, and release the response
    if (DeliverText(interp, state, cb_name, &response.value, text_buffer.finish()) != TCL_OK) {
        return TCL_ERROR;
    }

    if (text_buffer.stopped() && !control.stops.empty() && strcmp(reason, "cancelled") != 0) {
        reason = "text_marker";
    }
    if (control.fit_context && strcmp(reason, "token_limit") == 0 &&
            state->n_past >= std::min<int>(state->n_ctx, llama_n_ctx_seq(state->ctx))) {
        reason = "context_limit";
    }
    state->prepare_us = prompt.prepare_us;
    state->t_eval_ms = prompt.prefill_us / 1000.0;
    state->n_eval = prompt.tokens;
    state->t_gen_ms = (ggml_time_us() - start_gen) / 1000.0;
    state->n_gen = p_cnt;

    SetGenerationResult(interp,
        Tcl_NewStringObj(Tcl_DStringValue(&response.value), Tcl_DStringLength(&response.value)),
        control,
        reason,
        p_cnt, observations ? observations->obj : nullptr);
    return TCL_OK;
} catch (const std::exception &error) {
    ResetInferenceState(state);
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Generation failed: %s", error.what()));
    return GenerationError(interp, "sampling_error");
}

/* See ParseNativeTokens below for checked vocabulary and capacity conversion. */
static int ParseNativeTokens(Tcl_Interp *interp, LlamaState *state,
    Tcl_Obj *obj, int capacity, std::vector<llama_token> *tokens);

/**
 * @brief Implement llama::generate handle prompt with optional reset and streaming.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Number of Tcl words, at least three.
 * @param[in,out] objv Borrowed command words. Keep them live through callbacks.
 * @retval TCL_OK The generated text or requested detail dictionary.
 * @retval TCL_ERROR Invalid arity, handle, state, options, or prompt, or a checked prompt or
 *     generation failure.
 * Requires an idle, non-embedding, synchronized single-sequence handle.
 * Switches are checked by ParseCallOptions. A nonempty system string prefixes the
 * prompt only when the effective position is zero. Tokenization adds model
 * special tokens at that position and disables parsing of literal special tokens.
 * Tokenizer exceptions return a Tcl error before sampling or inference state changes.
 * With -prompt_ids, pass an empty prompt string and omit -system. IDs are
 * validated against the context vocabulary and decoded as supplied, without
 * inserting specials. They must leave one free context position.
 * Schema conversion errors use {TCLLLAMA GENERATION SCHEMA}.
 * A pending native fork needs new prompt tokens unless a reset was requested.
 * Prompt and existing positions must leave at least one slot for generation.
 * A prompt that produces no tokens is rejected before any state change.
 * The batch and any replacement sampler are prepared before applying
 * options, resetting inference, or decoding.
 *
 * @par Tcl error codes
 * The initial word-count rejection sets a usage message directly.
 * ParseCallOptions propagates Tcl list and scalar conversion errors with the error code supplied
 * by Tcl, if set. Examples include {TCL VALUE INTEGER} for a noninteger passed to
 * Tcl_GetIntFromObj, {TCL VALUE NUMBER} for some scalar conversions, and {TCL VALUE LIST
 * BRACE} for an unmatched opening brace in list input. ParseSamplingDict validates -options
 * as a key-value list before any num_predict dictionary lookup. An odd list or an explicit
 * token-limit conflict produces a binding diagnostic.
 * The generation loop sets {TCLLLAMA GENERATION reason} on its explicit control, sampling,
 * conversion, callback and decode errors. The reasons are control_error, sampling_error,
 * conversion_error, callback_error and decode_error.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Validate and preserve the handle for the command.
 * - P2. Parse per-call switches and determine the effective position.
 * - P3. Convert prompt IDs or tokenize text and validate capacity and fork requirements.
 * - P4. Prepare the batch before applying sampling options or resetting.
 * - P5. Decode the prompt and pass its measurements to generation.
 *
 * @par Execution cycle
 * All work is synchronous on the interpreter thread. Decode failure resets
 * inference and reports Decode failed. The generation loop owns cancellation,
 * streaming callbacks, and their errors. Callback-driven handle deletion is
 * observed before continuing, and final destruction waits for the guard.
 */
static int Llama_Generate_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    // --- P1. Validate and preserve the handle for the command
    if (objc < 3) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::generate handle prompt ?-callback proc? ?-control commandPrefix? ?-details bool? ?-options dict? ?-reset bool? ?-stop_ids list? ?-system string? ?-prompt_ids list? ?-max_tokens int? ?-logprobs bool? ?-top_logprobs int? ?-logprob_callback prefix?", -1));
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK)
        return TCL_ERROR;
    if (RequireSingleSequence(interp, state) != TCL_OK)
        return TCL_ERROR;
    LlamaOperation operation(state);

    // --- P2. Parse per-call switches and determine the effective position
    const int64_t start_prepare = ggml_time_us();
    const char *prompt = Tcl_GetString(objv[2]);
    ParsedCallOptions parsed;
    if (ParseCallOptions(interp, objc, objv, state, 0, &parsed) != TCL_OK)
        return TCL_ERROR;
    const int past = parsed.reset ? 0 : state->n_past;

    // --- P3. Resolve literal IDs or tokenize text, then check capacity
    std::vector<llama_token> tokens;
    int32_t n_tok;
    if (parsed.prompt_ids) {
        if (prompt[0] || parsed.system) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "-prompt_ids requires an empty prompt and no -system", -1));
            return TCL_ERROR;
        }
        if (ParseNativeTokens(interp, state, parsed.prompt_ids,
                state->n_ctx - past - 1, &tokens) != TCL_OK) {
            return TCL_ERROR;
        }
        n_tok = static_cast<int32_t>(tokens.size());
    } else {
        std::string full_prompt = (parsed.system && parsed.system[0] && past == 0)
            ? std::string(parsed.system) + "\n\n" + prompt
            : std::string(prompt);
        try {
            tokens.resize(full_prompt.length() + 256);
        } catch (const std::exception &) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Unable to allocate tokenization buffer", -1));
            return TCL_ERROR;
        }
        if (TokenizeForTcl(interp, state->vocab, full_prompt.c_str(), full_prompt.length(),
                tokens, past == 0, false, n_tok) != TCL_OK) {
            return TCL_ERROR;
        }
        if (n_tok < 0) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Tokenization failed", -1));
            return TCL_ERROR;
        }
    }

    if (state->sequence_fork_pending && !parsed.reset && n_tok == 0) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("new prompt tokens required after native memory editing", -1));
        return TCL_ERROR;
    }
    if (CheckScopedTextBudget(interp, state, n_tok, past, parsed.sampling.n_predict,
            parsed.control.fit_context) != TCL_OK) {
        return TCL_ERROR;
    }
    if (n_tok == 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Prompt must produce at least one token", -1));
        return TCL_ERROR;
    }
    if (n_tok >= state->n_ctx - past) {
        char msg[256];
        snprintf(msg,
            sizeof(msg),
            "Context overflow: n_past=%d + n_tok=%d >= n_ctx=%d",
            past,
            n_tok,
            state->n_ctx);
        Tcl_SetObjResult(interp, Tcl_NewStringObj(msg, -1));
        return TCL_ERROR;
    }

    // --- P4. Prepare the batch before applying sampling options or resetting
    PromptTelemetry telemetry{};
    {
        TokenBatch batch;
        if (PreparePromptBatch(interp, batch, tokens.data(), n_tok, past) != TCL_OK)
            return TCL_ERROR;
        if (CommitCallSampling(interp, state, parsed) != TCL_OK)
            return TCL_ERROR;
        if (parsed.reset) {
            ResetInferenceState(state);
        }

        const int64_t start_eval = ggml_time_us();

        // --- P5. Decode the prompt and pass its measurements to generation
        if (DecodePromptBatch(state, batch.batch) != 0) {
            ResetInferenceState(state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed", -1));
            return TCL_ERROR;
        }
        state->n_past = past + n_tok;

        telemetry = {n_tok, start_eval - start_prepare, ggml_time_us() - start_eval};
    }

    return run_inference(interp, state, parsed.callback, parsed.stop_ids, parsed.control, telemetry);
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Could not prepare generation: %s", error.what()));
    return TCL_ERROR;
}

/**
 * @brief Implement llama::chat handle messages with optional sampling and callbacks.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Number of Tcl words, at least three.
 * @param[in,out] objv Borrowed command words. Keep them live through callbacks.
 * @retval TCL_OK Generated text or the requested detail dictionary.
 * @retval TCL_ERROR Invalid arity, handle, state, messages or settings, template or
 *     tokenization failure, capacity rejection, decode failure, or a generation error.
 * Requires an idle, non-embedding, synchronized single-sequence handle.
 * The nonempty conversation list contains dicts with a nonempty role and a
 * content field. Empty content is accepted by this binding check.
 * Chat rejects the generate-only reset and system switches. It clears the
 * same native context after input preparation. Each call starts at position zero.
 * Validated sampling options remain persistent.
 *
 * @par Tcl error codes
 * The initial word-count rejection sets a usage message directly.
 * ParseCallOptions and conversation parsing use Tcl list, dictionary, and scalar conversions.
 * Chat can replace the conversion message with a conversation or message diagnostic while
 * retaining the Tcl error code, if set. Tcl error codes on these paths include {TCL VALUE
 * INTEGER} for a noninteger passed to Tcl_GetIntFromObj; {TCL VALUE NUMBER} for some scalar
 * conversion failures; {TCL VALUE LIST BRACE} for an unmatched opening brace in list input; {TCL
 * VALUE DICTIONARY} for a Tcl dictionary conversion failure.
 * The generation loop sets {TCLLLAMA GENERATION reason} on its explicit control, sampling,
 * conversion, callback and decode errors. The reasons are control_error, sampling_error,
 * conversion_error, callback_error and decode_error.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Template handling
 * The binding reads tokenizer.chat_template into a 256-byte array.
 * Reported lengths 1 through 255 use that array. Lengths of 256 or more
 * use a buffer with room for the reported bytes and terminator.
 * Missing or empty metadata uses role/content lines and an assistant prefix.
 * The native renderer must return the requested length on its second pass.
 * Chat tokenization both adds and parses special tokens.
 * Tokenizer exceptions return a Tcl error before sampling or inference state changes.
 *
 * @par Ownership
 * Scoped strings back the native message views until formatting completes.
 * Preparation exceptions release those copies and return TCL_ERROR. The
 * prompt batch is also acquired before changing options or resetting KV.
 *
 * @par Processing flow
 * - P1. Validate and preserve the handle, then parse the conversation and switches.
 * - P2. Copy role and content strings for native formatting.
 * - P3. Read the template and size and render the conversation.
 * - P4. Tokenize, check capacity, prepare the batch and commit sampling before reset.
 * - P5. Decode the conversation and pass its measurements to generation.
 *
 * @par Execution cycle
 * The interpreter invokes the command synchronously. The conversation is decoded
 * from position zero before the first control poll. Streaming, cancellation,
 * error reset, and handle deletion follow the shared generation loop.
 */
static int Llama_Chat(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    // --- P1. Validate and preserve the handle, then parse the conversation and switches
    if (objc < 3) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::chat handle messages ?-callback proc? ?-control commandPrefix? ?-details bool? ?-options dict? ?-stop_ids list? ?-max_tokens int? ?-logprobs bool? ?-top_logprobs int? ?-logprob_callback prefix?", -1));
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK)
        return TCL_ERROR;
    if (RequireSingleSequence(interp, state) != TCL_OK)
        return TCL_ERROR;
    LlamaOperation operation(state);

    const int64_t start_prepare = ggml_time_us();
    int n_msgs;
    Tcl_Obj **msgs_elems;
    if (Tcl_ListObjGetElements(interp, objv[2], &n_msgs, &msgs_elems) != TCL_OK) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid messages list", -1));
        return TCL_ERROR;
    }
    if (n_msgs == 0) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("messages must contain at least one message", -1));
        return TCL_ERROR;
    }

    ParsedCallOptions parsed;
    if (ParseCallOptions(interp, objc, objv, state, 1, &parsed) != TCL_OK)
        return TCL_ERROR;

    int32_t fmt_len;
    std::vector<char> formatted;
    {
        // --- P2. Copy role and content strings for native formatting
        std::vector<llama_chat_message> cmsgs((size_t)n_msgs);
        std::vector<std::pair<std::string, std::string>> messages((size_t)n_msgs);
        const ScopedTclValue role_key(interp, Tcl_NewStringObj("role", -1));
        const ScopedTclValue content_key(interp, Tcl_NewStringObj("content", -1));
        for (int i = 0; i < n_msgs; ++i) {
            Tcl_Obj *role;
            Tcl_Obj *content;
            if (Tcl_DictObjGet(interp, msgs_elems[i], role_key.obj, &role) != TCL_OK ||
                Tcl_DictObjGet(interp, msgs_elems[i], content_key.obj, &content) != TCL_OK ||
                !role || !content || Tcl_GetCharLength(role) == 0) {
                Tcl_SetObjResult(interp,
                    Tcl_ObjPrintf(
                        "message %d must be a dict with non-empty role and content fields", i));
                return TCL_ERROR;
            }
            messages[i].first = Tcl_GetString(role);
#ifdef TCLLLAMA_TESTING
            if (ConsumeTestFailure(interp, "chat_message_copy"))
                throw std::bad_alloc();
#endif
            messages[i].second = Tcl_GetString(content);
            cmsgs[i] = {messages[i].first.c_str(), messages[i].second.c_str()};
        }

        // --- P3. Read the template and size and render the conversation
        char tmpl_buffer[256];
        const char *key = "tokenizer.chat_template";
        const int length = llama_model_meta_val_str(
            state->model, key, tmpl_buffer, sizeof(tmpl_buffer));
        if (length <= 0) {
            std::string fallback;
            for (const auto &message : messages) {
                fallback += message.first;
                fallback += ": ";
                fallback += message.second;
                fallback += '\n';
            }
            fallback += "assistant: ";
            if (fallback.size() >= INT32_MAX) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Chat rendering exceeds native size", -1));
                return TCL_ERROR;
            }
            fmt_len = static_cast<int32_t>(fallback.size());
            formatted.assign(fallback.begin(), fallback.end());
        } else {
            std::vector<char> large_template;
            const char *tmpl = tmpl_buffer;
            if (length >= (int)sizeof(tmpl_buffer)) {
                large_template.resize((size_t)length + 1);
                if (llama_model_meta_val_str(
                        state->model, key, large_template.data(), large_template.size()) != length) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not copy chat template", -1));
                    return TCL_ERROR;
                }
                tmpl = large_template.data();
            }

            fmt_len = llama_chat_apply_template(tmpl, cmsgs.data(), cmsgs.size(), true, NULL, 0);
            if (fmt_len < 0 || fmt_len == INT32_MAX) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Template application failed", -1));
                return TCL_ERROR;
            }
            formatted.resize((size_t)fmt_len + 1);
            const int32_t written = llama_chat_apply_template(
                tmpl, cmsgs.data(), cmsgs.size(), true, formatted.data(), fmt_len + 1);
#ifdef TCLLLAMA_TESTING
            const bool injected_mismatch = ConsumeTestFailure(interp, "chat_render_length");
#else
            const bool injected_mismatch = false;
#endif
            if (injected_mismatch || written != fmt_len || formatted.back() != '\0') {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Chat template render length changed", -1));
                return TCL_ERROR;
            }
        }

    }

    // --- P4. Tokenize, check capacity, and commit sampling before resetting active state
    std::vector<llama_token> tokens;
    try {
        tokens.resize(static_cast<size_t>(fmt_len) + 1024);
    } catch (const std::exception &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Unable to allocate tokenization buffer", -1));
        return TCL_ERROR;
    }
    int32_t n_tok;
    if (TokenizeForTcl(interp, state->vocab, formatted.data(), fmt_len, tokens,
            true, true, n_tok) != TCL_OK) {
        return TCL_ERROR;
    }

    if (n_tok < 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Tokenization failed", -1));
        return TCL_ERROR;
    }

    if (CheckScopedTextBudget(interp, state, n_tok, 0, parsed.sampling.n_predict,
            parsed.control.fit_context) != TCL_OK) {
        return TCL_ERROR;
    }
    if (n_tok >= state->n_ctx) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Context overflow in chat", -1));
        return TCL_ERROR;
    }
    PromptTelemetry telemetry{};
    {
        TokenBatch batch;
        if (PreparePromptBatch(interp, batch, tokens.data(), n_tok, 0) != TCL_OK)
            return TCL_ERROR;
        if (CommitCallSampling(interp, state, parsed) != TCL_OK)
            return TCL_ERROR;
        ResetInferenceState(state);

        const int64_t start_eval = ggml_time_us();

        // --- P5. Decode the conversation and pass its measurements to generation
        if (DecodePromptBatch(state, batch.batch) != 0) {
            ResetInferenceState(state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed", -1));
            return TCL_ERROR;
        }
        state->n_past = n_tok;

        telemetry = {n_tok, start_eval - start_prepare, ggml_time_us() - start_eval};
    }

    return run_inference(interp, state, parsed.callback, parsed.stop_ids, parsed.control, telemetry);
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Could not prepare chat: %s", error.what()));
    return TCL_ERROR;
}

/* ----------------- LLAMA::DETOKENIZE — legacy and native paths -----------
 * The two-argument command keeps the historical per-token rendering. The
 * explicit -native path returns the exact native byte sequence as a Tcl
 * ByteArray, because llama_detokenize returns bytes and does not promise that
 * every model vocabulary yields valid UTF-8.
 */
/**
 * @brief Implement llama::detokenize handle token_list with optional native output.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Number of command words, at least three.
 * @param[in,out] objv Borrowed handle, token list and options. Tcl may cache parsed forms.
 * @retval TCL_OK A legacy Tcl string or a native Tcl byte array is returned.
 * @retval TCL_ERROR Invalid arity, handle, list, ID, or switches, or a checked buffer or native
 *     size failure.
 *
 * Accepts an idle generation or embedding handle. The token list can be empty.
 * Each ID is checked after Tcl integer conversion against the loaded vocabulary.
 * The optional -native switch enables -remove_special and -unparse_special,
 * each a Boolean that defaults to false. Repeated switches are rejected.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the option Booleans, token list, and token IDs. The token-list failure replaces
 * the result message and retains the Tcl error code, if set. For a failed token ID conversion,
 * the legacy branch retains the Tcl error code and returns an invalid-ID message.
 * The native branch propagates both result and code. Examples include
 * {TCL VALUE INTEGER} for a noninteger ID, {TCL VALUE NUMBER} for some scalar conversion
 * failures, and {TCL VALUE LIST BRACE} for an unmatched opening brace in list input.
 * A converted ID outside the vocabulary is rejected by a separate validation branch.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Representation
 * The legacy loop retries display pieces using the native required size
 * and creates a Tcl string using the total byte length, including interior NUL.
 * Native mode
 * starts with an estimate of eight bytes per token, bounded to 32 bytes through
 * one MiB. A negative count requests a larger byte buffer; INT32_MIN is treated
 * as overflow. The second count must fit the buffer. Byte array construction
 * copies exactly the returned bytes, including zero bytes and non-UTF-8 bytes.
 *
 * @par Ownership
 * Model vocabulary and Tcl arguments are borrowed. Temporary ID and byte buffers
 * are local. Native exceptions are translated at the Tcl boundary. Inference
 * positions and samplers are unchanged.
 *
 * @par Processing flow
 * - P1. Validate switches and obtain the borrowed token list.
 * - P2. Convert IDs and run native detokenization with a checked retry.
 * - P3. Render legacy token pieces and copy the length-delimited string.
 */
static int Llama_Detokenize_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp,
            1,
            objv,
            "handle token_list ?-native? ?-remove_special boolean? ?-unparse_special boolean?");
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state)
        return TCL_ERROR;

    // --- P1. Validate switches and obtain the borrowed token list
    bool native = false;
    bool remove_special = false;
    bool unparse_special = false;
    bool seen_native = false;
    bool seen_remove = false;
    bool seen_unparse = false;
    for (int i = 3; i < objc;) {
        const char *option = Tcl_GetString(objv[i]);
        if (strcmp(option, "-native") == 0) {
            if (seen_native) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -native option", -1));
                return TCL_ERROR;
            }
            native = seen_native = true;
            ++i;
        } else if (strcmp(option, "-remove_special") == 0 ||
                   strcmp(option, "-unparse_special") == 0) {
            bool is_remove = strcmp(option, "-remove_special") == 0;
            bool *seen = is_remove ? &seen_remove : &seen_unparse;
            bool *value = is_remove ? &remove_special : &unparse_special;
            if (*seen) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate %s option", option));
                return TCL_ERROR;
            }
            if (i + 1 >= objc) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("missing boolean value for %s", option));
                return TCL_ERROR;
            }
            int parsed_boolean;
            if (Tcl_GetBooleanFromObj(interp, objv[i + 1], &parsed_boolean) != TCL_OK)
                return TCL_ERROR;
            *value = parsed_boolean != 0;
            *seen = true;
            i += 2;
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown detokenize option: %s", option));
            return TCL_ERROR;
        }
    }

    int n_tokens;
    Tcl_Obj **token_elems;
    if (Tcl_ListObjGetElements(interp, objv[2], &n_tokens, &token_elems) != TCL_OK) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token list", -1));
        return TCL_ERROR;
    }

    // --- P2. Convert IDs and run native detokenization with a checked retry
    if (native) {
        const int32_t n_vocab = llama_vocab_n_tokens(state->vocab);
        std::vector<llama_token> tokens;
        std::vector<char> output;
        try {
            tokens.reserve(static_cast<size_t>(n_tokens));
            for (int i = 0; i < n_tokens; ++i) {
                int token_id;
                if (GetExactIntFromObj(interp, token_elems[i], &token_id) != TCL_OK)
                    return TCL_ERROR;
                if (token_id < 0 || token_id >= n_vocab) {
                    Tcl_SetObjResult(
                        interp, Tcl_ObjPrintf("token ID must be between 0 and %d", n_vocab - 1));
                    return TCL_ERROR;
                }
                tokens.push_back(static_cast<llama_token>(token_id));
            }

            const int64_t estimate = std::max<int64_t>(32, static_cast<int64_t>(n_tokens) * 8);
            output.resize(static_cast<size_t>(std::min<int64_t>(estimate, 1024 * 1024)));
        } catch (const std::exception &) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Unable to allocate detokenization buffers", -1));
            return TCL_ERROR;
        }

        int32_t n_bytes = llama_detokenize(state->vocab,
            tokens.data(),
            n_tokens,
            output.data(),
            static_cast<int32_t>(output.size()),
            remove_special,
            unparse_special);
        if (n_bytes == INT32_MIN) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Native detokenization size overflow", -1));
            return TCL_ERROR;
        }
        if (n_bytes < 0) {
            const int32_t required = -n_bytes;
            try {
                output.resize(static_cast<size_t>(required));
            } catch (const std::exception &) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj("Unable to allocate native detokenization output", -1));
                return TCL_ERROR;
            }
            n_bytes = llama_detokenize(state->vocab,
                tokens.data(),
                n_tokens,
                output.data(),
                required,
                remove_special,
                unparse_special);
            if (n_bytes < 0 || n_bytes > required) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj("Native detokenization failed after buffer resize", -1));
                return TCL_ERROR;
            }
        }
        if (static_cast<size_t>(n_bytes) > output.size()) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("Native detokenization returned an invalid byte count", -1));
            return TCL_ERROR;
        }
        Tcl_SetObjResult(interp,
            Tcl_NewByteArrayObj(reinterpret_cast<const unsigned char *>(output.data()), n_bytes));
        return TCL_OK;
    }

    // --- P3. Render legacy token pieces and copy the length-delimited string
    if (seen_remove || seen_unparse) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("-remove_special and -unparse_special require -native", -1));
        return TCL_ERROR;
    }

    std::string result;
    std::vector<char> long_piece;
    for (int i = 0; i < n_tokens; ++i) {
        int token_id;
        if (GetExactIntFromObj(interp, token_elems[i], &token_id) != TCL_OK) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token ID", -1));
            return TCL_ERROR;
        }
        const int vocabulary = llama_vocab_n_tokens(state->vocab);
        if (token_id < 0 || token_id >= vocabulary) {
            Tcl_SetObjResult(interp,
                Tcl_ObjPrintf("token ID must be between 0 and %d", vocabulary - 1));
            return TCL_ERROR;
        }

        char piece[256];
        const char *bytes = piece;
        size_t capacity = sizeof(piece);
        int length = llama_token_to_piece(state->vocab, token_id, piece, sizeof(piece), 0, false);
        if (length < 0 && length != INT32_MIN) {
            const int required = -length;
            capacity = (size_t)required;
            long_piece.resize(capacity);
            bytes = long_piece.data();
            length = llama_token_to_piece(state->vocab, token_id, long_piece.data(), required, 0, false);
            if (length != required)
                length = -1;
        }
        if (length < 0 || (size_t)length > capacity ||
            (size_t)length > (size_t)std::numeric_limits<int>::max() - result.size()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Token piece conversion or size check failed", -1));
            return TCL_ERROR;
        }
        result.append(bytes, (size_t)length);
    }

    Tcl_SetObjResult(interp, Tcl_NewStringObj(result.data(), (int)result.size()));
    return TCL_OK;
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Detokenization failed: %s", error.what()));
    return TCL_ERROR;
}

/* VocabTypeName: see the contract at its definition below. */
static const char *VocabTypeName(enum llama_vocab_type type);

/**
 * @brief Inspect vocabulary through llama::vocab handle info|token|special|suppress.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Three words, or four for token with an ID.
 * @param[in,out] objv Borrowed command words that may gain parsed Tcl representations.
 * @retval TCL_OK The result is a dictionary or a list, depending on the subcommand.
 * @retval TCL_ERROR Invalid handle, subcommand, arity, or token ID.
 * Reads an idle generation or embedding handle without advancing its position.
 * info returns n_vocab and type. token takes a converted ID in the vocabulary
 * range and returns id, score, the native attribute bit mask, EOG and control
 * booleans, and text when the native pointer is present. Text is copied as a
 * terminated vocabulary string, distinct from the rendered token piece.
 * special returns raw native IDs for BOS, EOS, EOT, SEP, newline, padding, mask,
 * and fill-in-the-middle roles. Unavailable IDs retain the native sentinel.
 * suppress copies the native suppression list in its reported order. Missing
 * storage or a nonpositive count yields an empty list. Returned Tcl objects
 * retain no vocabulary pointers.
 *
 * @par Tcl error codes
 * The initial and recognized-subcommand word-count checks use Tcl_WrongNumArgs and {TCL
 * WRONGARGS}. An unknown subcommand has a binding diagnostic.
 * The token operation propagates Tcl integer conversion errors before checking the vocabulary
 * range. A conversion failure retains the error code supplied by Tcl, if set. Tcl error codes on
 * these paths include {TCL VALUE INTEGER} for a noninteger passed to Tcl_GetIntFromObj.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Dispatch the query and copy individual token metadata when requested.
 * - P2. Report vocabulary size and type for info.
 * - P3. Read native sentinel-bearing IDs and the suppression list.
 *
 * @par Local vocabulary table
 * Special pairs a static Tcl result key with a native getter. Each getter
 * borrows the live vocabulary for one call and returns a token ID or the
 * native sentinel. The Tcl result copies the key and stores the integer.
 */
static int Llama_Vocab_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle info|token id|special|suppress");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state)
        return TCL_ERROR;
    // --- P1. Dispatch the query and copy individual token metadata when requested
    const char *operation = Tcl_GetString(objv[2]);
    const llama_vocab *vocab = state->vocab;
    if (!strcmp(operation, "token")) {
        if (objc != 4) {
            Tcl_WrongNumArgs(interp, 3, objv, "tokenId");
            return TCL_ERROR;
        }
        int id;
        if (GetExactIntFromObj(interp, objv[3], &id) != TCL_OK)
            return TCL_ERROR;
        if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
            Tcl_SetObjResult(interp,
                Tcl_ObjPrintf(
                    "token ID must be between 0 and %d", llama_vocab_n_tokens(vocab) - 1));
            return TCL_ERROR;
        }
        const char *text = llama_vocab_get_text(vocab, (llama_token)id);
        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("id", -1), Tcl_NewIntObj(id));
        if (text)
            Tcl_DictObjPut(
                interp, result, Tcl_NewStringObj("text", -1), Tcl_NewStringObj(text, -1));
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("score", -1),
            Tcl_NewDoubleObj(llama_vocab_get_score(vocab, id)));
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("attr", -1),
            Tcl_NewIntObj((int)llama_vocab_get_attr(vocab, id)));
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("eog", -1),
            Tcl_NewBooleanObj(llama_vocab_is_eog(vocab, id)));
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("control", -1),
            Tcl_NewBooleanObj(llama_vocab_is_control(vocab, id)));
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    }
    // --- P2. Report vocabulary size and type for info
    if (!strcmp(operation, "info")) {
        if (objc != 3) {
            Tcl_WrongNumArgs(interp, 3, objv, "");
            return TCL_ERROR;
        }
        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("n_vocab", -1),
            Tcl_NewIntObj(llama_vocab_n_tokens(vocab)));
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("type", -1),
            Tcl_NewStringObj(VocabTypeName(llama_vocab_type(vocab)), -1));
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    }
    // --- P3. Read native sentinel-bearing IDs and the suppression list
    if (!strcmp(operation,"special")) {
        if(objc!=3){Tcl_WrongNumArgs(interp,3,objv,"");return TCL_ERROR;}
        /** @brief Describe one special token field in the Tcl result. */
        struct Special {
            const char *name; ///< NUL-terminated result key with static storage.
            /// Borrow the live vocabulary and return the raw token ID or sentinel.
            llama_token (*get)(const llama_vocab *);
        };
        const Special specials[]={
            {"bos",llama_vocab_bos},{"eos",llama_vocab_eos},{"eot",llama_vocab_eot},
            {"sep",llama_vocab_sep},{"nl",llama_vocab_nl},{"pad",llama_vocab_pad},{"mask",llama_vocab_mask},
            {"fim_pre",llama_vocab_fim_pre},{"fim_suf",llama_vocab_fim_suf},{"fim_mid",llama_vocab_fim_mid},
            {"fim_pad",llama_vocab_fim_pad},{"fim_rep",llama_vocab_fim_rep},{"fim_sep",llama_vocab_fim_sep}
        };
        Tcl_Obj *result=Tcl_NewDictObj();
        for(size_t i=0;i<sizeof(specials)/sizeof(specials[0]);++i){
            llama_token id=specials[i].get(vocab);
            Tcl_DictObjPut(interp,result,Tcl_NewStringObj(specials[i].name,-1),Tcl_NewIntObj(id));
        }
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    }
    if (!strcmp(operation, "suppress")) {
        if (objc != 3) {
            Tcl_WrongNumArgs(interp, 3, objv, "");
            return TCL_ERROR;
        }
        int32_t count = 0;
        const llama_token *ids = llama_vocab_get_suppress_tokens(vocab, &count);
        Tcl_Obj *result = Tcl_NewListObj(0, NULL);
        if (ids && count > 0)
            for (int32_t i = 0; i < count; ++i)
                Tcl_ListObjAppendElement(interp, result, Tcl_NewIntObj(ids[i]));
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("expected info, token, special or suppress", -1));
    return TCL_ERROR;
}


// ---------- Package and native engine introspection ----------

/**
 * @brief Return Tcl-Llama package information through llama::version.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Exactly one command word.
 * @param[in] objv Unused argument vector.
 * @retval TCL_OK The dictionary contains version, edition, and compiled.
 * @retval TCL_ERROR Extra arguments were supplied.
 * version comes from the generated package configuration. The edition is
 * Universal Edition. compiled combines the compiler date and time macros
 * and describes the build. No model or native engine query is required.
 */
static int Llama_Version_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 1) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::version", -1));
        return TCL_ERROR;
    }

    Tcl_Obj *dict = Tcl_NewDictObj();

    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("version", -1),
        Tcl_NewStringObj(TCLLLAMA_PACKAGE_VERSION, -1));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("edition", -1),
        Tcl_NewStringObj("Universal Edition", -1));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("compiled", -1),
        Tcl_NewStringObj(__DATE__ " " __TIME__, -1));

    Tcl_SetObjResult(interp, dict);
    return TCL_OK;
}

/**
 * @brief Report the pinned native engine through llama::engine_info.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Exactly one command word.
 * @param[in] objv Unused argument vector.
 * @retval TCL_OK The result is a dictionary with version, system_info and two engine-wide limits.
 * @retval TCL_ERROR Extra arguments, an unavailable system text copy, or an unrepresentable limit.
 * max_parallel_sequences and max_tensor_buft_overrides are native counts,
 * independent of the settings of any loaded context. The version and system
 * feature strings are copied into Tcl, substituting an empty string for a
 * null pointer. The binding serializes both the native system-info query and
 * its copy, then builds the Tcl result from the local string. No model handle
 * is required. The lock coordinates callers of this binding image.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_EngineInfo_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    (void)cd;
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }

    const char *version = llama_version();
    std::string system_info;
    {
        static std::mutex system_info_mutex;
        const std::lock_guard<std::mutex> lock(system_info_mutex);
        const char *native_info = llama_print_system_info();
        if (native_info)
            system_info = native_info;
    }
    const size_t max_sequences = llama_max_parallel_sequences();
    const size_t max_buft_overrides = llama_max_tensor_buft_overrides();
    const size_t tcl_wide_max = (size_t)std::numeric_limits<Tcl_WideInt>::max();
    if (max_sequences > tcl_wide_max || max_buft_overrides > tcl_wide_max) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("native engine limits exceed Tcl wide-integer range", -1));
        return TCL_ERROR;
    }

    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_DictObjPut(interp,
        result,
        Tcl_NewStringObj("version", -1),
        Tcl_NewStringObj(version ? version : "", -1));
    Tcl_DictObjPut(interp,
        result,
        Tcl_NewStringObj("system_info", -1),
        Tcl_NewStringObj(system_info.c_str(), -1));
    Tcl_DictObjPut(interp,
        result,
        Tcl_NewStringObj("max_parallel_sequences", -1),
        Tcl_NewWideIntObj((Tcl_WideInt)max_sequences));
    Tcl_DictObjPut(interp,
        result,
        Tcl_NewStringObj("max_tensor_buft_overrides", -1),
        Tcl_NewWideIntObj((Tcl_WideInt)max_buft_overrides));
    Tcl_SetObjResult(interp, result);
    return TCL_OK;
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Could not read engine info: %s", error.what()));
    return TCL_ERROR;
}


// ---------- Chat template queries ----------

/**
 * @brief List built-in engine template names through llama::chat_templates.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Exactly one command word.
 * @param[in] objv Unused argument vector.
 * @retval TCL_OK A Tcl list in native catalog order, possibly empty.
 * @retval TCL_ERROR Invalid arity, failed or inconsistent native count, null name, or caught standard exception.
 * The temporary vector holds borrowed pointers. Each name is copied into a
 * Tcl string. This queries the engine-wide catalog independently of the model.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Query the catalog size.
 * - P2. Read the borrowed names and check the size again.
 * - P3. Validate names and copy them into the result list.
 */
static int Llama_ChatTemplates_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }

    // --- P1. Query the catalog size
    const int32_t count = llama_chat_builtin_templates(NULL, 0);
    if (count < 0) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("could not query native chat template count", -1));
        return TCL_ERROR;
    }
    try {
        std::vector<const char *> templates((size_t)count, NULL);
        // --- P2. Read the borrowed names and check the size again
        const int32_t actual =
            count == 0 ? 0 : llama_chat_builtin_templates(templates.data(), templates.size());
        if (actual != count) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("native chat template count changed during query", -1));
            return TCL_ERROR;
        }

        // --- P3. Validate names and copy them into the result list
        Tcl_Obj *result = Tcl_NewListObj(0, NULL);
        for (int32_t i = 0; i < count; ++i) {
            if (!templates[(size_t)i]) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("native chat template list contains a null name", -1));
                return TCL_ERROR;
            }
            Tcl_ListObjAppendElement(interp, result, Tcl_NewStringObj(templates[(size_t)i], -1));
        }
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
        return TCL_ERROR;
    }
}

/**
 * @brief Query llama::model_template model_handle ?template_name?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Two or three command words.
 * @param[in,out] objv Borrowed command words that may gain parsed Tcl representations.
 * @retval TCL_OK The selected native template string is copied into the Tcl result.
 * @retval TCL_ERROR Invalid arity, invalid or busy model handle, invalid name, or a missing
 *     native template.
 *
 * The handle is a model command. With no name the engine supplies its default,
 * which can be an upstream-provided template. Named lookup uses the given name
 * literally. An empty name, a zero byte, or Tcl 8.6's modified UTF-8 encoding of
 * U+0000 (C0 80) is rejected. The returned pointer is borrowed and copied as a
 * terminated string before returning. The command retrieves text and changes
 * no context or template selection.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Validate the optional lookup name in Tcl string bytes.
 * - P2. Query the native model and copy the result.
 */
static int Llama_ModelTemplate_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2 && objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "model_handle ?template_name?");
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner)
        return TCL_ERROR;

    // --- P1. Validate the optional lookup name in Tcl string bytes
    const char *name = NULL;
    bool named = objc == 3;
    if (named) {
        int length = 0;
        name = Tcl_GetStringFromObj(objv[2], &length);
        if (length == 0) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("template name must not be empty", -1));
            return TCL_ERROR;
        }
        bool contains_nul = memchr(name, '\0', (size_t)length) != NULL;
        for (int i = 0; !contains_nul && i + 1 < length; ++i) {
            contains_nul = (unsigned char)name[i] == 0xC0 && (unsigned char)name[i + 1] == 0x80;
        }
        if (contains_nul) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("template name must not contain NUL bytes", -1));
            return TCL_ERROR;
        }
    }

    // --- P2. Query the native model and copy the result
    const char *value = llama_model_chat_template(owner->model, name);
    if (!value) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(named ? "named chat template is not available in model"
                                   : "model has no default chat template",
                -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj(value, -1));
    return TCL_OK;
}


// ---------- Model and context information ----------

/**
 * @brief Add an optional model metadata string using its native length.
 * @param[in,out] interp Interpreter used for the dictionary update.
 * @param[in,out] dict Writable, unshared Tcl dictionary.
 * @param[in] model Borrowed live model with stable scalar metadata during the call.
 * @param[in] field NUL-terminated Tcl key for the result.
 * @param[in] metadata_key NUL-terminated native GGUF key.
 * Negative results omit the field. The first read has room for 255 bytes plus
 * the terminator. Lengths of 256 or more trigger a second read with one extra
 * byte for the terminator. Tcl copies the reported bytes into its own string.
 * The native string accessor describes the C string representation of the
 * metadata and cannot report bytes after an embedded zero.
 * @throws std::exception If allocating the larger buffer fails.
 */
static void PutModelMeta(Tcl_Interp *interp,
    Tcl_Obj *dict,
    const struct llama_model *model,
    const char *field,
    const char *metadata_key) {
    char small[256];
    int32_t length = llama_model_meta_val_str(model, metadata_key, small, sizeof(small));
    if (length < 0)
        return;
    Tcl_Obj *value;
    if ((size_t)length < sizeof(small)) {
        value = Tcl_NewStringObj(small, length);
    } else {
        std::vector<char> buffer((size_t)length + 1);
        int32_t actual =
            llama_model_meta_val_str(model, metadata_key, buffer.data(), buffer.size());
        if (actual < 0)
            return;
        value = Tcl_NewStringObj(buffer.data(), actual);
    }
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj(field, -1), value);
}

/**
 * @brief Map a native vocabulary enum to the binding's lowercase name.
 * @param[in] type Vocabulary enum reported by the pinned engine.
 * @return Borrowed static name, or null for an unrecognized enum value.
 * The model dictionary omits vocab_type when there is no mapping. The
 * standalone vocabulary info path passes the result to the Tcl string constructor.
 */
static const char *VocabTypeName(enum llama_vocab_type type) {
    switch (type) {
    case LLAMA_VOCAB_TYPE_NONE:
        return "none";
    case LLAMA_VOCAB_TYPE_SPM:
        return "spm";
    case LLAMA_VOCAB_TYPE_BPE:
        return "bpe";
    case LLAMA_VOCAB_TYPE_WPM:
        return "wpm";
    case LLAMA_VOCAB_TYPE_UGM:
        return "ugm";
    case LLAMA_VOCAB_TYPE_RWKV:
        return "rwkv";
    case LLAMA_VOCAB_TYPE_PLAMO2:
        return "plamo2";
    case LLAMA_VOCAB_TYPE_TEST:
        return "test";
    case LLAMA_VOCAB_TYPE_PLAMO3:
        return "plamo3";
    }
    return NULL;
}

/**
 * @def REQUEST_INT(field)
 * @brief Copy a requested integer field as a Tcl wide integer.
 * @param[in] field Integer or enum member of the saved context parameters.
 * @return Tcl_DictObjPut status. The caller discards it.
 * Uses cp, requested and interp in Llama_Info_Cmd. The spelling of field
 * becomes the key in the writable requested dictionary.
 */

/**
 * @def REQUEST_FLOAT(field)
 * @brief Copy a requested floating-point field as a Tcl double.
 * @param[in] field Floating-point member of the saved context parameters.
 * @return Tcl_DictObjPut status. The caller discards it.
 * Uses cp, requested and interp in Llama_Info_Cmd. The spelling of field
 * becomes the key in the writable requested dictionary.
 */

/**
 * @def REQUEST_BOOL(field)
 * @brief Copy a requested flag as a Tcl Boolean.
 * @param[in] field Boolean member of the saved context parameters.
 * @return Tcl_DictObjPut status. The caller discards it.
 * Uses cp, requested and interp in Llama_Info_Cmd. The spelling of field
 * becomes the key in the writable requested dictionary.
 */

/**
 * @def EFFECTIVE_INT(key, value)
 * @brief Copy an effective native getter value as a Tcl wide integer.
 * @param[in] key Borrowed NUL-terminated string copied into a Tcl key.
 * @param[in] value Native integer value representable as a Tcl_WideInt.
 * @return Tcl_DictObjPut status. The caller discards it.
 * Evaluates value once and writes to effective using interp in Llama_Info_Cmd.
 */

/**
 * @brief Copy the loaded model and vocabulary fields shared by both info views.
 * @param[in,out] interp Owning interpreter used for dictionary updates.
 * @param[in,out] dict Writable result dictionary receiving the model fields.
 * @param[in] owner Live loaded-model owner, borrowed for the duration of the copy.
 * @throws std::exception If copying optional metadata fails to allocate memory.
 * Model size counts logical tensor bytes reported by llama.cpp. Load time is
 * measured once on this owner and is shared by all of its contexts.
 */
static void put_model_info(Tcl_Interp *interp, Tcl_Obj *dict, const LlamaModelOwner &owner) {
    const llama_model *model = owner.model;
    const llama_vocab *vocab = llama_model_get_vocab(model);
    char model_desc[256];
    llama_model_desc(model, model_desc, sizeof(model_desc));
    Tcl_DictObjPut(
        interp, dict, Tcl_NewStringObj("model_desc", -1), Tcl_NewStringObj(model_desc, -1));

    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("n_vocab", -1),
        Tcl_NewIntObj(llama_vocab_n_tokens(vocab)));

    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("model_size", -1),
        Tcl_NewWideIntObj(llama_model_size(model)));

    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("model_n_params", -1),
        Tcl_NewWideIntObj(llama_model_n_params(model)));

    const ScopedTclValue model_info_value(interp, Tcl_NewDictObj());
    Tcl_Obj *model_info = model_info_value.obj;
    PutModelMeta(interp, model_info, model, "architecture", "general.architecture");
    PutModelMeta(interp, model_info, model, "name", "general.name");
    PutModelMeta(interp, model_info, model, "description", "general.description");
    PutModelMeta(interp, model_info, model, "basename", "general.basename");
    PutModelMeta(interp, model_info, model, "finetune", "general.finetune");
    PutModelMeta(interp, model_info, model, "size_label", "general.size_label");
    PutModelMeta(interp, model_info, model, "tokenizer_model", "tokenizer.ggml.model");
    PutModelMeta(interp, model_info, model, "tokenizer_pre", "tokenizer.ggml.pre");
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("file_type", -1),
        Tcl_NewStringObj(llama_ftype_name(llama_model_ftype(model)), -1));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_ctx_train", -1),
        Tcl_NewIntObj(llama_model_n_ctx_train(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_embd", -1),
        Tcl_NewIntObj(llama_model_n_embd(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_embd_inp", -1),
        Tcl_NewIntObj(llama_model_n_embd_inp(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_embd_out", -1),
        Tcl_NewIntObj(llama_model_n_embd_out(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_layer", -1),
        Tcl_NewIntObj(llama_model_n_layer(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_head", -1),
        Tcl_NewIntObj(llama_model_n_head(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_head_kv", -1),
        Tcl_NewIntObj(llama_model_n_head_kv(model)));
    const char *vocab_type = VocabTypeName(llama_vocab_type(vocab));
    if (vocab_type) {
        Tcl_DictObjPut(interp,
            model_info,
            Tcl_NewStringObj("vocab_type", -1),
            Tcl_NewStringObj(vocab_type, -1));
    }
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("has_encoder", -1),
        Tcl_NewBooleanObj(llama_model_has_encoder(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("has_decoder", -1),
        Tcl_NewBooleanObj(llama_model_has_decoder(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("is_recurrent", -1),
        Tcl_NewBooleanObj(llama_model_is_recurrent(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("is_hybrid", -1),
        Tcl_NewBooleanObj(llama_model_is_hybrid(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("is_diffusion", -1),
        Tcl_NewBooleanObj(llama_model_is_diffusion(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_layer_nextn", -1),
        Tcl_NewIntObj(llama_model_n_layer_nextn(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("n_swa", -1),
        Tcl_NewIntObj(llama_model_n_swa(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("rope_type", -1),
        Tcl_NewIntObj(llama_model_rope_type(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("rope_freq_scale_train", -1),
        Tcl_NewDoubleObj(llama_model_rope_freq_scale_train(model)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("decoder_start_token", -1),
        Tcl_NewIntObj(llama_model_decoder_start_token(model)));
    const char *chat_template = llama_model_chat_template(model, NULL);
    if (chat_template)
        Tcl_DictObjPut(interp,
            model_info,
            Tcl_NewStringObj("chat_template", -1),
            Tcl_NewStringObj(chat_template, -1));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("token_bos", -1),
        Tcl_NewIntObj(llama_vocab_bos(vocab)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("token_eos", -1),
        Tcl_NewIntObj(llama_vocab_eos(vocab)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("token_eot", -1),
        Tcl_NewIntObj(llama_vocab_eot(vocab)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("tokenizer_add_bos", -1),
        Tcl_NewBooleanObj(llama_vocab_get_add_bos(vocab)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("tokenizer_add_eos", -1),
        Tcl_NewBooleanObj(llama_vocab_get_add_eos(vocab)));
    Tcl_DictObjPut(interp,
        model_info,
        Tcl_NewStringObj("tokenizer_add_sep", -1),
        Tcl_NewBooleanObj(llama_vocab_get_add_sep(vocab)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("load_us", -1),
        Tcl_NewWideIntObj(owner.load_us));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("model", -1), model_info);
}

/**
 * @brief Report model, context, sampling and telemetry through llama::info handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command and model or context handle.
 * @retval TCL_OK The result is a Tcl dictionary of copied values and nested dictionaries.
 * @retval TCL_ERROR Invalid arity, invalid or busy handle, or metadata allocation failure.
 * A model handle reports the same model fields without creating a context.
 * Both generation and embedding contexts are accepted. This is a read-only
 * query, including in native-only mode. It reports counts of tokens, threads,
 * model parameters, and bytes of model tensors along with effective native
 * context and batch sizes. Sequence mode is single, prefill_only, or independent.
 *
 * @par Positions and configuration
 * n_past and n_ctx_used are the binding position, or sequence-zero native
 * maximum plus one in native-only mode (zero for absent or empty memory).
 * These are positions rather than a count of occupied cells. n_ctx_available
 * subtracts this number from the binding's requested n_ctx. The top-level
 * n_ctx instead comes from the engine. context.requested records the
 * parameters sent at creation, including binding defaults. context.effective
 * contains only values reported by the native getters used here.
 *
 * @par Metadata and telemetry
 * Model strings such as architecture and tokenizer model are optional.
 * model_desc is read with a fixed 256-byte buffer. Native token IDs and
 * architecture fields retain their sentinel values. The sampling dictionary
 * reports selected configured controls, with suppress for infinite bias.
 * Telemetry reports prompt preparation in microseconds, prefill and generation
 * in milliseconds, and evaluated and generated token counts from the last
 * successful generate or chat. Rates are tokens per second, or zero for a
 * nonpositive duration. Explicit telemetry resets clear these fields.
 *
 * @par Processing flow
 * - P1. Dispatch model-only queries or report context mode and sizes.
 * - P2. Report model dimensions, metadata, and vocabulary attributes.
 * - P3. Record requested parameters and available effective getters.
 * - P4. Copy configured sampling values.
 * - P5. Compute telemetry and publish the result dictionary.
 */
static int Llama_Info_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    if (objc != 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::info handle", -1));
        return TCL_ERROR;
    }

    // --- P1. Dispatch model-only queries or report context mode and sizes
    Tcl_Command command = Tcl_GetCommandFromObj(interp, objv[1]);
    Tcl_CmdInfo command_info;
    if (command && Tcl_GetCommandInfoFromToken(command, &command_info) &&
        command_info.objProc == LlamaModelHandleCmd) {
        const auto *owner = GetLlamaModelOwner(interp, objv[1]);
        if (!owner) {
            return TCL_ERROR;
        }
        const ScopedTclValue result(interp, Tcl_NewDictObj());
        put_model_info(interp, result.obj, *owner);
        Tcl_SetObjResult(interp, result.obj);
        return TCL_OK;
    }

    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state)
        return TCL_ERROR;

    const ScopedTclValue result(interp, Tcl_NewDictObj());
    Tcl_Obj *dict = result.obj;

    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("n_seq_max", -1),
        Tcl_NewIntObj(llama_n_seq_max(state->ctx)));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("n_ctx_seq", -1),
        Tcl_NewIntObj(llama_n_ctx_seq(state->ctx)));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("native_state_only", -1),
        Tcl_NewBooleanObj(state->native_state_only));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("sequence_mode", -1),
        Tcl_NewStringObj(state->sequence_generation
                             ? "independent"
                             : (state->sequence_positions ? "prefill_only" : "single"),
            -1));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("context_kind", -1),
        Tcl_NewStringObj(state->embedding_context ? "embedding" : "generation", -1));
    Tcl_DictObjPut(
        interp, dict, Tcl_NewStringObj("n_ctx", -1), Tcl_NewIntObj(llama_n_ctx(state->ctx)));
    int n_past = state->n_past;
    if (state->native_state_only) {
        llama_memory_t memory = llama_get_memory(state->ctx);
        llama_pos max_position = memory ? llama_memory_seq_pos_max(memory, 0) : -1;
        n_past = max_position < 0 ? 0 : (int)max_position + 1;
    }
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_past", -1), Tcl_NewIntObj(n_past));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_ctx_used", -1), Tcl_NewIntObj(n_past));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("n_ctx_available", -1),
        Tcl_NewIntObj(state->n_ctx - n_past));
    Tcl_DictObjPut(
        interp, dict, Tcl_NewStringObj("n_batch", -1), Tcl_NewIntObj(llama_n_batch(state->ctx)));
    Tcl_DictObjPut(
        interp, dict, Tcl_NewStringObj("n_ubatch", -1), Tcl_NewIntObj(llama_n_ubatch(state->ctx)));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("n_threads", -1),
        Tcl_NewIntObj(llama_n_threads(state->ctx)));
    Tcl_DictObjPut(interp,
        dict,
        Tcl_NewStringObj("n_threads_batch", -1),
        Tcl_NewIntObj(llama_n_threads_batch(state->ctx)));

    // --- P2. Report model dimensions, metadata, and vocabulary attributes
    put_model_info(interp, dict, *state->model_owner);

    // --- P3. Record requested parameters and available effective getters
    Tcl_Obj *configuration = Tcl_NewDictObj(), *requested = Tcl_NewDictObj(),
            *effective = Tcl_NewDictObj();
    const llama_context_params &cp = state->context_params;
    /* REQUEST_INT inserts cp.field as a Tcl wide integer in requested.
     * The field name supplies the key. Uses interp and leaves the put status unchecked.
     */
#define REQUEST_INT(field)                                                                         \
    Tcl_DictObjPut(interp, requested, Tcl_NewStringObj(#field, -1), Tcl_NewWideIntObj(cp.field))
    /* REQUEST_FLOAT inserts cp.field as a Tcl double in requested.
     * The field name supplies the key. Uses interp and leaves the put status unchecked.
     */
#define REQUEST_FLOAT(field)                                                                       \
    Tcl_DictObjPut(interp, requested, Tcl_NewStringObj(#field, -1), Tcl_NewDoubleObj(cp.field))
    /* REQUEST_BOOL inserts cp.field as a Tcl Boolean in requested.
     * The field name supplies the key. Uses interp and leaves the put status unchecked.
     */
#define REQUEST_BOOL(field)                                                                        \
    Tcl_DictObjPut(interp, requested, Tcl_NewStringObj(#field, -1), Tcl_NewBooleanObj(cp.field))
    REQUEST_INT(n_ctx);
    REQUEST_INT(n_batch);
    REQUEST_INT(n_ubatch);
    REQUEST_INT(n_seq_max);
    REQUEST_INT(n_threads);
    REQUEST_INT(n_threads_batch);
    REQUEST_INT(n_outputs_max);
    REQUEST_INT(n_outputs_max_per_seq);
    REQUEST_INT(rope_scaling_type);
    REQUEST_INT(pooling_type);
    REQUEST_INT(attention_type);
    REQUEST_INT(flash_attn_type);
    REQUEST_FLOAT(rope_freq_base);
    REQUEST_FLOAT(rope_freq_scale);
    REQUEST_FLOAT(yarn_ext_factor);
    REQUEST_FLOAT(yarn_attn_factor);
    REQUEST_FLOAT(yarn_beta_fast);
    REQUEST_FLOAT(yarn_beta_slow);
    REQUEST_INT(yarn_orig_ctx);
    REQUEST_BOOL(no_perf);
    REQUEST_BOOL(offload_kqv);
    REQUEST_BOOL(op_offload);
    REQUEST_BOOL(swa_full);
    REQUEST_BOOL(kv_unified);
#undef REQUEST_INT
#undef REQUEST_FLOAT
#undef REQUEST_BOOL
    Tcl_DictObjPut(interp,
        requested,
        Tcl_NewStringObj("type_k", -1),
        Tcl_NewStringObj(ggml_type_name(cp.type_k), -1));
    Tcl_DictObjPut(interp,
        requested,
        Tcl_NewStringObj("type_v", -1),
        Tcl_NewStringObj(ggml_type_name(cp.type_v), -1));
    /* EFFECTIVE_INT copies key and inserts one Tcl wide integer built from value.
     * Uses the local effective dictionary and interp. The put status is unchecked.
     */
#define EFFECTIVE_INT(key, value)                                                                  \
    Tcl_DictObjPut(interp, effective, Tcl_NewStringObj(key, -1), Tcl_NewWideIntObj(value))
    EFFECTIVE_INT("n_ctx", llama_n_ctx(state->ctx));
    EFFECTIVE_INT("n_batch", llama_n_batch(state->ctx));
    EFFECTIVE_INT("n_ubatch", llama_n_ubatch(state->ctx));
    EFFECTIVE_INT("n_seq_max", llama_n_seq_max(state->ctx));
    EFFECTIVE_INT("n_ctx_seq", llama_n_ctx_seq(state->ctx));
    EFFECTIVE_INT("pooling_type", llama_pooling_type(state->ctx));
    EFFECTIVE_INT("n_threads", llama_n_threads(state->ctx));
    EFFECTIVE_INT("n_threads_batch", llama_n_threads_batch(state->ctx));
#undef EFFECTIVE_INT
    Tcl_DictObjPut(interp,
        effective,
        Tcl_NewStringObj("causal_attn", -1),
        Tcl_NewBooleanObj(llama_get_causal_attn(state->ctx)));
    Tcl_DictObjPut(interp, configuration, Tcl_NewStringObj("requested", -1), requested);
    Tcl_DictObjPut(interp, configuration, Tcl_NewStringObj("effective", -1), effective);
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("context", -1), configuration);

    // --- P4. Copy configured sampling values
    Tcl_Obj *sampling = Tcl_NewDictObj();
    Tcl_DictObjPut(
        interp, sampling, Tcl_NewStringObj("temperature", -1), Tcl_NewDoubleObj(state->temp));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("temperature_delta", -1),
        Tcl_NewDoubleObj(state->temperature_delta));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("temperature_exponent", -1),
        Tcl_NewDoubleObj(state->temperature_exponent));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("top_k", -1), Tcl_NewIntObj(state->top_k));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("top_p", -1), Tcl_NewDoubleObj(state->top_p));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("min_p", -1), Tcl_NewDoubleObj(state->min_p));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("top_n_sigma", -1),
        Tcl_NewDoubleObj(state->top_n_sigma));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("adaptive_p_target", -1),
        Tcl_NewDoubleObj(state->adaptive_p_target));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("adaptive_p_decay", -1),
        Tcl_NewDoubleObj(state->adaptive_p_decay));
    Tcl_DictObjPut(
        interp, sampling, Tcl_NewStringObj("typical_p", -1), Tcl_NewDoubleObj(state->typical_p));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("repeat_penalty", -1),
        Tcl_NewDoubleObj(state->repeat_penalty));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("dry_multiplier", -1),
        Tcl_NewDoubleObj(state->dry_multiplier));
    Tcl_DictObjPut(
        interp, sampling, Tcl_NewStringObj("dry_base", -1), Tcl_NewDoubleObj(state->dry_base));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("dry_allowed_length", -1),
        Tcl_NewIntObj(state->dry_allowed_length));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("dry_penalty_last_n", -1),
        Tcl_NewIntObj(state->dry_penalty_last_n));
    Tcl_Obj *breakers = Tcl_NewListObj(0, NULL);
    for (size_t i = 0; i < state->dry_sequence_breakers->size(); ++i) {
        const std::string &breaker = (*state->dry_sequence_breakers)[i];
        Tcl_ListObjAppendElement(
            interp, breakers, Tcl_NewStringObj(breaker.data(), (int)breaker.size()));
    }
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("dry_sequence_breakers", -1), breakers);
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("xtc_probability", -1),
        Tcl_NewDoubleObj(state->xtc_probability));
    Tcl_DictObjPut(interp,
        sampling,
        Tcl_NewStringObj("xtc_threshold", -1),
        Tcl_NewDoubleObj(state->xtc_threshold));
    Tcl_Obj *bias_info = Tcl_NewDictObj();
    for (size_t i = 0; i < state->logit_bias->size(); ++i) {
        const llama_logit_bias &entry = (*state->logit_bias)[i];
        Tcl_Obj *value = std::isinf(entry.bias) ? Tcl_NewStringObj("suppress", -1)
                                                : Tcl_NewDoubleObj(entry.bias);
        Tcl_DictObjPut(interp, bias_info, Tcl_NewIntObj(entry.token), value);
    }
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("logit_bias", -1), bias_info);

    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("sampling", -1), sampling);

    // --- P5. Compute telemetry and publish the result dictionary
    Tcl_Obj *telemetry = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("prepare_us", -1),
        Tcl_NewWideIntObj(state->prepare_us));
    Tcl_DictObjPut(
        interp, telemetry, Tcl_NewStringObj("t_eval_ms", -1), Tcl_NewDoubleObj(state->t_eval_ms));
    Tcl_DictObjPut(
        interp, telemetry, Tcl_NewStringObj("t_gen_ms", -1), Tcl_NewDoubleObj(state->t_gen_ms));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("n_eval", -1), Tcl_NewIntObj(state->n_eval));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("n_gen", -1), Tcl_NewIntObj(state->n_gen));

    double eval_tps =
        (state->t_eval_ms > 0.0) ? (state->n_eval / (state->t_eval_ms / 1000.0)) : 0.0;
    double gen_tps = (state->t_gen_ms > 0.0) ? (state->n_gen / (state->t_gen_ms / 1000.0)) : 0.0;

    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("eval_tps", -1), Tcl_NewDoubleObj(eval_tps));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("gen_tps", -1), Tcl_NewDoubleObj(gen_tps));

    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("telemetry", -1), telemetry);

    Tcl_SetObjResult(interp, dict);
    return TCL_OK;
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
    return TCL_ERROR;
}


// ---------- Diagnostics and memory management ----------

/**
 * @brief Query or change diagnostics through llama::verbose handle ?boolean?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Two or three command words.
 * @param[in,out] objv Borrowed handle and optional Tcl Boolean argument.
 * @retval TCL_OK The resulting per-context diagnostic flag as an integer, zero or one.
 * @retval TCL_ERROR Invalid arity, generation handle, or Boolean value.
 * Without a value the command is read-only. With a valid value it updates
 * the flag used for binding diagnostics. The engine-wide log callback or
 * level is outside this setting. Embedding handles are rejected.
 *
 * @par Tcl error codes
 * The initial word-count rejection sets a usage message directly.
 * Tcl converts the optional Boolean before changing the flag. A conversion failure retains the
 * error code supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE NUMBER}
 * for some scalar conversion failures.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_Verbose_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc < 2 || objc > 3) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::verbose handle ?0|1?", -1));
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;

    if (objc == 3) {
        int verbose;
        if (Tcl_GetBooleanFromObj(interp, objv[2], &verbose) != TCL_OK) {
            return TCL_ERROR;
        }
        state->verbose = verbose;
    }

    Tcl_SetObjResult(interp, Tcl_NewIntObj(state->verbose));
    return TCL_OK;
}

/**
 * @brief Read the next main token position through llama::get_context handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command and context handle.
 * @retval TCL_OK An integer token position.
 * @retval TCL_ERROR Invalid arity or invalid, busy, or embedding context handle.
 * The normal value is the binding's n_past. In native-only mode the value is
 * sequence-zero maximum plus one, or zero when native memory or positions are
 * absent. This reports a boundary and does not certify continuity.
 */
static int Llama_GetContext_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::get_context handle", -1));
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;

    int position = state->n_past;
    if (state->native_state_only) {
        llama_memory_t memory = llama_get_memory(state->ctx);
        llama_pos max_position = memory ? llama_memory_seq_pos_max(memory, 0) : -1;
        position = max_position < 0 ? 0 : (int)max_position + 1;
    }
    Tcl_SetObjResult(interp, Tcl_NewIntObj(position));
    return TCL_OK;
}

/**
 * @brief Inspect sequence-zero memory through llama::memory_info handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command and context handle.
 * @retval TCL_OK The result contains sequence, pos_min, pos_max, n_past, and can_shift.
 * @retval TCL_ERROR Invalid arity or handle, or the context exposes no native inference memory.
 * Requires an idle generation context. This read-only query borrows native
 * memory and reports sequence zero even when a multi-sequence table exists.
 * Positions are in tokens. Empty memory bounds use the native -1 sentinel.
 * n_past uses the binding position, or the native maximum plus one in
 * native-only mode, bounded below by zero. can_shift reports a native
 * capability for the memory type.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_MemoryInfo_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    llama_memory_t mem = llama_get_memory(state->ctx);
    if (!mem) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Model has no inference memory", -1));
        return TCL_ERROR;
    }
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("sequence", -1), Tcl_NewIntObj(0));
    Tcl_DictObjPut(interp,
        result,
        Tcl_NewStringObj("pos_min", -1),
        Tcl_NewIntObj(llama_memory_seq_pos_min(mem, 0)));
    Tcl_DictObjPut(interp,
        result,
        Tcl_NewStringObj("pos_max", -1),
        Tcl_NewIntObj(llama_memory_seq_pos_max(mem, 0)));
    int n_past = state->n_past;
    if (state->native_state_only) {
        llama_pos max_position = llama_memory_seq_pos_max(mem, 0);
        n_past = max_position < 0 ? 0 : (int)max_position + 1;
    }
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("n_past", -1), Tcl_NewIntObj(n_past));
    Tcl_DictObjPut(interp,
        result,
        Tcl_NewStringObj("can_shift", -1),
        Tcl_NewBooleanObj(llama_memory_can_shift(mem)));
    Tcl_SetObjResult(interp, result);
    return TCL_OK;
}

/**
 * @brief Remove a suffix through llama::memory_truncate handle position.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Exactly three command words.
 * @param[in,out] objv Borrowed handle and first token position to remove.
 * @retval TCL_OK The result is the new main token position.
 * @retval TCL_ERROR Invalid arity, handle, input or mode, unavailable native memory, or a
 *     checked serialization, allocation, copy, or native removal failure.
 *
 * Requires synchronized single-sequence generation with no pending KV update.
 * The converted position is inclusive from zero through n_past. Equality
 * returns immediately without resetting history or requiring native memory.
 * Partial truncation requires a proven zero-based native prefix of length
 * n_past and verifies the retained prefix after removal. Position zero
 * requires only that the replacement sequence be empty. Native memory
 * removal is used without a can_shift gate.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the position before the range check. A conversion failure retains the error code
 * supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE INTEGER} for a
 * noninteger passed to Tcl_GetIntFromObj.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Ownership and effects
 * The binding serializes the active context into scoped storage and restores
 * it into a scoped configured context with the same native capacity.
 * Removal applies to sequence zero from position to the end. Explicit
 * failures before installation preserve active inference. Success transfers
 * the replacement into the handle, frees the previous context, resets the
 * sampler history and telemetry, and preserves persistent options and snapshots.
 *
 * @par Processing flow
 * - P1. Validate the range and handle the unchanged position.
 * - P2. Prove the active prefix before retaining any part of it.
 * - P3. Remove the suffix from a temporary context and verify the result.
 * - P4. Install the shortened context and reset reporting and sampler history.
 */
static int Llama_MemoryTruncate_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle position");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (RequireSingleSequence(interp, state) != TCL_OK)
        return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK)
        return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("pending native memory update; prefill before truncation", -1));
        return TCL_ERROR;
    }
    // --- P1. Validate the range and handle the unchanged position
    int position;
    if (GetExactIntFromObj(interp, objv[2], &position) != TCL_OK)
        return TCL_ERROR;
    if (position < 0 || position > state->n_past) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("position must be between 0 and n_past", -1));
        return TCL_ERROR;
    }
    if (position == state->n_past) {
        Tcl_SetObjResult(interp, Tcl_NewIntObj(position));
        return TCL_OK;
    }
    // --- P2. Prove the active prefix before retaining any part of it
    LlamaOperation operation(state);
    int next;
    if (!llama_get_memory(state->ctx)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Model has no inference memory", -1));
        return TCL_ERROR;
    }
    if (position && (!NativeContinuationPosition(state->model, state->ctx, 0, &next) ||
                      next != state->n_past)) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Cannot truncate without a proven contiguous prefix", -1));
        return TCL_ERROR;
    }
    // --- P3. Remove the suffix from a temporary context and verify the result
    std::unique_ptr<llama_context, decltype(&llama_free)> context(nullptr, llama_free);
    try {
        const size_t size = llama_state_get_size(state->ctx);
        if (size) {
            std::unique_ptr<uint8_t[]> data(new uint8_t[size]);
            if (llama_state_get_data(state->ctx, data.get(), size) == size)
                context.reset(CreateConfiguredContext(state));
            if (context && (llama_n_ctx(context.get()) != llama_n_ctx(state->ctx) ||
                               llama_state_set_data(context.get(), data.get(), size) != size)) {
                context.reset();
            }
        }
        llama_memory_t memory = context ? llama_get_memory(context.get()) : nullptr;
        if (!memory || !llama_memory_seq_rm(memory, 0, position, -1) ||
            !NativeContinuationPosition(state->model, context.get(), 0, &next) ||
            next != position) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Cannot truncate this model's inference memory", -1));
            return TCL_ERROR;
        }
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Cannot truncate inference memory: %s", e.what()));
        return TCL_ERROR;
    }
    // --- P4. Install the shortened context and reset reporting and sampler history
    struct llama_context *previous = state->ctx;
    state->ctx = context.release();
    state->n_past = position;
    llama_sampler_reset(state->sampler);
    state->prepare_us = 0;
    state->t_eval_ms = state->t_gen_ms = 0.0;
    state->n_eval = state->n_gen = 0;
    llama_free(previous);
    Tcl_SetObjResult(interp, Tcl_NewIntObj(position));
    return TCL_OK;
}


// ---------- Text tokenization and inference reset ----------

/**
 * @brief Implement llama::tokenize handle text with optional special-token switches.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Number of command words, at least three.
 * @param[in,out] objv Borrowed handle, text, and optional Boolean switches.
 * @retval TCL_OK A Tcl list of vocabulary token IDs in native tokenization order.
 * @retval TCL_ERROR Invalid arity, handle, or options, checked size or allocation failure,
 *     native tokenizer exception, or invalid retry count.
 * Accepts an idle generation or embedding context. -add_special defaults to
 * true and uses the model's special-token insertion settings. -parse_special
 * defaults to false and controls recognition of literal special-token spellings.
 * Each switch may appear once. The text pointer and byte length come from Tcl's
 * string representation. Tcl 8.6 may represent U+0000 as C0 80. The byte length
 * is passed to the engine, so the input is not clipped using strlen or
 * transcoded to standard UTF-8 here.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the recognized option Booleans. A conversion failure retains the error code
 * supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE NUMBER} for some
 * scalar conversion failures.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Buffers and errors
 * The initial output capacity is text byte length plus two, clamped to 16–4096
 * IDs with an overflow guard. INT32_MIN signals overflow and other negative
 * counts request a resize and one retry. Both native calls convert exceptions
 * to Tcl errors. The binding releases its local storage after copying the result.
 * No inference state or sampler position changes.
 *
 * @par Processing flow
 * - P1. Apply the optional special-token switches.
 * - P2. Borrow length-delimited Tcl string bytes and allocate initial token storage.
 * - P3. Tokenize and retry on a representable short-buffer result.
 * - P4. Copy the token IDs into an owned Tcl result.
 */
static int Llama_Tokenize_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(
            interp, 1, objv, "handle text ?-add_special boolean? ?-parse_special boolean?");
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state)
        return TCL_ERROR;

    // --- P1. Apply the optional special-token switches
    bool add_special = true;
    bool parse_special = false;
    bool seen_add = false;
    bool seen_parse = false;
    for (int i = 3; i < objc;) {
        const char *option = Tcl_GetString(objv[i]);
        bool *seen = NULL;
        bool *value = NULL;
        if (strcmp(option, "-add_special") == 0) {
            seen = &seen_add;
            value = &add_special;
        } else if (strcmp(option, "-parse_special") == 0) {
            seen = &seen_parse;
            value = &parse_special;
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown tokenize option: %s", option));
            return TCL_ERROR;
        }
        if (*seen) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate %s option", option));
            return TCL_ERROR;
        }
        if (i + 1 >= objc) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("missing boolean value for %s", option));
            return TCL_ERROR;
        }
        int parsed_boolean;
        if (Tcl_GetBooleanFromObj(interp, objv[i + 1], &parsed_boolean) != TCL_OK)
            return TCL_ERROR;
        *value = parsed_boolean != 0;
        *seen = true;
        i += 2;
    }

    // --- P2. Borrow length-delimited Tcl string bytes and allocate initial token storage
    int text_len = 0;
    const char *text = Tcl_GetStringFromObj(objv[2], &text_len);
    if (text_len < 0) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Tokenization input length is not representable", -1));
        return TCL_ERROR;
    }
    const int32_t initial_capacity = std::max<int32_t>(
        16, std::min<int32_t>(text_len > INT32_MAX - 2 ? INT32_MAX : text_len + 2, 4096));
    std::vector<llama_token> tokens;
    try {
        tokens.resize(static_cast<size_t>(initial_capacity));
    } catch (const std::exception &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Unable to allocate tokenization buffer", -1));
        return TCL_ERROR;
    }
    // --- P3. Tokenize and retry on a representable short-buffer result
    int32_t n;
    if (TokenizeForTcl(interp, state->vocab, text, text_len, tokens,
            add_special, parse_special, n) != TCL_OK) {
        return TCL_ERROR;
    }
    if (n == INT32_MIN) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Tokenization result exceeds the native token limit", -1));
        return TCL_ERROR;
    }
    if (n < 0) {
        const int32_t required = -n;
        try {
            tokens.resize(static_cast<size_t>(required));
        } catch (const std::exception &) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Unable to allocate complete tokenization buffer", -1));
            return TCL_ERROR;
        }
        if (TokenizeForTcl(interp, state->vocab, text, text_len, tokens,
                add_special, parse_special, n) != TCL_OK) {
            return TCL_ERROR;
        }
        if (n < 0 || n > required) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Tokenization failed after buffer resize", -1));
            return TCL_ERROR;
        }
    }

    // --- P4. Copy the token IDs into an owned Tcl result
    Tcl_Obj *res = Tcl_NewListObj(0, NULL);
    Tcl_IncrRefCount(res);
    for (int i = 0; i < n; i++) {
        if (Tcl_ListObjAppendElement(interp, res, Tcl_NewIntObj(tokens[i])) != TCL_OK) {
            Tcl_DecrRefCount(res);
            return TCL_ERROR;
        }
    }
    Tcl_SetObjResult(interp, res);
    Tcl_DecrRefCount(res);
    return TCL_OK;
}

/**
 * @brief Clear active inference and telemetry through llama::clear_cache handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives its result.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command and context handle.
 * @retval TCL_OK The Tcl result is empty. The command does not set its own result.
 * @retval TCL_ERROR Invalid arity or invalid, busy, or embedding context handle.
 * Accepts generation handles in single- or multi-sequence mode, including
 * native-only state and pending KV updates. ResetInferenceState clears native
 * memory, sampler history, positions and continuation flags while preserving
 * options, registrations and snapshots. This command also zeros the token
 * and duration counters. The native context and model ownership are retained.
 */
static int Llama_ClearCache_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::clear_cache handle", -1));
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;

    ResetInferenceState(state);

    state->prepare_us = 0;
    state->t_eval_ms = 0.0;
    state->t_gen_ms = 0.0;
    state->n_eval = 0;
    state->n_gen = 0;

    return TCL_OK;
}

// ---------- Snapshot eligibility and ownership ----------

/**
 * @brief Verify every registered or empty native slot against the position table.
 * @param[in] model Borrowed model used by the context.
 * @param[in,out] context Borrowed live context, with no pending KV update.
 * @param[in] positions One logical next position per native slot, or -1 for an unused slot.
 * @return Whether the native slot count and proven prefixes match the table.
 */
static bool ValidateSequenceMemory(
    const llama_model *model, llama_context *context, const std::vector<int> &positions) {
    if (positions.size() != llama_n_seq_max(context))
        return false;
    for (size_t id = 0; id < positions.size(); ++id) {
        int next;
        if (positions[id] < -1 ||
            !NativeContinuationPosition(model, context, (llama_seq_id)id, &next) ||
            next != std::max(0, positions[id])) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Destroy an owned per-sequence sampling table and all its entries.
 * @param[in] table Table to consume or null for a no-op.
 * Each non-null entry owns sampler state and is deleted before the vector.
 */
static void DeleteSequenceSamplingTable(std::vector<SequenceSampling *> *table) {
    if (!table)
        return;
    for (SequenceSampling *sampling : *table)
        delete sampling;
    delete table;
}

/**
 * @brief Deleter for a scoped owner of an inference snapshot.
 */
struct InferenceSnapshotDeleter {
    /**
     * @brief Release native bytes, sampler clones and the snapshot.
     * @param[in] snapshot Owned snapshot to consume, or null.
     */
    void operator()(InferenceSnapshot *snapshot) const {
        FreeSnapshot(snapshot);
    }
};

/**
 * @brief Deleter for a scoped owner of a native sampler.
 */
struct SnapshotSamplerDeleter {
    /**
     * @brief Free the sampler with llama_sampler_free.
     * @param[in] sampler Owned sampler to consume, or null.
     */
    void operator()(llama_sampler *sampler) const {
        if (sampler)
            llama_sampler_free(sampler);
    }
};

/**
 * @brief Deleter for a scoped owner of a native context.
 */
struct SnapshotContextDeleter {
    /**
     * @brief Free the context with llama_free.
     * @param[in] context Owned context to consume, or null.
     */
    void operator()(llama_context *context) const {
        if (context)
            llama_free(context);
    }
};

/**
 * @brief Deleter for a scoped owner of a per-sequence sampling table.
 */
struct SequenceSamplingTableDeleter {
    /**
     * @brief Delete all sequence sampling objects and their table.
     * @param[in] table Owned table to consume, or null.
     */
    void operator()(std::vector<SequenceSampling *> *table) const {
        DeleteSequenceSamplingTable(table);
    }
};


// ---------- Private binding snapshots ----------

/**
 * @brief Capture a private snapshot through llama::snapshot_save handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK A Tcl wide integer reports the number of native context bytes saved.
 * @retval TCL_ERROR Invalid arity or handle, incompatible state or sampler, or checked capture
 *     failure.
 *
 * Requires an idle generation context with synchronized binding state and
 * no pending KV edit. Conventional memory must cover the saved logical
 * positions. Multi-sequence contexts also check architecture eligibility
 * and registry and sampler consistency. The main and any
 * populated independent sampler options must disable Adaptive-P because
 * the pinned clone omits its RNG state.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Ownership
 * The handle owns a single snapshot. A scoped owner holds native memory
 * bytes, copied options and positions, and cloned sampler state until
 * publication. For independent sampling it also owns cached logits and
 * generation flags per sequence. The size result counts the native buffer
 * only. The previous snapshot is freed after successful publication.
 * Checked failures before publication preserve it. No live state is replaced.
 *
 * @par Processing flow
 * - P1. Reject incompatible handles and live state.
 * - P2. Capture native bytes, persistent options and the main sampler.
 * - P3. Copy positions and validate and clone independent sequence state.
 * - P4. Publish the completed snapshot and free the previous one.
 */
static int Llama_SnapshotSave_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    // --- P1. Reject incompatible handles and live state
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (state->adaptive_p_target >= 0.0f) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Adaptive-P snapshots are unavailable: llama_sampler_clone in the pinned engine does not preserve its RNG state", -1));
        return TCL_ERROR;
    }
    const bool multisequence = state->sequence_positions != NULL;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("cannot save snapshot while a native KV copy/shift is pending", -1));
        return TCL_ERROR;
    }
    if (state->native_state_only) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "Cannot save a tclllama snapshot after loading native-only state", -1));
        return TCL_ERROR;
    }
    LlamaOperation operation(state);
    if (multisequence) {
        if (state->sequence_generation != (state->sequence_sampling != NULL)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid sequence sampler table", -1));
            return TCL_ERROR;
        }
        if (!SupportsConventionalSequenceMemory(state->model)) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "Multisequence snapshots support only tested llama/qwen3 decoder memory", -1));
            return TCL_ERROR;
        }
        if (!ValidateSequenceMemory(state->model, state->ctx, *state->sequence_positions) ||
            state->n_past != (*state->sequence_positions)[0]) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "Cannot snapshot inconsistent multisequence positions or memory", -1));
            return TCL_ERROR;
        }
    } else if (SupportsConventionalSequenceMemory(state->model)) {
        int next;
        if (!NativeContinuationPosition(state->model, state->ctx, 0, &next) ||
            next != state->n_past) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("Cannot snapshot inconsistent single-sequence memory", -1));
            return TCL_ERROR;
        }
    }
    // --- P2. Capture native bytes, persistent options and the main sampler
    try {
        const size_t size = llama_state_get_size(state->ctx);
        if (!size || size > (size_t)std::numeric_limits<Tcl_WideInt>::max()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot determine snapshot size", -1));
            return TCL_ERROR;
        }
        std::unique_ptr<InferenceSnapshot, InferenceSnapshotDeleter> snapshot(
            new (std::nothrow) InferenceSnapshot());
        if (!snapshot) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Snapshot allocation failed", -1));
            return TCL_ERROR;
        }
        snapshot->data = (uint8_t *)malloc(size);
        if (!snapshot->data) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Snapshot allocation failed", -1));
            return TCL_ERROR;
        }
        snapshot->size = size;
        snapshot->multisequence = multisequence;
        snapshot->sequence_generation = state->sequence_generation;
        snapshot->fork_pending = state->sequence_fork_pending;
        snapshot->n_past = state->n_past;
#ifdef TCLLLAMA_TESTING
        if (ConsumeTestFailure(interp, "snapshot_options"))
            throw std::bad_alloc();
#endif
        snapshot->options = SamplingOptionsFromState(state);
        if (llama_state_get_data(state->ctx, snapshot->data, size) != size) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to save native context state", -1));
            return TCL_ERROR;
        }
        snapshot->sampler = llama_sampler_clone(state->sampler);
        if (!snapshot->sampler) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to clone handle sampler", -1));
            return TCL_ERROR;
        }

        // --- P3. Copy positions and validate and clone independent sequence state
        if (multisequence) {
            snapshot->sequence_positions = *state->sequence_positions;
            if (state->sequence_generation) {
                if (!state->sequence_sampling ||
                    state->sequence_sampling->size() != snapshot->sequence_positions.size()) {
                    Tcl_SetObjResult(
                        interp, Tcl_NewStringObj("Invalid sequence sampler table", -1));
                    return TCL_ERROR;
                }
                snapshot->sequences.reserve(state->sequence_sampling->size());
                const size_t vocabulary = (size_t)llama_vocab_n_tokens(state->vocab);
                for (size_t id = 0; id < state->sequence_sampling->size(); ++id) {
                    SequenceSampling *active = (*state->sequence_sampling)[id];
                    const int position = snapshot->sequence_positions[id];
                    if ((!active && position > 0) ||
                        (active && (position < 0 ||
                                       (position == 0 && (active->started || active->finished ||
                                                             !active->logits.empty())) ||
                                       (snapshot->sequence_positions[id] > 0 &&
                                           active->logits.size() != vocabulary) ||
                                       (active->started && !active->sampler)))) {
                        Tcl_SetObjResult(interp,
                            Tcl_ObjPrintf("Sequence %d has inconsistent sampler state", (int)id));
                        return TCL_ERROR;
                    }
                    std::unique_ptr<SequenceSnapshot> saved;
                    if (active) {
                        if (AdaptivePEnabled(active->options)) {
                            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                                "Adaptive-P snapshots are unavailable: llama_sampler_clone in the pinned engine does not preserve its RNG state", -1));
                            return TCL_ERROR;
                        }
                        saved.reset(new (std::nothrow) SequenceSnapshot());
                        if (!saved) {
                            Tcl_SetObjResult(interp,
                                Tcl_NewStringObj("Sequence snapshot allocation failed", -1));
                            return TCL_ERROR;
                        }
                        saved->present = true;
                        saved->options = active->options;
                        saved->logits = active->logits;
                        saved->started = active->started;
                        saved->finished = active->finished;
                        if (active->sampler) {
                            saved->sampler = llama_sampler_clone(active->sampler);
                            if (!saved->sampler) {
                                Tcl_SetObjResult(interp,
                                    Tcl_ObjPrintf(
                                        "Failed to clone sampler for sequence %d", (int)id));
                                return TCL_ERROR;
                            }
                        }
                    }
                    snapshot->sequences.push_back(std::move(saved));
                }
            }
        }

        // --- P4. Publish the completed snapshot and free the previous one
        InferenceSnapshot *previous = state->snapshot;
        state->snapshot = snapshot.release();
        FreeSnapshot(previous);
        Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)size));
        return TCL_OK;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Failed to save snapshot: %s", e.what()));
        return TCL_ERROR;
    }
}

/**
 * @brief Restore the private snapshot through llama::snapshot_restore handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK The snapshot was restored. The result is empty.
 * @retval TCL_ERROR Invalid arity or handle, missing snapshot, incompatible or invalid state,
 *     or checked restore failure.
 *
 * Requires an idle generation context of the snapshot's binding mode.
 * Reads the handle-owned snapshot without consuming it. New native memory
 * is loaded into a temporary context made with the current model and
 * creation settings, including the current adapters and control vector.
 * The native capacity and consumed byte count must match. The binding checks
 * conventional memory coverage and multi-sequence sampler metadata before
 * installation.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par State and recovery
 * Clones the stored samplers for repeated restoration and installs the
 * saved logical positions, options, and independent sampler data.
 * The saved snapshot remains available. Telemetry and the native-only flag
 * are cleared along with the pending KV flag in both handle modes.
 * The native serializer in the pinned engine stores memory, without
 * context output logits or embeddings. Independent sequence cached logits
 * come from the binding snapshot itself. Use new prompt input before
 * ordinary single-context sampling. Exact continuation depends on
 * native clone support, model, and backend.
 *
 * Checked failures before the swap preserve active inference resources.
 * Test builds can inject native restore or pre-swap failure.
 *
 * @par Processing flow
 * - P1. Validate snapshot existence and compatibility.
 * - P2. Clone main sampling and prepare the restored registry.
 * - P3. Load native bytes into a compatible temporary context and verify prefixes.
 * - P4. Swap prepared state, reset telemetry and release the old resources.
 */
static int Llama_SnapshotRestore_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    LlamaOperation operation(state);
    // --- P1. Validate snapshot existence and compatibility
    InferenceSnapshot *snapshot = state->snapshot;
    if (!snapshot) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("No snapshot saved for handle", -1));
        return TCL_ERROR;
    }
    if (!snapshot->data || !snapshot->size || snapshot->n_past < 0 ||
        snapshot->n_past > state->n_ctx) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid snapshot", -1));
        return TCL_ERROR;
    }
    const bool multisequence = state->sequence_positions != NULL;
    if (snapshot->multisequence != multisequence ||
        snapshot->sequence_generation != state->sequence_generation) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Snapshot mode does not match this handle", -1));
        return TCL_ERROR;
    }
    if (multisequence &&
        (snapshot->fork_pending ||
            snapshot->sequence_positions.size() != state->sequence_positions->size() ||
            (snapshot->sequence_generation &&
                snapshot->sequences.size() != snapshot->sequence_positions.size()) ||
            snapshot->sequence_generation != (state->sequence_sampling != NULL) ||
            (snapshot->sequence_generation &&
                snapshot->sequences.size() != state->sequence_sampling->size()) ||
            !SupportsConventionalSequenceMemory(state->model))) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Invalid or incompatible multisequence snapshot", -1));
        return TCL_ERROR;
    }

    try {
        // --- P2. Clone main sampling and prepare the restored registry
        SamplingOptions restored_options = snapshot->options;
        std::unique_ptr<llama_sampler, SnapshotSamplerDeleter> sampler(
            llama_sampler_clone(snapshot->sampler));
        if (!sampler) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to clone snapshot sampler", -1));
            return TCL_ERROR;
        }

        std::vector<int> restored_positions;
        std::unique_ptr<std::vector<SequenceSampling *>, SequenceSamplingTableDeleter>
            restored_sequences;
        if (multisequence) {
            restored_positions = snapshot->sequence_positions;
            if (restored_positions.empty() || restored_positions[0] != snapshot->n_past ||
                restored_positions[0] < 0 ||
                restored_positions[0] > (int)llama_n_ctx_seq(state->ctx)) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("Invalid positions in multisequence snapshot", -1));
                return TCL_ERROR;
            }
            if (snapshot->sequence_generation) {
                restored_sequences.reset(
                    new std::vector<SequenceSampling *>(snapshot->sequences.size(), NULL));
                const size_t vocabulary = (size_t)llama_vocab_n_tokens(state->vocab);
                for (size_t id = 0; id < snapshot->sequences.size(); ++id) {
                    const SequenceSnapshot *saved = snapshot->sequences[id].get();
                    const int position = restored_positions[id];
                    if (!saved) {
                        if (position > 0) {
                            Tcl_SetObjResult(interp,
                                Tcl_ObjPrintf(
                                    "Sequence %d has prefill but no saved sampler state", (int)id));
                            restored_sequences.reset();
                            return TCL_ERROR;
                        }
                        continue;
                    }
                    if (!saved->present || position < 0 ||
                        (position == 0 &&
                            (saved->started || saved->finished || !saved->logits.empty())) ||
                        (position > 0 && saved->logits.size() != vocabulary) ||
                        (saved->started && !saved->sampler)) {
                        Tcl_SetObjResult(interp,
                            Tcl_ObjPrintf("Invalid saved sampler state for sequence %d", (int)id));
                        restored_sequences.reset();
                        return TCL_ERROR;
                    }
                    std::unique_ptr<SequenceSampling> active(
                        new (std::nothrow) SequenceSampling(saved->options));
                    if (!active) {
                        Tcl_SetObjResult(
                            interp, Tcl_NewStringObj("Sequence restore allocation failed", -1));
                        restored_sequences.reset();
                        return TCL_ERROR;
                    }
                    active->logits = saved->logits;
                    active->started = saved->started;
                    active->finished = saved->finished;
                    if (saved->sampler) {
                        active->sampler = llama_sampler_clone(saved->sampler);
                        if (!active->sampler) {
                            Tcl_SetObjResult(interp,
                                Tcl_ObjPrintf(
                                    "Failed to clone saved sampler for sequence %d", (int)id));
                            restored_sequences.reset();
                            return TCL_ERROR;
                        }
                    }
                    (*restored_sequences)[id] = active.release();
                }
            }
        }

        // --- P3. Load native bytes into a compatible temporary context and verify prefixes
        std::unique_ptr<llama_context, SnapshotContextDeleter> context(
            CreateConfiguredContext(state));
        if (!context) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create restore context", -1));
            return TCL_ERROR;
        }
#ifdef TCLLLAMA_TESTING
        const bool injected_state_restore_failure = ConsumeTestFailure(interp, "snapshot_state_restore");
#else
        const bool injected_state_restore_failure = false;
#endif
        if (llama_n_ctx(context.get()) != llama_n_ctx(state->ctx) ||
            injected_state_restore_failure ||
            llama_state_set_data(context.get(), snapshot->data, snapshot->size) != snapshot->size) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Failed to restore or validate snapshot state", -1));
            return TCL_ERROR;
        }

        int next;
        if ((multisequence &&
                !ValidateSequenceMemory(state->model, context.get(), restored_positions)) ||
            (!multisequence && SupportsConventionalSequenceMemory(state->model) &&
                (!NativeContinuationPosition(state->model, context.get(), 0, &next) ||
                    next != snapshot->n_past))) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Failed to validate snapshot sequence positions", -1));
            return TCL_ERROR;
        }

#ifdef TCLLLAMA_TESTING
        if (ConsumeTestFailure(interp, "snapshot_before_swap")) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Injected failure before replacing active context", -1));
            return TCL_ERROR;
        }
#endif

        // --- P4. Swap prepared state, reset telemetry and release the old resources
        llama_context *old_context = state->ctx;
        llama_sampler *old_sampler = state->sampler;
        std::vector<SequenceSampling *> *old_sequences = state->sequence_sampling;
        state->ctx = context.release();
        state->sampler = sampler.release();
        if (multisequence) {
            state->sequence_positions->swap(restored_positions);
            state->n_past = state->sequence_positions->at(0);
            if (snapshot->sequence_generation)
                state->sequence_sampling = restored_sequences.release();
        } else {
            state->n_past = snapshot->n_past;
        }
        state->sequence_fork_pending = false;
        SwapSamplingOptions(state, &restored_options);
        state->prepare_us = 0;
        state->t_eval_ms = state->t_gen_ms = 0.0;
        state->n_eval = state->n_gen = 0;
        llama_sampler_free(old_sampler);
        llama_free(old_context);
        if (multisequence && snapshot->sequence_generation)
            DeleteSequenceSamplingTable(old_sequences);
        state->native_state_only = 0;
        return TCL_OK;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Failed to restore snapshot: %s", e.what()));
        return TCL_ERROR;
    }
}

/**
 * @brief Release the private snapshot through llama::snapshot_discard handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK The stored snapshot was freed. The result is empty.
 * @retval TCL_ERROR Invalid arity, invalid or busy generation handle, or no snapshot was saved.
 *
 * Clears the snapshot slot on the owning handle. The active context, sampling
 * state, options, and telemetry are retained.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_SnapshotDiscard_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (!state->snapshot) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("No snapshot saved for handle", -1));
        return TCL_ERROR;
    }
    FreeSnapshot(state->snapshot);
    state->snapshot = NULL;
    return TCL_OK;
}

// ---------- Native-state conversion and temporary contexts ----------

/**
 * @brief Release an owned native context when a scoped owner resets or leaves scope.
 * The model and the configured resources must remain live through llama_free.
 */
struct NativeContextDeleter {
    /**
     * @brief Free the native context with llama_free.
     * @param[in] context Owned context to consume, or null.
     */
    void operator()(llama_context *context) const {
        if (context)
            llama_free(context);
    }
};

/**
 * @brief Unique owner of a temporary native context, released when installed.
 * The model and configured resources must outlive the owned context.
 */
typedef std::unique_ptr<llama_context, NativeContextDeleter> NativeContextPtr;

/**
 * @brief Check the slot range for an opaque native sequence operation.
 * @param[in] state Borrowed handle and optional sequence position table.
 * @param[in] id Converted native sequence ID.
 * @return True for zero through the table length minus one, or only zero
 *         on a single-sequence handle. Registration is not checked.
 */
static bool NativeStateSequenceIdValid(const LlamaState *state, int id) {
    const int limit = state->sequence_positions ? (int)state->sequence_positions->size() : 1;
    return id >= 0 && id < limit;
}

/**
 * @brief Convert a Tcl word to an exposed host sequence-state flag.
 * @param[in,out] interp Interpreter that receives the diagnostic.
 * @param[in] obj Borrowed Tcl value naming the flag.
 * @param[out] flags Writable flags output.
 * @retval TCL_OK none selects full state. partial_only and its alias swa_only
 *                select the native partial-memory flag.
 * @retval TCL_ERROR Unknown or unsupported flag, including on_device.
 *                   Leaves the output unchanged.
 */
static int ParseNativeStateFlags(Tcl_Interp *interp, Tcl_Obj *obj, llama_state_seq_flags *flags) {
    const char *name = Tcl_GetString(obj);
    if (!strcmp(name, "none")) {
        *flags = LLAMA_STATE_SEQ_FLAGS_NONE;
        return TCL_OK;
    }
    if (!strcmp(name, "partial_only") || !strcmp(name, "swa_only")) {
        *flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        return TCL_OK;
    }
    Tcl_SetObjResult(interp,
        Tcl_ObjPrintf("unsupported sequence state flags \"%s\"; use none or partial_only", name));
    return TCL_ERROR;
}

/**
 * @brief Read the optional -flags pair on sequence byte operations.
 * @param[in,out] interp Interpreter used for diagnostics.
 * @param[in] objc Number of command words.
 * @param[in] objv Borrowed Tcl argument vector.
 * @param[in] base Number of words required before the optional pair.
 * @param[out] flags Output initialized to full state before parsing.
 * @retval TCL_OK No flags specified, or exactly one valid -flags pair.
 * @retval TCL_ERROR Incorrect option syntax or unsupported flag.
 */
static int ParseNativeStateFlagsOption(
    Tcl_Interp *interp, int objc, Tcl_Obj *const objv[], int base, llama_state_seq_flags *flags) {
    *flags = LLAMA_STATE_SEQ_FLAGS_NONE;
    if (objc == base)
        return TCL_OK;
    if (objc != base + 2 || strcmp(Tcl_GetString(objv[base]), "-flags")) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("expected ?-flags none|partial_only?", -1));
        return TCL_ERROR;
    }
    return ParseNativeStateFlags(interp, objv[base + 1], flags);
}

/**
 * @brief Append a caller-provided token history to a native file buffer.
 * @param[in,out] interp Interpreter used for conversions and errors.
 * @param[in] state Borrowed handle providing the vocabulary.
 * @param[in,out] obj Borrowed Tcl list, possibly empty.
 * @param[in] capacity Max token count in this call, in addition to the uint32 limit.
 * @param[in,out] tokens Caller-owned output vector, initially empty at call sites.
 * @retval TCL_OK Every token ID was converted and validated.
 * @retval TCL_ERROR Invalid list, count or ID, or caught allocation failure.
 *                   A valid prefix may already be appended.
 * Checks converted token IDs against the vocabulary. The caller supplies
 * the history corresponding to the state being saved.
 */
static int ParseNativeTokens(Tcl_Interp *interp,
    LlamaState *state,
    Tcl_Obj *obj,
    int capacity,
    std::vector<llama_token> *tokens) {
    int count = 0;
    Tcl_Obj **items = NULL;
    if (Tcl_ListObjGetElements(interp, obj, &count, &items) != TCL_OK)
        return TCL_ERROR;
    if (count > capacity || (uint64_t)count > UINT32_MAX) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("token list exceeds native session capacity", -1));
        return TCL_ERROR;
    }
    try {
        tokens->reserve((size_t)count);
        const int vocabulary = llama_vocab_n_tokens(state->vocab);
        for (int i = 0; i < count; ++i) {
            int id;
            if (GetExactIntFromObj(interp, items[i], &id) != TCL_OK)
                return TCL_ERROR;
            if (id < 0 || id >= vocabulary) {
                Tcl_SetObjResult(interp,
                    Tcl_ObjPrintf("token ID at index %d is outside the model vocabulary", i));
                return TCL_ERROR;
            }
            tokens->push_back((llama_token)id);
        }
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

/**
 * @brief Validate token IDs returned by a native file load.
 * @param[in] state Borrowed handle providing the destination vocabulary.
 * @param[in] tokens Borrowed native token list.
 * @return True if all IDs are in the destination vocabulary, including an empty list.
 */
static bool NativeTokensValid(LlamaState *state, const std::vector<llama_token> &tokens) {
    const int vocabulary = llama_vocab_n_tokens(state->vocab);
    for (llama_token token : tokens) {
        if (token < 0 || token >= vocabulary)
            return false;
    }
    return true;
}

/**
 * @brief Obtain a nonempty native path argument for a synchronous save or load.
 * @param[in,out] interp Interpreter that receives the diagnostic.
 * @param[in] obj Borrowed Tcl path argument.
 * @param[out] path Pointer into the Tcl object's string representation.
 * @retval TCL_OK The C string starts with a nonzero byte.
 * @retval TCL_ERROR The string is empty.
 * Keep obj alive until the native call returns. The accessor leaves path
 * interpretation to the engine and performs no Tcl filesystem translation.
 */
static int CheckNativeStatePath(Tcl_Interp *interp, Tcl_Obj *obj, const char **path) {
    *path = Tcl_GetString(obj);
    if (!(*path)[0]) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("session path must not be empty", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

/**
 * @brief Publish a copy of native bytes as a Tcl byte array.
 * @param[in,out] interp Interpreter that owns the command result.
 * @param[in] bytes Borrowed byte vector, including zero and non-UTF-8 bytes.
 * @retval TCL_OK The returned byte array owns a copy, including an empty array.
 * @retval TCL_ERROR Its length exceeds the Tcl 8.6 signed int limit.
 */
static int SetNativeBytesResult(Tcl_Interp *interp, const std::vector<uint8_t> &bytes) {
    if (bytes.size() > (size_t)std::numeric_limits<int>::max()) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("native state exceeds Tcl 8.6 byte-array length", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(
        interp, Tcl_NewByteArrayObj(bytes.empty() ? NULL : bytes.data(), (int)bytes.size()));
    return TCL_OK;
}

/**
 * @brief Create a scoped replacement context with the current configuration.
 * @param[in] state Borrowed handle supplying the model and context controls.
 * @return Owned new context, or an empty owner on construction failure.
 * The model and configured resources continue to be retained by the handle.
 */
static NativeContextPtr NewNativeContext(LlamaState *state) {
    return NativeContextPtr(CreateConfiguredContext(state));
}

/**
 * @brief Copy the active native state into a scoped replacement context.
 * @param[in] state Borrowed handle under its operation guard.
 * @return An owned context on success, or empty on an unusable size,
 *         incomplete serialization or restore, creation failure, or bad_alloc.
 * The temporary byte buffer is limited to INT_MAX bytes. Its sole purpose is
 * the native memory transfer, without copying binding positions, sampler
 * state, or native output logits. The active context remains installed.
 *
 * @par Processing flow
 * - P1. Serialize the active native state within the temporary byte limit.
 * - P2. Create a configured context and require complete restoration.
 */
static NativeContextPtr CloneNativeContext(LlamaState *state) {
    // --- P1. Serialize the active native state within the temporary byte limit
    try {
        const size_t size = llama_state_get_size(state->ctx);
        if (!size || size > (size_t)std::numeric_limits<int>::max())
            return NativeContextPtr();
        std::vector<uint8_t> bytes(size);
        const size_t written = llama_state_get_data(state->ctx, bytes.data(), bytes.size());
        if (written != size)
            return NativeContextPtr();
        // --- P2. Create a configured context and require complete restoration
        NativeContextPtr context = NewNativeContext(state);
        if (!context || llama_state_set_data(context.get(), bytes.data(), bytes.size()) != size) {
            return NativeContextPtr();
        }
        return context;
    } catch (const std::bad_alloc &) {
        return NativeContextPtr();
    }
}

/**
 * @brief Transfer a prepared whole-context native restore to the handle.
 * @param[in,out] state Live handle under its operation guard.
 * @param[in,out] replacement Scoped owner emptied by the transfer.
 * @param[in] synchronized True when continuation position and sampler were prepared.
 *                          Defaults to false.
 * @param[in] next_position Position in tokens when synchronized, default zero.
 * @param[in] fresh_sampler Owned sampler consumed on the synchronized path.
 *                          Defaults to null and is unused otherwise.
 * @pre A successful native load prepared the replacement. A synchronized
 *      caller has a fresh sampler ready to install.
 * Frees the old context, clears pending KV and telemetry, and sets the
 * native-only flag from synchronized. Only synchronized replacement
 * changes the main position and sampler. Snapshot and options are retained.
 */
static void ReplaceContextWithNativeState(LlamaState *state,
    NativeContextPtr *replacement,
    bool synchronized = false,
    int next_position = 0,
    llama_sampler *fresh_sampler = NULL) {
    llama_context *old_context = state->ctx;
    state->ctx = replacement->release();
    state->native_state_only = !synchronized;
    state->sequence_fork_pending = false;
    state->prepare_us = 0;
    state->t_eval_ms = state->t_gen_ms = 0.0;
    state->n_eval = state->n_gen = 0;
    if (synchronized) {
        llama_sampler *old_sampler = state->sampler;
        state->sampler = fresh_sampler;
        state->n_past = next_position;
        if (old_sampler)
            llama_sampler_free(old_sampler);
    }
    llama_free(old_context);
}


// ---------- Whole-context bytes and native session files ----------

/**
 * @brief Query native save size through llama::state_size handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK A positive Tcl wide integer byte count for saving.
 * @retval TCL_ERROR Invalid arity or handle, pending KV edit, zero size, or an unrepresentable
 *     size.
 *
 * Reads native state under the operation guard. The pinned serializer counts
 * model architecture metadata and native memory. This size describes a
 * save of the current state. Restore takes the size of its input buffer.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_State_Size_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Cannot query native state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    LlamaOperation operation(state);
    const size_t size = llama_state_get_size(state->ctx);
    if (!size || size > (size_t)std::numeric_limits<Tcl_WideInt>::max()) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Could not represent native context state size", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)size));
    return TCL_OK;
}

/**
 * @brief Export native bytes through llama::state_get handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK A Tcl byte array containing the complete native save.
 * @retval TCL_ERROR Invalid arity or handle, pending KV edit, unusable size, allocation
 *     failure, or short serialization.
 *
 * Requires an idle generation context. Native-only state remains eligible.
 * The size must be nonzero and fit the Tcl 8.6 int-length limit.
 * A temporary vector owns the bytes until copied into Tcl. The pinned
 * save carries architecture metadata and native memory, without the
 * binding registry, sampler state, or context output logits.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_State_Get_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Cannot read native state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    LlamaOperation operation(state);
    try {
        const size_t size = llama_state_get_size(state->ctx);
        if (!size || size > (size_t)std::numeric_limits<int>::max()) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "native context state is empty or exceeds Tcl 8.6 byte-array capacity", -1));
            return TCL_ERROR;
        }
        std::vector<uint8_t> bytes(size);
        const size_t written = llama_state_get_data(state->ctx, bytes.data(), bytes.size());
        if (written != size) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("llama.cpp returned an unexpected context-state size", -1));
            return TCL_ERROR;
        }
        return SetNativeBytesResult(interp, bytes);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
}

/**
 * @brief Import native bytes through llama::state_set handle byteArray.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly three command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK The consumed byte count as a Tcl wide integer.
 * @retval TCL_ERROR Invalid arity or handle, empty input, failed preparation, or rejected or
 *     incomplete native read.
 *
 * Borrows a nonempty Tcl byte array and loads it into a fresh configured
 * context. Compatibility is limited to native checks, including the
 * architecture and native memory layout. The native format carries no weight
 * identity. The caller must supply state from the matching model and setup. A successful load can replace a
 * handle with pending KV work. Snapshot and persistent settings are kept.
 *
 * A fresh sampler is prepared only for an eligible single sequence with
 * proven native prefix. Other successful imports enter native-only mode.
 * New prompt input is needed for binding inference from a reconciled
 * position. Checked failures before installation preserve active state.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Obtain the nonempty borrowed byte array.
 * - P2. Load a configured temporary context and require exact consumption.
 * - P3. Verify the native prefix and construct a fresh sampler when eligible.
 * - P4. Transfer the restored context and report bytes read.
 */
static int Llama_State_Set_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle byteArray");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    // --- P1. Obtain the nonempty borrowed byte array
    int byte_count = 0;
    unsigned char *source = Tcl_GetByteArrayFromObj(objv[2], &byte_count);
    if (byte_count <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("native context state must not be empty", -1));
        return TCL_ERROR;
    }
    // --- P2. Load a configured temporary context and require exact consumption
    LlamaOperation operation(state);
    NativeContextPtr context = NewNativeContext(state);
    if (!context) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Failed to create temporary context for native state restore", -1));
        return TCL_ERROR;
    }
    const size_t read = llama_state_set_data(context.get(), source, (size_t)byte_count);
    if (read != (size_t)byte_count) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("llama.cpp rejected or incompletely read native context state", -1));
        return TCL_ERROR;
    }
    // --- P3. Verify the native prefix and construct a fresh sampler when eligible
    int next_position = 0;
    const bool can_continue = !state->sequence_positions &&
        llama_n_seq_max(context.get()) == 1 &&
        SupportsConventionalSequenceMemory(state->model) &&
        NativeContinuationPosition(state->model, context.get(), 0, &next_position);
    llama_sampler *fresh_sampler = NULL;
    if (can_continue) {
        try {
            fresh_sampler = CreateContinuationSampler(state, SamplingOptionsFromState(state));
        } catch (const std::exception &error) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
            return TCL_ERROR;
        }
        if (!fresh_sampler) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "Could not initialize a fresh sampler for native state continuation", -1));
            return TCL_ERROR;
        }
    }
    // --- P4. Transfer the restored context and report bytes read
    ReplaceContextWithNativeState(state, &context, can_continue, next_position, fresh_sampler);
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)read));
    return TCL_OK;
}

/**
 * @brief Write a native session through llama::state_save_file handle path tokens.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly four command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK The token count supplied for the saved session.
 * @retval TCL_ERROR Invalid arity or handle, pending KV edit, invalid path or tokens, or a
 *     native save failure.
 *
 * Takes a nonempty native path and a token list limited by the binding's
 * configured n_ctx. The list is caller-supplied history and can be empty.
 * The pinned writer opens the path for direct write and truncation. This
 * file operation is not atomic. The save contains native context state and
 * the supplied IDs, without binding sampler or registry state. The live
 * inference state is unchanged by the save.
 *
 * @par Allocation failure
 * If allocating the token vector in ParseNativeTokens fails, that helper catches std::bad_alloc,
 * sets "Memory allocation failed", and returns TCL_ERROR. The command propagates the error
 * before calling the native file writer.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * ParseNativeTokens propagates Tcl list and integer conversion errors before the native save. A
 * conversion failure retains the error code supplied by Tcl, if set. Tcl error codes on these
 * paths include {TCL VALUE INTEGER} for a noninteger passed to Tcl_GetIntFromObj; {TCL VALUE
 * LIST BRACE} for an unmatched opening brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_State_Save_File_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 4) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle path tokens");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Cannot save native state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    const char *path;
    if (CheckNativeStatePath(interp, objv[2], &path) != TCL_OK)
        return TCL_ERROR;
    std::vector<llama_token> tokens;
    if (ParseNativeTokens(interp, state, objv[3], state->n_ctx, &tokens) != TCL_OK)
        return TCL_ERROR;
    LlamaOperation operation(state);
    const bool saved = llama_state_save_file(
        state->ctx, path, tokens.empty() ? NULL : tokens.data(), tokens.size());
    if (!saved) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("llama.cpp failed to save native session file", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)tokens.size()));
    return TCL_OK;
}

/**
 * @brief Load a native session through llama::state_load_file handle path.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly three command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK A Tcl dictionary with tokens and token_count.
 * @retval TCL_ERROR Invalid arity, handle or path, temporary context or allocation failure,
 *     native load failure, or invalid capacity, tokens or sampler preparation.
 *
 * Uses a fresh configured context. The pinned loader checks the native
 * session header and consumes the complete file on success. Token capacity
 * is the binding's configured n_ctx. Native layout compatibility does
 * not establish model identity.
 *
 * Single-sequence continuation additionally requires the token count to
 * match the next position of the proven native prefix. This prepares a
 * new sampler, without replaying the saved token list into it. Otherwise
 * a successful restore is native-only. The prior active context survives
 * checked preparation failures. A saved binding snapshot is retained.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Create a configured temporary context.
 * - P2. Load the file and validate returned token count and IDs.
 * - P3. Verify the native prefix and prepare a sampler if eligible.
 * - P4. Complete the token result and install the prepared context.
 */
static int Llama_State_Load_File_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle path");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    const char *path;
    if (CheckNativeStatePath(interp, objv[2], &path) != TCL_OK)
        return TCL_ERROR;
    // --- P1. Create a configured temporary context
    LlamaOperation operation(state);
    NativeContextPtr context = NewNativeContext(state);
    if (!context) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Failed to create temporary context for native session load", -1));
        return TCL_ERROR;
    }
    try {
        // --- P2. Load the file and validate returned token count and IDs
        std::vector<llama_token> tokens((size_t)state->n_ctx);
        size_t count = 0;
        if (!llama_state_load_file(context.get(), path, tokens.data(), tokens.size(), &count)) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("llama.cpp failed to load native session file", -1));
            return TCL_ERROR;
        }
        if (count > tokens.size()) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("llama.cpp returned an invalid session token count", -1));
            return TCL_ERROR;
        }
        tokens.resize(count);
        if (!NativeTokensValid(state, tokens)) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "native session file contains token IDs outside this model vocabulary", -1));
            return TCL_ERROR;
        }
        // --- P3. Verify the native prefix and prepare a sampler if eligible
        int next_position = 0;
        const bool can_continue = !state->sequence_positions &&
            llama_n_seq_max(context.get()) == 1 &&
            SupportsConventionalSequenceMemory(state->model) &&
            NativeContinuationPosition(state->model, context.get(), 0, &next_position) &&
            next_position == (int)count;
        llama_sampler *fresh_sampler = NULL;
        if (can_continue) {
            try {
                fresh_sampler = CreateContinuationSampler(state, SamplingOptionsFromState(state));
            } catch (const std::exception &error) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
                return TCL_ERROR;
            }
            if (!fresh_sampler) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj(
                        "Could not initialize a fresh sampler for native session continuation",
                        -1));
                return TCL_ERROR;
            }
        }
        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_Obj *token_list = Tcl_NewListObj(0, NULL);
        for (llama_token token : tokens)
            Tcl_ListObjAppendElement(interp, token_list, Tcl_NewIntObj(token));
        // --- P4. Complete the token result and install the prepared context
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("tokens", -1), token_list);
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("token_count", -1),
            Tcl_NewWideIntObj((Tcl_WideInt)count));
        ReplaceContextWithNativeState(state, &context, can_continue, next_position, fresh_sampler);
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
}


// ---------- Per-sequence bytes and native session files ----------

/**
 * @brief Query a native save size through llama::state_seq_size handle sequenceId ?-flags value?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Three words, or five with flags.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK A positive Tcl wide integer byte count.
 * @retval TCL_ERROR Invalid arity, handle, ID, flags, pending KV edit, or unusable native
 *     count.
 *
 * Accepts slot IDs regardless of binding registration. none is the default.
 * partial_only and swa_only select the same native partial-memory flag.
 * The save-size query includes the native byte format header, even for a
 * sequence with no populated positions. The result is not a token count.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the sequence ID before the slot and flags checks. A conversion failure retains
 * the error code supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE
 * INTEGER} for a noninteger passed to Tcl_GetIntFromObj.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_State_Seq_Size_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3 && objc != 5) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceId ?-flags none|partial_only?");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    int id;
    if (GetExactIntFromObj(interp, objv[2], &id) != TCL_OK)
        return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, id)) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("sequence ID is outside this context's n_seq_max", -1));
        return TCL_ERROR;
    }
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Cannot query sequence state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    llama_state_seq_flags flags;
    if (ParseNativeStateFlagsOption(interp, objc, objv, 3, &flags) != TCL_OK)
        return TCL_ERROR;
    LlamaOperation operation(state);
    const size_t size = llama_state_seq_get_size_ext(state->ctx, (llama_seq_id)id, flags);
    if (!size || size > (size_t)std::numeric_limits<Tcl_WideInt>::max()) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Could not determine native sequence state size", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)size));
    return TCL_OK;
}

/**
 * @brief Export native bytes through llama::state_seq_get handle sequenceId ?-flags value?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Three words, or five with flags.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK A Tcl byte array for the native sequence state.
 * @retval TCL_ERROR Invalid arity, handle, ID, flags, pending KV edit, or checked export
 *     failure.
 *
 * Accepts an unregistered slot. Flags match state_seq_size.
 * The pinned byte format contains a header and source sequence ID with the
 * selected memory. Its length must be positive and fit the Tcl int limit.
 * Tcl copies the exact bytes. Binding options, sampler history and cached
 * logits are outside this format.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the sequence ID before the slot and flags checks. A conversion failure retains
 * the error code supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE
 * INTEGER} for a noninteger passed to Tcl_GetIntFromObj.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_State_Seq_Get_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3 && objc != 5) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceId ?-flags none|partial_only?");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    int id;
    if (GetExactIntFromObj(interp, objv[2], &id) != TCL_OK)
        return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, id)) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("sequence ID is outside this context's n_seq_max", -1));
        return TCL_ERROR;
    }
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Cannot read sequence state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    llama_state_seq_flags flags;
    if (ParseNativeStateFlagsOption(interp, objc, objv, 3, &flags) != TCL_OK)
        return TCL_ERROR;
    LlamaOperation operation(state);
    try {
        const size_t size = llama_state_seq_get_size_ext(state->ctx, (llama_seq_id)id, flags);
        if (!size || size > (size_t)std::numeric_limits<int>::max()) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("native sequence state exceeds Tcl 8.6 byte-array capacity", -1));
            return TCL_ERROR;
        }
        std::vector<uint8_t> bytes(size);
        const size_t written = llama_state_seq_get_data_ext(
            state->ctx, bytes.data(), bytes.size(), (llama_seq_id)id, flags);
        if (written != size) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("llama.cpp returned an unexpected sequence-state size", -1));
            return TCL_ERROR;
        }
        return SetNativeBytesResult(interp, bytes);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
}

/**
 * @brief Import bytes through llama::state_seq_set handle destinationSequenceId byteArray ?-flags
 *     value?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Four words, or six with flags.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK A Tcl wide integer reporting exactly the input bytes consumed.
 * @retval TCL_ERROR Invalid arity, handle, destination, bytes, flags, pending KV edit, or
 *     checked import failure.
 *
 * Borrows the nonempty byte array. Clones the active native context before
 * restoring the specified destination slot, which need not be registered.
 * The pinned native reader interprets the header and maps state to the
 * destination ID. Complete byte consumption is required.
 *
 * For full, position-compatible state on a previously synchronized handle,
 * updates the destination metadata, including registering an unregistered
 * destination when it publishes a position. The applicable sampler is fresh.
 * Independent sampling needs new prefill to obtain cached logits. Partial
 * imports or unproven native prefixes put the result in native-only mode.
 * The sequence format does not identify the producing model weights.
 * The active context is preserved on checked preparation failures.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the destination ID before the slot and flags checks. Tcl_GetByteArrayFromObj
 * obtains the input bytes without a conversion error return. A conversion failure retains the
 * error code supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE INTEGER}
 * for a noninteger passed to Tcl_GetIntFromObj.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Validate the destination, flags, binary representation and pending state.
 * - P2. Apply native bytes to the temporary clone and require exact consumption.
 * - P3. Prepare destination continuation metadata and samplers if eligible.
 * - P4. Transfer the context with its destination metadata or native-only status.
 */
static int Llama_State_Seq_Set_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 4 && objc != 6) {
        Tcl_WrongNumArgs(
            interp, 1, objv, "handle destinationSequenceId byteArray ?-flags none|partial_only?");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    // --- P1. Validate the destination, flags, binary representation and pending state
    int dest;
    if (GetExactIntFromObj(interp, objv[2], &dest) != TCL_OK)
        return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, dest)) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("destination sequence ID is outside this context's n_seq_max", -1));
        return TCL_ERROR;
    }
    llama_state_seq_flags flags;
    if (ParseNativeStateFlagsOption(interp, objc, objv, 4, &flags) != TCL_OK)
        return TCL_ERROR;
    int byte_count = 0;
    unsigned char *source = Tcl_GetByteArrayFromObj(objv[3], &byte_count);
    if (byte_count <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("native sequence state must not be empty", -1));
        return TCL_ERROR;
    }
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Cannot restore sequence state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    LlamaOperation operation(state);
    NativeContextPtr context = CloneNativeContext(state);
    if (!context) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Failed to clone context for native sequence-state restore", -1));
        return TCL_ERROR;
    }
    // --- P2. Apply native bytes to the temporary clone and require exact consumption
    size_t read = 0;
    try {
        read = llama_state_seq_set_data_ext(
            context.get(), source, (size_t)byte_count, (llama_seq_id)dest, flags);
    } catch (const std::exception &error) {
        Tcl_SetObjResult(interp,
            Tcl_ObjPrintf(
                "llama.cpp raised while restoring native sequence state: %s", error.what()));
        return TCL_ERROR;
    } catch (...) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "llama.cpp raised an unknown error while restoring native sequence state", -1));
        return TCL_ERROR;
    }
    if (read != (size_t)byte_count) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("llama.cpp rejected or incompletely read native sequence state", -1));
        return TCL_ERROR;
    }
    // --- P3. Prepare destination continuation metadata and samplers if eligible
    int next_position = 0;
    llama_sampler *fresh_handle_sampler = NULL;
    std::unique_ptr<SequenceSampling> fresh_sequence_sampler;
    const int continuation_status = PrepareSequenceContinuation(state,
        context.get(),
        dest,
        flags,
        0,
        false,
        &next_position,
        &fresh_handle_sampler,
        &fresh_sequence_sampler);
    if (continuation_status < 0) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "Could not prepare fresh sampler for native sequence continuation", -1));
        return TCL_ERROR;
    }
    // --- P4. Transfer the context with its destination metadata or native-only status
    ReplaceContextWithNativeSequenceState(state,
        context.release(),
        continuation_status == 1,
        dest,
        next_position,
        fresh_handle_sampler,
        &fresh_sequence_sampler);
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)read));
    return TCL_OK;
}

/**
 * @brief Write a native sequence file through llama::state_seq_save_file handle sequenceId path
 *     tokens.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly five command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK Native file bytes written, as a Tcl wide integer.
 * @retval TCL_ERROR Invalid arity, handle, ID, path, tokens, pending KV edit, or failed or
 *     unrepresentable write.
 *
 * A slot ID is sufficient, without binding registration. The token list is
 * supplied by the caller and limited to native per-sequence token capacity.
 * The pinned writer stores the session header, tokens and full sequence
 * memory. It opens the target for direct write and truncation. Its byte count
 * is checked after the file operation. Live inference state is retained.
 *
 * @par Allocation failure
 * If allocating the token vector in ParseNativeTokens fails, that helper catches std::bad_alloc,
 * sets "Memory allocation failed", and returns TCL_ERROR. The command propagates the error
 * before calling the native file writer.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the sequence ID. ParseNativeTokens propagates list and integer conversion errors
 * before the native save. A conversion failure retains the error code supplied by Tcl, if set.
 * Tcl error codes on these paths include {TCL VALUE INTEGER} for a noninteger passed to
 * Tcl_GetIntFromObj; {TCL VALUE LIST BRACE} for an unmatched opening brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_State_Seq_Save_File_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 5) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceId path tokens");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    int id;
    if (GetExactIntFromObj(interp, objv[2], &id) != TCL_OK)
        return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, id)) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("sequence ID is outside this context's n_seq_max", -1));
        return TCL_ERROR;
    }
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Cannot save sequence state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    const char *path;
    if (CheckNativeStatePath(interp, objv[3], &path) != TCL_OK)
        return TCL_ERROR;
    std::vector<llama_token> tokens;
    if (ParseNativeTokens(interp, state, objv[4], (int)llama_n_ctx_seq(state->ctx), &tokens) !=
        TCL_OK)
        return TCL_ERROR;
    LlamaOperation operation(state);
    const size_t written = llama_state_seq_save_file(
        state->ctx, path, (llama_seq_id)id, tokens.empty() ? NULL : tokens.data(), tokens.size());
    if (!written) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("llama.cpp failed to save native sequence-state file", -1));
        return TCL_ERROR;
    }
    if (written > (size_t)std::numeric_limits<Tcl_WideInt>::max()) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("native sequence-state file size exceeds Tcl integer range", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)written));
    return TCL_OK;
}

/**
 * @brief Load a sequence file through llama::state_seq_load_file handle destinationSequenceId
 *     path.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly four command words.
 * @param[in,out] objv Borrowed command words. Tcl may cache parsed representations.
 * @retval TCL_OK A Tcl dictionary with bytes_read, tokens, and token_count.
 * @retval TCL_ERROR Invalid arity, handle, destination, path, pending KV edit, file or
 *     preparation failure.
 *
 * Loads full native sequence memory into a clone of the active context.
 * The file tokens are bounded by native per-sequence capacity and checked
 * against the destination vocabulary. bytes_read is the engine's consumed
 * file count. The pinned sequence loader may return before end of file.
 * It has a different header from the whole-context file format.
 *
 * Eligible continuation requires a previously synchronized handle with
 * a proven native prefix and a file token count matching the new next
 * position. It installs destination metadata and any fresh sampler, with
 * independent cached logits initially empty. Ineligible success installs
 * native-only state. Checked failures before the transfer preserve active
 * inference. The token list is returned for the caller's use.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the destination ID before slot and file validation. A conversion failure retains
 * the error code supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE
 * INTEGER} for a noninteger passed to Tcl_GetIntFromObj.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Validate destination and path, then clone native state.
 * - P2. Load full sequence memory and validate count, byte range and token IDs.
 * - P3. Prepare continuation when the file count matches the proven prefix.
 * - P4. Build the byte and token result, then install the context.
 */
static int Llama_State_Seq_Load_File_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 4) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle destinationSequenceId path");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    // --- P1. Validate destination and path, then clone native state
    int dest;
    if (GetExactIntFromObj(interp, objv[2], &dest) != TCL_OK)
        return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, dest)) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("destination sequence ID is outside this context's n_seq_max", -1));
        return TCL_ERROR;
    }
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Cannot restore sequence state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    const char *path;
    if (CheckNativeStatePath(interp, objv[3], &path) != TCL_OK)
        return TCL_ERROR;
    LlamaOperation operation(state);
    NativeContextPtr context = CloneNativeContext(state);
    if (!context) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Failed to clone context for native sequence-file restore", -1));
        return TCL_ERROR;
    }
    try {
        // --- P2. Load full sequence memory and validate count, byte range and token IDs
        std::vector<llama_token> tokens((size_t)llama_n_ctx_seq(state->ctx));
        size_t count = 0;
        const size_t read = llama_state_seq_load_file(
            context.get(), path, (llama_seq_id)dest, tokens.data(), tokens.size(), &count);
        if (!read || count > tokens.size()) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("llama.cpp failed to load native sequence-state file", -1));
            return TCL_ERROR;
        }
        if (read > (size_t)std::numeric_limits<Tcl_WideInt>::max()) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("native sequence-state file size exceeds Tcl integer range", -1));
            return TCL_ERROR;
        }
        tokens.resize(count);
        if (!NativeTokensValid(state, tokens)) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "native sequence file contains token IDs outside this model vocabulary", -1));
            return TCL_ERROR;
        }
        // --- P3. Prepare continuation when the file count and native bounds agree
        int next_position = 0;
        llama_sampler *fresh_handle_sampler = NULL;
        std::unique_ptr<SequenceSampling> fresh_sequence_sampler;
        const int continuation_status = PrepareSequenceContinuation(state,
            context.get(),
            dest,
            LLAMA_STATE_SEQ_FLAGS_NONE,
            count,
            true,
            &next_position,
            &fresh_handle_sampler,
            &fresh_sequence_sampler);
        if (continuation_status < 0) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "Could not prepare fresh sampler for native sequence-file continuation", -1));
            return TCL_ERROR;
        }
        // --- P4. Build the byte and token result, then install the context
        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_Obj *token_list = Tcl_NewListObj(0, NULL);
        for (llama_token token : tokens)
            Tcl_ListObjAppendElement(interp, token_list, Tcl_NewIntObj(token));
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("bytes_read", -1),
            Tcl_NewWideIntObj((Tcl_WideInt)read));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("tokens", -1), token_list);
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("token_count", -1),
            Tcl_NewWideIntObj((Tcl_WideInt)count));
        ReplaceContextWithNativeSequenceState(state,
            context.release(),
            continuation_status == 1,
            dest,
            next_position,
            fresh_handle_sampler,
            &fresh_sequence_sampler);
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
}

// ---------- Initialization options ----------

/**
 * @brief Hold parsed model and context settings before creating native resources.
 * The extra context parameters start from the pinned engine defaults.
 * Explicit switches are tracked separately so omission can preserve native
 * defaults. Device handles are borrowed from the backend registry. Split
 * weights and metadata overrides are owned until copied into the model owner.
 */
struct InitOptions {
    /** @brief Context parameter template initialized by the engine. */
    llama_context_params extra = llama_context_default_params();
    /** @brief Whether flash_attn_type was supplied. */
    bool flash_type_set = false;
    /** @brief Whether devices was supplied, including an empty list. */
    bool devices_set = false;
    /** @brief Whether tensor_split was supplied. */
    bool tensor_split_set = false;
    /** @brief Borrowed backend devices in caller-specified order. */
    std::vector<ggml_backend_dev_t> devices;
    /** @brief Owned nonnegative relative weights for selected devices. */
    std::vector<float> tensor_split;
    /** @brief Owned typed metadata overrides before adding the terminator. */
    std::vector<llama_model_kv_override> overrides;
    int use_extra_bufts, ///< Extra buffer types, or -1 to keep the engine default.
        no_host, ///< Host buffer policy, or -1 to keep the engine default.
        load_mtp, ///< Model MTP load switch, or -1 to keep the engine default.
        op_offload, ///< Operation offload, or -1 to keep the engine default.
        swa_full, ///< Full SWA cache switch, or -1 to keep the engine default.
        kv_unified; ///< Unified KV switch, or -1 to keep the engine default.
    int split_mode, ///< Native split enum, or -1 to keep the engine default.
        load_mode, ///< Native load enum, with -2 retaining the engine default.
        lazy_mode; ///< Native lazy load enum, or -1 to keep the engine default.
    /** @brief Per-sequence sampler enable flag, initially false. */
    int sequence_sampling;
    /** @brief Requested sequence slots, initially one. */
    int n_seq_max;
    /** @brief Inference thread count, or zero for the engine default. */
    int n_threads;
    /** @brief Batch thread count, or zero for the engine default. */
    int n_threads_batch;
    /** @brief Requested maximum batch tokens, initially 2048. */
    int n_batch;
    /** @brief Requested microbatch tokens, or zero for the native default capped by batch. */
    int n_ubatch;
    /** @brief Requested offloaded layers, with -2 retaining the engine default. */
    int n_gpu_layers;
    /** @brief Device index, or -1 to keep the engine default. */
    int main_gpu;
    /** @brief Tensor validation switch, or -1 to keep the engine default. */
    int check_tensors;
    /** @brief KV offload switch, or -1 to keep the engine default. */
    int offload_kqv;
    /** @brief Boolean shorthand for attention mode, initially unset (-1). */
    int flash_attn;
    /**
     * @brief Initialize native defaults, omission sentinels, and binding limits.
     * The lists start empty. The requested batch has 2048 token slots, with
     * one sequence and independent sequence sampling disabled. Thread and
     * microbatch zero values defer to defaults. Unset flags leave the engine
     * parameters unchanged until a caller explicitly supplies a value.
     */
    InitOptions()
        : use_extra_bufts(-1), no_host(-1), load_mtp(-1), op_offload(-1), swa_full(-1),
          kv_unified(-1), split_mode(-1), load_mode(-2), lazy_mode(-1), sequence_sampling(0),
          n_seq_max(1), n_threads(0), n_threads_batch(0), n_batch(2048), n_ubatch(0),
          n_gpu_layers(-2), main_gpu(-1), check_tensors(-1), offload_kqv(-1), flash_attn(-1) {
    }
};

/** @brief Select which initialization option family a command may accept. */
enum InitOptionScope {
    INIT_OPTIONS_ALL,     ///< Combined model and context options for legacy init.
    INIT_OPTIONS_MODEL,   ///< Model-loading options only.
    INIT_OPTIONS_CONTEXT ///< Context creation options only.
};

/**
 * @brief Parse and validate a Tcl initialization dictionary.
 * @param[in,out] interp Interpreter used for conversion and diagnostics.
 * @param[in,out] obj Borrowed Tcl key-value list, which may acquire parsed forms.
 * @param[in,out] options Writable candidate populated in place.
 * @param[in] scope Allowed option family. Defaults to combined scope.
 * @param[in] embedding_context Whether attention and pooling use embedding names.
 *                              Defaults to false.
 * @retval TCL_OK The candidate passed validation.
 * @retval TCL_ERROR Invalid input, duplicate or misplaced option, incompatible
 *                   settings, or caught standard exception.
 * @pre Start with freshly defaulted options. Discard the candidate on failure
 *      because earlier keys may already be applied.
 *
 * @par Values and limits
 * Thread counts are 1 through 256; batch and microbatch are 1 through 2048
 * tokens. Sequence count is 1 through 64 and cannot exceed the batch.
 * Independent sampling requires more than one sequence. Explicit output
 * limits and YaRN original context use a nonnegative converted Tcl int.
 * The total output limit is zero (automatic) or between sequence count and batch.
 * Numeric ranges are tested after Tcl conversion. KV storage is f16 or f32.
 * RoPE scaling accepts -1, 0, 1 and 2. RoPE and YaRN values must fit float32,
 * without nonzero values rounding to zero. RoPE base is zero or greater
 * than one and frequency scale is nonnegative. YaRN attention and beta
 * values must be nonzero. Flash type is -1, 0 or 1,
 * mutually exclusive with the Boolean shorthand. Generation accepts attention
 * and pooling values -1 and 0. Embeddings accept named modes, with model and
 * default both selecting unspecified. Attention can be causal or non_causal.
 * Pooling names are none, mean, cls, last and rank.
 *
 * Model loading accepts GPU layers -1 through 999, split mode 0 through 3,
 * load mode -1 through 4 and lazy mode 0 through 2. The main device index is
 * bounded by the native device limit and by the selected list when present.
 * Devices are distinct registry handles. Split weights are finite nonnegative
 * float32 values, one per explicitly selected device, with a float32-bounded
 * total. Split weights are disallowed with split mode zero. Tensor mode
 * requires a non-CPU device. Metadata overrides have unique
 * keys of 1 through 127 Tcl string bytes and types int, float, bool or str.
 * Integers are signed decimal int64; floats must be finite; strings use at
 * most 127 bytes. Keys and values pass the local containsNul helper, which
 * borrows a Tcl object and examines its Unicode representation for U+0000.
 *
 * @par Processing flow
 * - P1. Validate key-value pairs, reject duplicates, and apply option scope.
 * - P2. Parse device, split and typed metadata lists.
 * - P3. Convert scalar context and model options.
 * - P4. Validate cross-option and native device constraints.
 */
static int ParseInitOptions(Tcl_Interp *interp,
    Tcl_Obj *obj,
    InitOptions *options,
    InitOptionScope scope = INIT_OPTIONS_ALL,
    bool embedding_context = false) {
    try {
    // --- P1. Validate key-value pairs, reject duplicates, and apply option scope
    int count;
    Tcl_Obj **items;
    std::vector<std::string> seen;
    if (Tcl_ListObjGetElements(interp, obj, &count, &items) != TCL_OK) return TCL_ERROR;
    if (count % 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("-options must be a key-value dictionary", -1));
        return TCL_ERROR;
    }
    for (int i = 0; i < count; i += 2) {
        const char *key = Tcl_GetString(items[i]);
        for (size_t j = 0; j < seen.size(); ++j) {
            if (seen[j] == key) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate initialization option \"%s\"", key));
                return TCL_ERROR;
            }
        }
        seen.push_back(key);
        const bool model_option = strcmp(key, "n_gpu_layers") == 0 ||
            strcmp(key, "main_gpu") == 0 || strcmp(key, "check_tensors") == 0 ||
            strcmp(key,"use_extra_bufts")==0 || strcmp(key,"no_host")==0 || strcmp(key,"load_mtp")==0 ||
            strcmp(key,"split_mode")==0 || strcmp(key,"load_mode")==0 || strcmp(key,"lazy_mode")==0 ||
            !strcmp(key,"devices") || !strcmp(key,"tensor_split") || !strcmp(key,"kv_overrides");
        if ((scope == INIT_OPTIONS_MODEL && !model_option) ||
            (scope == INIT_OPTIONS_CONTEXT && model_option)) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                "initialization option \"%s\" belongs to the %s configuration",
                key, model_option ? "model" : "context"));
            return TCL_ERROR;
        }
        // --- P2. Parse device, split and typed metadata lists
        if (!strcmp(key,"devices")) {
            int n; Tcl_Obj **ids;
            if (Tcl_ListObjGetElements(interp,items[i+1],&n,&ids)!=TCL_OK) return TCL_ERROR;
            if (n>llama_max_devices()) { Tcl_SetObjResult(interp,Tcl_NewStringObj("too many selected devices",-1));return TCL_ERROR; }
            for (int j=0;j<n;++j) {
                int index;
                if(GetExactIntFromObj(interp,ids[j],&index)!=TCL_OK)return TCL_ERROR;
                if(index<0 || (size_t)index>=ggml_backend_dev_count()) {Tcl_SetObjResult(interp,Tcl_NewStringObj("device index outside llama::devices enumeration",-1));return TCL_ERROR;}
                ggml_backend_dev_t dev=ggml_backend_dev_get(index);
                if(std::find(options->devices.begin(),options->devices.end(),dev)!=options->devices.end()){Tcl_SetObjResult(interp,Tcl_NewStringObj("duplicate selected device",-1));return TCL_ERROR;}
                options->devices.push_back(dev);
            }
            options->devices_set=true;
            continue;
        }
        if (!strcmp(key,"tensor_split")) {
            int n;Tcl_Obj **weights;
            if(Tcl_ListObjGetElements(interp,items[i+1],&n,&weights)!=TCL_OK)return TCL_ERROR;
            if(n<1 || n>llama_max_devices()){Tcl_SetObjResult(interp,Tcl_NewStringObj("tensor_split requires 1..llama_max_devices components",-1));return TCL_ERROR;}
            for(int j=0;j<n;++j){
                double weight;
                if(Tcl_GetDoubleFromObj(interp,weights[j],&weight)!=TCL_OK)return TCL_ERROR;
                if(!std::isfinite(weight)||weight<0 || weight>std::numeric_limits<float>::max()){Tcl_SetObjResult(interp,Tcl_NewStringObj("tensor_split weights must be finite nonnegative float32 numbers",-1));return TCL_ERROR;}
                options->tensor_split.push_back((float)weight);
            }
            options->tensor_split_set=true;
            continue;
        }
        if (!strcmp(key,"kv_overrides")) {
            int n;Tcl_Obj **records;
            if(Tcl_ListObjGetElements(interp,items[i+1],&n,&records)!=TCL_OK)return TCL_ERROR;
            for(int j=0;j<n;++j){
                int len;Tcl_Obj **record;
                if(Tcl_ListObjGetElements(interp,records[j],&len,&record)!=TCL_OK)return TCL_ERROR;
                if(len!=3){Tcl_SetObjResult(interp,Tcl_NewStringObj("each kv_override must be {key int|float|bool|str value}",-1));return TCL_ERROR;}
                llama_model_kv_override entry={};
                /* Function: containsNul
                 * Borrows obj while scanning the Tcl Unicode representation.
                 * Returns true when a code unit is U+0000. Tcl may cache that representation.
                 */
                auto containsNul=[](Tcl_Obj *obj) {
                    int len;const Tcl_UniChar *chars=Tcl_GetUnicodeFromObj(obj,&len);
                    for(int k=0;k<len;++k)if(chars[k]==0)return true;
                    return false;
                };
                if(containsNul(record[0]) || containsNul(record[2])){
                    Tcl_SetObjResult(interp,Tcl_NewStringObj("metadata overrides cannot contain NUL characters",-1));return TCL_ERROR;
                }
                int bytes;const char *name=Tcl_GetStringFromObj(record[0],&bytes);
                if(bytes<1 || bytes>= (int)sizeof(entry.key) || (int)strlen(name)!=bytes){Tcl_SetObjResult(interp,Tcl_NewStringObj("override keys require 1..127 non-NUL UTF-8 bytes",-1));return TCL_ERROR;}
                for(const auto &old:options->overrides)if(!strcmp(old.key,name)){Tcl_SetObjResult(interp,Tcl_NewStringObj("duplicate metadata override key",-1));return TCL_ERROR;}
                memcpy(entry.key,name,bytes);
                const char *type=Tcl_GetString(record[1]);
                if(!strcmp(type,"int")){
                    const char *text=Tcl_GetString(record[2]);
                    bool negative=*text=='-'; if(*text=='-'||*text=='+')++text;
                    uint64_t magnitude=0,limit=(uint64_t)std::numeric_limits<int64_t>::max()+(negative?1:0);
                    bool valid=*text!=0;
                    for(;*text;++text){
                        if(*text<'0'||*text>'9'||magnitude>(limit-(uint64_t)(*text-'0'))/10){valid=false;break;}
                        magnitude=magnitude*10+(*text-'0');
                    }
                    if(!valid){Tcl_SetObjResult(interp,Tcl_NewStringObj("override int requires a signed decimal int64 value",-1));return TCL_ERROR;}
                    entry.tag=LLAMA_KV_OVERRIDE_TYPE_INT;
                    entry.val_i64=negative ? -(int64_t)(magnitude- (magnitude?1:0))-(magnitude?1:0) : (int64_t)magnitude;
                }else if(!strcmp(type,"float")){
                    double value;if(Tcl_GetDoubleFromObj(interp,record[2],&value)!=TCL_OK)return TCL_ERROR;
                    if(!std::isfinite(value)){Tcl_SetObjResult(interp,Tcl_NewStringObj("override float must be finite",-1));return TCL_ERROR;}
                    entry.tag=LLAMA_KV_OVERRIDE_TYPE_FLOAT;entry.val_f64=value;
                }else if(!strcmp(type,"bool")){
                    int value;if(Tcl_GetBooleanFromObj(interp,record[2],&value)!=TCL_OK)return TCL_ERROR;
                    entry.tag=LLAMA_KV_OVERRIDE_TYPE_BOOL;entry.val_bool=value;
                }else if(!strcmp(type,"str")){
                    const char *value=Tcl_GetStringFromObj(record[2],&bytes);
                    if(bytes>= (int)sizeof(entry.val_str) || (int)strlen(value)!=bytes){Tcl_SetObjResult(interp,Tcl_NewStringObj("override strings require at most 127 non-NUL UTF-8 bytes",-1));return TCL_ERROR;}
                    entry.tag=LLAMA_KV_OVERRIDE_TYPE_STR;memcpy(entry.val_str,value,bytes);
                }else{Tcl_SetObjResult(interp,Tcl_NewStringObj("override type must be int, float, bool or str",-1));return TCL_ERROR;}
                options->overrides.push_back(entry);
            }
            continue;
        }
        // --- P3. Convert scalar context and model options
        uint32_t *unsigned_target=NULL;
        if(!strcmp(key,"n_outputs_max"))unsigned_target=&options->extra.n_outputs_max;
        if(!strcmp(key,"n_outputs_max_per_seq"))unsigned_target=&options->extra.n_outputs_max_per_seq;
        if(!strcmp(key,"yarn_orig_ctx"))unsigned_target=&options->extra.yarn_orig_ctx;
        if(unsigned_target){
            int value;
            if(GetExactIntFromObj(interp,items[i+1],&value)!=TCL_OK)return TCL_ERROR;
            if(value<0){Tcl_SetObjResult(interp,Tcl_NewStringObj("context size/output values must be nonnegative int32",-1));return TCL_ERROR;}
            *unsigned_target=(uint32_t)value;continue;
        }
        float *float_target=NULL;
        if(!strcmp(key,"rope_freq_base"))float_target=&options->extra.rope_freq_base;
        if(!strcmp(key,"rope_freq_scale"))float_target=&options->extra.rope_freq_scale;
        if(!strcmp(key,"yarn_ext_factor"))float_target=&options->extra.yarn_ext_factor;
        if(!strcmp(key,"yarn_attn_factor"))float_target=&options->extra.yarn_attn_factor;
        if(!strcmp(key,"yarn_beta_fast"))float_target=&options->extra.yarn_beta_fast;
        if(!strcmp(key,"yarn_beta_slow"))float_target=&options->extra.yarn_beta_slow;
        if(float_target){
            double value;
            if(Tcl_GetDoubleFromObj(interp,items[i+1],&value)!=TCL_OK)return TCL_ERROR;
            const bool rope=!strncmp(key,"rope_",5);
            if(!std::isfinite(value)||fabs(value)>std::numeric_limits<float>::max() ||
                (rope&&value<0) || (!strcmp(key,"rope_freq_base")&&value!=0&&value<=1) ||
                (!rope&&strcmp(key,"yarn_ext_factor")&&value==0)){
                Tcl_SetObjResult(interp,Tcl_NewStringObj("invalid finite RoPE/YaRN value: base must be 0 or >1; scale nonnegative; YaRN attention/beta nonzero (negative selects model defaults)",-1));return TCL_ERROR;
            }
            float converted=(float)value;
            if(value!=0 && converted==0){Tcl_SetObjResult(interp,Tcl_NewStringObj("context float underflows float32",-1));return TCL_ERROR;}
            *float_target=converted;continue;
        }
        if(!strcmp(key,"rope_scaling_type") || !strcmp(key,"attention_type") || !strcmp(key,"pooling_type") || !strcmp(key,"flash_attn_type")){
            int value;
            if (embedding_context &&
                (!strcmp(key, "attention_type") || !strcmp(key, "pooling_type"))) {
                const char *name = Tcl_GetString(items[i + 1]);
                if (!strcmp(key, "attention_type")) {
                    if (!strcmp(name, "model") || !strcmp(name, "default")) value = LLAMA_ATTENTION_TYPE_UNSPECIFIED;
                    else if (!strcmp(name, "causal")) value = LLAMA_ATTENTION_TYPE_CAUSAL;
                    else if (!strcmp(name, "non_causal")) value = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
                    else { Tcl_SetObjResult(interp, Tcl_NewStringObj("attention_type must be model, causal, or non_causal", -1)); return TCL_ERROR; }
                } else {
                    if (!strcmp(name, "model") || !strcmp(name, "default")) value = LLAMA_POOLING_TYPE_UNSPECIFIED;
                    else if (!strcmp(name, "none")) value = LLAMA_POOLING_TYPE_NONE;
                    else if (!strcmp(name, "mean")) value = LLAMA_POOLING_TYPE_MEAN;
                    else if (!strcmp(name, "cls")) value = LLAMA_POOLING_TYPE_CLS;
                    else if (!strcmp(name, "last")) value = LLAMA_POOLING_TYPE_LAST;
                    else if (!strcmp(name, "rank")) value = LLAMA_POOLING_TYPE_RANK;
                    else { Tcl_SetObjResult(interp, Tcl_NewStringObj("pooling_type must be model, none, mean, cls, last, or rank", -1)); return TCL_ERROR; }
                }
            } else if (GetExactIntFromObj(interp, items[i+1], &value) != TCL_OK) {
                return TCL_ERROR;
            }
            if(!strcmp(key,"rope_scaling_type")){
                if(value< -1||value>2){Tcl_SetObjResult(interp,Tcl_NewStringObj("rope_scaling_type supports -1 unspecified, 0 none, 1 linear, 2 yarn; LongRoPE remains unverified",-1));return TCL_ERROR;}
                options->extra.rope_scaling_type=(llama_rope_scaling_type)value;
            }else if(!strcmp(key,"flash_attn_type")){
                if(value< -1||value>1){Tcl_SetObjResult(interp,Tcl_NewStringObj("flash_attn_type must be -1, 0 or 1",-1));return TCL_ERROR;}
                options->extra.flash_attn_type=(llama_flash_attn_type)value;options->flash_type_set=true;
            }else{
                if (!embedding_context && value != -1 && value != 0) {
                    Tcl_SetObjResult(interp,Tcl_NewStringObj("this inference binding supports only unspecified (-1) or causal attention / no pooling (0)",-1));return TCL_ERROR;
                }
                if (embedding_context && !strcmp(key, "pooling_type") &&
                    (value < LLAMA_POOLING_TYPE_UNSPECIFIED || value > LLAMA_POOLING_TYPE_RANK)) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("pooling_type is outside the pinned llama.cpp enum", -1)); return TCL_ERROR;
                }
                if (embedding_context && !strcmp(key, "attention_type") &&
                    (value < LLAMA_ATTENTION_TYPE_UNSPECIFIED || value > LLAMA_ATTENTION_TYPE_NON_CAUSAL)) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("attention_type is outside the pinned llama.cpp enum", -1)); return TCL_ERROR;
                }
                if(!strcmp(key,"attention_type"))options->extra.attention_type=(llama_attention_type)value;
                else options->extra.pooling_type=(enum llama_pooling_type)value;
            }
            continue;
        }
        if(!strcmp(key,"type_k")||!strcmp(key,"type_v")){
            const char *value=Tcl_GetString(items[i+1]);
            ggml_type type;
            if(!strcmp(value,"f16"))type=GGML_TYPE_F16;
            else if(!strcmp(value,"f32"))type=GGML_TYPE_F32;
            else{Tcl_SetObjResult(interp,Tcl_NewStringObj("KV storage type supports f16 or f32; quantized/BF16 cache types remain unverified",-1));return TCL_ERROR;}
            if(!strcmp(key,"type_k"))options->extra.type_k=type;else options->extra.type_v=type;
            continue;
        }
        if(!strcmp(key,"no_perf")){
            int value;if(Tcl_GetBooleanFromObj(interp,items[i+1],&value)!=TCL_OK)return TCL_ERROR;
            options->extra.no_perf=value;continue;
        }
        int value;
        int *boolean_target = NULL;
        if (!strcmp(key,"use_extra_bufts")) boolean_target=&options->use_extra_bufts;
        if (!strcmp(key,"no_host")) boolean_target=&options->no_host;
        if (!strcmp(key,"load_mtp")) boolean_target=&options->load_mtp;
        if (!strcmp(key,"op_offload")) boolean_target=&options->op_offload;
        if (!strcmp(key,"swa_full")) boolean_target=&options->swa_full;
        if (!strcmp(key,"kv_unified")) boolean_target=&options->kv_unified;
        if (boolean_target) {
            if(Tcl_GetBooleanFromObj(interp,items[i+1],boolean_target)!=TCL_OK)return TCL_ERROR;
            continue;
        }
        if (strcmp(key, "check_tensors") == 0 || strcmp(key, "offload_kqv") == 0 ||
            strcmp(key, "flash_attn") == 0 || strcmp(key, "sequence_sampling") == 0) {
            if (Tcl_GetBooleanFromObj(interp, items[i + 1], &value) != TCL_OK) return TCL_ERROR;
            if (strcmp(key, "check_tensors") == 0) options->check_tensors = value;
            else if (strcmp(key, "offload_kqv") == 0) options->offload_kqv = value;
            else if (strcmp(key, "sequence_sampling") == 0) options->sequence_sampling = value;
            else options->flash_attn = value;
        } else {
            int minimum = 1;
            int maximum = 2048;
            int32_t *target = NULL;
            if (!strcmp(key,"split_mode")) {minimum=0;maximum=3;target=(int32_t *)&options->split_mode;}
            else if (!strcmp(key,"load_mode")) {minimum=-1;maximum=4;target=(int32_t *)&options->load_mode;}
            else if (!strcmp(key,"lazy_mode")) {minimum=0;maximum=2;target=(int32_t *)&options->lazy_mode;}
            else if (strcmp(key, "n_threads") == 0) { maximum = 256; target = (int32_t *)&options->n_threads; }
            else if (strcmp(key, "n_threads_batch") == 0) { maximum = 256; target = (int32_t *)&options->n_threads_batch; }
            else if (strcmp(key, "n_batch") == 0) target = (int32_t *)&options->n_batch;
            else if (strcmp(key, "n_seq_max") == 0) { maximum = 64; target = (int32_t *)&options->n_seq_max; }
            else if (strcmp(key, "n_ubatch") == 0) target = (int32_t *)&options->n_ubatch;
            else if (strcmp(key, "n_gpu_layers") == 0) { minimum = -1; maximum = 999; target = (int32_t *)&options->n_gpu_layers; }
            else if (strcmp(key, "main_gpu") == 0) { minimum = 0; maximum = llama_max_devices()-1; target = (int32_t *)&options->main_gpu; }
            else {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown initialization option \"%s\"", key));
                return TCL_ERROR;
            }
            if (GetExactIntFromObj(interp, items[i + 1], &value) != TCL_OK) return TCL_ERROR;
            if (value < minimum || value > maximum) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("option \"%s\" must be between %d and %d", key, minimum, maximum));
                return TCL_ERROR;
            }
            *target = value;
        }
    }
    // --- P4. Validate cross-option and native device constraints
    if (options->n_ubatch && options->n_ubatch > options->n_batch) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("n_ubatch cannot exceed n_batch", -1));
        return TCL_ERROR;
    }
    if (options->n_seq_max > options->n_batch) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "n_batch must be at least n_seq_max for multi-sequence contexts", -1));
        return TCL_ERROR;
    }
    if (options->sequence_sampling && options->n_seq_max == 1) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("sequence_sampling requires n_seq_max greater than 1", -1)); return TCL_ERROR;
    }
    const uint32_t output_limit=options->extra.n_outputs_max?options->extra.n_outputs_max:(uint32_t)options->n_batch;
    if(output_limit>(uint32_t)options->n_batch || output_limit<(uint32_t)options->n_seq_max){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("n_outputs_max must be 0 or between n_seq_max and n_batch",-1));return TCL_ERROR;
    }
    if(options->flash_type_set && options->flash_attn>=0){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("flash_attn and flash_attn_type cannot be combined",-1));return TCL_ERROR;
    }
    if(options->tensor_split_set && (!options->devices_set || options->devices.size()!=options->tensor_split.size())){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("tensor_split requires explicit devices and one weight per selected device",-1));return TCL_ERROR;
    }
    if(options->tensor_split_set){
        double sum=0;for(float value:options->tensor_split)sum+=value;
        if(sum>std::numeric_limits<float>::max()){
            Tcl_SetObjResult(interp,Tcl_NewStringObj("tensor_split total exceeds finite float32 range",-1));return TCL_ERROR;
        }
    }
    if(options->tensor_split_set && options->split_mode==LLAMA_SPLIT_MODE_NONE){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("tensor_split is incompatible with split_mode none (0)",-1));return TCL_ERROR;
    }
    if(options->devices_set && options->main_gpu>=0 && (size_t)options->main_gpu>=options->devices.size()){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("main_gpu must index the selected device list",-1));return TCL_ERROR;
    }
    if(options->split_mode==LLAMA_SPLIT_MODE_TENSOR){
        bool accelerator=false;
        if(options->devices_set){for(auto dev:options->devices)if(ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU)accelerator=true;}
        else{for(size_t j=0;j<ggml_backend_dev_count();++j)if(ggml_backend_dev_type(ggml_backend_dev_get(j))!=GGML_BACKEND_DEVICE_TYPE_CPU)accelerator=true;}
        if(!accelerator){Tcl_SetObjResult(interp,Tcl_NewStringObj("tensor split mode requires non-CPU devices",-1));return TCL_ERROR;}
    }
    return TCL_OK;
    } catch(const std::exception &error) {
        Tcl_SetObjResult(interp,Tcl_NewStringObj(error.what(),-1));return TCL_ERROR;
    }
}


// ---------- Native model and context creation ----------

/**
 * @brief Select a supported native evaluation route for an embedding context.
 * @param[in,out] interp Interpreter that receives the incompatibility diagnostic.
 * @param[in] state Live embedding context after native initialization.
 * @param[out] use_encoder Whether to call llama_encode on success.
 * @retval TCL_OK Noncausal encoding or causal decoding is available.
 * @retval TCL_ERROR Effective attention is incompatible, or the architecture query failed.
 * The pinned engine redirects decode to encode for contexts without inference memory.
 * This includes BERT-family models even when the model encoder flag is false.
 * The llama-embed architecture also supports noncausal encode with memory present.
 * Model architectures exposing both native paths are rejected by the context command.
 */
static int GetEmbeddingEvaluationMode(
    Tcl_Interp *interp, const LlamaState *state, bool &use_encoder) {
    use_encoder = llama_model_has_encoder(state->model) ||
                  llama_get_memory(state->ctx) == nullptr;
    const bool causal = llama_get_causal_attn(state->ctx);
    if (!use_encoder && !causal) {
        // The pinned engine prefixes the description with its effective architecture.
        // Unlike raw GGUF metadata, this reflects architecture overrides at load time.
        constexpr char architecture_prefix[] = "llama-embed ";
        char description[64];
        int length;
        try {
            length = llama_model_desc(state->model, description, sizeof(description));
        } catch (const std::exception &) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("Unable to read embedding model architecture", -1));
            return TCL_ERROR;
        }
        if (length < static_cast<int>(sizeof(architecture_prefix) - 1) ||
            strncmp(description, architecture_prefix, sizeof(architecture_prefix) - 1) != 0) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("Decoder embedding contexts require causal attention", -1));
            return TCL_ERROR;
        }
        use_encoder = true;
    }
    if (use_encoder && causal) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Encoder embedding contexts require non-causal attention", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}


/**
 * @brief Create an independently owned context command sharing a model.
 * @param[in,out] interp Interpreter that registers the new context command.
 * @param[in,out] owner Borrowed live model owner. The context retains its own reference.
 * @param[in] n_ctx Requested context size in tokens.
 * @param[in] init_options Validated context parameters.
 * @param[in] embedding_context Enable embedding output. Defaults to generation mode.
 * @retval TCL_OK The result is the new Tcl command name.
 * @retval TCL_ERROR Incompatible scale or embedding attention, checked construction failure, or
 *                   command identity or registration failure.
 * @pre The owner belongs to this interpreter. The caller holds its own reference.
 * The prepared state owns all partial allocations and the retained model
 * reference until Tcl registers the context command. Preparation failures
 * release both, including an exception during the initial DRY options copy.
 * The original caller reference is unchanged. A custom scale unequal to
 * training scale needs explicit none or linear RoPE, because the pinned YaRN
 * path may change shared model state. Embedding creation clamps requested
 * batch to n_ctx and microbatch to batch. Generation creates its sampler and
 * optional binding sequence tables. The embedding path checks effective attention
 * before publishing the handle. Native getters describe effective settings after
 * the engine applies its own limits or rounding.
 *
 * @par Processing flow
 * - P1. Reject incompatible shared-model RoPE settings.
 * - P2. Allocate the context state and retain the model owner.
 * - P3. Resolve native context parameters and create the context.
 * - P4. Borrow vocabulary and prepare generation state when applicable.
 * - P5. Reserve a unique command identity and transfer the state to Tcl.
 */
static int CreateContextHandle(Tcl_Interp *interp,
    LlamaModelOwner *owner,
    int n_ctx,
    const InitOptions &init_options,
    bool embedding_context = false) try {
    // --- P1. Reject incompatible shared-model RoPE settings
    const auto &extra=init_options.extra;
    const float training_scale=llama_model_rope_freq_scale_train(owner->model);
    if(extra.rope_freq_scale>0 && extra.rope_freq_scale!=training_scale &&
       (extra.rope_scaling_type==LLAMA_ROPE_SCALING_TYPE_YARN ||
        extra.rope_scaling_type==LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED)){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("custom scale requires explicit none/linear RoPE; YaRN may mutate the shared model in this pinned engine",-1));
        return TCL_ERROR;
    }
    // --- P2. Allocate the context state and retain the model owner
    std::unique_ptr<char, decltype(&LlamaStateFree)> pending(
        static_cast<char *>(ckalloc(sizeof(LlamaState))), LlamaStateFree);
    LlamaState *state = reinterpret_cast<LlamaState *>(pending.get());
    memset(state, 0, sizeof(LlamaState));
    state->model_owner = owner;
    ModelOwnerRetainContext(owner);
    state->model = owner->model;
    state->grammar = new std::string();
    state->json_schema = new std::string();
    state->logit_bias = new std::vector<llama_logit_bias>();
    state->dry_sequence_breakers = new std::vector<std::string>();
#ifdef TCLLLAMA_TESTING
    if (ConsumeTestFailure(interp, "context_dry_options"))
        throw std::bad_alloc();
#endif
    *state->dry_sequence_breakers = {"\n", ":", "\"", "*"};
    state->interp = interp;
    set_defaults(state);
    state->n_ctx = n_ctx;
    state->embedding_context = embedding_context;

    // --- P3. Resolve native context parameters and create the context
    llama_context_params cparams = init_options.extra;
    cparams.n_ctx = n_ctx;
    cparams.n_seq_max = init_options.n_seq_max;
    cparams.n_batch = embedding_context ? (uint32_t)std::min<int>(init_options.n_batch, n_ctx)
                                        : (uint32_t)init_options.n_batch;
    if (init_options.n_ubatch)
        cparams.n_ubatch = embedding_context
                               ? std::min<uint32_t>(init_options.n_ubatch, cparams.n_batch)
                               : init_options.n_ubatch;
    else if (cparams.n_ubatch > cparams.n_batch)
        cparams.n_ubatch = cparams.n_batch;
    if (embedding_context) {
        cparams.embeddings = true;
        cparams.n_seq_max = (uint32_t)init_options.n_seq_max;
    }
    if (init_options.n_threads)
        cparams.n_threads = init_options.n_threads;
    if (init_options.n_threads_batch)
        cparams.n_threads_batch = init_options.n_threads_batch;
    if (init_options.offload_kqv >= 0)
        cparams.offload_kqv = init_options.offload_kqv;
    if (init_options.flash_attn >= 0)
        cparams.flash_attn_type = init_options.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                                          : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (init_options.op_offload >= 0)
        cparams.op_offload = init_options.op_offload;
    if (init_options.swa_full >= 0)
        cparams.swa_full = init_options.swa_full;
    if (init_options.kv_unified >= 0)
        cparams.kv_unified = init_options.kv_unified;
    state->context_params = cparams;
    state->ctx = llama_init_from_model(state->model, cparams);
    if (!state->ctx) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create context", -1));
        return TCL_ERROR;
    }

    if (embedding_context) {
        bool use_encoder;
        if (GetEmbeddingEvaluationMode(interp, state, use_encoder) != TCL_OK) {
            return TCL_ERROR;
        }
    }

    // --- P4. Borrow vocabulary and prepare generation state when applicable
    state->vocab = llama_model_get_vocab(state->model);
    if (!embedding_context && init_options.n_seq_max > 1) {
        try {
            state->sequence_positions = new std::vector<int>(init_options.n_seq_max, -1);
        } catch (const std::exception &) {
            state->sequence_positions = NULL;
        }
        if (!state->sequence_positions) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
            return TCL_ERROR;
        }
        (*state->sequence_positions)[0] = 0;
        if (init_options.sequence_sampling) {
            try {
                state->sequence_sampling =
                    new std::vector<SequenceSampling *>(init_options.n_seq_max, NULL);
            } catch (const std::exception &) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
                return TCL_ERROR;
            }
            state->sequence_generation = true;
        }
    }
    if (!embedding_context) {
        try {
            state->sampler = CreateSampler(state, SamplingOptionsFromState(state));
        } catch (const std::exception &error) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
            return TCL_ERROR;
        } catch (...) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create sampler", -1));
            return TCL_ERROR;
        }
        if (!state->sampler) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create sampler", -1));
            return TCL_ERROR;
        }
    }

    // --- P5. Reserve a unique command identity and transfer the state to Tcl
    char handle[64];
    for (;;) {
        unsigned long long id = next_handle_id.load();
        if (id == std::numeric_limits<unsigned long long>::max()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle identity space exhausted", -1));
            return TCL_ERROR;
        }
        if (!next_handle_id.compare_exchange_weak(id, id + 1))
            continue;
        snprintf(handle, sizeof(handle), "::llama%llu", id);
        if (!Tcl_FindCommand(interp, handle, NULL, TCL_GLOBAL_ONLY))
            break;
    }
    state->command = Tcl_CreateObjCommand(interp, handle, LlamaHandleCmd, state, LlamaHandleDelete);
    if (!state->command) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create context handle", -1));
        return TCL_ERROR;
    }
    pending.release();
    Tcl_SetObjResult(interp, Tcl_NewStringObj(handle, -1));
    return TCL_OK;
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Could not prepare context: %s", error.what()));
    return TCL_ERROR;
} catch (...) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not prepare context", -1));
    return TCL_ERROR;
}

/**
 * @brief Open a native model with option storage owned for its lifetime.
 * @param[in,out] interp Interpreter receiving the error or associated with the owner.
 * @param[in] model_path Borrowed nonempty native C string path, valid for this call.
 * @param[in] options Validated model-loading options.
 * @return An owned initial model reference, or null with a Tcl diagnostic
 *         on a native load failure or caught standard exception.
 * @pre The caller releases the returned reference or transfers it to a Tcl
 *      command. Contexts retain their own references.
 * The owner copies the device list and override records with terminators.
 * Explicit split weights are zero-padded to the native device limit. The
 * engine receives its defaults for unset fields and borrowed pointers into
 * the owned vectors for supplied fields.
 *
 * @par Processing flow
 * - P1. Allocate the owner and backing arrays for native options.
 * - P2. Apply selected native loading parameters and transfer the loaded model.
 */
static LlamaModelOwner *LoadModelOwner(
    Tcl_Interp *interp, const char *model_path, const InitOptions &options) {
    try {
    // --- P1. Allocate the owner and backing arrays for native options
    std::unique_ptr<LlamaModelOwner> owner(new LlamaModelOwner(interp,NULL));
    owner->load_devices=options.devices;
    owner->load_devices.push_back(NULL);
    owner->load_tensor_split=options.tensor_split;
    if(options.tensor_split_set)owner->load_tensor_split.resize(llama_max_devices(),0.0f);
    owner->load_overrides=options.overrides;
    owner->load_overrides.push_back(llama_model_kv_override{});
    // --- P2. Apply selected native loading parameters and transfer the loaded model
    llama_model_params params = llama_model_default_params();
    if(options.devices_set)params.devices=owner->load_devices.data();
    if(options.tensor_split_set)params.tensor_split=owner->load_tensor_split.data();
    if(!options.overrides.empty())params.kv_overrides=owner->load_overrides.data();
    if(options.n_gpu_layers>=-1)params.n_gpu_layers = options.n_gpu_layers;
    if(options.main_gpu>=0)params.main_gpu = options.main_gpu;
    if(options.use_extra_bufts>=0)params.use_extra_bufts=options.use_extra_bufts;
    if(options.no_host>=0)params.no_host=options.no_host;
    if(options.load_mtp>=0)params.load_mtp=options.load_mtp;
    if(options.split_mode>=0)params.split_mode=(llama_split_mode)options.split_mode;
    if(options.load_mode>=-1)params.load_mode=(llama_load_mode)options.load_mode;
    if(options.lazy_mode>=0)params.lazy_mode=(llama_lazy_mode)options.lazy_mode;
    if (options.check_tensors >= 0) params.check_tensors = options.check_tensors;
    auto *scope = static_cast<ExecutionCheckpoint *>(
        Tcl_GetAssocData(interp, execution_checkpoint_key, nullptr));
    if (!PollExecutionCheckpoint(scope, "loadEnter")) {
        return nullptr;
    }
    if (scope) {
        params.progress_callback = ExecutionLoadProgress;
        params.progress_callback_user_data = scope;
    }
    const int64_t start_load = ggml_time_us();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, params), llama_model_free);
    const int64_t returned_at = ggml_time_us();
    owner->load_us = returned_at - start_load;
    if (scope && scope->signal && scope->signal->load_observed.load()) {
        scope->signal->load_returned.store(returned_at);
    }
    const bool keep = PollExecutionCheckpoint(scope, "loadReturn");
    if (!keep) {
        return nullptr;
    }
    if (!model) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to load model", -1));
        return NULL;
    }
    owner->model = model.release();
    return owner.release();
    }catch(const std::exception &error){
        Tcl_SetObjResult(interp,Tcl_NewStringObj(error.what(),-1));return NULL;
    }
}

/**
 * @brief Register llama::model_load model_path ?-options modelOptions?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc Two or four command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK A model command name is returned.
 * @retval TCL_ERROR Invalid arity, path, or options, model load failure, or checked
 *     registration failure.
 *
 * Loads a nonempty native path and accepts model-only options. On success
 * the Tcl command owns the initial reference. Explicit context creation may
 * retain it independently. Checked naming or registration failure releases it.
 *
 * @par Tcl error codes
 * The initial word-count rejection sets a usage message directly.
 * ParseInitOptions propagates Tcl conversion errors for model options. A conversion failure
 * retains the error code supplied by Tcl, if set. Tcl error codes on these paths include {TCL
 * VALUE INTEGER} for a noninteger passed to Tcl_GetIntFromObj; {TCL VALUE NUMBER} for some
 * scalar conversion failures; {TCL VALUE LIST BRACE} for an unmatched opening brace in list
 * input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Validate the path and model-only options.
 * - P2. Load the model, then reserve and publish its Tcl command.
 */
static int Llama_ModelLoad_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2 && objc != 4) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Usage: llama::model_load model_path ?-options modelOptions?", -1));
        return TCL_ERROR;
    }
    // --- P1. Validate the path and model-only options
    const char *model_path = Tcl_GetString(objv[1]);
    if (!model_path[0]) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("model_path must not be empty", -1));
        return TCL_ERROR;
    }
    InitOptions options;
    if (objc == 4) {
        if (strcmp(Tcl_GetString(objv[2]), "-options") != 0) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("expected -options modelOptions", -1));
            return TCL_ERROR;
        }
        if (ParseInitOptions(interp, objv[3], &options, INIT_OPTIONS_MODEL) != TCL_OK)
            return TCL_ERROR;
    }
    // --- P2. Load the model, then reserve and publish its Tcl command
    LlamaModelOwner *owner = LoadModelOwner(interp, model_path, options);
    if (!owner)
        return TCL_ERROR;
    char handle[64];
    for (;;) {
        unsigned long long id = next_handle_id.load();
        if (id == std::numeric_limits<unsigned long long>::max()) {
            ModelOwnerRelease(owner);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle identity space exhausted", -1));
            return TCL_ERROR;
        }
        if (!next_handle_id.compare_exchange_weak(id, id + 1))
            continue;
        snprintf(handle, sizeof(handle), "::llamaModel%llu", id);
        if (!Tcl_FindCommand(interp, handle, NULL, TCL_GLOBAL_ONLY))
            break;
    }
    owner->command =
        Tcl_CreateObjCommand(interp, handle, LlamaModelHandleCmd, owner, LlamaModelHandleDelete);
    if (!owner->command) {
        ModelOwnerRelease(owner);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create model handle", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj(handle, -1));
    return TCL_OK;
}

/**
 * @brief Implement llama::context_create model_handle ?n_ctx? ?-options contextOptions?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc Two through five command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK A generation context command name is returned.
 * @retval TCL_ERROR Invalid arity, invalid or busy model handle, invalid context size or
 *     options, or creation failure.
 *
 * Defaults to 4096 context tokens and accepts a converted count of 512 through
 * 32768. Options are context-only. The context retains a shared model reference
 * and owns separate native memory and sampling state.
 *
 * @par Tcl error codes
 * The initial word-count rejection sets a usage message directly.
 * Tcl converts n_ctx and ParseInitOptions propagates conversion errors for context options. A
 * conversion failure retains the error code supplied by Tcl, if set. Tcl error codes on these
 * paths include {TCL VALUE INTEGER} for a noninteger passed to Tcl_GetIntFromObj; {TCL VALUE
 * NUMBER} for some scalar conversion failures; {TCL VALUE LIST BRACE} for an unmatched opening
 * brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_ContextCreate_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 2 || objc > 5) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "Usage: llama::context_create model_handle ?n_ctx? ?-options contextOptions?", -1));
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner)
        return TCL_ERROR;
    int n_ctx = 4096;
    int next_arg = 2;
    if (next_arg < objc && strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0) {
        if (GetExactIntFromObj(interp, objv[next_arg], &n_ctx) != TCL_OK)
            return TCL_ERROR;
        if (n_ctx < 512 || n_ctx > 32768) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("n_ctx must be between 512 and 32768", -1));
            return TCL_ERROR;
        }
        ++next_arg;
    }
    InitOptions options;
    if (next_arg < objc) {
        if (strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0 || next_arg + 2 != objc) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("expected ?-options contextOptions?", -1));
            return TCL_ERROR;
        }
        if (ParseInitOptions(interp, objv[next_arg + 1], &options, INIT_OPTIONS_CONTEXT) != TCL_OK)
            return TCL_ERROR;
    }
    return CreateContextHandle(interp, owner, n_ctx, options);
}

/**
 * @brief Implement llama::embedding_context_create model_handle ?n_ctx? ?-options
 *     contextOptions?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc Two through five command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK An embedding context command name is returned.
 * @retval TCL_ERROR Invalid arity, invalid or busy model, invalid context size or options, or
 *     checked creation failure.
 *
 * Requires an encoder-only or decoder-only model with a positive training
 * context length. The default size is that length. An explicit size ranges
 * from one token through the training limit. Embedding mode accepts attention
 * and pooling names. It rejects sequence_sampling and bounds sequence
 * slots by the smaller of requested context and batch. Pooling compatibility
 * with vector extraction is checked during evaluation. No generation sampler
 * or binding sequence registry is created for this mode. The effective attention
 * must be noncausal for the native encode route or causal for decode. A mismatch
 * releases the partial context before returning a Tcl error.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts n_ctx and ParseInitOptions propagates conversion errors for embedding context
 * options. A conversion failure retains the error code supplied by Tcl, if set. Tcl error codes
 * on these paths include {TCL VALUE INTEGER} for a noninteger passed to Tcl_GetIntFromObj; {TCL
 * VALUE NUMBER} for some scalar conversion failures; {TCL VALUE LIST BRACE} for an unmatched
 * opening brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Validate the model architecture and training context.
 * - P2. Parse embedding context options and check limits before creation.
 */
static int Llama_EmbeddingContextCreate_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 2 || objc > 5) {
        Tcl_WrongNumArgs(interp, 1, objv, "model_handle ?n_ctx? ?-options contextOptions?");
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner)
        return TCL_ERROR;

    // --- P1. Validate the model architecture and training context
    const bool encoder = llama_model_has_encoder(owner->model);
    const bool decoder = llama_model_has_decoder(owner->model);
    if (encoder == decoder) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "embedding contexts currently require an encoder-only or decoder-only model", -1));
        return TCL_ERROR;
    }

    const int32_t n_ctx_train = llama_model_n_ctx_train(owner->model);
    if (n_ctx_train <= 0) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("model has no usable training context length", -1));
        return TCL_ERROR;
    }
    int n_ctx = n_ctx_train;
    int next_arg = 2;
    if (next_arg < objc && strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0) {
        if (GetExactIntFromObj(interp, objv[next_arg], &n_ctx) != TCL_OK)
            return TCL_ERROR;
        if (n_ctx < 1 || n_ctx > n_ctx_train) {
            Tcl_SetObjResult(interp,
                Tcl_ObjPrintf(
                    "n_ctx must be between 1 and the model training context (%d)", n_ctx_train));
            return TCL_ERROR;
        }
        ++next_arg;
    }
    // --- P2. Parse embedding context options and check limits before creation
    InitOptions options;
    if (next_arg < objc) {
        if (strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0 || next_arg + 2 != objc) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("expected -options contextOptions", -1));
            return TCL_ERROR;
        }
        if (ParseInitOptions(interp, objv[next_arg + 1], &options, INIT_OPTIONS_CONTEXT, true) !=
            TCL_OK)
            return TCL_ERROR;
    }
    if (options.sequence_sampling) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("sequence_sampling is not applicable to embedding contexts", -1));
        return TCL_ERROR;
    }
    if (options.n_seq_max > std::min(options.n_batch, n_ctx)) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "embedding n_seq_max cannot exceed the effective n_batch or n_ctx", -1));
        return TCL_ERROR;
    }
    return CreateContextHandle(interp, owner, n_ctx, options, true);
}


// ---------- Embedding representation and resource guards ----------

/**
 * @brief Copy float components into a Tcl list or binary embedding object.
 * @param[in] values Borrowed readable float array with count elements.
 * @param[in] count Vector dimension in float components.
 * @param[in] format Borrowed output selector validated by the caller.
 * @return New Tcl object with reference count zero. Tcl owns its copied contents.
 * @throws std::length_error If the f32le byte length would exceed Tcl int.
 * @throws std::bad_alloc If allocating the temporary binary buffer fails.
 * f32le writes four IEEE-754 bytes per component in little-endian order.
 * The list representation stores each component as a Tcl double.
 */
static Tcl_Obj *EmbeddingVectorObjFromData(const float *values, size_t count, const char *format) {
    if (strcmp(format, "f32le") == 0) {
        static_assert(sizeof(float) == sizeof(uint32_t), "Float32 output requires 32-bit float");
        static_assert(std::numeric_limits<float>::is_iec559, "Float32 output requires IEEE-754");
        if (count > (size_t)std::numeric_limits<int>::max() / sizeof(float)) {
            throw std::length_error("embedding byte array exceeds Tcl's maximum object length");
        }
        std::vector<unsigned char> bytes(count * sizeof(float));
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits;
            memcpy(&bits, &values[i], sizeof(bits));
            bytes[i * 4 + 0] = (unsigned char)(bits & 0xffu);
            bytes[i * 4 + 1] = (unsigned char)((bits >> 8) & 0xffu);
            bytes[i * 4 + 2] = (unsigned char)((bits >> 16) & 0xffu);
            bytes[i * 4 + 3] = (unsigned char)((bits >> 24) & 0xffu);
        }
        return Tcl_NewByteArrayObj(bytes.data(), (int)bytes.size());
    }
    Tcl_Obj *list = Tcl_NewListObj(0, NULL);
    for (size_t i = 0; i < count; ++i) {
        Tcl_ListObjAppendElement(NULL, list, Tcl_NewDoubleObj((double)values[i]));
    }
    return list;
}

/**
 * @brief Copy a caller-owned embedding vector into its Tcl representation.
 * @param[in] values Borrowed float vector.
 * @param[in] format Validated list or f32le selector.
 * @return New Tcl object, as in EmbeddingVectorObjFromData.
 * Length and allocation exceptions from conversion propagate.
 */
static Tcl_Obj *EmbeddingVectorObj(const std::vector<float> &values, const char *format) {
    return EmbeddingVectorObjFromData(values.data(), values.size(), format);
}

/**
 * @brief Estimate a temporary token buffer size from Tcl string length.
 * @param[in] text_length Nonnegative length in Tcl string bytes.
 * @param[in] max_tokens Positive token capacity from effective native limits.
 * @return A count between one and max_tokens, adding up to eight slots to
 *         the byte length without overflowing the int range.
 */
static int EmbeddingInitialTokenCapacity(int text_length, int max_tokens) {
    const int reserve = std::min(8, max_tokens);
    const int capacity = text_length >= max_tokens - reserve ? max_tokens : text_length + reserve;
    return std::max(1, std::min(max_tokens, capacity));
}

/**
 * @brief Clear native inference memory at entry and exit of an embedding evaluation.
 * The context stays live for the entire scope. The null memory handle used
 * by models without KV memory is allowed.
 */
struct EmbeddingMemoryGuard {
    llama_memory_t memory; ///< Borrowed context memory, or null.
    /**
     * @brief Borrow and clear native memory, including cache data when present.
     * @param[in] ctx Live native context that outlives the guard.
     */
    explicit EmbeddingMemoryGuard(llama_context *ctx) : memory(llama_get_memory(ctx)) {
        if (memory)
            llama_memory_clear(memory, true);
    }
    /**
     * @brief Clear any borrowed native memory before releasing the evaluation scope.
     */
    ~EmbeddingMemoryGuard() {
        if (memory)
            llama_memory_clear(memory, true);
    }
};

/**
 * @brief Publish the legacy embedding output or an opt-in operation result.
 * @param[in,out] interp Interpreter retaining the selected result.
 * @param[in] output Newly created or caller-owned vector or ordered vector list.
 * @param[in] details Include a telemetry dictionary when true.
 * @param[in] inputs Number of successfully evaluated texts.
 * @param[in] tokens Total input tokens across those texts, including inserted specials.
 * @param[in] prepare_us Monotonic wall microseconds spent preparing native inputs.
 * @param[in] embedding_us Monotonic wall microseconds for evaluation and output extraction.
 * Tcl retains output as the result or a member of the result. No handle or
 * native data is retained and errors bypass this helper.
 */
static void set_embedding_result(Tcl_Interp *interp, Tcl_Obj *output, bool details,
    int inputs, int64_t tokens, int64_t prepare_us, int64_t embedding_us) {
    if (!details) {
        Tcl_SetObjResult(interp, output);
        return;
    }
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_Obj *telemetry = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("inputs", -1), Tcl_NewIntObj(inputs));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("input_tokens", -1),
        Tcl_NewWideIntObj(tokens));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("prepare_us", -1),
        Tcl_NewWideIntObj(prepare_us));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("embedding_us", -1),
        Tcl_NewWideIntObj(embedding_us));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("output", -1), output);
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("telemetry", -1), telemetry);
    Tcl_SetObjResult(interp, result);
}


// ---------- Embedding evaluation ----------

/**
 * @brief Implement llama::embed embedding_handle text with vector output options.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc At least three command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK One newly copied vector as a Tcl list or f32le byte array.
 * @retval TCL_ERROR Invalid arity, handle, options, input, capacity or pooling, or checked
 *     allocation, evaluation or conversion failure.
 *
 * Requires an idle embedding context and nonempty text. Options default to
 * -normalize none, -format list, -add_special true and -parse_special false.
 * -normalize l2 uses a double-precision sum of squares and rejects a zero or
 * nonfinite norm. Nonfinite components are rejected in both normalization modes.
 * Tokenization uses the Tcl byte length and is bounded by the effective
 * context, sequence, batch and microbatch limits. Pooling must be native
 * mean, cls or last. none yields per-token values and rank yields scores,
 * so neither is accepted for this command.
 *
 * A synchronous operation submits sequence zero once, using noncausal encode
 * for a native encoder, a context without inference memory or a noncausal
 * llama-embed context. Other supported cases use causal decode. It borrows the
 * native vector until copying n_embd_out components.
 * The memory guard clears native KV before and after evaluation. This path does
 * not advance the binding position. Tokenizer exceptions return a Tcl error
 * before evaluation.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl converts the option Booleans. A conversion failure retains the error code supplied by Tcl,
 * if set. Tcl error codes on these paths include {TCL VALUE NUMBER} for some scalar conversion
 * failures.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * With -details true, output is wrapped with operation-local token counts and
 * phase times. Errors return the existing Tcl diagnostic without telemetry.
 *
 * @par Processing flow
 * - P1. Validate output and tokenization switches.
 * - P2. Check the evaluation route and tokenize within effective limits.
 * - P3. Check pooling and model output dimension.
 * - P4. Prepare borrowed batch arrays and evaluate once under scope guards.
 * - P5. Copy native data, validate and normalize values, and publish a Tcl vector.
 */
static int Llama_Embed_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "embedding_handle text ?-normalize none|l2? ?-format list|f32le? ?-add_special boolean? ?-parse_special boolean? ?-details boolean?");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state)
        return TCL_ERROR;
    if (!state->embedding_context) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("llama::embed requires an embedding context", -1));
        return TCL_ERROR;
    }

    // --- P1. Validate output and tokenization switches
    const char *normalization = "none";
    const char *format = "list";
    bool add_special = true, parse_special = false;
    bool seen_normalize = false, seen_format = false, seen_add = false, seen_parse = false;
    bool details = false;
    bool seen_details = false;
    for (int i = 3; i < objc;) {
        const char *option = Tcl_GetString(objv[i++]);
        if (i >= objc) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("missing value for %s", option));
            return TCL_ERROR;
        }
        if (strcmp(option, "-normalize") == 0) {
            if (seen_normalize) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -normalize", -1));
                return TCL_ERROR;
            }
            seen_normalize = true;
            normalization = Tcl_GetString(objv[i++]);
            if (strcmp(normalization, "none") != 0 && strcmp(normalization, "l2") != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-normalize must be none or l2", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(option, "-format") == 0) {
            if (seen_format) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -format", -1));
                return TCL_ERROR;
            }
            seen_format = true;
            format = Tcl_GetString(objv[i++]);
            if (strcmp(format, "list") != 0 && strcmp(format, "f32le") != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-format must be list or f32le", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(option, "-details") == 0) {
            if (seen_details) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -details", -1));
                return TCL_ERROR;
            }
            seen_details = true;
            int boolean_value;
            if (Tcl_GetBooleanFromObj(interp, objv[i++], &boolean_value) != TCL_OK) {
                return TCL_ERROR;
            }
            details = boolean_value != 0;
        } else if (strcmp(option, "-add_special") == 0 || strcmp(option, "-parse_special") == 0) {
            const bool add = strcmp(option, "-add_special") == 0;
            bool *seen = add ? &seen_add : &seen_parse;
            bool *target = add ? &add_special : &parse_special;
            if (*seen) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate %s", option));
                return TCL_ERROR;
            }
            *seen = true;
            int boolean_value;
            if (Tcl_GetBooleanFromObj(interp, objv[i++], &boolean_value) != TCL_OK)
                return TCL_ERROR;
            *target = boolean_value != 0;
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown embed option: %s", option));
            return TCL_ERROR;
        }
    }

    // --- P2. Check the evaluation route and tokenize within effective limits
    const int64_t start_prepare = details ? ggml_time_us() : 0;
    bool use_encoder;
    if (GetEmbeddingEvaluationMode(interp, state, use_encoder) != TCL_OK) {
        return TCL_ERROR;
    }
    int text_length = 0;
    const char *text = Tcl_GetStringFromObj(objv[2], &text_length);
    if (text_length <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding text must not be empty", -1));
        return TCL_ERROR;
    }
    uint32_t capacity = std::min<uint32_t>(llama_n_ctx(state->ctx), llama_n_ctx_seq(state->ctx));
    capacity = std::min<uint32_t>(capacity, llama_n_batch(state->ctx));
    capacity = std::min<uint32_t>(capacity, llama_n_ubatch(state->ctx));
    const int max_tokens = capacity > (uint32_t)std::numeric_limits<int>::max()
                               ? std::numeric_limits<int>::max()
                               : (int)capacity;
    if (max_tokens <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding context has no token capacity", -1));
        return TCL_ERROR;
    }
    const int initial_capacity = EmbeddingInitialTokenCapacity(text_length, max_tokens);
    std::vector<llama_token> tokens;
    try {
        tokens.resize((size_t)initial_capacity);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
    int32_t token_count;
    if (TokenizeForTcl(interp, state->vocab, text, text_length, tokens,
            add_special, parse_special, token_count) != TCL_OK) {
        return TCL_ERROR;
    }
    if (token_count < 0) {
        const int64_t needed = -(int64_t)token_count;
        if (needed <= 0 || needed > max_tokens) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("input text exceeds embedding context or batch capacity", -1));
            return TCL_ERROR;
        }
        try {
            tokens.resize((size_t)needed);
        } catch (const std::bad_alloc &) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
            return TCL_ERROR;
        }
        if (TokenizeForTcl(interp, state->vocab, text, text_length, tokens,
                add_special, parse_special, token_count) != TCL_OK) {
            return TCL_ERROR;
        }
    }
    if (token_count <= 0 || token_count > max_tokens) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("tokenization produced no tokens or exceeded embedding capacity", -1));
        return TCL_ERROR;
    }
    tokens.resize((size_t)token_count);

    // --- P3. Check pooling and model output dimension
    const enum llama_pooling_type pooling = llama_pooling_type(state->ctx);
    if (pooling == LLAMA_POOLING_TYPE_RANK) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "RANK pooling produces reranking scores, not a text embedding vector", -1));
        return TCL_ERROR;
    }
    if (pooling == LLAMA_POOLING_TYPE_NONE) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("pooling_type NONE produces per-token vectors; this command returns one vector per text", -1));
        return TCL_ERROR;
    }
    if (pooling != LLAMA_POOLING_TYPE_MEAN && pooling != LLAMA_POOLING_TYPE_CLS &&
        pooling != LLAMA_POOLING_TYPE_LAST) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("embedding context has no supported sequence pooling type", -1));
        return TCL_ERROR;
    }
    const int dimension = llama_model_n_embd_out(state->model);
    if (dimension <= 0 || (size_t)dimension > std::numeric_limits<size_t>::max() / sizeof(float)) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("model reports an invalid embedding dimension", -1));
        return TCL_ERROR;
    }

    // --- P4. Prepare borrowed batch arrays and evaluate once under scope guards
    LlamaOperation operation(state);
    std::vector<llama_pos> positions;
    std::vector<int32_t> sequence_counts;
    std::vector<llama_seq_id *> sequence_ids;
    std::vector<int8_t> output_flags;
    try {
        positions.resize((size_t)token_count);
        sequence_counts.assign((size_t)token_count, 1);
        sequence_ids.resize((size_t)token_count);
        output_flags.assign((size_t)token_count, 0);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Memory allocation failed while preparing embedding batch", -1));
        return TCL_ERROR;
    }
    llama_seq_id sequence_id = 0;
    for (int i = 0; i < token_count; ++i) {
        positions[(size_t)i] = i;
        sequence_ids[(size_t)i] = &sequence_id;
    }
    output_flags.back() = 1;
    struct llama_batch batch = {};
    batch.n_tokens = token_count;
    batch.token = tokens.data();
    batch.pos = positions.data();
    batch.n_seq_id = sequence_counts.data();
    batch.seq_id = sequence_ids.data();
    batch.logits = output_flags.data();
    EmbeddingMemoryGuard memory_guard(state->ctx);
    const int64_t start_embedding = details ? ggml_time_us() : 0;
#ifdef TCLLLAMA_TESTING
    if (TestProbeState *probes = GetTestProbeState(interp))
        ++probes->embedding_calls;
#endif
    int native_status =
        EvaluateBatch(state, batch, use_encoder, "embeddingEnter");

    // --- P5. Copy native data, validate and normalize values, and publish a Tcl vector
    std::vector<float> output;
    if (native_status == 0) {
        float *native_vector = llama_get_embeddings_seq(state->ctx, 0);
        if (native_vector) {
            try {
                output.assign(native_vector, native_vector + dimension);
            } catch (const std::bad_alloc &) {
                native_status = -1000;
            }
        } else {
            native_status = -1001;
        }
    }
    if (native_status != 0) {
        Tcl_SetObjResult(interp,
            Tcl_ObjPrintf(
                "embedding evaluation or extraction failed (native status %d)", native_status));
        return TCL_ERROR;
    }
    const int64_t embedding_us = details ? ggml_time_us() - start_embedding : 0;
    double norm_squared = 0.0;
    for (float value : output) {
        if (!std::isfinite(value)) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("native embedding contains a non-finite value", -1));
            return TCL_ERROR;
        }
        norm_squared += (double)value * (double)value;
    }
    if (strcmp(normalization, "l2") == 0) {
        if (!(norm_squared > 0.0) || !std::isfinite(norm_squared)) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("cannot L2-normalize a zero or non-finite embedding", -1));
            return TCL_ERROR;
        }
        const double norm = std::sqrt(norm_squared);
        for (float &value : output)
            value = (float)((double)value / norm);
    }
    try {
        set_embedding_result(interp, EmbeddingVectorObj(output, format), details, 1,
            token_count, start_embedding - start_prepare, embedding_us);
    } catch (const std::exception &error) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

/**
 * @brief Implement llama::embed_batch embedding_handle texts with vector output options.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc At least three command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK A Tcl list containing one vector per text in input order.
 * @retval TCL_ERROR Invalid arity, handle, options, inputs, effective limits, or checked
 *     allocation, evaluation or conversion failure.
 *
 * Uses the same switch defaults and vector representations as llama::embed.
 * The text list may be empty and then returns an empty list without evaluation.
 * A nonempty list must fit effective n_seq_max and contain nonempty texts.
 * A single sequence is bounded by effective context, per-sequence context,
 * batch and microbatch. An optional positive -max_input_tokens further
 * tightens the per-sequence limit. The aggregate token count must fit context, batch,
 * microbatch and int32. With -truncate true, keep the prefix of each
 * tokenized sequence up to the per-sequence capacity, including any
 * special tokens already present in that prefix. The default is false.
 * The aggregate capacity still applies and the command never splits a batch.
 * It accepts effective mean, cls and last pooling and uses n_embd_out floats
 * per text. A positive -dimensions requests an output prefix of that
 * size up to n_embd_out. L2 normalization applies to the returned prefix.
 * Callers select widths appropriate to the model. Evaluation route, tokenization and capacity checks precede native
 * memory clear. A tokenizer exception discards the pending batch as a Tcl error.
 *
 * Each text has its own sequence ID and positions starting at zero. Only the
 * final row of each sequence requests output. One synchronous encode or decode
 * evaluates the batch using the same dispatch as llama::embed. Native vectors
 * are copied before leaving the guarded scope. Components must be finite.
 * L2 normalization is per vector with a double-precision sum and a positive
 * finite norm. A partial allocation releases all acquired arrays before
 * memory clear or evaluation. The result list owns appended vectors until the
 * complete result is published. Errors release the list and its vectors.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl parses the input list and converts option Booleans. A conversion failure retains the error
 * code supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE NUMBER} for
 * some scalar conversion failures; {TCL VALUE LIST BRACE} for an unmatched opening brace in list
 * input.
 * {TCLLLAMA EMBEDDING CAPACITY} identifies per-sequence or combined
 * token capacity errors. Other binding checks may supply only a diagnostic.
 *
 * With -details true, output is wrapped with operation-local token counts and
 * phase times. Errors return the existing Tcl diagnostic without telemetry.
 *
 * @par Processing flow
 * - P1. Validate output and tokenization switches.
 * - P2. Check list, evaluation route, pooling, dimensions and capacities.
 * - P3. Tokenize the entire batch and reserve output storage before evaluation.
 * - P4. Populate native rows and evaluate once under scope guards.
 * - P5. Copy ordered vectors, validate and normalize values, and build the Tcl result.
 */
static int Llama_EmbedBatch_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv,
            "embedding_handle texts ?-normalize none|l2? ?-format list|f32le? ?-add_special boolean? ?-parse_special boolean? ?-details boolean? ?-truncate boolean? ?-max_input_tokens count? ?-dimensions count?");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state)
        return TCL_ERROR;
    if (!state->embedding_context) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("llama::embed_batch requires an embedding context", -1));
        return TCL_ERROR;
    }

    // --- P1. Validate output and tokenization switches
    const char *normalization = "none";
    const char *format = "list";
    bool add_special = true, parse_special = false;
    bool seen_normalize = false, seen_format = false, seen_add = false, seen_parse = false;
    bool details = false;
    bool seen_details = false;
    bool truncate = false, seen_truncate = false;
    int input_limit = 0, width = 0;
    for (int i = 3; i < objc;) {
        const char *option = Tcl_GetString(objv[i++]);
        if (i >= objc) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("missing value for %s", option));
            return TCL_ERROR;
        }
        if (strcmp(option, "-normalize") == 0) {
            if (seen_normalize) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -normalize", -1));
                return TCL_ERROR;
            }
            seen_normalize = true;
            normalization = Tcl_GetString(objv[i++]);
            if (strcmp(normalization, "none") != 0 && strcmp(normalization, "l2") != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-normalize must be none or l2", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(option, "-format") == 0) {
            if (seen_format) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -format", -1));
                return TCL_ERROR;
            }
            seen_format = true;
            format = Tcl_GetString(objv[i++]);
            if (strcmp(format, "list") != 0 && strcmp(format, "f32le") != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-format must be list or f32le", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(option, "-details") == 0) {
            if (seen_details) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -details", -1));
                return TCL_ERROR;
            }
            seen_details = true;
            int boolean_value;
            if (Tcl_GetBooleanFromObj(interp, objv[i++], &boolean_value) != TCL_OK) {
                return TCL_ERROR;
            }
            details = boolean_value != 0;
        } else if (strcmp(option, "-dimensions") == 0) {
            if (width != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -dimensions", -1));
                return TCL_ERROR;
            }
            if (GetExactIntFromObj(interp, objv[i++], &width) != TCL_OK) {
                return TCL_ERROR;
            }
            if (width < 1) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-dimensions must be positive", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(option, "-max_input_tokens") == 0) {
            if (input_limit != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -max_input_tokens", -1));
                return TCL_ERROR;
            }
            if (GetExactIntFromObj(interp, objv[i++], &input_limit) != TCL_OK) {
                return TCL_ERROR;
            }
            if (input_limit < 1) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-max_input_tokens must be positive", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(option, "-truncate") == 0) {
            if (seen_truncate) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -truncate", -1));
                return TCL_ERROR;
            }
            seen_truncate = true;
            int boolean_value;
            if (Tcl_GetBooleanFromObj(interp, objv[i++], &boolean_value) != TCL_OK) {
                return TCL_ERROR;
            }
            truncate = boolean_value != 0;
        } else if (strcmp(option, "-add_special") == 0 || strcmp(option, "-parse_special") == 0) {
            const bool add = strcmp(option, "-add_special") == 0;
            bool *seen = add ? &seen_add : &seen_parse;
            bool *target = add ? &add_special : &parse_special;
            if (*seen) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate %s", option));
                return TCL_ERROR;
            }
            *seen = true;
            int boolean_value;
            if (Tcl_GetBooleanFromObj(interp, objv[i++], &boolean_value) != TCL_OK)
                return TCL_ERROR;
            *target = boolean_value != 0;
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown embed_batch option: %s", option));
            return TCL_ERROR;
        }
    }

    // --- P2. Check list, evaluation route, pooling, dimensions and capacities
    const int64_t start_prepare = details ? ggml_time_us() : 0;
    int n_texts = 0;
    Tcl_Obj **text_objects = NULL;
    if (Tcl_ListObjGetElements(interp, objv[2], &n_texts, &text_objects) != TCL_OK)
        return TCL_ERROR;
    if (n_texts == 0) {
        set_embedding_result(interp, Tcl_NewListObj(0, nullptr), details, 0, 0, 0, 0);
        return TCL_OK;
    }
    bool use_encoder;
    if (GetEmbeddingEvaluationMode(interp, state, use_encoder) != TCL_OK) {
        return TCL_ERROR;
    }
    const uint32_t n_seq_max = llama_n_seq_max(state->ctx);
    if (n_texts > (int)n_seq_max) {
        Tcl_SetObjResult(interp,
            Tcl_ObjPrintf("batch has %d texts but context n_seq_max is %u", n_texts, n_seq_max));
        return TCL_ERROR;
    }
    const enum llama_pooling_type pooling = llama_pooling_type(state->ctx);
    if (pooling == LLAMA_POOLING_TYPE_RANK) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "RANK pooling produces reranking scores, not text embedding vectors", -1));
        return TCL_ERROR;
    }
    if (pooling == LLAMA_POOLING_TYPE_NONE) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("pooling_type NONE produces per-token vectors; this command returns one vector per text", -1));
        return TCL_ERROR;
    }
    if (pooling != LLAMA_POOLING_TYPE_MEAN && pooling != LLAMA_POOLING_TYPE_CLS &&
        pooling != LLAMA_POOLING_TYPE_LAST) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("embedding context has no supported sequence pooling type", -1));
        return TCL_ERROR;
    }
    const int dimension = llama_model_n_embd_out(state->model);
    if (dimension <= 0 || (size_t)dimension > std::numeric_limits<size_t>::max() / sizeof(float)) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("model reports an invalid embedding dimension", -1));
        return TCL_ERROR;
    }

    if (width > dimension) {
        Tcl_SetErrorCode(interp, "TCLLLAMA", "EMBEDDING", "DIMENSIONS", nullptr);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("-dimensions exceeds the model output width", -1));
        return TCL_ERROR;
    }
    if (width == 0) {
        width = dimension;
    }

    uint32_t per_sequence_capacity =
        std::min<uint32_t>(llama_n_ctx(state->ctx), llama_n_ctx_seq(state->ctx));
    per_sequence_capacity = std::min<uint32_t>(per_sequence_capacity, llama_n_batch(state->ctx));
    per_sequence_capacity = std::min<uint32_t>(per_sequence_capacity, llama_n_ubatch(state->ctx));
    if (input_limit > 0) {
        per_sequence_capacity = std::min(per_sequence_capacity, (uint32_t)input_limit);
    }
    uint32_t total_capacity =
        std::min<uint32_t>(llama_n_ctx(state->ctx), llama_n_batch(state->ctx));
    total_capacity = std::min<uint32_t>(total_capacity, llama_n_ubatch(state->ctx));
    if (per_sequence_capacity == 0 || total_capacity == 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding context has no batch capacity", -1));
        return TCL_ERROR;
    }

    // --- P3. Tokenize the entire batch and reserve output storage before evaluation
    std::vector<std::vector<llama_token> > token_lists;
    std::vector<llama_seq_id> sequence_storage;
    std::vector<float> outputs;
    try {
        token_lists.resize((size_t)n_texts);
        sequence_storage.resize((size_t)n_texts);
        if ((size_t)n_texts > std::numeric_limits<size_t>::max() / (size_t)dimension) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("embedding result size overflows size_t", -1));
            return TCL_ERROR;
        }
        outputs.resize((size_t)n_texts * (size_t)dimension);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("Memory allocation failed while preparing embedding batch", -1));
        return TCL_ERROR;
    }
    size_t total_tokens = 0;
    for (int i = 0; i < n_texts; ++i) {
        int text_length = 0;
        const char *text = Tcl_GetStringFromObj(text_objects[i], &text_length);
        if (text_length <= 0) {
            Tcl_SetObjResult(
                interp, Tcl_ObjPrintf("embedding text at index %d must not be empty", i));
            return TCL_ERROR;
        }
        int max_tokens = per_sequence_capacity > (uint32_t)std::numeric_limits<int>::max()
                             ? std::numeric_limits<int>::max()
                             : (int)per_sequence_capacity;
        int initial_capacity = EmbeddingInitialTokenCapacity(text_length, max_tokens);
        try {
            token_lists[(size_t)i].resize((size_t)initial_capacity);
        } catch (const std::bad_alloc &) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("Memory allocation failed while tokenizing embedding batch", -1));
            return TCL_ERROR;
        }
        int32_t count;
        if (TokenizeForTcl(interp, state->vocab, text, text_length, token_lists[(size_t)i],
                add_special, parse_special, count) != TCL_OK) {
            return TCL_ERROR;
        }
        if (count < 0) {
            int64_t needed = -(int64_t)count;
            if (needed > std::numeric_limits<int32_t>::max() ||
                (!truncate && needed > max_tokens)) {
                Tcl_SetErrorCode(interp, "TCLLLAMA", "EMBEDDING", "CAPACITY", nullptr);
                Tcl_SetObjResult(interp,
                    Tcl_ObjPrintf("text at index %d exceeds per-sequence embedding capacity", i));
                return TCL_ERROR;
            }
            try {
                token_lists[(size_t)i].resize((size_t)needed);
            } catch (const std::bad_alloc &) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj(
                        "Memory allocation failed while tokenizing embedding batch", -1));
                return TCL_ERROR;
            }
            if (TokenizeForTcl(interp, state->vocab, text, text_length, token_lists[(size_t)i],
                    add_special, parse_special, count) != TCL_OK) {
                return TCL_ERROR;
            }
        }
        if (count <= 0) {
            Tcl_SetObjResult(interp,
                Tcl_ObjPrintf(
                    "tokenization at index %d did not produce tokens", i));
            return TCL_ERROR;
        }
        count = std::min(count, max_tokens);
        token_lists[(size_t)i].resize((size_t)count);
        if (total_tokens > (size_t)total_capacity - (size_t)count) {
            Tcl_SetErrorCode(interp, "TCLLLAMA", "EMBEDDING", "CAPACITY", nullptr);
            Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                "combined batch needs more than the context's %u-token n_ctx/n_batch/n_ubatch capacity; automatic sub-batching is disabled",
                total_capacity));
            return TCL_ERROR;
        }
        total_tokens += (size_t)count;
        sequence_storage[(size_t)i] = (llama_seq_id)i;
    }
    if (total_tokens > (size_t)std::numeric_limits<int32_t>::max()) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("embedding batch exceeds native int32 token capacity", -1));
        return TCL_ERROR;
    }

    // --- P4. Populate native rows and evaluate once under scope guards
    LlamaOperation operation(state);
    TokenBatch batch_guard;
    if (batch_guard.Allocate(interp, (int32_t)total_tokens) != TCL_OK)
        return TCL_ERROR;
    llama_batch &batch = batch_guard.batch;
    int32_t row = 0;
    for (int i = 0; i < n_texts; ++i) {
        const std::vector<llama_token> &tokens = token_lists[(size_t)i];
        for (size_t j = 0; j < tokens.size(); ++j, ++row) {
            batch.token[row] = tokens[j];
            batch.pos[row] = (llama_pos)j;
            batch.n_seq_id[row] = 1;
            batch.seq_id[row][0] = sequence_storage[(size_t)i];
            batch.logits[row] = j + 1 == tokens.size() ? 1 : 0;
        }
    }
    batch.n_tokens = row;
    EmbeddingMemoryGuard memory_guard(state->ctx);
    const int64_t start_embedding = details ? ggml_time_us() : 0;
#ifdef TCLLLAMA_TESTING
    if (TestProbeState *probes = GetTestProbeState(interp))
        ++probes->embedding_calls;
#endif
    const int native_status =
        EvaluateBatch(state, batch, use_encoder, "embeddingEnter");
    if (native_status != 0) {
        Tcl_SetObjResult(interp,
            Tcl_ObjPrintf("native embedding batch evaluation failed (status %d)", native_status));
        return TCL_ERROR;
    }
    // --- P5. Copy ordered vectors, validate and normalize values, and build the Tcl result
    for (int i = 0; i < n_texts; ++i) {
        float *native_vector = llama_get_embeddings_seq(state->ctx, (llama_seq_id)i);
        if (!native_vector) {
            Tcl_SetObjResult(interp,
                Tcl_ObjPrintf("native embedding output is missing for batch sequence %d", i));
            return TCL_ERROR;
        }
        std::copy(native_vector,
            native_vector + dimension,
            outputs.begin() + (size_t)i * (size_t)dimension);
    }
    const int64_t embedding_us = details ? ggml_time_us() - start_embedding : 0;
    for (int i = 0; i < n_texts; ++i) {
        float *begin = outputs.data() + (size_t)i * (size_t)dimension;
        double norm_squared = 0.0;
        for (int j = 0; j < dimension; ++j) {
            if (!std::isfinite(begin[j])) {
                Tcl_SetObjResult(interp,
                    Tcl_ObjPrintf(
                        "native embedding for batch sequence %d contains a non-finite value", i));
                return TCL_ERROR;
            }
            if (j < width) {
                norm_squared += (double)begin[j] * (double)begin[j];
            }
        }
        if (strcmp(normalization, "l2") == 0) {
            if (!(norm_squared > 0.0) || !std::isfinite(norm_squared)) {
                Tcl_SetObjResult(interp,
                    Tcl_ObjPrintf("cannot L2-normalize zero or non-finite batch embedding %d", i));
                return TCL_ERROR;
            }
            const double norm = std::sqrt(norm_squared);
            for (int j = 0; j < width; ++j)
                begin[j] = (float)((double)begin[j] / norm);
        }
    }
    const ScopedTclValue result(interp, Tcl_NewListObj(0, NULL));
    try {
        for (int i = 0; i < n_texts; ++i) {
#ifdef TCLLLAMA_TESTING
            if (i > 0 && ConsumeTestFailure(interp, "embed_batch_result"))
                throw std::bad_alloc();
#endif
            const ScopedTclValue vector(interp, EmbeddingVectorObjFromData(
                outputs.data() + (size_t)i * (size_t)dimension, (size_t)width, format));
            if (Tcl_ListObjAppendElement(interp, result.obj, vector.obj) != TCL_OK)
                return TCL_ERROR;
        }
    } catch (const std::exception &error) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
        return TCL_ERROR;
    }
    set_embedding_result(interp, result.obj, details, n_texts, total_tokens,
        start_embedding - start_prepare, embedding_us);
    return TCL_OK;
}


// ---------- Legacy initialization and handle release ----------

/**
 * @brief Implement legacy llama::init model_path ?n_ctx? ?-options dict?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc Two through five command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK A generation context command name is returned.
 * @retval TCL_ERROR Invalid arity, path, context size, or options, or model or context creation
 *     failure.
 *
 * Defaults to 4096 tokens, with explicit values between 512 and 32768.
 * Accepts both model and context options. Loads a model and creates its first
 * context without publishing a standalone model command. The temporary model
 * reference is scoped to this call. A successful context retains its own reference.
 *
 * @par Tcl error codes
 * The initial word-count rejection sets a usage message directly.
 * Tcl converts n_ctx and ParseInitOptions propagates conversion errors for model and context
 * options. A conversion failure retains the error code supplied by Tcl, if set. Tcl error codes
 * on these paths include {TCL VALUE INTEGER} for a noninteger passed to Tcl_GetIntFromObj; {TCL
 * VALUE NUMBER} for some scalar conversion failures; {TCL VALUE LIST BRACE} for an unmatched
 * opening brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Validate the path, context size and combined options.
 * - P2. Create the model and context, then release the temporary reference.
 */
static int Llama_Init_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 2 || objc > 5) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Usage: llama::init model_path ?n_ctx? ?-options dict?", -1));
        return TCL_ERROR;
    }
    // --- P1. Validate the path, context size and combined options
    const char *model_path = Tcl_GetString(objv[1]);
    if (!model_path[0]) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("model_path must not be empty", -1));
        return TCL_ERROR;
    }
    int n_ctx = 4096;
    int next_arg = 2;
    if (next_arg < objc && strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0) {
        if (GetExactIntFromObj(interp, objv[next_arg], &n_ctx) != TCL_OK)
            return TCL_ERROR;
        if (n_ctx < 512 || n_ctx > 32768) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("n_ctx must be between 512 and 32768", -1));
            return TCL_ERROR;
        }
        ++next_arg;
    }
    InitOptions options;
    if (next_arg < objc) {
        if (strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0 || next_arg + 2 != objc) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("expected ?-options dict? after n_ctx", -1));
            return TCL_ERROR;
        }
        if (ParseInitOptions(interp, objv[next_arg + 1], &options) != TCL_OK)
            return TCL_ERROR;
    }
    // --- P2. Create the model and context, then release the temporary reference
    std::unique_ptr<LlamaModelOwner, decltype(&ModelOwnerRelease)> owner(
        LoadModelOwner(interp, model_path, options), ModelOwnerRelease);
    if (!owner)
        return TCL_ERROR;
    return CreateContextHandle(interp, owner.get(), n_ctx, options);
}

/**
 * @brief Release a context command through llama::free handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK Handle validation passed and token deletion was requested.
 * @retval TCL_ERROR The word count or context validation failed before deletion.
 *
 * @par Tcl result
 * A valid invocation leaves an empty Tcl result.
 *
 * @par Errors
 * An incorrect word count sets "Usage: llama::free handle" directly.
 * The usage branch assigns the message without setting a structured error code.
 * Validation reports "Invalid handle" or "Model is busy in another context".
 * Generation and embedding handles are accepted, including the busy handle
 * of the active operation.
 *
 * @par Side effects
 * Requests deletion by command token and discards Tcl_DeleteCommandFromToken's
 * status. TCL_OK therefore reports the request, without confirming deletion.
 * On actual deletion, Tcl invalidates the command and its deletion callback
 * clears the stored token, marks the context closing, and schedules native
 * cleanup. Outstanding preserves can defer cleanup. Destruction releases the
 * context's model reference.
 */
static int Llama_Free_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::free handle", -1));
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1], true, true);
    if (!state)
        return TCL_ERROR;
    Tcl_DeleteCommandFromToken(interp, state->command);
    return TCL_OK;
}

/**
 * @brief Release one context through llama::context_free contextHandle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK The delegated release validated the handle and requested deletion.
 * @retval TCL_ERROR The delegated word-count or context validation failed before deletion.
 *
 * @par Tcl result
 * A valid invocation leaves an empty Tcl result.
 *
 * @par Errors
 * Arity errors use the delegated usage message "Usage: llama::free handle".
 * The usage branch assigns the message without setting a structured error code.
 * Validation reports "Invalid handle" or "Model is busy in another context",
 * with the same generation, embedding, and busy-handle rules as Llama_Free_Cmd.
 *
 * @par Side effects
 * Delegates token deletion to Llama_Free_Cmd, which discards the deletion status.
 * TCL_OK leaves the effective deletion status unreported. If Tcl deletes the
 * command, it invalidates the handle and schedules context destruction, which
 * can be deferred by an active preserve and releases the context's model reference.
 */
static int Llama_ContextFree_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    return Llama_Free_Cmd(cd, interp, objc, objv);
}

/**
 * @brief Release the model command through llama::model_free model_handle.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the command and receives the result.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed Tcl command words. Conversions may cache representations.
 * @retval TCL_OK Model and ownership checks passed and token deletion was requested.
 * @retval TCL_ERROR The word count, model, or ownership validation failed before deletion.
 *
 * @par Tcl result
 * A valid invocation leaves an empty Tcl result.
 *
 * @par Errors
 * An incorrect word count uses Tcl_WrongNumArgs with "model_handle"
 * and sets the Tcl error code {TCL WRONGARGS}. Validation reports an invalid
 * or busy model handle, or rejects an owner with a nonzero context count or
 * a reference count other than one. The ownership diagnostic reports that
 * contexts or adapters still reference the model. The advanced profile also
 * reports {TCLLLAMA ADVANCED RENDER BUSY} if a plan retains it.
 * The MTMD profile reports {TCLLLAMA VISION BUSY} if a projector holds it.
 *
 * @par Side effects
 * Requests deletion by command token and discards Tcl_DeleteCommandFromToken's
 * status. TCL_OK therefore reports the request, without confirming deletion.
 * On actual deletion, the callback clears the token, marks the owner closing,
 * and releases the command's model reference. Releasing the last reference
 * destroys the native model and its owned load options.
 */
static int Llama_ModelFree_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "model_handle");
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner)
        return TCL_ERROR;
#ifdef TCLLLAMA_STATIC_COMMON
    if (owner->plan_count != 0) {
        Tcl_SetErrorCode(interp, "TCLLLAMA", "ADVANCED", "RENDER", "BUSY", NULL);
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Cannot free model while chat plans still reference it", -1));
        return TCL_ERROR;
    }
#endif
#ifdef TCLLLAMA_STATIC_MTMD
    if (owner->projector_count != 0) {
        Tcl_SetErrorCode(interp, "TCLLLAMA", "VISION", "BUSY", nullptr);
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Cannot free model while vision projectors still reference it", -1));
        return TCL_ERROR;
    }
#endif
    if (owner->context_count != 0 || owner->references != 1) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj(
                "Cannot free model while contexts or adapters still reference it", -1));
        return TCL_ERROR;
    }
    Tcl_DeleteCommandFromToken(interp, owner->command);
    return TCL_OK;
}

/* Temporary Tcl values must also be released if a C++ allocation throws. */
// ---------- Tcl values and LoRA ownership ----------

/**
 * @brief Borrow a live LoRA adapter from a handle in the current interpreter.
 * @param[in,out] interp Interpreter used for lookup and diagnostics.
 * @param[in] obj Borrowed Tcl object naming a command.
 * @return Borrowed owner on verified callback, client data, interpreter and token, or null.
 * No reference transfers. Callers perform attachment and model checks separately.
 */
static LoraOwner *GetLora(Tcl_Interp *interp, Tcl_Obj *obj) {
    Tcl_Command command = Tcl_GetCommandFromObj(interp, obj);
    Tcl_CmdInfo info;
    if (command && Tcl_GetCommandInfoFromToken(command, &info) && info.isNativeObjectProc &&
        info.objProc == LoraHandleCmd && info.deleteProc == DeleteLora &&
        info.objClientData && info.deleteData == info.objClientData) {
        LoraOwner *owner = static_cast<LoraOwner *>(info.objClientData);
        if (owner->interp == interp && owner->command == command && owner->adapter)
            return owner;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("invalid LoRA handle", -1));
    return nullptr;
}

/**
 * @brief Load, query, attach, or release adapters through llama::lora.
 * @details Tclllama_Init supplies NULL as the unnamed ClientData. This callback ignores it.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Three or four command words, depending on the operation.
 * @param[in,out] objv Borrowed Tcl arguments. Conversion may cache representations.
 * @retval TCL_OK Load returns the generated command name, info a dictionary, and apply
 *     and free an empty Tcl result.
 * @retval TCL_ERROR Invalid arity, operation, handle, or options, incompatible state, checked
 *     native failure, or caught standard exception.
 *
 * load takes a model handle and a native GGUF adapter path. The adapter owner
 * retains the model, and the new command is intended to own the initial adapter
 * reference. The current load path does not check the command registration result.
 * Name allocation uses a process-wide sequence with no synchronization.
 *
 * apply takes a generation context and a list of {adapterHandle scale} pairs.
 * The context must be idle and synchronized, with all native sequences empty
 * and no snapshot or pending KV edit. Adapters must belong to that model and
 * may appear once. Scales must be finite and within float32 magnitude.
 * An empty list removes all attachments. The replacement context is made
 * with current controls. Each new attachment retains a reference. After the
 * context is replaced, the old native context is freed before detaching old
 * adapter references. The pinned native setter returns zero on normal return.
 *
 * info and free reject a busy model. info copies borrowed aLoRA invocation
 * token IDs and string metadata, omitting entries whose native sizing fails.
 * free requires the sole command reference and checks deletion by token.
 * Direct command deletion invalidates the token and releases the command
 * reference while existing context attachments retain the adapter.
 *
 * @par Tcl error codes
 * The initial word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}. Later operation or
 * operand-count checks may produce a binding diagnostic instead.
 * The apply list, each adapter pair, and each scale are converted by Tcl. A conversion failure
 * retains the error code supplied by Tcl, if set. Tcl error codes on these paths include {TCL
 * VALUE NUMBER} for some scalar conversion failures; {TCL VALUE LIST BRACE} for an unmatched
 * opening brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Own the model and native adapter locally until command publication succeeds.
 * - P2. Check context state and collect validated adapter and scale pairs.
 * - P3. Prepare a replacement and transfer the new attachment references.
 * - P4. Release an unattached command or copy adapter metadata.
 */
static int Llama_Lora_Cmd(ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "load|free|info|apply handle ?args?");
        return TCL_ERROR;
    }
    const char *op = Tcl_GetString(objv[1]);
    try {
        // --- P1. Load native adapter data and publish the handle
        if (!strcmp(op, "load") && objc == 4) {
            LlamaModelOwner *m = GetLlamaModelOwner(interp, objv[2]);
            if (!m)
                return TCL_ERROR;
            std::unique_ptr<LoraOwner, decltype(&ReleaseLora)> owner(
                new LoraOwner{interp, nullptr, m, nullptr, 1}, ReleaseLora);
            ++m->references;
            owner->adapter = llama_adapter_lora_init(m->model, Tcl_GetString(objv[3]));
            if (!owner->adapter) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("native LoRA load failed", -1));
                return TCL_ERROR;
            }
            std::string name;
            for (;;) {
                unsigned long long id;
                if (!ReserveHandleId(next_lora_handle_id, id)) {
                    Tcl_SetObjResult(
                        interp, Tcl_NewStringObj("LoRA handle identity space exhausted", -1));
                    return TCL_ERROR;
                }
                name = "::llama::lora_" + std::to_string(id);
                if (!Tcl_FindCommand(interp, name.c_str(), nullptr, TCL_GLOBAL_ONLY))
                    break;
            }
#ifdef TCLLLAMA_TESTING
            if (!ConsumeTestFailure(interp, "lora_publish"))
#endif
                owner->command = Tcl_CreateObjCommand(
                    interp, name.c_str(), LoraHandleCmd, owner.get(), DeleteLora);
            if (!owner->command) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create LoRA handle", -1));
                return TCL_ERROR;
            }
            owner.release();
            Tcl_SetObjResult(interp, Tcl_NewStringObj(name.c_str(), -1));
            return TCL_OK;
        }
        // --- P2. Check context state and collect validated adapter and scale pairs
        if(!strcmp(op,"apply") && objc==4){
            LlamaState *state=GetLlamaState(interp,objv[2]);if(!state)return TCL_ERROR;
            if(state->snapshot || state->native_state_only || state->sequence_fork_pending){Tcl_SetObjResult(interp,Tcl_NewStringObj("adapter changes require synchronized empty context without snapshot or pending fork",-1));return TCL_ERROR;}
            for(uint32_t i=0;i<llama_n_seq_max(state->ctx);++i)if(llama_memory_seq_pos_max(llama_get_memory(state->ctx),i)>=0){Tcl_SetObjResult(interp,Tcl_NewStringObj("clear_cache before changing adapters",-1));return TCL_ERROR;}
            int n;Tcl_Obj **entries;if(Tcl_ListObjGetElements(interp,objv[3],&n,&entries)!=TCL_OK)return TCL_ERROR;
            std::unique_ptr<std::vector<std::pair<LoraOwner *,float> > > next(new std::vector<std::pair<LoraOwner *,float> >());
            std::vector<llama_adapter_lora *> native;std::vector<float> scales;
            for(int i=0;i<n;++i){
                int len;Tcl_Obj **pair;if(Tcl_ListObjGetElements(interp,entries[i],&len,&pair)!=TCL_OK)return TCL_ERROR;
                if(len!=2){Tcl_SetObjResult(interp,Tcl_NewStringObj("each adapter entry must be {handle scale}",-1));return TCL_ERROR;}
                LoraOwner *a=GetLora(interp,pair[0]);if(!a)return TCL_ERROR;
                if(a->model!=state->model_owner){Tcl_SetObjResult(interp,Tcl_NewStringObj("adapter belongs to another model",-1));return TCL_ERROR;}
                double scale;if(Tcl_GetDoubleFromObj(interp,pair[1],&scale)!=TCL_OK)return TCL_ERROR;
                if(!std::isfinite(scale)||fabs(scale)>std::numeric_limits<float>::max()){Tcl_SetObjResult(interp,Tcl_NewStringObj("scale must be finite float32",-1));return TCL_ERROR;}
                for(auto &old:*next)if(old.first==a){Tcl_SetObjResult(interp,Tcl_NewStringObj("duplicate adapter",-1));return TCL_ERROR;}
                next->push_back({a,(float)scale});native.push_back(a->adapter);scales.push_back((float)scale);
            }
            // --- P3. Prepare a replacement and transfer the new attachment references
            std::unique_ptr<llama_context,decltype(&llama_free)> replacement(CreateConfiguredContext(state),llama_free);
            if(!replacement) {Tcl_SetObjResult(interp,Tcl_NewStringObj("could not prepare replacement context",-1));return TCL_ERROR;}
            if(llama_set_adapters_lora(replacement.get(),native.data(),native.size(),scales.data())!=0){Tcl_SetObjResult(interp,Tcl_NewStringObj("native adapter application failed",-1));return TCL_ERROR;}
            for(auto &a:*next)++a.first->refs;
            llama_context *old=state->ctx; state->ctx=replacement.release(); llama_free(old);
            if(state->adapters){for(auto &a:*state->adapters)ReleaseLora(a.first);delete state->adapters;}
            state->adapters=next.release();
            return TCL_OK;
        }
        // --- P4. Release an unattached command or copy adapter metadata
        LoraOwner *a=GetLora(interp,objv[2]);if(!a)return TCL_ERROR;
        if(a->model->busy){Tcl_SetObjResult(interp,Tcl_NewStringObj("model is busy",-1));return TCL_ERROR;}
        if(!strcmp(op,"free") && objc==3){
            if(a->refs!=1){Tcl_SetObjResult(interp,Tcl_NewStringObj("adapter is attached to contexts",-1));return TCL_ERROR;}
            if (Tcl_DeleteCommandFromToken(interp, a->command) != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to delete LoRA handle", -1));
                return TCL_ERROR;
            }
            return TCL_OK;
        }
        if(!strcmp(op,"info") && objc==3){
            uint64_t count=llama_adapter_get_alora_n_invocation_tokens(a->adapter);
            const llama_token *ids=llama_adapter_get_alora_invocation_tokens(a->adapter);
            if(count>(uint64_t)std::numeric_limits<int>::max()){Tcl_SetObjResult(interp,Tcl_NewStringObj("invocation tokens exceed Tcl limits",-1));return TCL_ERROR;}
            ScopedTclValue result(interp, Tcl_NewDictObj());
            Tcl_Obj *d = result.obj, *tokens = Tcl_NewListObj(0, NULL);
            for (uint64_t i = 0; i < count; ++i)
                Tcl_ListObjAppendElement(interp, tokens, Tcl_NewIntObj(ids[i]));
            Tcl_DictObjPut(interp, d, Tcl_NewStringObj("invocation_tokens", -1), tokens);
            Tcl_Obj *meta = Tcl_NewDictObj();
            Tcl_DictObjPut(interp, d, Tcl_NewStringObj("metadata", -1), meta);
            for (int i = 0; i < llama_adapter_meta_count(a->adapter); ++i) {
                int k = llama_adapter_meta_key_by_index(a->adapter, i, NULL, 0),
                    v = llama_adapter_meta_val_str_by_index(a->adapter, i, NULL, 0);
                if (k < 0 || v < 0)
                    continue;
                std::vector<char> kb(k + 1), vb(v + 1);
                llama_adapter_meta_key_by_index(a->adapter, i, kb.data(), kb.size());
                llama_adapter_meta_val_str_by_index(a->adapter, i, vb.data(), vb.size());
                Tcl_DictObjPut(
                    interp, meta, Tcl_NewStringObj(kb.data(), k), Tcl_NewStringObj(vb.data(), v));
            }
            Tcl_DictObjPut(interp, d, Tcl_NewStringObj("metadata", -1), meta);
            Tcl_SetObjResult(interp, d);
            return TCL_OK;
        }
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("invalid lora operation or arguments", -1));
    return TCL_ERROR;
}


// ---------- Context controls and loaded model metadata ----------

/**
 * @brief Query or change a generation context through llama::context_control handle operation.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc At least three words, with operation-specific arity.
 * @param[in,out] objv Borrowed Tcl arguments. Conversion may cache representations.
 * @retval TCL_OK A Boolean for causal_attn, a pair for threads, or empty for synchronize and
 *     control_vector.
 * @retval TCL_ERROR Invalid arity, operation, context, mode, ranges, or state, or checked
 *     native or allocation failure.
 *
 * causal_attn reads the effective native flag. synchronize waits for queued work.
 * threads optionally changes inference and batch thread counts (each 1 through
 * 256) and updates the saved configuration used by replacement contexts.
 * It returns effective native counts in inference, batch order.
 *
 * control_vector takes a Tcl list and optional inclusive first and last layers.
 * An active vector requires n_embd * (n_layer - 1) finite float32 components,
 * one block per nonzero layer, even for a restricted interval. Layer bounds
 * default to 1 and n_layer - 1 and require 1 <= first <= last < n_layer.
 * An empty list removes the vector, subject to the same layer bounds.
 * This operation requires synchronized empty native memory with no snapshot or
 * pending KV edit. It prepares a new configured context before applying the
 * change and transferring the context and owned data. Tcl input is borrowed
 * only for the call. Checked failures before transfer preserve the old state.
 *
 * @par Tcl error codes
 * The initial word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}. Later operation or
 * operand-count checks may produce a binding diagnostic instead.
 * Tcl converts thread counts, the control-vector list, optional layer bounds, and float
 * coefficients. A conversion failure retains the error code supplied by Tcl, if set. Tcl error
 * codes on these paths include {TCL VALUE INTEGER} for a noninteger passed to Tcl_GetIntFromObj;
 * {TCL VALUE NUMBER} for some scalar conversion failures; {TCL VALUE LIST BRACE} for an
 * unmatched opening brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Handle effective attention, synchronization and thread queries or updates.
 * - P2. Check empty memory, layer interval and coefficient count.
 * - P3. Convert coefficients and apply to a temporary context before installation.
 */
static int Llama_ContextControl_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(
            interp, 1, objv, "handle threads|synchronize|causal_attn|control_vector ?args?");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    // --- P1. Handle effective attention, synchronization and thread queries or updates
    const char *op = Tcl_GetString(objv[2]);
    if (strcmp(op, "causal_attn") == 0 && objc == 3) {
        Tcl_SetObjResult(interp, Tcl_NewBooleanObj(llama_get_causal_attn(state->ctx)));
        return TCL_OK;
    }
    if (strcmp(op, "synchronize") == 0 && objc == 3) {
        llama_synchronize(state->ctx);
        return TCL_OK;
    }
    if (strcmp(op, "threads") == 0 && (objc == 3 || objc == 5)) {
        if (objc == 5) {
            int a, b;
            if (GetExactIntFromObj(interp, objv[3], &a) != TCL_OK ||
                GetExactIntFromObj(interp, objv[4], &b) != TCL_OK)
                return TCL_ERROR;
            if (a < 1 || a > 256 || b < 1 || b > 256) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("threads must be between 1 and 256", -1));
                return TCL_ERROR;
            }
            llama_set_n_threads(state->ctx, a, b);
            state->context_params.n_threads = a;
            state->context_params.n_threads_batch = b;
        }
        Tcl_Obj *items[] = {Tcl_NewIntObj(llama_n_threads(state->ctx)),
            Tcl_NewIntObj(llama_n_threads_batch(state->ctx))};
        Tcl_SetObjResult(interp, Tcl_NewListObj(2, items));
        return TCL_OK;
    }
    // --- P2. Check empty memory, layer interval and coefficient count
    if (strcmp(op, "control_vector") == 0 && (objc == 4 || objc == 6)) {
        if (state->native_state_only || state->sequence_fork_pending || state->snapshot) {
            Tcl_SetObjResult(interp,Tcl_NewStringObj("control vector changes require synchronized memory and no snapshot or pending fork",-1)); return TCL_ERROR;
        }
        for (uint32_t i = 0; i < llama_n_seq_max(state->ctx); ++i) {
            if (llama_memory_seq_pos_max(llama_get_memory(state->ctx), i) >= 0) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("clear_cache before changing control vectors", -1));
                return TCL_ERROR;
            }
        }
        int count; Tcl_Obj **items;
        if (Tcl_ListObjGetElements(interp,objv[3],&count,&items) != TCL_OK) return TCL_ERROR;
        const int layers=llama_model_n_layer(state->model), dim=llama_model_n_embd(state->model);
        int first=1,last=layers-1;
        if (objc == 6 && (GetExactIntFromObj(interp,objv[4],&first) != TCL_OK || GetExactIntFromObj(interp,objv[5],&last) != TCL_OK)) return TCL_ERROR;
        if ((count && (size_t)count != (size_t)dim*(layers-1)) || first < 1 || last < first || last >= layers) {
            Tcl_SetObjResult(interp,Tcl_NewStringObj("expected n_embd * (n_layer - 1) floats and layers 1 <= first <= last < n_layer",-1)); return TCL_ERROR;
        }
        // --- P3. Convert coefficients and apply to a temporary context before installation
        try {
            std::unique_ptr<std::vector<float> > data(new std::vector<float>(count));
            for (int i=0;i<count;++i) {
                double value;
                if (Tcl_GetDoubleFromObj(interp, items[i], &value) != TCL_OK)
                    return TCL_ERROR;
                if (!std::isfinite(value) || fabs(value) > std::numeric_limits<float>::max()) {
                    Tcl_SetObjResult(interp,
                        Tcl_NewStringObj("control values must be finite float32 numbers", -1));
                    return TCL_ERROR;
                }
                (*data)[i] = (float)value;
            }
            std::unique_ptr<llama_context,decltype(&llama_free)> replacement(CreateConfiguredContext(state),llama_free);
            if(!replacement) {Tcl_SetObjResult(interp,Tcl_NewStringObj("could not prepare replacement context",-1));return TCL_ERROR;}
            if (llama_set_adapter_cvec(replacement.get(),count ? data->data() : NULL,count,dim,first,last) != 0) {
                Tcl_SetObjResult(interp,Tcl_NewStringObj("native control vector application failed",-1)); return TCL_ERROR;
            }
            delete state->control_vector; state->control_vector=data.release();
            state->control_start=first; state->control_end=last;
            llama_context *old=state->ctx; state->ctx=replacement.release(); llama_free(old);
            return TCL_OK;
        } catch (const std::exception &e) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
            return TCL_ERROR;
        }
    }
    Tcl_SetObjResult(
        interp, Tcl_NewStringObj("invalid context_control operation or arguments", -1));
    return TCL_ERROR;
}

/**
 * @brief Read scalar model metadata through llama::model_meta model_handle operation.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Three words for count or keys, or four for get or index.
 * @param[in,out] objv Borrowed Tcl arguments. Conversion may cache representations.
 * @retval TCL_OK An integer for count, a list for keys, a string for get, or a
 *     two-element key/value list for index.
 * @retval TCL_ERROR Invalid arity, invalid or busy model, unsupported operation, index or key
 *     error, or caught standard exception.
 *
 * count and keys use the native loaded-model metadata index. index takes a
 * zero-based index below count and returns key and string value. get selects
 * a scalar by key. The local value lambda queries the required byte length
 * by index, copies the native C string through a local buffer, and returns an
 * empty Tcl string if the initial query fails. Tcl owns the result copies.
 * This path exposes the model's scalar string view and has no typed array
 * representation. Bytes after a native C-string terminator are unavailable.
 * The query modifies neither model nor inference state.
 *
 * @par Tcl error codes
 * The initial word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}. Later operation or
 * operand-count checks may produce a binding diagnostic instead.
 * The index operation propagates Tcl integer conversion errors, including {TCL VALUE INTEGER}
 * for a noninteger index. A converted index outside the metadata range is a separate validation
 * error.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Resolve the loaded-model metadata count.
 * - P2. Copy native metadata strings for key and indexed queries.
 * - P3. Resolve a scalar by key and copy its string representation.
 */
static int Llama_ModelMeta_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3 && objc != 4) {
        Tcl_WrongNumArgs(interp, 1, objv, "model_handle count|keys|get|index ?keyOrIndex?");
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner)
        return TCL_ERROR;
    // --- P1. Resolve the loaded-model metadata count
    const char *op = Tcl_GetString(objv[2]);
    int count = llama_model_meta_count(owner->model);
    if (!strcmp(op, "count") && objc == 3) {
        Tcl_SetObjResult(interp, Tcl_NewIntObj(count));
        return TCL_OK;
    }
    try {
        // --- P2. Copy native metadata strings for key and indexed queries
        /* Function: value
         * Borrows the captured model owner and the zero-based index for this call.
         * key selects the name rather than the value. Returns a new Tcl string.
         * A failed size query yields an empty string. Allocation may throw.
         */
        auto value = [&](int index, bool key) -> Tcl_Obj * {
            int n = key ? llama_model_meta_key_by_index(owner->model, index, NULL, 0)
                        : llama_model_meta_val_str_by_index(owner->model, index, NULL, 0);
            if (n < 0)
                return Tcl_NewStringObj("", 0);
            std::vector<char> b((size_t)n + 1);
            if (key)
                llama_model_meta_key_by_index(owner->model, index, b.data(), b.size());
            else
                llama_model_meta_val_str_by_index(owner->model, index, b.data(), b.size());
            return Tcl_NewStringObj(b.data(), n);
        };
        if (!strcmp(op, "keys") && objc == 3) {
            ScopedTclValue result(interp, Tcl_NewListObj(0, NULL));
            Tcl_Obj *list = result.obj;
            for (int i = 0; i < count; ++i)
                Tcl_ListObjAppendElement(interp, list, value(i, true));
            Tcl_SetObjResult(interp, list);
            return TCL_OK;
        }
        if (!strcmp(op, "index") && objc == 4) {
            int i;
            if (GetExactIntFromObj(interp, objv[3], &i) != TCL_OK)
                return TCL_ERROR;
            if (i < 0 || i >= count) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("metadata index out of range", -1));
                return TCL_ERROR;
            }
            Tcl_Obj *pair[] = {value(i, true), value(i, false)};
            Tcl_SetObjResult(interp, Tcl_NewListObj(2, pair));
            return TCL_OK;
        }
        // --- P3. Resolve a scalar by key and copy its string representation
        if (!strcmp(op, "get") && objc == 4) {
            const char *key = Tcl_GetString(objv[3]);
            int n = llama_model_meta_val_str(owner->model, key, NULL, 0);
            if (n < 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("metadata key absent or not scalar", -1));
                return TCL_ERROR;
            }
            std::vector<char> b((size_t)n + 1);
            llama_model_meta_val_str(owner->model, key, b.data(), b.size());
            Tcl_SetObjResult(interp, Tcl_NewStringObj(b.data(), n));
            return TCL_OK;
        }
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("invalid model_meta operation or arguments", -1));
    return TCL_ERROR;
}


// ---------- GGUF handle lifecycle and typed conversions ----------

/**
 * @brief Process-wide atomic number source for metadata command names.
 * Starts at one. The open path consumes an ID with fetch_add and rejects
 * the maximum value after the increment. The unsigned counter can wrap.
 */
static std::atomic<unsigned long long> next_gguf_handle_id(1);

/**
 * @brief Reject direct calls to a registered GGUF metadata handle command.
 * @param[in,out] interp Interpreter receiving the diagnostic.
 * @retval TCL_ERROR The handle is not directly callable.
 * The unnamed ClientData carries the GGUF owner. This callback ignores it,
 * the word count, and the command words. GgufHandleDelete receives the owner on deletion.
 *
 * @par Execution cycle
 * Tcl invokes the command synchronously on direct calls to the handle.
 */
static int GgufHandleCmd(ClientData, Tcl_Interp *interp, int, Tcl_Obj *const[]) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj("GGUF handle is not directly callable", -1));
    return TCL_ERROR;
}

/**
 * @brief Release the metadata owner when Tcl deletes its command.
 * @param[in] data Owned GgufOwner passed as Tcl deletion data.
 * Deletion releases parsed metadata.
 *
 * @par Execution cycle
 * Explicit closure, command deletion and interpreter teardown use this
 * synchronous delete callback.
 */
static void GgufHandleDelete(ClientData data) {
    GgufOwner *owner = (GgufOwner *)data;
    delete owner;
}

/**
 * @brief Borrow metadata from a live GGUF handle in the current interpreter.
 * @param[in,out] interp Interpreter used for lookup and error reporting.
 * @param[in,out] name Borrowed Tcl command name or cached command object.
 * @return Borrowed owner on success, or null with an invalid-handle diagnostic.
 * Requires matching native callbacks, client data, interpreter and command
 * token, plus a live GGUF context. No ownership transfers to the caller.
 */
static GgufOwner *GetGgufOwner(Tcl_Interp *interp, Tcl_Obj *name) {
    Tcl_Command command = Tcl_GetCommandFromObj(interp, name);
    Tcl_CmdInfo info;
    if (command && Tcl_GetCommandInfoFromToken(command, &info) && info.isNativeObjectProc &&
        info.objProc == GgufHandleCmd && info.deleteProc == GgufHandleDelete &&
        info.objClientData && info.deleteData == info.objClientData) {
        GgufOwner *owner = (GgufOwner *)info.objClientData;
        if (owner->interp == interp && owner->command == command && owner->gguf) {
            return owner;
        }
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid GGUF handle", -1));
    return NULL;
}

/**
 * @brief Map a native metadata type to its Tcl type name.
 * @param[in] type Native GGUF type code.
 * @return A borrowed static C string, or null for an unsupported code.
 */
static const char *GgufTypeName(enum gguf_type type) {
    switch (type) {
    case GGUF_TYPE_UINT8:
        return "uint8";
    case GGUF_TYPE_INT8:
        return "int8";
    case GGUF_TYPE_UINT16:
        return "uint16";
    case GGUF_TYPE_INT16:
        return "int16";
    case GGUF_TYPE_UINT32:
        return "uint32";
    case GGUF_TYPE_INT32:
        return "int32";
    case GGUF_TYPE_FLOAT32:
        return "float32";
    case GGUF_TYPE_BOOL:
        return "bool";
    case GGUF_TYPE_STRING:
        return "string";
    case GGUF_TYPE_ARRAY:
        return "array";
    case GGUF_TYPE_UINT64:
        return "uint64";
    case GGUF_TYPE_INT64:
        return "int64";
    case GGUF_TYPE_FLOAT64:
        return "float64";
    default:
        return NULL;
    }
}

/**
 * @brief Represent an unsigned 64-bit number as exact decimal text.
 * @param[in] value Unsigned value, including values above the signed wide range.
 * @return New Tcl string with zero reference count and its own copied bytes.
 * Allocation failures from decimal conversion propagate.
 */
static Tcl_Obj *GgufUInt64Obj(uint64_t value) {
    const std::string decimal = std::to_string(value);
    return Tcl_NewStringObj(decimal.data(), (int)decimal.size());
}

/**
 * @brief Convert a native size or offset to the metadata decimal representation.
 * @param[in] value Size or offset in its caller-defined units.
 * @return New Tcl string with the decimal uint64 representation of the size.
 * Allocation failures from decimal conversion propagate.
 */
static Tcl_Obj *GgufSizeObj(size_t value) {
    return GgufUInt64Obj((uint64_t)value);
}

/**
 * @brief Copy one native array element without assuming pointer alignment.
 * @param[in] data Borrowed readable native array storage.
 * @param[in] index Zero-based element index.
 * @param[in] size Element size in bytes.
 * @param[out] value Writable object with at least size bytes.
 * @pre Index, extent, and index-times-size address arithmetic are validated
 *      by the caller. The source and destination regions do not overlap.
 */
static void GgufReadArrayElement(const void *data, size_t index, size_t size, void *value) {
    memcpy(value, (const unsigned char *)data + index * size, size);
}

/**
 * @brief Copy one typed scalar metadata value to a Tcl object.
 * @param[in] gguf Borrowed live metadata context.
 * @param[in] key_id Valid zero-based metadata index.
 * @param[in] type Native type of that entry, prevalidated by the caller.
 * @return A new Tcl object, or null for an unsupported type or absent string.
 * Small integers use Tcl int, uint32 and int64 use wide int, and uint64 is
 * decimal text. Floats use Tcl double and bool uses Tcl Boolean. String
 * data is copied from the borrowed C string up to its first terminator.
 */
static Tcl_Obj *GgufScalarValue(
    const struct gguf_context *gguf, int64_t key_id, enum gguf_type type) {
    switch (type) {
    case GGUF_TYPE_UINT8:
        return Tcl_NewIntObj(gguf_get_val_u8(gguf, key_id));
    case GGUF_TYPE_INT8:
        return Tcl_NewIntObj(gguf_get_val_i8(gguf, key_id));
    case GGUF_TYPE_UINT16:
        return Tcl_NewIntObj(gguf_get_val_u16(gguf, key_id));
    case GGUF_TYPE_INT16:
        return Tcl_NewIntObj(gguf_get_val_i16(gguf, key_id));
    case GGUF_TYPE_UINT32:
        return Tcl_NewWideIntObj((Tcl_WideInt)gguf_get_val_u32(gguf, key_id));
    case GGUF_TYPE_INT32:
        return Tcl_NewIntObj(gguf_get_val_i32(gguf, key_id));
    case GGUF_TYPE_FLOAT32:
        return Tcl_NewDoubleObj((double)gguf_get_val_f32(gguf, key_id));
    case GGUF_TYPE_BOOL:
        return Tcl_NewBooleanObj(gguf_get_val_bool(gguf, key_id));
    case GGUF_TYPE_STRING: {
        const char *value = gguf_get_val_str(gguf, key_id);
        return value ? Tcl_NewStringObj(value, -1) : NULL;
    }
    case GGUF_TYPE_UINT64:
        return GgufUInt64Obj(gguf_get_val_u64(gguf, key_id));
    case GGUF_TYPE_INT64:
        return Tcl_NewWideIntObj((Tcl_WideInt)gguf_get_val_i64(gguf, key_id));
    case GGUF_TYPE_FLOAT64:
        return Tcl_NewDoubleObj(gguf_get_val_f64(gguf, key_id));
    default:
        return NULL;
    }
}

/**
 * @brief Copy one numeric or Boolean element from native GGUF array storage.
 * @param[in] data Borrowed native array storage in the selected element type.
 * @param[in] type Primitive numeric or Boolean GGUF type.
 * @param[in] index Zero-based element index, already checked by the caller.
 * @return A new Tcl object, or null for unsupported element types.
 * Integer widths, floating conversion, and Boolean representation match
 * the scalar conversion. Strings require the separate native string getter.
 */
static Tcl_Obj *GgufArrayElement(const void *data, enum gguf_type type, size_t index) {
    switch (type) {
    case GGUF_TYPE_UINT8: {
        uint8_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewIntObj(v);
    }
    case GGUF_TYPE_INT8: {
        int8_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewIntObj(v);
    }
    case GGUF_TYPE_UINT16: {
        uint16_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewIntObj(v);
    }
    case GGUF_TYPE_INT16: {
        int16_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewIntObj(v);
    }
    case GGUF_TYPE_UINT32: {
        uint32_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewWideIntObj((Tcl_WideInt)v);
    }
    case GGUF_TYPE_INT32: {
        int32_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewIntObj(v);
    }
    case GGUF_TYPE_FLOAT32: {
        float v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewDoubleObj((double)v);
    }
    case GGUF_TYPE_BOOL: {
        int8_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewBooleanObj(v != 0);
    }
    case GGUF_TYPE_UINT64: {
        uint64_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return GgufUInt64Obj(v);
    }
    case GGUF_TYPE_INT64: {
        int64_t v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewWideIntObj((Tcl_WideInt)v);
    }
    case GGUF_TYPE_FLOAT64: {
        double v;
        GgufReadArrayElement(data, index, sizeof(v), &v);
        return Tcl_NewDoubleObj(v);
    }
    default:
        return NULL;
    }
}

/**
 * @brief Parse the optional metadata key-list or array slice arguments.
 * @param[in,out] interp Interpreter used for range errors and Tcl conversion.
 * @param[in] objc Number of Tcl command words.
 * @param[in,out] objv Borrowed Tcl argument vector.
 * @param[in] first_option Index at which option-value pairs begin.
 * @param[out] offset Start index after conversion, default zero.
 * @param[out] limit Maximum values requested, default 100.
 * @param[out] range_specified Whether an explicit range was supplied.
 * @retval TCL_OK Unique recognized option pairs with nonnegative converted
 *                wide values and limit at most 10000.
 * @retval TCL_ERROR Invalid pairs, range, duplicate or unrecognized option.
 *                   Outputs may have been partly written.
 * The caller uses the collection size to validate the start and bound the
 * result. Offsets and limits count entries, not bytes. Tcl 8.6 can map
 * a value outside the signed wide range to a different signed value.
 * The checks here apply to the converted value.
 */
static int GgufParseRange(Tcl_Interp *interp,
    int objc,
    Tcl_Obj *const objv[],
    int first_option,
    Tcl_WideInt *offset,
    Tcl_WideInt *limit,
    bool *range_specified) {
    bool saw_offset = false;
    bool saw_limit = false;
    *offset = 0;
    *limit = 100;
    *range_specified = false;
    if ((objc - first_option) % 2 != 0) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("options must be -offset value and/or -limit value", -1));
        return TCL_ERROR;
    }
    for (int i = first_option; i < objc; i += 2) {
        const char *option = Tcl_GetString(objv[i]);
        Tcl_WideInt value;
        if (GetExactWideIntFromObj(interp, objv[i + 1], &value) != TCL_OK)
            return TCL_ERROR;
        if (value < 0) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("offset and limit must be nonnegative", -1));
            return TCL_ERROR;
        }
        if (!strcmp(option, "-offset")) {
            if (saw_offset) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -offset option", -1));
                return TCL_ERROR;
            }
            saw_offset = true;
            *offset = value;
        } else if (!strcmp(option, "-limit")) {
            if (saw_limit) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -limit option", -1));
                return TCL_ERROR;
            }
            saw_limit = true;
            *limit = value;
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown range option \"%s\"", option));
            return TCL_ERROR;
        }
    }
    *range_specified = saw_offset || saw_limit;
    if (*limit > 10000) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("limit cannot exceed 10000 values per query", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}


// ---------- Read-only GGUF commands ----------

/**
 * @brief Open read-only GGUF metadata from a path or a bounded byte prefix.
 * @details Tclllama_Init supplies NULL as the unnamed ClientData. This callback ignores it.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Two command words for a path or three for -prefix bytes.
 * @param[in,out] objv Borrowed Tcl arguments. Conversion may cache representations.
 * @retval TCL_OK The Tcl metadata handle command name.
 * @retval TCL_ERROR Invalid arguments, native parse, allocation, identity, or registration failure.
 *
 * The prefix form accepts up to 8 MiB including all metadata and tensor descriptors.
 * Neither form allocates a tensor data context. The native parser copies metadata
 * before returning. A scoped owner releases the context unless transferred to Tcl.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their own.
 *
 * @par Processing flow
 * - P1. Select and validate the input.
 * - P2. Parse metadata and acquire its scoped owner.
 * - P3. Reserve a command name and transfer the metadata to Tcl.
 */
static int Llama_GgufOpen_Cmd(
    ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    // --- P1. Validate the input without opening the model
    const bool fromPrefix = objc == 3 && !strcmp(Tcl_GetString(objv[1]), "-prefix");
    if (objc != 2 && !fromPrefix) {
        Tcl_WrongNumArgs(interp, 1, objv, "path | -prefix bytes");
        return TCL_ERROR;
    }
    const char *nativePath = nullptr;
    int length = 0;
    const unsigned char *prefix = nullptr;
    if (fromPrefix) {
        prefix = Tcl_GetByteArrayFromObj(objv[2], &length);
        if (length < 1 || length > 8 * 1024 * 1024) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("GGUF prefix must contain 1 to 8388608 bytes", -1));
            return TCL_ERROR;
        }
    } else {
        if (TclObjectHasNul(objv[1])) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("GGUF path cannot contain NUL", -1));
            return TCL_ERROR;
        }
        if (Tcl_FSConvertToPathType(interp, objv[1]) != TCL_OK) {
            return TCL_ERROR;
        }
        nativePath = static_cast<const char *>(Tcl_FSGetNativePath(objv[1]));
        if (!nativePath) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("could not convert GGUF path", -1));
            return TCL_ERROR;
        }
    }
    // --- P2. Parse the metadata and acquire its scoped owner
    std::unique_ptr<GgufOwner> owner(new GgufOwner{interp, nullptr, nullptr});
    struct gguf_init_params params = {true, nullptr};
    if (fromPrefix) {
        owner->gguf = gguf_init_from_buffer(prefix, static_cast<size_t>(length), params);
    } else {
        owner->gguf = gguf_init_from_file(nativePath, params);
    }
    if (!owner->gguf) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("failed to open or parse GGUF metadata", -1));
        return TCL_ERROR;
    }
    // --- P3. Reserve a command name and transfer the metadata to Tcl
    std::string handle;
    for (;;) {
        unsigned long long id;
        if (!ReserveHandleId(next_gguf_handle_id, id)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("GGUF handle identity space exhausted", -1));
            return TCL_ERROR;
        }
        handle = "::llama::gguf" + std::to_string(id);
        if (!Tcl_FindCommand(interp, handle.c_str(), NULL, TCL_GLOBAL_ONLY))
            break;
    }
#ifdef TCLLLAMA_TESTING
    if (!ConsumeTestFailure(interp, "gguf_publish"))
#endif
        owner->command = Tcl_CreateObjCommand(
            interp, handle.c_str(), GgufHandleCmd, owner.get(), GgufHandleDelete);
    if (!owner->command) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("failed to create GGUF handle", -1));
        return TCL_ERROR;
    }
    owner.release();
    Tcl_SetObjResult(interp, Tcl_NewStringObj(handle.data(), (int)handle.size()));
    return TCL_OK;
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Could not open GGUF metadata: %s", error.what()));
    return TCL_ERROR;
}

/**
 * @brief Release a read-only metadata handle through llama::gguf_close gguf_handle.
 * @details Tclllama_Init supplies NULL as the unnamed ClientData. This callback ignores it.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly two command words.
 * @param[in,out] objv Borrowed Tcl arguments. Conversion may cache representations.
 * @retval TCL_OK Tcl deleted the verified command token.
 * @retval TCL_ERROR Invalid arity or handle, or Tcl rejected token deletion.
 *
 * @par Tcl result
 * A valid invocation leaves an empty Tcl result.
 *
 * @par Errors
 * An incorrect word count uses Tcl_WrongNumArgs with "gguf_handle"
 * and sets the Tcl error code {TCL WRONGARGS}. Handle validation reports
 * "Invalid GGUF handle". A renamed live handle is accepted by its current name.
 *
 * @par Side effects
 * Tcl invalidates the verified token and its deletion callback frees the
 * parsed metadata.
 */
static int Llama_GgufClose_Cmd(ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "gguf_handle");
        return TCL_ERROR;
    }
    GgufOwner *owner = GetGgufOwner(interp, objv[1]);
    if (!owner)
        return TCL_ERROR;
    if (Tcl_DeleteCommandFromToken(interp, owner->command) != 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to delete GGUF handle", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

/**
 * @brief Read typed GGUF metadata through llama::gguf gguf_handle operation.
 * @details Tclllama_Init supplies NULL as the unnamed ClientData. This callback ignores it.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc At least three command words, with operation-specific arity.
 * @param[in,out] objv Borrowed Tcl arguments. Conversion may cache representations.
 * @retval TCL_OK A Tcl dictionary for info or get, or a list for keys.
 * @retval TCL_ERROR Invalid arity, handle, operation, key, range options, offset, or native
 *     type, or caught standard exception.
 *
 * info reports version, alignment in bytes, key and tensor counts, and data
 * offset in bytes. keys reads names in native order. get rejects U+0000 in
 * the lookup key and returns type/value for scalars. Arrays return type,
 * element_type, count, offset and values. Values are copied into Tcl.
 * The metadata remains read-only. Scalar get rejects explicit range options.
 *
 * Keys, tensors and arrays use zero-based offsets up to and including the collection
 * count. A slice ends at the smaller of the requested limit and entries
 * remaining. Default offset and limit are zero and 100, with a limit cap of
 * 10000. A terminal offset or zero limit yields an empty list. Numeric array
 * sizes are checked before reading storage; nested arrays are rejected.
 * Native string getters report C strings without a byte length. Embedded NUL
 * bytes and any suffix after them cannot be preserved by this interface.
 *
 * Tensor descriptors copy name, type, padded GGML shape, logical bytes and
 * offset relative to the GGUF data section. Payloads are never read.
 *
 * @par Tcl error codes
 * The initial word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}. Later operation or
 * operand-count checks may produce a binding diagnostic instead.
 * GgufParseRange propagates Tcl wide-integer conversion errors for range options. Missing
 * values, invalid options, and out-of-range converted values have binding diagnostics. A
 * conversion failure retains the error code supplied by Tcl, if set. Tcl error codes on these
 * paths include {TCL VALUE NUMBER} for some scalar conversion failures.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Read handle-level counts for the info branch.
 * - P2. Bound the requested slice of key names.
 * - P3. Copy a bounded page of tensor descriptors.
 * - P4. Resolve the metadata key and dispatch by its native type.
 * - P5. Validate array type, extent and storage, then copy the selected segment.
 */
static int Llama_Gguf_Cmd(ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc < 3) {
        Tcl_WrongNumArgs(
            interp, 1, objv, "gguf_handle info|keys|tensors|get ?key? ?-offset value? ?-limit value?");
        return TCL_ERROR;
    }
    GgufOwner *owner = GetGgufOwner(interp, objv[1]);
    if (!owner)
        return TCL_ERROR;
    // --- P1. Read handle-level counts for the info branch
    const char *operation = Tcl_GetString(objv[2]);
    const int64_t key_count = gguf_get_n_kv(owner->gguf);
    try {
        if (!strcmp(operation, "info") && objc == 3) {
            Tcl_Obj *result = Tcl_NewDictObj();
            Tcl_DictObjPut(interp,
                result,
                Tcl_NewStringObj("version", -1),
                Tcl_NewWideIntObj((Tcl_WideInt)gguf_get_version(owner->gguf)));
            Tcl_DictObjPut(interp,
                result,
                Tcl_NewStringObj("alignment", -1),
                GgufSizeObj(gguf_get_alignment(owner->gguf)));
            Tcl_DictObjPut(interp,
                result,
                Tcl_NewStringObj("key_count", -1),
                Tcl_NewWideIntObj((Tcl_WideInt)key_count));
            Tcl_DictObjPut(interp,
                result,
                Tcl_NewStringObj("tensor_count", -1),
                Tcl_NewWideIntObj((Tcl_WideInt)gguf_get_n_tensors(owner->gguf)));
            Tcl_DictObjPut(interp,
                result,
                Tcl_NewStringObj("data_offset", -1),
                GgufSizeObj(gguf_get_data_offset(owner->gguf)));
            Tcl_SetObjResult(interp, result);
            return TCL_OK;
        }
        // --- P2. Bound the requested slice of key names
        if (!strcmp(operation, "keys")) {
            Tcl_WideInt offset, limit;
            bool range_specified;
            if (GgufParseRange(interp, objc, objv, 3, &offset, &limit, &range_specified) != TCL_OK)
                return TCL_ERROR;
            (void)range_specified;
            if ((uint64_t)offset > (uint64_t)key_count) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("key offset is out of range", -1));
                return TCL_ERROR;
            }
            const uint64_t available = (uint64_t)key_count - (uint64_t)offset;
            const size_t amount = (size_t)std::min<uint64_t>((uint64_t)limit, available);
            Tcl_Obj *list = Tcl_NewListObj(0, NULL);
            for (size_t i = 0; i < amount; ++i) {
                const char *key = gguf_get_key(owner->gguf, (int64_t)((uint64_t)offset + i));
                if (!key)
                    throw std::runtime_error("GGUF returned a null metadata key");
                Tcl_ListObjAppendElement(interp, list, Tcl_NewStringObj(key, -1));
            }
            Tcl_SetObjResult(interp, list);
            return TCL_OK;
        }
        // --- P3. Copy a bounded page of tensor descriptors
        if (!strcmp(operation, "tensors")) {
            Tcl_WideInt offset, limit;
            bool range_specified;
            if (GgufParseRange(interp, objc, objv, 3, &offset, &limit,
                    &range_specified) != TCL_OK) {
                return TCL_ERROR;
            }
            (void)range_specified;
            const int64_t count = gguf_get_n_tensors(owner->gguf);
            if (offset > count) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("tensor offset is out of range", -1));
                return TCL_ERROR;
            }
            const int64_t end = offset + std::min<int64_t>(limit, count - offset);
            const ScopedTclValue page(interp, Tcl_NewListObj(0, nullptr));
            for (int64_t id = offset; id < end; ++id) {
                const ScopedTclValue entry(interp, Tcl_NewDictObj());
                Tcl_Obj *shape = Tcl_NewListObj(0, nullptr);
                const int64_t *dimensions = gguf_get_tensor_ne(owner->gguf, id);
                for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
                    Tcl_ListObjAppendElement(interp, shape, Tcl_NewWideIntObj(dimensions[axis]));
                }
                const auto type = gguf_get_tensor_type(owner->gguf, id);
                Tcl_DictObjPut(interp, entry.obj, Tcl_NewStringObj("shape", -1), shape);
                Tcl_DictObjPut(interp, entry.obj, Tcl_NewStringObj("name", -1),
                    Tcl_NewStringObj(gguf_get_tensor_name(owner->gguf, id), -1));
                Tcl_DictObjPut(interp, entry.obj, Tcl_NewStringObj("type", -1),
                    Tcl_NewStringObj(ggml_type_name(type), -1));
                Tcl_DictObjPut(interp, entry.obj, Tcl_NewStringObj("bytes", -1),
                    GgufSizeObj(gguf_get_tensor_size(owner->gguf, id)));
                Tcl_DictObjPut(interp, entry.obj, Tcl_NewStringObj("offset", -1),
                    GgufSizeObj(gguf_get_tensor_offset(owner->gguf, id)));
                Tcl_ListObjAppendElement(interp, page.obj, entry.obj);
            }
            Tcl_SetObjResult(interp, page.obj);
            return TCL_OK;
        }
        // --- P4. Resolve the metadata key and dispatch by its native type
        if (!strcmp(operation, "get") && objc >= 4) {
            if (TclObjectHasNul(objv[3])) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("GGUF keys cannot contain NUL", -1));
                return TCL_ERROR;
            }
            const char *key = Tcl_GetString(objv[3]);
            Tcl_WideInt offset, limit;
            bool range_specified;
            if (GgufParseRange(interp, objc, objv, 4, &offset, &limit, &range_specified) != TCL_OK)
                return TCL_ERROR;
            const int64_t key_id = gguf_find_key(owner->gguf, key);
            if (key_id < 0 || key_id >= key_count) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("GGUF key not found: %s", key));
                return TCL_ERROR;
            }
            const enum gguf_type type = gguf_get_kv_type(owner->gguf, key_id);
            const char *type_name = GgufTypeName(type);
            if (!type_name)
                throw std::runtime_error("GGUF contains an unsupported metadata type");
            if (type != GGUF_TYPE_ARRAY) {
                if (range_specified) {
                    Tcl_SetObjResult(
                        interp, Tcl_NewStringObj("-offset and -limit apply only to arrays", -1));
                    return TCL_ERROR;
                }
                Tcl_Obj *value = GgufScalarValue(owner->gguf, key_id, type);
                if (!value)
                    throw std::runtime_error("GGUF scalar type has no safe Tcl representation");
                Tcl_Obj *result = Tcl_NewDictObj();
                Tcl_DictObjPut(
                    interp, result, Tcl_NewStringObj("type", -1), Tcl_NewStringObj(type_name, -1));
                Tcl_DictObjPut(interp, result, Tcl_NewStringObj("value", -1), value);
                Tcl_SetObjResult(interp, result);
                return TCL_OK;
            }

            // --- P5. Validate array type, extent and storage, then copy the selected segment
            const enum gguf_type element_type = gguf_get_arr_type(owner->gguf, key_id);
            const char *element_name = GgufTypeName(element_type);
            if (!element_name || element_type == GGUF_TYPE_ARRAY) {
                throw std::runtime_error("GGUF array has an unsupported element type");
            }
            const size_t count = gguf_get_arr_n(owner->gguf, key_id);
            if ((uint64_t)offset > (uint64_t)count) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("array offset is out of range", -1));
                return TCL_ERROR;
            }
            const size_t start = (size_t)offset;
            const size_t available = count - start;
            const size_t amount = (size_t)std::min<uint64_t>((uint64_t)limit, (uint64_t)available);
            Tcl_Obj *values = Tcl_NewListObj(0, NULL);
            if (element_type == GGUF_TYPE_STRING) {
                for (size_t i = 0; i < amount; ++i) {
                    const char *value = gguf_get_arr_str(owner->gguf, key_id, start + i);
                    if (!value)
                        throw std::runtime_error("GGUF returned a null array string");
                    Tcl_ListObjAppendElement(interp, values, Tcl_NewStringObj(value, -1));
                }
            } else {
                size_t element_size = 0;
                switch (element_type) {
                case GGUF_TYPE_UINT8:
                case GGUF_TYPE_INT8:
                case GGUF_TYPE_BOOL:
                    element_size = 1;
                    break;
                case GGUF_TYPE_UINT16:
                case GGUF_TYPE_INT16:
                    element_size = 2;
                    break;
                case GGUF_TYPE_UINT32:
                case GGUF_TYPE_INT32:
                case GGUF_TYPE_FLOAT32:
                    element_size = 4;
                    break;
                case GGUF_TYPE_UINT64:
                case GGUF_TYPE_INT64:
                case GGUF_TYPE_FLOAT64:
                    element_size = 8;
                    break;
                default:
                    break;
                }
                if (!element_size || count > std::numeric_limits<size_t>::max() / element_size) {
                    throw std::runtime_error(
                        "GGUF array size is invalid or overflows addressable memory");
                }
                const void *data = gguf_get_arr_data(owner->gguf, key_id);
                if (count && !data)
                    throw std::runtime_error("GGUF returned null array data");
                for (size_t i = 0; i < amount; ++i) {
                    Tcl_Obj *value = GgufArrayElement(data, element_type, start + i);
                    if (!value)
                        throw std::runtime_error("GGUF array type has no safe Tcl representation");
                    Tcl_ListObjAppendElement(interp, values, value);
                }
            }
            Tcl_Obj *result = Tcl_NewDictObj();
            Tcl_DictObjPut(
                interp, result, Tcl_NewStringObj("type", -1), Tcl_NewStringObj("array", -1));
            Tcl_DictObjPut(interp,
                result,
                Tcl_NewStringObj("element_type", -1),
                Tcl_NewStringObj(element_name, -1));
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("count", -1), GgufSizeObj(count));
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("offset", -1), GgufSizeObj(start));
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("values", -1), values);
            Tcl_SetObjResult(interp, result);
            return TCL_OK;
        }
    } catch (const std::exception &error) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("invalid gguf operation or arguments", -1));
    return TCL_ERROR;
}


// ---------- Device and backend introspection ----------

/**
 * @def DEVICE_PUT(obj, key, val)
 * @brief Insert one device-property value into a local Tcl dictionary.
 * @param[in,out] obj Writable Tcl destination dictionary.
 * @param[in] key Borrowed NUL-terminated property name copied into a Tcl key.
 * @param[in] val Tcl value retained by the dictionary on success.
 * @return Tcl_DictObjPut status. The caller discards it.
 * Uses interp in Llama_Devices_Cmd and writes one entry per invocation.
 */

/**
 * @brief Enumerate registered devices through llama::devices.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly one command word.
 * @param[in,out] objv Borrowed Tcl arguments. Conversion may cache representations.
 * @retval TCL_OK A Tcl list with a dictionary per available registry entry.
 * @retval TCL_ERROR Extra arguments were supplied.
 *
 * Skips null native handles and retains each device's registry index.
 * Dicts copy the native type, optional name, description, device ID, backend,
 * memory counts in bytes when representable as Tcl wide integers, and capability
 * flags. Registry handles and strings are borrowed only during this call.
 * Enumeration describes the current registry and does not evaluate a model
 * or establish actual acceleration or tensor placement.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_Devices_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }
    Tcl_Obj *devices = Tcl_NewListObj(0, NULL);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (!device)
            continue;
        struct ggml_backend_dev_props p = {};
        ggml_backend_dev_get_props(device, &p);
        const char *type = "unknown";
        switch (p.type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:
            type = "cpu";
            break;
        case GGML_BACKEND_DEVICE_TYPE_GPU:
            type = "gpu";
            break;
        case GGML_BACKEND_DEVICE_TYPE_IGPU:
            type = "igpu";
            break;
        case GGML_BACKEND_DEVICE_TYPE_ACCEL:
            type = "accelerator";
            break;
        case GGML_BACKEND_DEVICE_TYPE_META:
            type = "meta";
            break;
        }
        Tcl_Obj *entry = Tcl_NewDictObj();
        Tcl_Obj *caps = Tcl_NewDictObj();
        /* DEVICE_PUT copies key and inserts val into obj using interp.
         * The dictionary retains val on success. The put status is unchecked.
         */
#define DEVICE_PUT(obj, key, val) Tcl_DictObjPut(interp, obj, Tcl_NewStringObj(key, -1), val)
        DEVICE_PUT(entry, "index", Tcl_NewWideIntObj((Tcl_WideInt)i));
        DEVICE_PUT(entry, "type", Tcl_NewStringObj(type, -1));
        if (p.name)
            DEVICE_PUT(entry, "name", Tcl_NewStringObj(p.name, -1));
        if (p.description)
            DEVICE_PUT(entry, "description", Tcl_NewStringObj(p.description, -1));
        if (p.device_id)
            DEVICE_PUT(entry, "device_id", Tcl_NewStringObj(p.device_id, -1));
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        const char *backend = reg ? ggml_backend_reg_name(reg) : NULL;
        if (backend)
            DEVICE_PUT(entry, "backend", Tcl_NewStringObj(backend, -1));
        if (p.memory_free <= (size_t)std::numeric_limits<Tcl_WideInt>::max())
            DEVICE_PUT(entry, "memory_free", Tcl_NewWideIntObj((Tcl_WideInt)p.memory_free));
        if (p.memory_total <= (size_t)std::numeric_limits<Tcl_WideInt>::max())
            DEVICE_PUT(entry, "memory_total", Tcl_NewWideIntObj((Tcl_WideInt)p.memory_total));
        DEVICE_PUT(caps, "async", Tcl_NewBooleanObj(p.caps.async));
        DEVICE_PUT(caps, "host_buffer", Tcl_NewBooleanObj(p.caps.host_buffer));
        DEVICE_PUT(caps, "buffer_from_host_ptr", Tcl_NewBooleanObj(p.caps.buffer_from_host_ptr));
        DEVICE_PUT(caps, "events", Tcl_NewBooleanObj(p.caps.events));
        DEVICE_PUT(caps, "mmap_support", Tcl_NewBooleanObj(p.caps.mmap_support));
        DEVICE_PUT(entry, "capabilities", caps);
        Tcl_ListObjAppendElement(interp, devices, entry);
#undef DEVICE_PUT
    }
    Tcl_SetObjResult(interp, devices);
    return TCL_OK;
}

/**
 * @brief Report backend registry information through llama::backend_info.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter used for lookup, conversion, and results.
 * @param[in] objc Exactly one command word.
 * @param[in,out] objv Borrowed Tcl arguments. Conversion may cache representations.
 * @retval TCL_OK A dictionary containing backends, mmap, mlock, gpu_offload and rpc.
 * @retval TCL_ERROR Extra arguments were supplied.
 *
 * Each backend entry copies an optional name and a feature dictionary from the
 * native feature hook when exposed. Missing feature values become empty strings.
 * mmap and mlock describe native platform support. The pinned gpu_offload
 * predicate tests for a registered GPU or iGPU device or RPC backend. rpc
 * tests for a registered RPC backend. The predicates may load registry plugins
 * when the registry is empty. These booleans do not measure usable memory,
 * establish a remote connection, or report placement for a model or context.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 */
static int Llama_BackendInfo_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_Obj *backends = Tcl_NewListObj(0, NULL);
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        if (!reg)
            continue;
        Tcl_Obj *entry = Tcl_NewDictObj();
        const char *name = ggml_backend_reg_name(reg);
        if (name)
            Tcl_DictObjPut(interp, entry, Tcl_NewStringObj("name", -1), Tcl_NewStringObj(name, -1));
        Tcl_Obj *features = Tcl_NewDictObj();
        ggml_backend_get_features_t get_features =
            (ggml_backend_get_features_t)ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_get_features");
        if (get_features) {
            struct ggml_backend_feature *list = get_features(reg);
            if (list)
                for (struct ggml_backend_feature *f = list; f->name; ++f) {
                    Tcl_DictObjPut(interp,
                        features,
                        Tcl_NewStringObj(f->name, -1),
                        Tcl_NewStringObj(f->value ? f->value : "", -1));
                }
        }
        Tcl_DictObjPut(interp, entry, Tcl_NewStringObj("features", -1), features);
        Tcl_ListObjAppendElement(interp, backends, entry);
    }
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("backends", -1), backends);
    Tcl_DictObjPut(
        interp, result, Tcl_NewStringObj("mmap", -1), Tcl_NewBooleanObj(llama_supports_mmap()));
    Tcl_DictObjPut(
        interp, result, Tcl_NewStringObj("mlock", -1), Tcl_NewBooleanObj(llama_supports_mlock()));
    Tcl_DictObjPut(interp,
        result,
        Tcl_NewStringObj("gpu_offload", -1),
        Tcl_NewBooleanObj(llama_supports_gpu_offload()));
    Tcl_DictObjPut(
        interp, result, Tcl_NewStringObj("rpc", -1), Tcl_NewBooleanObj(llama_supports_rpc()));
    Tcl_SetObjResult(interp, result);
    return TCL_OK;
}

/* Create a sequence-local configuration from immutable handle defaults, never another sequence. */
// ---------- Independent sequence sampling and generation ----------

/**
 * @brief Hold one reference to a non-null Tcl object for a local scope.
 * Use one guard per acquired reference. Copying the guard would not acquire another reference.
 */
struct TclObjectReference {
    Tcl_Obj *value; ///< Tcl object kept alive by the reference.
    /**
     * @brief Acquire one Tcl reference to the supplied object.
     * @param[in] obj Non-null object. Its previous reference holders retain ownership of their references.
     */
    explicit TclObjectReference(Tcl_Obj *obj) : value(obj) {
        Tcl_IncrRefCount(value);
    }
    /**
     * @brief Release the reference. Tcl may destroy the object.
     */
    ~TclObjectReference() {
        Tcl_DecrRefCount(value);
    }
};

/**
 * @brief Generate raw token IDs or text with independent sequence sampling.
 * @param[in,out] interp Interpreter for input conversion, callbacks, and results.
 * @param[in,out] state Live, synchronized, idle generation handle with sequence sampling enabled.
 * @param[in] id Registered sequence ID. Its prefill must have saved logits.
 * @param[in] objc Number of Tcl words. Options start at index four.
 * @param[in] objv Borrowed Tcl argument vector, valid throughout this call.
 * @param[in] text_output True for text, with optional callback and stop token IDs.
 * @retval TCL_OK Sets the output or the detail dictionary from SetGenerationResult().
 * @retval TCL_ERROR Invalid arguments, sampler or logits, Tcl control or delivery error,
 *                   failed token conversion, or failed decode. Standard exceptions may
 *                   reach the Tcl dispatcher.
 * Options are unique pairs: -control, -details, -options and -max_tokens along
 * with -callback and -stop_ids in text mode. The explicit maximum is 1–4096
 * tokens. The default is positive num_predict or one. An override that changes
 * num_predict conflicts with an explicit maximum. Sampling options can change
 * before sampling starts. The new chain transfers to the sequence after construction.
 * Each accepted ordinary token that decodes advances the position and replaces its
 * logits. Sequence zero also advances the handle position. Sampling accepts terminal
 * and text stop tokens before the stop check. EOG and control tokens mark the
 * sequence finished, while a text stop ID or marker leaves that flag unset.
 * Successful stop reasons are already_finished, token_limit, cancelled, eog,
 * control_token, stop_id, text_marker, and context_limit. Cancellation and
 * capacity exhaustion preserve committed positions. Sampling,
 * callback, conversion and decode failures in the loop reset all sequences.
 * An exception reaching the dispatcher can leave changes from earlier iterations.
 *
 * @par Processing flow
 * - P1. Validate options and prepare or replace the sequence sampler.
 * - P2. Run control and sampling while the handle is busy.
 * - P3. Convert and deliver text before decoding the token.
 * - P4. Decode an ordinary token and commit logits and positions.
 * - P5. Flush buffered text and publish the result and termination reason.
 *
 * @par Execution cycle
 * Poll the Tcl control prefix before each sample with the count of already decoded
 * ordinary tokens. Stream nonempty text synchronously before the current decode and
 * flush pending text at exit when the buffer did not stop. Text can reach the
 * callback and result before its token is decoded. The operation guard retains
 * resources and marks the handle and model busy. Usual handle lookup rejects
 * reentry on this handle or another context of the same model.
 * Callback handling checks whether Tcl deleted the handle. Raw mode returns only
 * decoded token IDs and does not invoke a delivery callback.
 */
static int GenerateSequence(Tcl_Interp *interp,
    LlamaState *state,
    int id,
    int objc,
    Tcl_Obj *const objv[],
    bool text_output) {
    // --- P1. Validate options and prepare the sequence sampler
    if (!state->sequence_generation) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Requires sequence_sampling true at initialization", -1));
        return TCL_ERROR;
    }
    if ((objc - 4) % 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Expected option-value pairs", -1));
        return TCL_ERROR;
    }
    SequenceSampling *s = (*state->sequence_sampling)[id];
    SamplingOptions options = s ? s->options : SamplingOptionsFromState(state);
    const int prior_limit = options.n_predict;
    bool configure = false, saw_max = false;
    const char *callback = NULL;
    GenerationControl control;
    int maximum = options.n_predict > 0 ? options.n_predict : 1;
    std::vector<llama_token> stop_ids;
    std::vector<std::string> seen;
    for (int i = 4; i < objc; i += 2) {
        const char *key = Tcl_GetString(objv[i]);
        for (size_t j = 0; j < seen.size(); ++j) {
            if (seen[j] == key) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate option \"%s\"", key));
                return TCL_ERROR;
            }
        }
        seen.push_back(key);
        if (!strcmp(key, "-control") || !strcmp(key, "-details")) {
            if (ParseGenerationControl(interp, key, objv[i + 1], &control) != TCL_OK)
                return TCL_ERROR;
        } else if (strcmp(key, "-options") == 0 && !configure) {
            if (s && s->started) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Sampling options are frozen after generation starts; clear_cache or recreate sequence", -1)); return TCL_ERROR; }
            if (ParseSamplingDict(interp, objv[i+1], llama_vocab_n_tokens(state->vocab), &options) != TCL_OK) return TCL_ERROR;
            configure = true;
        } else if (strcmp(key, "-max_tokens") == 0 && !saw_max) {
            if (ParseOptionInt(interp, key, objv[i + 1], &maximum, 1, 4096) != TCL_OK)
                return TCL_ERROR;
            saw_max = true;
        } else if (strcmp(key, "-callback") == 0 && text_output) {
            callback = Tcl_GetString(objv[i + 1]);
            if (!callback[0]) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("option \"-callback\" must not be empty", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(key, "-stop_ids") == 0 && text_output) {
            int count;
            Tcl_Obj **items;
            if (Tcl_ListObjGetElements(interp, objv[i + 1], &count, &items) != TCL_OK)
                return TCL_ERROR;
            const int vocabulary = llama_vocab_n_tokens(state->vocab);
            for (int j = 0; j < count; ++j) {
                int token;
                if (GetExactIntFromObj(interp, items[j], &token) != TCL_OK)
                    return TCL_ERROR;
                if (token < 0 || token >= vocabulary) {
                    Tcl_SetObjResult(interp,
                        Tcl_ObjPrintf("stop token ID must be between 0 and %d", vocabulary - 1));
                    return TCL_ERROR;
                }
                stop_ids.push_back((llama_token)token);
            }
        } else {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("Unknown or duplicate sequence generation option", -1));
            return TCL_ERROR;
        }
    }
    if (configure && options.n_predict != prior_limit) {
        if (saw_max) {
            Tcl_SetObjResult(
                interp, Tcl_NewStringObj("num_predict and -max_tokens cannot be combined", -1));
            return TCL_ERROR;
        }
        maximum = options.n_predict > 0 ? options.n_predict : 1;
    }
    if (!s || s->logits.empty()) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Sequence requires prefill before generation", -1));
        return TCL_ERROR;
    }
    if (configure || !s->sampler) {
        llama_sampler *sampler = NULL;
        try {
            sampler = CreateSampler(state, options);
        } catch (const std::exception &error) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
            return TCL_ERROR;
        } catch (...) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not construct sequence sampler", -1));
            return TCL_ERROR;
        }
        if (!sampler) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid sequence sampler or grammar", -1));
            return TCL_ERROR;
        }
        if (s->sampler)
            llama_sampler_free(s->sampler);
        s->sampler = sampler;
        std::swap(s->options, options);
    }
    // --- P2. Run control and sampling under the operation guard
    LlamaOperation operation(state);
    TclObjectReference token_result(Tcl_NewListObj(0, NULL));
    SequenceResponseBuffer response;
    TextBuffer text_buffer(
        text_output && s->options.grammar.empty() && s->options.json_schema.empty());
    int &position = (*state->sequence_positions)[id];
    int vocabulary = llama_vocab_n_tokens(state->vocab);
    int generated = 0;
    const char *reason = s->finished ? "already_finished" : "token_limit";
    for (int i = 0; i < maximum && !s->finished && position < (int)llama_n_ctx_seq(state->ctx);
        ++i) {
        bool cancelled;
        if (PollGenerationControl(interp, state, control, generated, &cancelled) != TCL_OK) {
            ResetInferenceState(state);
            return TCL_ERROR;
        }
        if (cancelled) {
            reason = "cancelled";
            break;
        }
        llama_token token;
        s->started = true;
        if (SampleFromLogits(interp, s->sampler, vocabulary, s->logits.data(), &token) != TCL_OK) {
            ResetInferenceState(state);
            return GenerationError(interp, "sampling_error");
        }
        if (llama_vocab_is_eog(state->vocab, token) ||
            (llama_vocab_get_attr(state->vocab, token) & LLAMA_TOKEN_ATTR_CONTROL)) {
            reason = llama_vocab_is_eog(state->vocab, token) ? "eog" : "control_token";
            s->finished = true;
            break;
        }
        // --- P3. Convert and deliver text before decoding
        if (text_output) {
            if (std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end()) {
                reason = "stop_id";
                break;
            }

            char small_piece[512];
            int piece_size = llama_token_to_piece(
                state->vocab, token, small_piece, sizeof(small_piece), 0, false);
            std::vector<char> large_piece;
            const char *piece = small_piece;
            if (piece_size < 0) {
                large_piece.resize((size_t)-piece_size);
                piece_size = llama_token_to_piece(
                    state->vocab, token, large_piece.data(), large_piece.size(), 0, false);
                piece = large_piece.data();
            }
            if (piece_size < 0) {
                ResetInferenceState(state);
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Token conversion failed", -1));
                return GenerationError(interp, "conversion_error");
            }
            if (piece_size > 0 && DeliverText(interp,
                                      state,
                                      callback,
                                      &response.value,
                                      text_buffer.push(piece, (size_t)piece_size)) != TCL_OK)
                return TCL_ERROR;
            if (text_buffer.stopped()) {
                reason = "text_marker";
                break;
            }
        }
        // --- P4. Decode an ordinary token and commit progress
#ifdef TCLLLAMA_TESTING
        const int status = ConsumeTestFailure(interp, "sequence_decode")
            ? -1 : DecodeToken(state, token, position, id);
#else
        const int status = DecodeToken(state, token, position, id);
#endif
        if (status == 0)
            state->sequence_fork_pending = false;
        const float *logits = status == 0 ? llama_get_logits_ith(state->ctx, -1) : NULL;
        if (!logits) {
            ResetInferenceState(state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed; all sequences reset", -1));
            return GenerationError(interp, "decode_error");
        }
        s->logits.assign(logits, logits + vocabulary);
        ++position;
        ++generated;
        if (id == 0)
            state->n_past = position;
        if (text_output) {
            /* Text was delivered before decode, matching legacy streaming. */
        } else {
            Tcl_ListObjAppendElement(interp, token_result.value, Tcl_NewIntObj(token));
        }
    }
    // --- P5. Flush buffered text and publish the result
    if (!s->finished && !strcmp(reason, "token_limit") && generated < maximum &&
        position >= (int)llama_n_ctx_seq(state->ctx))
        reason = "context_limit";
    if (text_output && !text_buffer.stopped() &&
        DeliverText(interp, state, callback, &response.value, text_buffer.finish()) != TCL_OK) {
        return TCL_ERROR;
    }
    if (text_output) {
        SetGenerationResult(interp,
            Tcl_NewStringObj(Tcl_DStringValue(&response.value), Tcl_DStringLength(&response.value)),
            control,
            reason,
            generated);
    } else {
        SetGenerationResult(interp, token_result.value, control, reason, generated);
    }
    return TCL_OK;
}

// ---------- Sequence memory and dispatch ----------

/**
 * @brief Query native sequence positions or edit KV memory on a temporary context.
 * @param[in,out] interp Interpreter for Tcl conversion, diagnostics, and results.
 * @param[in,out] state Idle generation handle with native inference memory.
 * @param[in] objc Number of Tcl words in the sequence memory call.
 * @param[in] objv Borrowed arguments: command, handle, memory, operation, ID, and operands.
 * @retval TCL_OK Returns operation, synchronized, pending, and a sequences list
 *                with sequence, pos_min, pos_max, and next_position. Successful
 *                rm also sets native_return to true. info lists only the requested ID.
 * @retval TCL_ERROR Invalid request, unsupported memory, pending edit, or failed preparation
 *                   or position verification. Standard exceptions reach the sequence dispatcher.
 *
 * Operations are info id, rm id p0 p1, cp src dst p0 p1, keep id,
 * add id p0 p1 delta, and div id p0 p1 divisor. A removal ID of -1 selects
 * every registered sequence. Ranges are in token positions, half open, with
 * -1 resolving to zero for p0 and to the sequence limit for p1. Empty memory
 * reports -1 bounds and next position zero. A monosequence handle registers ID zero.
 * info permits native-only and pending state. Edits require synchronized conventional
 * llama or qwen3 decoder memory, with no recurrent, hybrid or sliding-window
 * state and no pending edit. Copies require an empty registered destination and
 * a zero-based prefix. With kv_unified disabled, cross-stream copies require p0 to be
 * -1 or 0 and p1 to be the literal -1. An explicit upper bound is rejected even if
 * it covers all source positions.
 * Transforms require shifting support, a whole sequence, and at most one
 * populated sequence. add permits a delta in [-capacity, 0] and div a divisor above one.
 * keep clears other streams while preserving their registered IDs.
 * Edits verify active prefix coverage. Synchronized results are checked again unless
 * a deferred copy or transform is pending, in which case the known position mapping
 * and the native endpoints are checked. Interior removal or a nonempty shifted
 * suffix enters native-only mode. Deferred work needs a decode before serialization.
 * A committed edit replaces and frees the active context and clears handle timing and
 * token counters. With independent sequence sampling, it replaces the sampling state
 * of affected sequences with fresh samplers and empty cached logits. For an affected
 * single sequence without a registry, it replaces the main sampler. A multisequence
 * handle without independent sampling keeps its main sampler.
 *
 * @par Tcl error codes
 * Below five command words this helper uses Tcl_WrongNumArgs and {TCL WRONGARGS}. An
 * unrecognized operation or a wrong operand count after that check produces a binding
 * diagnostic. Integer conversions propagate their Tcl error code, if set. Explicit range,
 * registration, mode, preparation and native failures set a binding diagnostic.
 *
 * @par Processing flow
 * - P1. Validate the operation and build the read-only result on demand.
 * - P2. Reconcile current endpoints and predict the effect of the edit.
 * - P3. Prepare replacement samplers, clone the context, and edit the clone.
 * - P4. Check observable positions and publish the replacement context and metadata.
 *
 * @par Local callables
 * registered borrows the handle and sequence limit to test range and registration.
 * result borrows the same state and builds the Tcl result against the active
 * context at the time it is invoked. Both callables expire on return.
 */
static int Llama_SequenceMemory(Tcl_Interp *interp, LlamaState *state,
                              int objc, Tcl_Obj *const objv[]) {
    // --- P1. Validate operation and provide the query result
    if (objc < 5) { Tcl_WrongNumArgs(interp, 3, objv, "info|rm|cp|keep|add|div sequenceId ?args?"); return TCL_ERROR; }
    const std::string op=Tcl_GetString(objv[3]);
    const bool query=op=="info", remove=op=="rm", copy=op=="cp", keep=op=="keep", add=op=="add", divide=op=="div";
    if ((!query&&!remove&&!copy&&!keep&&!add&&!divide) ||
        ((query||keep)&&objc!=5) || (remove&&objc!=7) ||
        ((copy||add||divide)&&objc!=8)) {
        Tcl_SetObjResult(interp,Tcl_NewStringObj("expected memory info id, rm id p0 p1, cp src dst p0 p1, keep id, add id p0 p1 delta, or div id p0 p1 divisor",-1)); return TCL_ERROR;
    }
    const int count=(int)llama_n_seq_max(state->ctx);
    /* Function: registered checks the current handle registration for an ID. */
    auto registered=[&](int id) {return id>=0 && id<count && (!state->sequence_positions ? id==0 : (*state->sequence_positions)[id]>=0);};
    int id;
    if (GetExactIntFromObj(interp, objv[4], &id) != TCL_OK)
        return TCL_ERROR;
    if (!(remove && id == -1) && !registered(id)) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("sequence ID is out of range or unregistered", -1));
        return TCL_ERROR;
    }
    llama_memory_t active=llama_get_memory(state->ctx);
    if(!active){Tcl_SetObjResult(interp,Tcl_NewStringObj("model has no inference memory",-1));return TCL_ERROR;}
    /* Function: result publishes current native bounds and binding flags to Tcl. */
    auto result=[&]() {
        Tcl_Obj *d=Tcl_NewDictObj(),*list=Tcl_NewListObj(0,NULL);
        Tcl_DictObjPut(interp,d,Tcl_NewStringObj("synchronized",-1),Tcl_NewBooleanObj(!state->native_state_only));
        Tcl_DictObjPut(interp,d,Tcl_NewStringObj("pending",-1),Tcl_NewBooleanObj(state->sequence_fork_pending));
        Tcl_DictObjPut(interp,d,Tcl_NewStringObj("operation",-1),Tcl_NewStringObj(op.c_str(),-1));
        for(int s=0;s<count;++s)if(registered(s)&&(!query||s==id)){
            llama_memory_t m=llama_get_memory(state->ctx);
            Tcl_Obj *entry=Tcl_NewDictObj();
            const int lo=llama_memory_seq_pos_min(m,s),hi=llama_memory_seq_pos_max(m,s);
            Tcl_DictObjPut(interp,entry,Tcl_NewStringObj("sequence",-1),Tcl_NewIntObj(s));
            Tcl_DictObjPut(interp,entry,Tcl_NewStringObj("pos_min",-1),Tcl_NewIntObj(lo));
            Tcl_DictObjPut(interp,entry,Tcl_NewStringObj("pos_max",-1),Tcl_NewIntObj(hi));
            Tcl_DictObjPut(interp,entry,Tcl_NewStringObj("next_position",-1),Tcl_NewIntObj(hi+1));
            Tcl_ListObjAppendElement(interp,list,entry);
        }
        Tcl_DictObjPut(interp,d,Tcl_NewStringObj("sequences",-1),list);
        if(remove)Tcl_DictObjPut(interp,d,Tcl_NewStringObj("native_return",-1),Tcl_NewBooleanObj(true));
        Tcl_SetObjResult(interp,d);
    };
    if(query){result();return TCL_OK;}
    // --- P2. Reconcile current positions and predict the edit
    if(RequireSynchronizedBindingState(interp,state)!=TCL_OK)return TCL_ERROR;
    if(state->sequence_fork_pending){Tcl_SetObjResult(interp,Tcl_NewStringObj("pending native KV update; decode new tokens before editing memory",-1));return TCL_ERROR;}
    if(!SupportsConventionalSequenceMemory(state->model)){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("memory editing requires conventional llama/qwen3 decoder memory without recurrent, hybrid or SWA state",-1));return TCL_ERROR;
    }
    LlamaOperation operation(state);
    const int capacity=(int)llama_n_ctx_seq(state->ctx);
    std::vector<int> before(count,-1),after(count,-1);
    std::vector<bool> affected(count,false);
    for (int s = 0; s < count; ++s) {
        if (!registered(s))
            continue;
        before[s] = state->sequence_positions ? (*state->sequence_positions)[s] : state->n_past;
        int next;
        if (!NativeContinuationPosition(state->model, state->ctx, s, &next) ||
            next != before[s]) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "logical/native memory positions cannot be reconciled", -1));
            return TCL_ERROR;
        }
    }
    after=before;
    int dest=-1,p0=-1,p1=-1,value=0;
    if(copy){
        if(GetExactIntFromObj(interp,objv[5],&dest)!=TCL_OK)return TCL_ERROR;
        if(!registered(dest)||dest==id||before[dest]!=0){Tcl_SetObjResult(interp,Tcl_NewStringObj("copy destination must be a different registered empty sequence",-1));return TCL_ERROR;}
    }
    if(!keep){
        int offset=copy?6:5;
        if(GetExactIntFromObj(interp,objv[offset],&p0)!=TCL_OK || GetExactIntFromObj(interp,objv[offset+1],&p1)!=TCL_OK)return TCL_ERROR;
        if(p0< -1||p1< -1||p0>capacity||p1>capacity || (p1>=0 && p1<(p0<0?0:p0))){
            Tcl_SetObjResult(interp,Tcl_NewStringObj("positions require -1 sentinels or 0 <= p0 <= p1 <= sequence capacity",-1));return TCL_ERROR;
        }
    }
    const int start=p0<0?0:p0,end=p1<0?capacity:p1;
    bool synchronized=true,pending=false;
    if(remove){
        for(int s=0;s<count;++s)if(registered(s)&&(id==-1||s==id)){
            affected[s]=true;
            if(start<before[s]&&end>start){
                if(start==0&&end>=before[s])after[s]=0;
                else if(end>=before[s])after[s]=start;
                else synchronized=false; // prefix deletion or interior hole
            }
        }
    }else if(copy){
        if(start!=0){Tcl_SetObjResult(interp,Tcl_NewStringObj("KV copies must start at position zero to preserve a continuable prefix",-1));return TCL_ERROR;}
        if(!state->context_params.kv_unified && (start!=0||p1!=-1)){
            Tcl_SetObjResult(interp,Tcl_NewStringObj("cross-stream copy supports only the whole sequence: p0 -1/0 and p1 -1",-1));return TCL_ERROR;
        }
        affected[dest]=true;
        int last=std::min(end,before[id]);
        after[dest]=start<last?last:0;
        if(after[dest] && start!=0)synchronized=false;
        pending=before[id]>0 && start<last;
    }else if(keep){
        for(int s=0;s<count;++s)if(registered(s)&&s!=id){affected[s]=true;after[s]=0;}
    }else{
        if(!llama_memory_can_shift(active)){Tcl_SetObjResult(interp,Tcl_NewStringObj("native memory does not support position shifting",-1));return TCL_ERROR;}
        if(GetExactIntFromObj(interp,objv[7],&value)!=TCL_OK)return TCL_ERROR;
        int populated=0;for(int position:before)if(position>0)++populated;
        if(populated>1 || start!=0 || (p1!=-1&&end<before[id])){
            Tcl_SetObjResult(interp,Tcl_NewStringObj("position transforms require a whole sequence and at most one populated sequence to avoid shared-cell side effects",-1));return TCL_ERROR;
        }
        if((add&&(value>0||value< -capacity))||(divide&&value<=1)){
            Tcl_SetObjResult(interp,Tcl_NewStringObj("add requires -capacity <= delta <= 0; div requires divisor > 1",-1));return TCL_ERROR;
        }
        affected[id]=true;
        after[id]=add?std::max(0,before[id]+value):(before[id]?((before[id]-1)/value)+1:0);
        pending=after[id]>0 && (divide||value!=0);
    }
    // --- P3. Prepare replacement samplers and edit a cloned context
    // Prepare fresh samplers before the native mutation; unrelated sequences retain theirs.
    std::vector<std::unique_ptr<SequenceSampling>> fresh(count);
    std::unique_ptr<llama_sampler,SnapshotSamplerDeleter> fresh_handle;
    for(int s=0;s<count;++s)if(affected[s]){
        if(state->sequence_sampling){
            SequenceSampling *old=(*state->sequence_sampling)[s];
            fresh[s].reset(new SequenceSampling(old?old->options:SamplingOptionsFromState(state)));
            fresh[s]->sampler=CreateSampler(state,fresh[s]->options);
            if(!fresh[s]->sampler)throw std::runtime_error("could not prepare fresh sequence sampler");
        }else if(!state->sequence_positions){
            fresh_handle.reset(CreateSampler(state,SamplingOptionsFromState(state)));
            if(!fresh_handle)throw std::runtime_error("could not prepare fresh handle sampler");
        }
    }
    NativeContextPtr context=CloneNativeContext(state);
    if(!context){Tcl_SetObjResult(interp,Tcl_NewStringObj("could not prepare temporary memory context",-1));return TCL_ERROR;}
    llama_memory_t memory=llama_get_memory(context.get());
    if(remove){if(!llama_memory_seq_rm(memory,id,p0,p1)){Tcl_SetObjResult(interp,Tcl_NewStringObj("native sequence range removal rejected",-1));return TCL_ERROR;}}
    else if(copy)llama_memory_seq_cp(memory,id,dest,p0,p1);
    else if(keep){
        llama_memory_seq_keep(memory,id);
        // Native keep touches the selected stream; explicitly clear the other streams.
        for (int s = 0; s < count; ++s)
            if (s != id && !llama_memory_seq_rm(memory, s, -1, -1))
                throw std::runtime_error("native sequence cleanup rejected");
    } else if (add)
        llama_memory_seq_add(memory, id, p0, p1, value);
    else
        llama_memory_seq_div(memory, id, p0, p1, value);
    // --- P4. Verify positions before publication
    for (int s = 0; s < count; ++s) {
        if (!registered(s))
            continue;
        const int maximum = llama_memory_seq_pos_max(memory, s);
        if (!synchronized) {
            after[s] = maximum + 1;
            continue;
        }
        int next;
        // Whole-prefix copy and whole-sequence shift/division map the proven prefix
        // to another prefix. Defer serialization until the native update is applied.
        const bool valid = pending
            ? llama_memory_seq_pos_min(memory, s) == (after[s] == 0 ? -1 : 0) &&
                maximum == after[s] - 1
            : NativeContinuationPosition(state->model, context.get(), s, &next) &&
                next == after[s];
        if (!valid) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "native position postconditions failed; active context preserved", -1));
            return TCL_ERROR;
        }
    }
    llama_context *old=state->ctx;state->ctx=context.release();llama_free(old);
    for(int s=0;s<count;++s)if(registered(s)){
        if(state->sequence_positions)(*state->sequence_positions)[s]=after[s];
        if(affected[s]&&state->sequence_sampling){delete (*state->sequence_sampling)[s];(*state->sequence_sampling)[s]=fresh[s].release();}
    }
    if(fresh_handle){llama_sampler_free(state->sampler);state->sampler=fresh_handle.release();}
    state->n_past=after[0];state->native_state_only=!synchronized;state->sequence_fork_pending=pending;
    state->t_eval_ms=state->t_gen_ms=0;state->n_eval=state->n_gen=0;
    result();return TCL_OK;
}

/**
 * @brief Operate on sequences and their native memory through llama::sequence.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter that owns the handle and receives the result.
 * @param[in] objc Number of words in the command invocation.
 * @param[in] objv Borrowed Tcl arguments, including optional generation callbacks.
 * @retval TCL_OK Returns the registered or forked ID, an info dictionary,
 *                the new prefill position, a token ID list for generate, text for
 *                generate_text, or a dictionary for memory. Generation can wrap
 *                its output in the requested detail dictionary. Successful delete
 *                leaves an empty Tcl result.
 * @retval TCL_ERROR Invalid arity, action, handle, state, or arguments, native memory or decode
 *     failure, or caught standard exception. Delegated memory and generation errors can supply
 *     the diagnostic.
 *
 * Except for memory dispatch, operations require synchronized state and a
 * multisequence handle. IDs index the binding table. Position -1 is unregistered
 * and zero is empty. Sequence zero is reserved for the handle and cannot be deleted.
 * info reports sampling_started, finished, sequence, n_past, capacity and native
 * pos_min/pos_max. Registration and info do not decode.
 * fork requires a proven nonempty zero-based source prefix and
 * an unused nonzero destination. It is restricted to conventional llama and qwen3
 * memory without recurrence, hybrid memory or sliding windows. It prepares an
 * independent copy of options, logits and any clonable sampler, with Adaptive-P
 * cloning rejected. The native transfer precedes publishing the destination and
 * sets the pending flag on success. On a native copy exception the command
 * checks deletion by token. If deletion fails, lookup still rejects the handle
 * and the Tcl command must be removed to release its resources.
 * Failed post-copy verification resets all sequences. While the pending
 * flag is set, further forks and sequence deletion fail. A successful decode, a cache
 * reset, or restoration of a compatible multisequence snapshot can clear the flag.
 * Snapshot restoration reinstates the saved registry, replacing intervening forks.
 * prefill appends a nonempty token list within n_batch and leaves one sequence
 * position free. Independent sampling must not have started. It saves final
 * logits when needed and updates n_past for ID zero. Decode or logit failure
 * resets all sequences. Batch storage and prospective logits are prepared without
 * installing them in the live sampling table. Generation delegates callback execution
 * to GenerateSequence().
 *
 * @par Memory results and errors
 * Llama_SequenceMemory accepts an eligible single-sequence or multisequence handle. It returns
 * operation, synchronized, pending, and a sequences list with sequence, pos_min, pos_max, and
 * next_position for each reported ID. The info operation reports only the requested ID.
 * Successful rm also sets native_return to true.
 * Info can query native-only or pending memory. Edits check ID registration, ranges, memory and
 * architecture support, synchronization, pending state, and operation-specific constraints. In
 * rm, ID -1 selects all registered sequences. Range ends are exclusive. A bound of -1 selects
 * zero for p0 or sequence capacity for p1. With kv_unified disabled, a cross-stream cp
 * requires p0 to be -1 or 0 and p1 to be literally -1, even when an explicit upper bound
 * would cover the source. Invalid operations, failed preparation, native
 * removal rejection, and failed position verification return TCL_ERROR. A standard exception in
 * the helper reaches the dispatcher, which supplies its diagnostic.
 * An accepted edit replaces the native context and clears telemetry. Independent sampling
 * replaces the affected sequence states with fresh samplers and empty cached logits. An
 * affected monosequence handle replaces its main sampler. A multisequence handle without
 * independent sampling keeps its main sampler. Depending on the edit, the handle can enter
 * native-only state or require a decode to settle pending KV work.
 *
 * @par Invocation
 * Use llama::sequence handle create|info|delete id, prefill id tokenIds, fork sourceId
 * destinationId, or generate|generate_text id with optional option-value pairs.
 * The memory forms after llama::sequence handle memory are info id, rm id p0 p1, cp src dst p0
 * p1, keep id, add id p0 p1 delta, and div id p0 p1 divisor.
 *
 * @par Tcl error codes
 * The dispatcher uses Tcl_WrongNumArgs and {TCL WRONGARGS} below four command words. After
 * handle lookup, the memory helper also uses that code below five words. Other invalid action,
 * operation, or operand counts use binding diagnostics.
 * Tcl converts IDs and token lists for sequence operations. Llama_SequenceMemory propagates
 * integer conversion errors for IDs, ranges and edit operands. GenerateSequence propagates
 * conversion failures in recognized call and sampling options. A conversion failure retains the
 * error code supplied by Tcl, if set. Tcl error codes on these paths include {TCL VALUE INTEGER}
 * for a noninteger passed to Tcl_GetIntFromObj; {TCL VALUE NUMBER} for some scalar conversion
 * failures; {TCL VALUE LIST BRACE} for an unmatched opening brace in list input.
 * The generation loop sets {TCLLLAMA GENERATION reason} on its explicit control, sampling,
 * conversion, callback and decode errors. The reasons are control_error, sampling_error,
 * conversion_error, callback_error and decode_error. In sequence generation, text delivery and
 * token-to-text conversion errors apply to generate_text.
 * Binding validation, dispatch, and native failure branches that set only a message assign no
 * structured code of their own.
 *
 * @par Processing flow
 * - P1. Resolve the handle and validate action, registration and native memory.
 * - P2. Validate a fork, prepare sampler state, then copy and verify native memory.
 * - P3. Dispatch generation or info and handle deletion.
 * - P4. Validate, decode and commit a single sequence prefill.
 */
static int Llama_Sequence_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    try {
    // --- P1. Resolve the handle and validate the sequence action
    (void)cd;
    if (objc < 4) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle create|info|delete|prefill sequenceId ?tokenIds?"); return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (strcmp(Tcl_GetString(objv[2]), "memory") == 0)
        return Llama_SequenceMemory(interp, state, objc, objv);
    if (!state->sequence_positions) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Requires initialization with n_seq_max greater than 1", -1)); return TCL_ERROR;
    }
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK) return TCL_ERROR;
    const char *action = Tcl_GetString(objv[2]);
    bool prefill = strcmp(action, "prefill") == 0;
    bool generate = strcmp(action, "generate") == 0;
    bool generate_text = strcmp(action, "generate_text") == 0;
    bool fork = strcmp(action, "fork") == 0;
    if ((!prefill && !generate && !generate_text && !fork && objc != 4) || ((prefill || fork) && objc != 5) ||
        (!prefill && !generate && !generate_text && !fork && strcmp(action, "create") && strcmp(action, "info") && strcmp(action, "delete"))) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Expected create|info|delete id, prefill id tokenIds, or generate[_text] id ?options?", -1)); return TCL_ERROR;
    }
    int id;
    if (GetExactIntFromObj(interp, objv[3], &id) != TCL_OK) return TCL_ERROR;
    if (id < 0 || id >= (int)state->sequence_positions->size()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence ID out of range", -1)); return TCL_ERROR;
    }
    int &position = (*state->sequence_positions)[id];
    llama_memory_t memory = llama_get_memory(state->ctx);
    if (!memory) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Model has no inference memory", -1)); return TCL_ERROR; }
    if (strcmp(action, "create") == 0) {
        if (position >= 0) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence already registered", -1)); return TCL_ERROR; }
        position = 0;
        Tcl_SetObjResult(interp, Tcl_NewIntObj(id)); return TCL_OK;
    }
    if (position < 0) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence is not registered", -1)); return TCL_ERROR; }
    // --- P2. Prepare, copy and verify a fork before publication
    if (fork) {
        if (state->sequence_fork_pending) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork copy pending; decode a token or clear_cache first", -1)); return TCL_ERROR;
        }
        int dest;
        if (GetExactIntFromObj(interp, objv[4], &dest) != TCL_OK) return TCL_ERROR;
        if (dest <= 0 || dest >= (int)state->sequence_positions->size() || dest == id ||
            (*state->sequence_positions)[dest] >= 0) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork destination must be an unused nonzero sequence ID", -1)); return TCL_ERROR;
        }
        SequenceSampling *source = state->sequence_sampling ? (*state->sequence_sampling)[id] : NULL;
        if (position == 0 || position > (int)llama_n_ctx_seq(state->ctx)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork requires a nonempty sequence within context capacity", -1)); return TCL_ERROR;
        }
        if (state->sequence_generation && source && source->finished) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot fork a finished sequence", -1)); return TCL_ERROR;
        }
        if (source && source->sampler && AdaptivePEnabled(source->options)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "Fork is unavailable when it would clone Adaptive-P: llama_sampler_clone in the pinned engine does not preserve its RNG state", -1));
            return TCL_ERROR;
        }
        if (state->sequence_generation && !source) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Source sequence has no independent sampling state", -1)); return TCL_ERROR;
        }
        if (source && (source->logits.size() != (size_t)llama_vocab_n_tokens(state->vocab) ||
            (source->started && !source->sampler))) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Source sequence has inconsistent logits or sampler state", -1)); return TCL_ERROR;
        }
        if (!SupportsConventionalSequenceMemory(state->model)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "Fork requires conventional llama/qwen3 decoder memory", -1));
            return TCL_ERROR;
        }
        LlamaOperation operation(state);
        int next;
        if (!NativeContinuationPosition(state->model, state->ctx, id, &next) ||
            next != position) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "Fork requires contiguous memory from position zero", -1));
            return TCL_ERROR;
        }
        if (llama_memory_seq_pos_min(memory, dest) != -1 ||
            llama_memory_seq_pos_max(memory, dest) != -1) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork destination contains unexpected native memory", -1)); return TCL_ERROR;
        }
        std::unique_ptr<SequenceSampling> copy;
        if (source) {
            copy.reset(new SequenceSampling(source->options));
            copy->logits = source->logits;
            copy->started = source->started;
            copy->finished = source->finished;
            if (source->sampler) {
#ifdef TCLLLAMA_TESTING
                if (ConsumeTestFailure(interp, "fork_sampler_clone")) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj(
                        "Injected sampler clone failure", -1));
                    return TCL_ERROR;
                }
#endif
                copy->sampler = llama_sampler_clone(source->sampler);
                if (!copy->sampler) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to clone source sequence sampler", -1));
                    return TCL_ERROR;
                }
            }
        }
        try {
            llama_memory_seq_cp(memory, id, dest, -1, -1);
#ifdef TCLLLAMA_TESTING
            if (ConsumeTestFailure(interp, "fork_native_exception"))
                throw std::runtime_error("Injected exception after native KV mutation");
#endif
        } catch (...) {
            if (Tcl_DeleteCommandFromToken(interp, state->command) == 0 &&
                state->command == NULL) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Native fork failed; handle closed", -1));
            } else {
                state->closing = true;
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
                    "Native fork failed; handle invalidated; remove its Tcl command", -1));
            }
            return TCL_ERROR;
        }
#ifdef TCLLLAMA_TESTING
        const bool injected_copy_verification_failure = ConsumeTestFailure(interp, "fork_after_kv_copy");
#else
        const bool injected_copy_verification_failure = false;
#endif
        if (injected_copy_verification_failure ||
            llama_memory_seq_pos_min(memory, dest) != 0 ||
            llama_memory_seq_pos_max(memory, dest) != position - 1) {
            ResetInferenceState(state);
#ifdef TCLLLAMA_TESTING
            if (injected_copy_verification_failure) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
                    "Injected post-copy verification failure; all sequences reset", -1));
                return TCL_ERROR;
            }
#endif
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork could not be verified; all sequences reset", -1)); return TCL_ERROR;
        }
        (*state->sequence_positions)[dest] = position;
        state->sequence_fork_pending = true;
        if (state->sequence_sampling) (*state->sequence_sampling)[dest] = copy.release();
        Tcl_SetObjResult(interp, Tcl_NewIntObj(dest)); return TCL_OK;
    }
    // --- P3. Dispatch generation, info or deletion
    if (generate || generate_text)
        return GenerateSequence(interp, state, id, objc, objv, generate_text);
    if (strcmp(action, "info") == 0) {
        Tcl_Obj *result = Tcl_NewDictObj();
        SequenceSampling *s = state->sequence_sampling ? (*state->sequence_sampling)[id] : NULL;
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("sampling_started", -1), Tcl_NewBooleanObj(s && s->started));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("finished", -1), Tcl_NewBooleanObj(s && s->finished));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("sequence", -1), Tcl_NewIntObj(id));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("n_past", -1), Tcl_NewIntObj(position));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("capacity", -1), Tcl_NewIntObj(llama_n_ctx_seq(state->ctx)));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("pos_min", -1), Tcl_NewIntObj(llama_memory_seq_pos_min(memory, id)));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("pos_max", -1), Tcl_NewIntObj(llama_memory_seq_pos_max(memory, id)));
        Tcl_SetObjResult(interp, result); return TCL_OK;
    }
    LlamaOperation operation(state);
    if (strcmp(action, "delete") == 0) {
        if (state->sequence_fork_pending) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork copy pending; decode a token or clear_cache first", -1)); return TCL_ERROR;
        }
        if (id == 0) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence 0 cannot be deleted; use clear_cache", -1)); return TCL_ERROR; }
        if (!llama_memory_seq_rm(memory, id, -1, -1)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot remove sequence memory", -1)); return TCL_ERROR;
        }
        if (state->sequence_sampling) {
            delete (*state->sequence_sampling)[id]; (*state->sequence_sampling)[id] = NULL;
        }
        position = -1; return TCL_OK;
    }
    // --- P4. Validate, decode and commit single-sequence prefill
    int count;
    Tcl_Obj **items;
    if (Tcl_ListObjGetElements(interp, objv[4], &count, &items) != TCL_OK) return TCL_ERROR;
    if (count <= 0 || (uint32_t)count > llama_n_batch(state->ctx) ||
        count >= (int)llama_n_ctx_seq(state->ctx) - position) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Token count exceeds batch or sequence capacity, or is empty", -1)); return TCL_ERROR;
    }
    std::vector<llama_token> tokens(count);
    for (int i = 0; i < count; ++i) {
        int token;
        if (GetExactIntFromObj(interp, items[i], &token) != TCL_OK) return TCL_ERROR;
        if (token < 0 || token >= llama_vocab_n_tokens(state->vocab)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token ID", -1)); return TCL_ERROR;
        }
        tokens[i] = token;
    }
    SequenceSampling *sampling = state->sequence_sampling ? (*state->sequence_sampling)[id] : NULL;
    if (sampling && sampling->started) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Prefill after generation requires clear_cache or sequence recreation", -1));
        return TCL_ERROR;
    }
    TokenBatch batch;
    if (batch.Allocate(interp, count) != TCL_OK)
        return TCL_ERROR;
    std::unique_ptr<SequenceSampling> prepared;
    std::vector<float> next_logits;
    if (state->sequence_sampling) {
        if (!sampling)
            prepared.reset(new SequenceSampling(SamplingOptionsFromState(state)));
        next_logits.resize(llama_vocab_n_tokens(state->vocab));
    }
    for (int i = 0; i < count; ++i) {
        fill_batch(batch.batch, tokens[i], position + i, i == count - 1);
        batch.batch.seq_id[i][0] = id;
    }
    const int status = EvaluateBatch(state, batch.batch);
    if (status == 0) state->sequence_fork_pending = false;
    if (status != 0) {
        ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed; all sequences reset", -1)); return TCL_ERROR;
    }
    if (state->sequence_sampling) {
        const float *logits = llama_get_logits_ith(state->ctx, -1);
        if (!logits) {
            ResetInferenceState(state);
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj("Logits unavailable; all sequences reset", -1));
            return TCL_ERROR;
        }
        std::copy(logits, logits + next_logits.size(), next_logits.begin());
        if (prepared)
            sampling = (*state->sequence_sampling)[id] = prepared.release();
        sampling->logits.swap(next_logits);
    }
    position += count;
    if (id == 0) state->n_past = position;
    Tcl_SetObjResult(interp, Tcl_NewIntObj(position)); return TCL_OK;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Sequence operation failed: %s", e.what()));
        return TCL_ERROR;
    }
}

// ---------- Multisequence batch prefill ----------

/**
 * @brief Stage one sequence's prefill tokens, logits, and optional new sampling state.
 * Entries own temporary buffers and transfer any new state only after decode
 * and logit verification for the entire request.
 */
struct BatchPrefillEntry {
    int id; ///< Registered sequence ID, or -1 before parsing.
    int start_index; ///< Zero-based row for the first token in the combined batch.
    int last_index; ///< Zero-based row supplying the sequence logits.
    int position; ///< Starting logical token position from the handle.
    std::vector<llama_token> tokens; ///< Owned validated token IDs in input order.
    std::vector<float> logits; ///< Owned staging buffer for one vocabulary row.
    SequenceSampling *sampling; ///< Borrowed handle or staged sampling object, or null.
    std::unique_ptr<SequenceSampling> created_sampling; ///< Owns the staged state until publication.

    /**
     * @brief Initialize an unassigned entry with zero positions and no sampling state.
     */
    BatchPrefillEntry() : id(-1), start_index(0), last_index(0), position(0), sampling(NULL) {
    }
};



/**
 * @brief Implement llama::batch_prefill handle sequenceTokenLists.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter for conversion, diagnostics, and results.
 * @param[in] objc Tcl word count, exactly three.
 * @param[in] objv Borrowed arguments with a list of {sequenceId tokenIds} pairs.
 * @retval TCL_OK Returns positions by ID, n_tokens, and native_decode_calls (one).
 * @retval TCL_ERROR Invalid arity, handle, state or input, allocation, decode or logits
 *     failure, or caught standard exception.
 *
 * Requires a synchronized generation handle with multiple sequences and no pending
 * fork or KV update. Supply at least two distinct registered IDs and nonempty
 * in-vocabulary lists. The aggregate must fit n_batch, each sequence must retain
 * one free position, and independent generation must not have started.
 * Fill batch rows in input order, preserving each list order, and request logits
 * on its last row. Copy required native logits before publishing any position
 * or new sampling state. ID zero also updates the handle position. Preparation
 * errors preserve positions and samplers. Native decode or logits failure and
 * caught exceptions after decode begins reset the entire inference state.
 * The command does not evaluate Tcl callbacks.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl parses the outer list, per-sequence entries and token lists, and converts IDs. A
 * conversion failure retains the error code supplied by Tcl, if set. Tcl error codes on these
 * paths include {TCL VALUE INTEGER} for a noninteger passed to Tcl_GetIntFromObj; {TCL VALUE
 * LIST BRACE} for an unmatched opening brace in list input.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Resolve the handle and verify batch preconditions.
 * - P2. Parse entries and stage tokens, logits, and any new sampling objects.
 * - P3. Fill native rows, decode once, and collect the requested logits.
 * - P4. Publish positions, new sampling state, and the Tcl result.
 */
static int Llama_Batch_Prefill_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    // --- P1. Resolve the handle and check batch preconditions
    (void)cd;
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceTokenLists");
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (!state->sequence_positions) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Requires initialization with n_seq_max greater than 1", -1));
        return TCL_ERROR;
    }
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK)
        return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(
            interp, Tcl_NewStringObj("Fork copy pending; decode a token or clear_cache first", -1));
        return TCL_ERROR;
    }

    bool decode_attempted = false;
    try {
        // --- P2. Validate and stage the input entries
        int entry_count;
        Tcl_Obj **entry_objects;
        if (Tcl_ListObjGetElements(interp, objv[2], &entry_count, &entry_objects) != TCL_OK)
            return TCL_ERROR;
        if (entry_count < 2 || entry_count > (int)state->sequence_positions->size()) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "Batch prefill requires at least two distinct sequence entries", -1));
            return TCL_ERROR;
        }

        const int n_batch = (int)llama_n_batch(state->ctx);
        const int n_ctx_seq = (int)llama_n_ctx_seq(state->ctx);
        const int vocabulary = llama_vocab_n_tokens(state->vocab);
        std::vector<BatchPrefillEntry> entries;
        std::vector<int> seen_ids;
        entries.reserve(entry_count);
        seen_ids.reserve(entry_count);
        size_t total_tokens = 0;

        for (int entry_index = 0; entry_index < entry_count; ++entry_index) {
            int field_count;
            Tcl_Obj **fields;
            if (Tcl_ListObjGetElements(interp, entry_objects[entry_index], &field_count, &fields) !=
                TCL_OK)
                return TCL_ERROR;
            if (field_count != 2) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj(
                        "Each batch entry must contain a sequence ID and token list", -1));
                return TCL_ERROR;
            }

            BatchPrefillEntry entry;
            if (GetExactIntFromObj(interp, fields[0], &entry.id) != TCL_OK)
                return TCL_ERROR;
            if (entry.id < 0 || entry.id >= (int)state->sequence_positions->size()) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence ID out of range", -1));
                return TCL_ERROR;
            }
            if (std::find(seen_ids.begin(), seen_ids.end(), entry.id) != seen_ids.end()) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("Duplicate sequence ID in batch prefill", -1));
                return TCL_ERROR;
            }
            seen_ids.push_back(entry.id);

            entry.position = (*state->sequence_positions)[entry.id];
            if (entry.position < 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence is not registered", -1));
                return TCL_ERROR;
            }
            entry.sampling =
                state->sequence_sampling ? (*state->sequence_sampling)[entry.id] : NULL;
            if (entry.sampling && entry.sampling->started) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Batch prefill after generation requires clear_cache or sequence recreation", -1));
                return TCL_ERROR;
            }

            int token_count;
            Tcl_Obj **token_objects;
            if (Tcl_ListObjGetElements(interp, fields[1], &token_count, &token_objects) != TCL_OK)
                return TCL_ERROR;
            if (token_count <= 0) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("Each sequence token list must be nonempty", -1));
                return TCL_ERROR;
            }
            if ((size_t)token_count > (size_t)n_batch - total_tokens) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("Combined token count exceeds n_batch", -1));
                return TCL_ERROR;
            }
            if (token_count >= n_ctx_seq - entry.position) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj(
                        "Token count exceeds sequence capacity; one position must remain", -1));
                return TCL_ERROR;
            }

            entry.start_index = (int)total_tokens;
            entry.last_index = entry.start_index + token_count - 1;
            entry.tokens.reserve(token_count);
            for (int token_index = 0; token_index < token_count; ++token_index) {
                int token;
                if (GetExactIntFromObj(interp, token_objects[token_index], &token) != TCL_OK)
                    return TCL_ERROR;
                if (token < 0 || token >= vocabulary) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token ID", -1));
                    return TCL_ERROR;
                }
                entry.tokens.push_back(token);
            }

            if (state->sequence_sampling) {
                if (!entry.sampling) {
                    entry.created_sampling.reset(
                        new SequenceSampling(SamplingOptionsFromState(state)));
                    entry.sampling = entry.created_sampling.get();
                }
                entry.logits.resize(vocabulary);
            }
            total_tokens += (size_t)token_count;
            entries.push_back(std::move(entry));
        }

        // --- P3. Fill, decode and collect logits from the combined batch
        TokenBatch batch_guard;
        if (batch_guard.Allocate(interp, (int32_t)total_tokens) != TCL_OK)
            return TCL_ERROR;
        llama_batch &batch = batch_guard.batch;

        int batch_index = 0;
        for (const BatchPrefillEntry &entry : entries) {
            for (size_t token_index = 0; token_index < entry.tokens.size(); ++token_index) {
                batch.token[batch_index] = entry.tokens[token_index];
                batch.pos[batch_index] = entry.position + (int)token_index;
                batch.n_seq_id[batch_index] = 1;
                batch.seq_id[batch_index][0] = entry.id;
                batch.logits[batch_index] = token_index + 1 == entry.tokens.size();
                ++batch_index;
            }
        }
        batch.n_tokens = batch_index;

        int native_decode_calls = 0;
        LlamaOperation operation(state);
        decode_attempted = true;
        ++native_decode_calls;
        const int status = EvaluateBatch(state, batch);
        if (status != 0) {
            ResetInferenceState(state);
            Tcl_SetObjResult(interp,
                Tcl_ObjPrintf("Batch decode failed (status %d); all sequences reset", status));
            return TCL_ERROR;
        }
        state->sequence_fork_pending = false;

        if (state->sequence_sampling) {
            for (BatchPrefillEntry &entry : entries) {
                const float *logits = llama_get_logits_ith(state->ctx, entry.last_index);
                if (!logits) {
                    ResetInferenceState(state);
                    Tcl_SetObjResult(interp,
                        Tcl_NewStringObj("Batch logits unavailable; all sequences reset", -1));
                    return TCL_ERROR;
                }
                std::copy(logits, logits + vocabulary, entry.logits.begin());
            }
        }

        // --- P4. Publish positions, sampling state and the result
        Tcl_Obj *positions = Tcl_NewDictObj();
        for (BatchPrefillEntry &entry : entries) {
            const int new_position = entry.position + (int)entry.tokens.size();
            (*state->sequence_positions)[entry.id] = new_position;
            if (entry.id == 0)
                state->n_past = new_position;
            if (state->sequence_sampling) {
                if (entry.created_sampling) {
                    (*state->sequence_sampling)[entry.id] = entry.created_sampling.release();
                    entry.sampling = (*state->sequence_sampling)[entry.id];
                }
                entry.sampling->logits.swap(entry.logits);
            }
            Tcl_DictObjPut(interp, positions, Tcl_NewIntObj(entry.id), Tcl_NewIntObj(new_position));
        }

        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("positions", -1), positions);
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("n_tokens", -1),
            Tcl_NewWideIntObj((Tcl_WideInt)total_tokens));
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("native_decode_calls", -1),
            Tcl_NewIntObj(native_decode_calls));
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::exception &e) {
        if (decode_attempted)
            ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Batch prefill failed: %s", e.what()));
        return TCL_ERROR;
    }
}

// ---------- Multisequence batch step ----------

/**
 * @brief Release staged sampler chains still owned by a batch step entry.
 */
struct BatchStepSamplerDeleter {
    /**
     * @brief Destroy a native sampler chain if present.
     * @param[in] sampler Owned chain or null. A non-null pointer becomes invalid.
     */
    void operator()(llama_sampler *sampler) const {
        if (sampler)
            llama_sampler_free(sampler);
    }
};

/**
 * @brief Stage one sequence's candidate sampler, token, and prospective logits.
 * Native sampling mutates the staged chain. The live state keeps its previous
 * chain until commit.
 */
struct BatchStepEntry {
    int id; ///< Registered sequence ID, or -1 before assignment.
    int position; ///< Initial sequence position in tokens.
    llama_token token; ///< Selected ID, or -1 before selection.
    int batch_index; ///< Zero-based ordinary-token row, or -1 for an omitted row.
    bool generated; ///< True once a candidate token has been selected.
    bool terminal; ///< True for an EOG or control token.
    bool context_full; ///< True when the current position reaches the native sequence limit.
    bool configure; ///< True when this entry stages an options override.
    SamplingOptions options; ///< Call-local copy of the effective sampling options.
    SequenceSampling *sampling; ///< Borrowed live sampling state from the handle.
    std::unique_ptr<llama_sampler, BatchStepSamplerDeleter> sampler; ///< Owned candidate until transferred.
    std::vector<float> next_logits; ///< Owned copy of the prospective logits row.

    /**
     * @brief Initialize an unassigned entry without a candidate or live state reference.
     */
    BatchStepEntry()
        : id(-1), position(0), token(-1), batch_index(-1), generated(false), terminal(false),
          context_full(false), configure(false), sampling(NULL) {
    }
};

/**
 * @brief Implement llama::batch_step handle sequenceIds ?-options optionsBySequence?.
 * @param[in] cd Unused Tcl client data.
 * @param[in,out] interp Interpreter for conversion, diagnostics, and the result.
 * @param[in] objc Tcl word count, three or five.
 * @param[in] objv Borrowed arguments with distinct IDs and optional per-ID sampling overrides.
 * @retval TCL_OK Returns sequences (per-ID token, finished, position, and status),
 *                decoded_tokens, and native_decode_calls (zero or one).
 * @retval TCL_ERROR Invalid arity, handle, arguments, state or sampler, failed decode or
 *     logits, or caught standard exception.
 *
 * Requires synchronized independent sampling and saved logits from successful
 * prefill. Supply 1 through min(n_seq_max, n_batch) registered IDs. Overrides
 * are limited to requested IDs before generation starts or finishes. Keys that
 * convert to the same numeric ID replace the preceding entry. Adaptive-P
 * is rejected for participating samplers because the pinned clone loses RNG state.
 * Sampling proceeds in request order on temporary chains. Only ordinary tokens
 * occupy batch rows. Terminal tokens are returned and mark the sequence finished
 * without advancing its position. A full sequence becomes finished without
 * sampling. Status is generated, terminal, context_full, or already_finished.
 * Finished entries with no new token return an empty Tcl value.
 * Positions and replacement samplers publish after required logit rows are copied.
 * ID zero also updates the handle position. A successful native decode clears
 * the pending KV flag. A call without ordinary tokens leaves that flag unchanged.
 * Validation or sampler errors before decode preserve the live chains and positions.
 * Any nonzero native decode status or missing logits and caught exceptions after decode begins
 * reset all sequences. The command does not invoke Tcl callbacks.
 *
 * @par Allocation failure
 * The binding owns batch arrays and flat sequence-ID backing storage.
 * Partial acquisition releases all owned arrays and returns a Tcl error
 * without decoding or publishing staged changes.
 *
 * @par Tcl error codes
 * The command word-count guard uses Tcl_WrongNumArgs and {TCL WRONGARGS}.
 * Tcl parses the requested ID list and per-sequence options dictionary, converts IDs and keys,
 * and propagates conversion errors from ParseSamplingDict. If a key fails integer conversion,
 * the command closes the dictionary iteration and propagates the Tcl result and error code.
 * A converted ID outside the requested set instead gets a binding diagnostic without an
 * explicitly assigned error code. Examples include {TCL VALUE INTEGER} for a noninteger passed
 * to Tcl_GetIntFromObj; {TCL VALUE NUMBER} for some
 * scalar conversion failures; {TCL VALUE LIST BRACE} for an unmatched opening brace in list
 * input; {TCL VALUE DICTIONARY} for a Tcl dictionary conversion failure.
 * Binding checks that set only a diagnostic message assign no structured error code of their
 * own.
 *
 * @par Processing flow
 * - P1. Resolve the handle and validate IDs and sampling overrides.
 * - P2. Stage one sampled token per eligible sequence in request order.
 * - P3. Decode the ordinary rows together when present and copy their logits.
 * - P4. Publish sampler state, positions, and the per-sequence results.
 *
 * @par Local callable
 * The count_if predicate counts preceding entries that selected an ordinary
 * token, giving the current row its native index. It borrows each entry during
 * the count and has no captured state.
 */
static int Llama_Batch_Step_Cmd(
    ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    // --- P1. Resolve the handle and validate IDs and overrides
    (void)cd;
    if (objc != 3 && objc != 5) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceIds ?-options optionsBySequence?");
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state)
        return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK)
        return TCL_ERROR;
    if (!state->sequence_generation || !state->sequence_sampling) {
        Tcl_SetObjResult(interp,
            Tcl_NewStringObj("batch_step requires sequence_sampling true at initialization", -1));
        return TCL_ERROR;
    }
    bool decode_attempted = false;
    try {
        int count = 0;
        Tcl_Obj **items = NULL;
        if (Tcl_ListObjGetElements(interp, objv[2], &count, &items) != TCL_OK)
            return TCL_ERROR;
        const int n_batch = (int)llama_n_batch(state->ctx);
        if (count <= 0 || count > (int)state->sequence_positions->size() || count > n_batch) {
            Tcl_SetObjResult(interp,
                Tcl_NewStringObj(
                    "sequenceIds must contain between 1 and min(n_seq_max, n_batch) IDs", -1));
            return TCL_ERROR;
        }

        std::vector<int> requested_ids;
        requested_ids.reserve(count);
        for (int i = 0; i < count; ++i) {
            int id;
            if (GetExactIntFromObj(interp, items[i], &id) != TCL_OK)
                return TCL_ERROR;
            if (id < 0 || id >= (int)state->sequence_positions->size()) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence ID out of range", -1));
                return TCL_ERROR;
            }
            if (std::find(requested_ids.begin(), requested_ids.end(), id) != requested_ids.end()) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Duplicate sequence ID", -1));
                return TCL_ERROR;
            }
            requested_ids.push_back(id);
        }

        const int vocabulary = llama_vocab_n_tokens(state->vocab);
        std::map<int, SamplingOptions> configured_options;
        if (objc == 5) {
            if (strcmp(Tcl_GetString(objv[3]), "-options") != 0) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("Expected -options optionsBySequence", -1));
                return TCL_ERROR;
            }
            Tcl_DictSearch search;
            Tcl_Obj *key, *value;
            int done;
            if (Tcl_DictObjFirst(interp, objv[4], &search, &key, &value, &done) != TCL_OK)
                return TCL_ERROR;
            try {
                while (!done) {
                    int id;
                    if (GetExactIntFromObj(interp, key, &id) != TCL_OK) {
                        Tcl_DictObjDone(&search);
                        return TCL_ERROR;
                    }
                    if (std::find(requested_ids.begin(), requested_ids.end(), id) ==
                        requested_ids.end()) {
                        Tcl_DictObjDone(&search);
                        Tcl_SetObjResult(interp,
                            Tcl_NewStringObj(
                                "optionsBySequence may contain only requested sequence IDs", -1));
                        return TCL_ERROR;
                    }
                    if (configured_options.count(id)) {
                        Tcl_DictObjDone(&search);
                        Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                            "duplicate sequence ID %d in optionsBySequence", id));
                        return TCL_ERROR;
                    }
                    SamplingOptions options = SamplingOptionsFromState(state);
                    SequenceSampling *existing = (*state->sequence_sampling)[id];
                    if (existing)
                        options = existing->options;
                    if (existing && (existing->started || existing->finished)) {
                        Tcl_DictObjDone(&search);
                        Tcl_SetObjResult(interp,
                            Tcl_NewStringObj(
                                "Sampling options are frozen after generation starts", -1));
                        return TCL_ERROR;
                    }
                    if (ParseSamplingDict(interp, value, vocabulary, &options) != TCL_OK) {
                        Tcl_DictObjDone(&search);
                        return TCL_ERROR;
                    }
                    configured_options.emplace(id, std::move(options));
                    Tcl_DictObjNext(&search, &key, &value, &done);
                }
            } catch (...) {
                Tcl_DictObjDone(&search);
                throw;
            }
            Tcl_DictObjDone(&search);
        }

        // --- P2. Stage candidate samplers and tokens in request order
        const int context_capacity = (int)llama_n_ctx_seq(state->ctx);
        std::vector<BatchStepEntry> entries;
        entries.reserve(count);

        for (int i = 0; i < count; ++i) {
            BatchStepEntry entry;
            entry.id = requested_ids[i];
            entry.position = (*state->sequence_positions)[entry.id];
            if (entry.position < 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence is not registered", -1));
                return TCL_ERROR;
            }
            entry.sampling = (*state->sequence_sampling)[entry.id];
            if (!entry.sampling || entry.sampling->logits.size() != (size_t)vocabulary) {
                Tcl_SetObjResult(interp,
                    Tcl_NewStringObj(
                        "Sequence requires a successful prefill before batch_step", -1));
                return TCL_ERROR;
            }
            if (entry.sampling->finished) {
                entries.push_back(std::move(entry));
                continue;
            }
            if (entry.position >= context_capacity) {
                entry.context_full = true;
                entries.push_back(std::move(entry));
                continue;
            }

            std::map<int, SamplingOptions>::const_iterator configured =
                configured_options.find(entry.id);
            if (configured != configured_options.end()) {
                entry.configure = true;
                entry.options = configured->second;
            } else {
                entry.options = entry.sampling->options;
            }
            if (AdaptivePEnabled(entry.options)) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
                    "batch_step does not support Adaptive-P because the pinned llama_sampler_clone does not preserve its RNG state", -1));
                return TCL_ERROR;
            }
            llama_sampler *candidate =
                entry.configure
                    ? CreateSampler(state, entry.options)
                    : (entry.sampling->sampler ? llama_sampler_clone(entry.sampling->sampler)
                                               : CreateSampler(state, entry.options));
            if (!candidate) {
                Tcl_SetObjResult(
                    interp, Tcl_NewStringObj("Could not clone or create sequence sampler", -1));
                return TCL_ERROR;
            }
            entry.sampler.reset(candidate);
            if (SampleFromLogits(interp,
                    entry.sampler.get(),
                    vocabulary,
                    entry.sampling->logits.data(),
                    &entry.token) != TCL_OK) {
                return TCL_ERROR;
            }
            entry.generated = true;
            entry.terminal =
                llama_vocab_is_eog(state->vocab, entry.token) ||
                (llama_vocab_get_attr(state->vocab, entry.token) & LLAMA_TOKEN_ATTR_CONTROL);
            if (!entry.terminal) {
                entry.next_logits.resize(vocabulary);
                entry.batch_index = (int)std::count_if(entries.begin(),
                    entries.end(),
                    /* Borrow one preceding entry and return true for a sampled,
                     * nonterminal token. No capture, mutation or retained reference.
                     */
                    [](const BatchStepEntry &prior) { return prior.generated && !prior.terminal; });
            }
            entries.push_back(std::move(entry));
        }

        // --- P3. Decode ordinary tokens and copy their logits
        int ordinary_count = 0;
        for (const BatchStepEntry &entry : entries) {
            if (entry.generated && !entry.terminal)
                ++ordinary_count;
        }

        int native_decode_calls = 0;
        LlamaOperation operation(state);
        if (ordinary_count > 0) {
            TokenBatch batch_guard;
            if (batch_guard.Allocate(interp, ordinary_count) != TCL_OK)
                return TCL_ERROR;
            llama_batch &batch = batch_guard.batch;
            for (BatchStepEntry &entry : entries) {
                if (!entry.generated || entry.terminal)
                    continue;
                batch.token[entry.batch_index] = entry.token;
                batch.pos[entry.batch_index] = entry.position;
                batch.n_seq_id[entry.batch_index] = 1;
                batch.seq_id[entry.batch_index][0] = entry.id;
                batch.logits[entry.batch_index] = 1;
            }
            batch.n_tokens = ordinary_count;

            decode_attempted = true;
            ++native_decode_calls;
#ifdef TCLLLAMA_TESTING
            const int status =
                ConsumeTestFailure(interp, "batch_step_decode") ? -1 : EvaluateBatch(state, batch);
#else
            const int status = EvaluateBatch(state, batch);
#endif
            if (status != 0) {
                ResetInferenceState(state);
                Tcl_SetObjResult(interp,
                    Tcl_ObjPrintf(
                        "Batch step decode failed (status %d); all sequences reset", status));
                return TCL_ERROR;
            }
            state->sequence_fork_pending = false;

            for (BatchStepEntry &entry : entries) {
                if (!entry.generated || entry.terminal)
                    continue;
                const float *logits = llama_get_logits_ith(state->ctx, entry.batch_index);
                if (!logits) {
                    ResetInferenceState(state);
                    Tcl_SetObjResult(interp,
                        Tcl_NewStringObj("Batch step logits unavailable; all sequences reset", -1));
                    return TCL_ERROR;
                }
                std::copy(logits, logits + vocabulary, entry.next_logits.begin());
            }
        }

        // --- P4. Publish samplers, positions and sequence results
        Tcl_Obj *sequence_results = Tcl_NewDictObj();
        for (BatchStepEntry &entry : entries) {
            SequenceSampling *sampling = entry.sampling;
            if (entry.generated) {
                if (sampling->sampler)
                    llama_sampler_free(sampling->sampler);
                sampling->sampler = entry.sampler.release();
                if (entry.configure)
                    std::swap(sampling->options, entry.options);
                sampling->started = true;
                if (entry.terminal)
                    sampling->finished = true;
                else {
                    sampling->logits.swap(entry.next_logits);
                    ++(*state->sequence_positions)[entry.id];
                    if (entry.id == 0)
                        state->n_past = (*state->sequence_positions)[entry.id];
                }
            } else if (entry.context_full) {
                sampling->finished = true;
            }

            const bool finished = sampling->finished;
            Tcl_Obj *item = Tcl_NewDictObj();
            Tcl_DictObjPut(interp,
                item,
                Tcl_NewStringObj("token", -1),
                entry.generated ? Tcl_NewIntObj(entry.token) : Tcl_NewObj());
            Tcl_DictObjPut(
                interp, item, Tcl_NewStringObj("finished", -1), Tcl_NewBooleanObj(finished));
            Tcl_DictObjPut(interp,
                item,
                Tcl_NewStringObj("position", -1),
                Tcl_NewIntObj((*state->sequence_positions)[entry.id]));
            const char *status = entry.generated
                                     ? (entry.terminal ? "terminal" : "generated")
                                     : (entry.context_full ? "context_full" : "already_finished");
            Tcl_DictObjPut(
                interp, item, Tcl_NewStringObj("status", -1), Tcl_NewStringObj(status, -1));
            Tcl_DictObjPut(interp, sequence_results, Tcl_NewIntObj(entry.id), item);
        }

        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("sequences", -1), sequence_results);
        Tcl_DictObjPut(
            interp, result, Tcl_NewStringObj("decoded_tokens", -1), Tcl_NewIntObj(ordinary_count));
        Tcl_DictObjPut(interp,
            result,
            Tcl_NewStringObj("native_decode_calls", -1),
            Tcl_NewIntObj(native_decode_calls));
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::exception &e) {
        if (decode_attempted)
            ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Batch step failed: %s", e.what()));
        return TCL_ERROR;
    }
}

// ---------- Tcl package initialization ----------

/**
 * @brief Describe an object command installed during package loading.
 * Names are absolute and point into one of the registered package namespaces.
 */
struct PackageCommand {
    const char *name; ///< Absolute Tcl command name.
    Tcl_ObjCmdProc *proc; ///< Native dispatcher.
};

static const PackageCommand package_commands[] = {
    {"::llama::lora", Llama_Lora_Cmd},
    {"::llama::context_control", Llama_ContextControl_Cmd},
    {"::llama::model_meta", Llama_ModelMeta_Cmd},
    {"::llama::gguf_open", Llama_GgufOpen_Cmd},
    {"::llama::gguf_close", Llama_GgufClose_Cmd},
    {"::llama::gguf", Llama_Gguf_Cmd},
    {"::llama::version", Llama_Version_Cmd},
    {"::llama::engine_info", Llama_EngineInfo_Cmd},
    {"::llama::chat_templates", Llama_ChatTemplates_Cmd},
    {"::llama::model_template", Llama_ModelTemplate_Cmd},
    {"::llama::devices", Llama_Devices_Cmd},
    {"::llama::backend_info", Llama_BackendInfo_Cmd},
    {"::llama::init", Llama_Init_Cmd},
    {"::llama::free", Llama_Free_Cmd},
    {"::llama::model_load", Llama_ModelLoad_Cmd},
    {"::llama::execution_scope", Llama_ExecutionScope_Cmd},
    {"::llama::execution_signal", Llama_ExecutionSignal_Cmd},
    {"::llama::model_free", Llama_ModelFree_Cmd},
    {"::llama::context_create", Llama_ContextCreate_Cmd},
    {"::llama::embedding_context_create", Llama_EmbeddingContextCreate_Cmd},
    {"::llama::embed", Llama_Embed_Cmd},
    {"::llama::embed_batch", Llama_EmbedBatch_Cmd},
    {"::llama::context_free", Llama_ContextFree_Cmd},
    {"::llama::generate", Llama_Generate_Cmd},
    {"::llama::fim", Llama_Fim_Cmd},
    {"::llama::prefill", Llama_Prefill_Cmd},
    {"::llama::sequence", Llama_Sequence_Cmd},
    {"::llama::batch_prefill", Llama_Batch_Prefill_Cmd},
    {"::llama::batch_step", Llama_Batch_Step_Cmd},
    {"::llama::chat", Llama_Chat},
#ifdef TCLLLAMA_STATIC_COMMON
    {"::llama::chat_render", Llama_ChatRender_Cmd},
    {"::llama::generate_plan", tclllama_generate_plan},
#endif
#ifdef TCLLLAMA_STATIC_MTMD
    {"::llama::image_create", tclllama_image_create},
    {"::llama::projector_open", tclllama_projector_open},
#endif
    {"::llama::vocab", Llama_Vocab_Cmd},
    {"::llama::tokenize", Llama_Tokenize_Cmd},
    {"::llama::detokenize", Llama_Detokenize_Cmd},
    {"::llama::clear_cache", Llama_ClearCache_Cmd},
    {"::llama::snapshot_save", Llama_SnapshotSave_Cmd},
    {"::llama::snapshot_restore", Llama_SnapshotRestore_Cmd},
    {"::llama::snapshot_discard", Llama_SnapshotDiscard_Cmd},
    {"::llama::state_size", Llama_State_Size_Cmd},
    {"::llama::state_get", Llama_State_Get_Cmd},
    {"::llama::state_set", Llama_State_Set_Cmd},
    {"::llama::state_save_file", Llama_State_Save_File_Cmd},
    {"::llama::state_load_file", Llama_State_Load_File_Cmd},
    {"::llama::state_seq_size", Llama_State_Seq_Size_Cmd},
    {"::llama::state_seq_get", Llama_State_Seq_Get_Cmd},
    {"::llama::state_seq_set", Llama_State_Seq_Set_Cmd},
    {"::llama::state_seq_save_file", Llama_State_Seq_Save_File_Cmd},
    {"::llama::state_seq_load_file", Llama_State_Seq_Load_File_Cmd},
    {"::llama::get_context", Llama_GetContext_Cmd},
    {"::llama::memory_info", Llama_MemoryInfo_Cmd},
    {"::llama::memory_truncate", Llama_MemoryTruncate_Cmd},
    {"::llama::info", Llama_Info_Cmd},
    {"::llama::verbose", Llama_Verbose_Cmd},
#ifdef TCLLLAMA_TESTING
    {"::tclllama::test::batch_resources", Llama_Test_BatchResources_Cmd},
    {"::tclllama::test::fail_next", Llama_Test_FailNext_Cmd},
    {"::tclllama::test::same_model", Llama_Test_SameModel_Cmd},
    {"::tclllama::test::embedding_eval_calls", Llama_Test_EmbeddingEvalCalls_Cmd},
    {"::tclllama::test::handle_identity", Llama_Test_HandleIdentity_Cmd},
#endif
};

/**
 * @brief Roll back only this load attempt's registered commands and namespaces.
 * Fixed storage is sized by the registration table. Tcl owns the tokens;
 * this guard tracks which ones it must delete on failure.
 */
struct PackageRegistration {
    Tcl_Interp *interp; ///< Target interpreter on its owning thread.
    Tcl_Command commands[sizeof(package_commands) / sizeof(package_commands[0])]; ///< Installed tokens.
    Tcl_Namespace *namespaces[3]; ///< Created parent and child namespaces in creation order.
    size_t command_count = 0; ///< Number of rollback command tokens.
    size_t namespace_count = 0; ///< Number of rollback namespace tokens.
    bool committed = false; ///< True once Tcl accepted the package.

    /**
     * @brief Start an empty transaction for an interpreter.
     * @param[in] target Interpreter receiving the new package.
     */
    explicit PackageRegistration(Tcl_Interp *target) : interp(target) {}
    PackageRegistration(const PackageRegistration &) = delete;
    PackageRegistration &operator=(const PackageRegistration &) = delete;

    /**
     * @brief Preserve an existing namespace or create a tracked namespace.
     * @param[in] name Absolute namespace name. Its parent must already exist.
     * @return Whether the namespace is available for registration.
     */
    bool EnsureNamespace(const char *name) {
        if (Tcl_FindNamespace(interp, name, nullptr, TCL_GLOBAL_ONLY))
            return true;
        Tcl_Namespace *created = Tcl_CreateNamespace(interp, name, nullptr, nullptr);
        if (!created)
            return false;
        namespaces[namespace_count++] = created;
        return true;
    }

    /**
     * @brief Register a vacant object command and remember its token.
     * @param[in] entry Command already checked for conflicts.
     * @return Whether Tcl installed the dispatcher.
     */
    bool Register(const PackageCommand &entry) {
        Tcl_Command token = Tcl_CreateObjCommand(interp, entry.name, entry.proc, nullptr, nullptr);
        if (!token) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("Could not register command %s", entry.name));
            return false;
        }
        commands[command_count++] = token;
        return true;
    }

    /**
     * @brief Remove only this attempt's registrations and retain its Tcl diagnostic.
     * A successful package load leaves its namespaces and commands with Tcl.
     */
    ~PackageRegistration() {
        if (committed || (!command_count && !namespace_count))
            return;
        Tcl_InterpState error = Tcl_SaveInterpState(interp, TCL_ERROR);
        while (command_count)
            Tcl_DeleteCommandFromToken(interp, commands[--command_count]);
        while (namespace_count)
            Tcl_DeleteNamespace(namespaces[--namespace_count]);
        Tcl_RestoreInterpState(interp, error);
    }
};

/**
 * @brief Verify the Tcl API required by the package.
 * @param[in,out] interp Tcl interpreter to verify.
 * @return Whether the interpreter provides a compatible Tcl 8.6 API.
 * The TEA build writes the image-wide Stubs table once. Later interpreters
 * check their own Tcl package through the established table.
 */
static bool CheckTclCompatibility(Tcl_Interp *interp) {
#ifdef USE_TCL_STUBS
    struct StubsRejected {};
    static std::once_flag stubs_once;
    try {
        // Initialize the shared Stubs pointer once, retrying a rejected interpreter.
        std::call_once(stubs_once, [interp] {
            if (!Tcl_InitStubs(interp, "8.6", 0))
                throw StubsRejected{};
        });
    } catch (const StubsRejected &) {
        return false;
    }
    return Tcl_PkgRequire(interp, "Tcl", "8.6", 0) != nullptr;
#else
    return Tcl_InitStubs(interp, "8.6", 0) != nullptr;
#endif
}

/**
 * @brief Initialize the backend and register the tclllama package in Tcl.
 * @param[in,out] interp Live interpreter owning the namespaces and package record.
 * @retval TCL_OK The commands and requested package version were installed.
 * @retval TCL_ERROR Compatibility, naming, registration, or package provision failed.
 * Existing namespaces and commands are preserved. A collision with a command
 * name or an incompatible package version rejects the load. Later failures
 * roll back commands and namespaces made by this attempt and retain the error.
 * Native backend initialization is process-wide. A test build attaches its
 * private probes only after a successful load and Tcl destroys them at teardown.
 *
 * @par Processing flow
 * - P1. Check Tcl compatibility, package version and command names.
 * - P2. Prepare namespaces and register each dispatcher, tracking the new tokens.
 * - P3. Initialize the backend once, provide the package and commit the registrations.
 */
int Tclllama_Init(Tcl_Interp *interp) try {
    // --- P1. Validate the Tcl package and preflight all command names
    if (!CheckTclCompatibility(interp))
        return TCL_ERROR;
    if (Tcl_PkgPresent(interp, "tclllama", nullptr, 0) &&
        !Tcl_PkgPresent(interp, "tclllama", TCLLLAMA_PACKAGE_VERSION, 1)) {
        return TCL_ERROR;
    }
    Tcl_ResetResult(interp);
    for (const PackageCommand &entry : package_commands) {
        if (Tcl_FindCommand(interp, entry.name, nullptr, TCL_GLOBAL_ONLY)) {
            Tcl_SetObjResult(interp,
                Tcl_ObjPrintf("Cannot load tclllama: command %s already exists", entry.name));
            return TCL_ERROR;
        }
    }

    // --- P2. Prepare namespaces and register the dispatchers
    PackageRegistration registration(interp);
    if (!registration.EnsureNamespace("::llama"))
        return TCL_ERROR;
#ifdef TCLLLAMA_TESTING
    if (!registration.EnsureNamespace("::tclllama") ||
        !registration.EnsureNamespace("::tclllama::test")) {
        return TCL_ERROR;
    }
    std::unique_ptr<TestProbeState> probes;
    if (!GetTestProbeState(interp))
        probes.reset(new TestProbeState());
#endif
    for (const PackageCommand &entry : package_commands) {
        if (!registration.Register(entry))
            return TCL_ERROR;
    }

    // --- P3. Initialize the backend, provide the package, and transfer ownership
    static std::once_flag backend_once;
    std::call_once(backend_once, llama_backend_init);
    const int status = Tcl_PkgProvide(interp, "tclllama", TCLLLAMA_PACKAGE_VERSION);
    if (status != TCL_OK)
        return status;
#ifdef TCLLLAMA_TESTING
    if (probes)
        Tcl_SetAssocData(interp, test_probe_key, DeleteTestProbeState, probes.release());
#endif
    registration.committed = true;
    return TCL_OK;
} catch (const std::exception &error) {
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Could not initialize tclllama: %s", error.what()));
    return TCL_ERROR;
}

#ifdef __cplusplus
}
#endif
