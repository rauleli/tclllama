/*
 * tclllama.c - Tcl binding for llama.cpp; package version comes from TEA.
 *
 * Public commands are registered by Tclllama_Init. This file owns model
 * handles and implements model loading, generation, chat, tokenization and
 * related inspection commands. It requires Tcl 8.6 and the llama.cpp API
 * revision selected by the project build. See API.md for the public command
 * contract. The project license applies.
 */

#include <tcl.h>
#include <algorithm>
#include "tclllama_version.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <string>
#include <chrono>
#include <atomic>
#include <limits>
#include <cmath>
#include <new>
#include <memory>
#include <map>
#include <stdexcept>

#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "stream_buffer.h"
#include "sampling_guard.h"
#include "schema_adapter.h"

#ifdef __cplusplus
extern "C" {
#endif

struct SamplingOptions {
    float temp, top_p, min_p, repeat_penalty;
    float presence_penalty, frequency_penalty, mirostat_tau, mirostat_eta;
    float typical_p, dry_multiplier, dry_base, xtc_probability, xtc_threshold;
    float temperature_delta, temperature_exponent, top_n_sigma;
    float adaptive_p_target, adaptive_p_decay;
    int32_t top_k, repeat_last_n, n_predict, mirostat, seed;
    int32_t dry_allowed_length, dry_penalty_last_n;
    std::string grammar;
    std::string json_schema;
    std::vector<llama_logit_bias> logit_bias;
    std::vector<std::string> dry_sequence_breakers;
};

/* A sequence owns its sampler, immutable-after-start options and last logits. */
struct SequenceSampling {
    SamplingOptions options;
    llama_sampler *sampler;
    std::vector<float> logits;
    bool started, finished;
    explicit SequenceSampling(const SamplingOptions &o) : options(o), sampler(NULL), started(false), finished(false) {}
    ~SequenceSampling() { if (sampler) llama_sampler_free(sampler); }
};

/* A sequence snapshot owns a clone of that sequence's mutable sampler state. */
struct SequenceSnapshot {
    bool present;
    bool started;
    bool finished;
    SamplingOptions options;
    std::vector<float> logits;
    llama_sampler *sampler;

    SequenceSnapshot() : present(false), started(false), finished(false), sampler(NULL) {}
    ~SequenceSnapshot() { if (sampler) llama_sampler_free(sampler); }
};

/* A snapshot belongs to one handle and owns native plus logical inference state. */
struct InferenceSnapshot {
    uint8_t *data;
    size_t size;
    int n_past;
    bool multisequence;
    bool sequence_generation;
    bool fork_pending;
    SamplingOptions options;
    struct llama_sampler *sampler;
    std::vector<int> sequence_positions;
    std::vector<std::unique_ptr<SequenceSnapshot> > sequences;

    InferenceSnapshot() : data(NULL), size(0), n_past(0), multisequence(false),
        sequence_generation(false), fork_pending(false), sampler(NULL) {}
};

static void FreeSnapshot(InferenceSnapshot *snapshot) {
    if (!snapshot) return;
    if (snapshot->sampler) llama_sampler_free(snapshot->sampler);
    free(snapshot->data);
    delete snapshot;
}

/* A model owner is shared by its Tcl model command and its context handles.
 * Contexts retain it until their native llama_context has been destroyed. */
struct LlamaModelOwner {
    Tcl_Interp *interp;
    Tcl_Command command;
    struct llama_model *model;
    std::vector<ggml_backend_dev_t> load_devices;
    std::vector<float> load_tensor_split;
    std::vector<llama_model_kv_override> load_overrides;
    size_t references;
    size_t context_count;
    bool closing;
    bool busy;

    LlamaModelOwner(Tcl_Interp *owner_interp, struct llama_model *native_model)
        : interp(owner_interp), command(NULL), model(native_model), references(1),
          context_count(0), closing(false), busy(false) {}
};

/* A GGUF inspection handle owns only parsed metadata, never inference weights. */
struct GgufOwner {
    Tcl_Interp *interp;
    Tcl_Command command;
    struct gguf_context *gguf;
    ~GgufOwner() { if (gguf) gguf_free(gguf); }
};

static void ModelOwnerRetainContext(LlamaModelOwner *owner) {
    ++owner->references;
    ++owner->context_count;
}

static void ModelOwnerRelease(LlamaModelOwner *owner) {
    if (--owner->references != 0) return;
    if (owner->model) llama_model_free(owner->model);
    delete owner;
}

static void ModelOwnerReleaseContext(LlamaModelOwner *owner) {
    if (owner->context_count > 0) --owner->context_count;
    ModelOwnerRelease(owner);
}

/* Adapter command and attached contexts retain the same native adapter. */
struct LoraOwner {
    LlamaModelOwner *model;
    llama_adapter_lora *adapter;
    size_t refs;
};
static void ReleaseLora(LoraOwner *a) {
    if (--a->refs) return;
    llama_adapter_lora_free(a->adapter);
    ModelOwnerRelease(a->model);
    delete a;
}
struct NativeLoraDeleter {
    void operator()(llama_adapter_lora *p) const { llama_adapter_lora_free(p); }
};
static void DeleteLora(ClientData p) { ReleaseLora((LoraOwner *)p); }
static int LoraHandleCmd(ClientData,Tcl_Interp *i,int,Tcl_Obj *const[]) {
    Tcl_SetObjResult(i,Tcl_NewStringObj("use llama::lora with this adapter handle",-1)); return TCL_ERROR;
}

/* ----------------- ESTRUCTURA DE ESTADO DE TCLLLAMA ----------------- */
typedef struct {
    Tcl_Interp *interp;
    Tcl_Command command;
    int closing;
    int busy;
    LlamaModelOwner *model_owner;
    struct llama_model * model;
    struct llama_context * ctx;
    struct llama_sampler * sampler;
    const struct llama_vocab * vocab;
    struct llama_context_params context_params;
    std::vector<std::pair<LoraOwner *,float> > *adapters;
    std::vector<float> *control_vector;
    int control_start, control_end;
    InferenceSnapshot *snapshot;
    std::vector<int> *sequence_positions; // -1: unregistered; sequence-local positions
    std::vector<SequenceSampling *> *sequence_sampling;
    bool sequence_generation;
    bool sequence_fork_pending;
    std::string *grammar;
    std::string *json_schema;
    std::vector<llama_logit_bias> *logit_bias;
    std::vector<std::string> *dry_sequence_breakers;
    
    float   temp;
    float   typical_p;
    float   dry_multiplier;
    float   dry_base;
    float   xtc_probability;
    float   xtc_threshold;
    float   temperature_delta;
    float   temperature_exponent;
    float   top_n_sigma;
    float   adaptive_p_target;
    float   adaptive_p_decay;
    int32_t top_k;
    float   top_p;
    float   min_p;
    float   repeat_penalty;
    int32_t repeat_last_n;
    float   presence_penalty;
    float   frequency_penalty;
    int32_t mirostat;
    float   mirostat_tau;
    float   mirostat_eta;
    int32_t seed;
    int32_t dry_allowed_length;
    int32_t dry_penalty_last_n;
    
    int32_t n_predict;
    int32_t n_ctx;
    int     n_past;
    int     verbose;
    int     native_state_only;
    bool    embedding_context;

    // Métricas de Telemetría (v7.0)
    double  t_eval_ms;    // Tiempo de ingestión del prompt
    double  t_gen_ms;     // Tiempo de generación de tokens
    int     n_eval;       // Tokens ingeridos (prompt)
    int     n_gen;        // Tokens generados (respuesta)
} LlamaState;

static std::atomic<unsigned long long> next_handle_id(1);
/* Reapply context-local control data to every temporary replacement context. */
static llama_context *CreateConfiguredContext(LlamaState *state) {
    try {
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(state->model, state->context_params), llama_free);
    if (!ctx) return NULL;
    if (state->control_vector && !state->control_vector->empty() &&
        llama_set_adapter_cvec(ctx.get(), state->control_vector->data(),
            state->control_vector->size(), llama_model_n_embd(state->model),
            state->control_start, state->control_end) != 0) return NULL;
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

static LlamaState *GetLlamaState(Tcl_Interp *interp, Tcl_Obj *name,
                                 bool allow_busy = false,
                                 bool allow_embedding = false);

#ifdef TCLLLAMA_TESTING
/* Test-only one-shot fault selector; absent from ordinary package builds. */
static std::string tclllama_test_failure;
static uint64_t tclllama_test_embedding_eval_calls = 0;

/* Test-only counter for proving batching reaches one native evaluation call. */
static int Llama_Test_EmbeddingEvalCalls_Cmd(ClientData cd, Tcl_Interp *interp,
                                              int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc > 2 || (objc == 2 && strcmp(Tcl_GetString(objv[1]), "reset") != 0)) {
        Tcl_WrongNumArgs(interp, 1, objv, "?reset?");
        return TCL_ERROR;
    }
    if (objc == 2) tclllama_test_embedding_eval_calls = 0;
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj(
        (Tcl_WideInt)tclllama_test_embedding_eval_calls));
    return TCL_OK;
}

static bool ConsumeTestFailure(const char *point) {
    if (tclllama_test_failure == point) {
        tclllama_test_failure.clear();
        return true;
    }
    return false;
}

/* Private test-build command; arms one supported failure point. */
static int Llama_Test_FailNext_Cmd(ClientData cd, Tcl_Interp *interp,
                                  int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "fork_sampler_clone|fork_after_kv_copy|sequence_decode|batch_step_decode|snapshot_state_restore|snapshot_before_swap");
        return TCL_ERROR;
    }
    const char *point = Tcl_GetString(objv[1]);
    static const char *allowed[] = {
        "fork_sampler_clone", "fork_after_kv_copy", "sequence_decode",
        "batch_step_decode", "snapshot_state_restore", "snapshot_before_swap"
    };
    bool valid = false;
    for (const char *candidate : allowed) {
        if (strcmp(point, candidate) == 0) valid = true;
    }
    if (!valid) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Unknown test-only failure point", -1));
        return TCL_ERROR;
    }
    tclllama_test_failure = point;
    Tcl_SetObjResult(interp, Tcl_NewStringObj(point, -1));
    return TCL_OK;
}

/* Test-only probe used to prove that two contexts reference the same native
 * llama_model pointer rather than independently loading the same GGUF path. */
static int Llama_Test_SameModel_Cmd(ClientData cd, Tcl_Interp *interp,
                                    int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "context_a context_b");
        return TCL_ERROR;
    }
    LlamaState *first = GetLlamaState(interp, objv[1]);
    if (!first) return TCL_ERROR;
    LlamaState *second = GetLlamaState(interp, objv[2]);
    if (!second) return TCL_ERROR;
    Tcl_SetObjResult(interp, Tcl_NewBooleanObj(
        first->model_owner == second->model_owner && first->model == second->model));
    return TCL_OK;
}
#endif

static void LlamaStateFree(char *data) {
    LlamaState *state = (LlamaState *)data;
    FreeSnapshot(state->snapshot);
    if (state->sequence_sampling) {
        for (SequenceSampling *sampling : *state->sequence_sampling) delete sampling;
        delete state->sequence_sampling;
    }
    delete state->control_vector;
    delete state->sequence_positions;
    delete state->grammar;
    delete state->json_schema;
    delete state->logit_bias;
    delete state->dry_sequence_breakers;
    if (state->sampler) llama_sampler_free(state->sampler);
    if (state->ctx) llama_free(state->ctx);
    if (state->adapters) { for (auto &a : *state->adapters) ReleaseLora(a.first); delete state->adapters; }
    if (state->model_owner) ModelOwnerReleaseContext(state->model_owner);
    ckfree(data);
}

static void LlamaHandleDelete(ClientData data) {
    LlamaState *state = (LlamaState *)data;
    state->closing = 1;
    state->command = NULL;
    Tcl_EventuallyFree((ClientData)state, LlamaStateFree);
}

static int LlamaHandleCmd(ClientData data, Tcl_Interp *interp, int objc,
                          Tcl_Obj *const objv[]) {
    (void)data; (void)objc; (void)objv;
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle is not directly callable", -1));
    return TCL_ERROR;
}

static LlamaState *GetLlamaState(Tcl_Interp *interp, Tcl_Obj *name,
                                 bool allow_busy, bool allow_embedding) {
    Tcl_Command command = Tcl_GetCommandFromObj(interp, name);
    Tcl_CmdInfo info;
    if (command && Tcl_GetCommandInfoFromToken(command, &info) &&
        info.isNativeObjectProc && info.objProc == LlamaHandleCmd &&
        info.deleteProc == LlamaHandleDelete && info.objClientData &&
        info.deleteData == info.objClientData) {
        LlamaState *state = (LlamaState *)info.objClientData;
        if (state->interp == interp && state->command == command && !state->closing) {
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

/* Model handles are separate Tcl commands; their references can outlive the
 * command while contexts still retain the native llama_model. */
static int LlamaModelHandleCmd(ClientData data, Tcl_Interp *interp, int objc,
                               Tcl_Obj *const objv[]) {
    (void)data; (void)objc; (void)objv;
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Model handle is not directly callable", -1));
    return TCL_ERROR;
}

static void LlamaModelHandleDelete(ClientData data) {
    LlamaModelOwner *owner = (LlamaModelOwner *)data;
    owner->closing = true;
    owner->command = NULL;
    ModelOwnerRelease(owner);
}

static LlamaModelOwner *GetLlamaModelOwner(Tcl_Interp *interp, Tcl_Obj *name,
                                            bool allow_busy = false) {
    Tcl_Command command = Tcl_GetCommandFromObj(interp, name);
    Tcl_CmdInfo info;
    if (command && Tcl_GetCommandInfoFromToken(command, &info) &&
        info.isNativeObjectProc && info.objProc == LlamaModelHandleCmd &&
        info.deleteProc == LlamaModelHandleDelete && info.objClientData &&
        info.deleteData == info.objClientData) {
        LlamaModelOwner *owner = (LlamaModelOwner *)info.objClientData;
        if (owner->interp == interp && owner->command == command && !owner->closing) {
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

class LlamaOperation {
    LlamaState *state;
public:
    explicit LlamaOperation(LlamaState *value) : state(value) {
        Tcl_Preserve((ClientData)state);
        state->busy = 1;
        if (state->model_owner) state->model_owner->busy = true;
    }
    ~LlamaOperation() {
        if (state->model_owner) state->model_owner->busy = false;
        state->busy = 0;
        Tcl_Release((ClientData)state);
    }
};

static int CheckHandleAfterCallback(Tcl_Interp *interp, LlamaState *state) {
    if (Tcl_InterpDeleted(interp)) return TCL_ERROR;
    if (!state->closing) return TCL_OK;
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle was deleted during callback", -1));
    return TCL_ERROR;
}

static int InvokeCallback(Tcl_Interp *interp, LlamaState *state,
                          const char *name, const char *text, int length) {
    Tcl_Obj *cmd = Tcl_NewListObj(0, NULL);
    Tcl_IncrRefCount(cmd);
    Tcl_ListObjAppendElement(interp, cmd, Tcl_NewStringObj(name, -1));
    Tcl_ListObjAppendElement(interp, cmd, Tcl_NewStringObj(text, length));
    int result = Tcl_EvalObjEx(interp, cmd, TCL_EVAL_DIRECT);
    Tcl_DecrRefCount(cmd);
    if (CheckHandleAfterCallback(interp, state) != TCL_OK) return TCL_ERROR;
    return result;
}

/* Call-local control: Tcl command prefix + decoded-token count. Never called
 * inside native decode or between accepting an ordinary token and decoding it.
 * argv owns the prefix throughout the synchronous operation. */
struct GenerationControl {
    Tcl_Obj *prefix = NULL;
    bool detailed = false;
};

static int ParseGenerationControl(Tcl_Interp *interp, const char *key,
                                  Tcl_Obj *value, GenerationControl *control) {
    if (!strcmp(key, "-details")) {
        int enabled;
        if (Tcl_GetBooleanFromObj(interp, value, &enabled) != TCL_OK) return TCL_ERROR;
        control->detailed = enabled != 0;
    } else {
        int count;
        if (Tcl_ListObjLength(interp, value, &count) != TCL_OK) return TCL_ERROR;
        if (!count) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("-control requires a nonempty command prefix", -1));
            return TCL_ERROR;
        }
        control->prefix = value;
    }
    return TCL_OK;
}

/* Error results keep their original message, with a machine-readable category. */
static int GenerationError(Tcl_Interp *interp, const char *reason) {
    Tcl_SetErrorCode(interp, "TCLLLAMA", "GENERATION", reason, NULL);
    return TCL_ERROR;
}

static int PollGenerationControl(Tcl_Interp *interp, LlamaState *state,
                                  const GenerationControl &control, int generated,
                                  bool *cancelled) {
    *cancelled = false;
    if (!control.prefix) return TCL_OK;
    Tcl_Obj *command = Tcl_DuplicateObj(control.prefix);
    Tcl_IncrRefCount(command);
    Tcl_ListObjAppendElement(interp, command, Tcl_NewIntObj(generated));
    int code = Tcl_EvalObjEx(interp, command, TCL_EVAL_DIRECT);
    Tcl_DecrRefCount(command);
    if (CheckHandleAfterCallback(interp, state) != TCL_OK) code = TCL_ERROR;
    int keep_going = 0;
    if (code == TCL_OK) code = Tcl_GetBooleanFromObj(interp, Tcl_GetObjResult(interp), &keep_going);
    if (code != TCL_OK) return GenerationError(interp, "control_error");
    *cancelled = !keep_going;
    return TCL_OK;
}

/* Legacy output is unchanged unless explicitly wrapped in a detail dictionary.
 * generated_tokens counts only ordinary tokens successfully decoded this call. */
static void SetGenerationResult(Tcl_Interp *interp, Tcl_Obj *output,
                                const GenerationControl &control,
                                const char *reason, int generated) {
    if (!control.detailed) { Tcl_SetObjResult(interp, output); return; }
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("output", -1), output);
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("reason", -1), Tcl_NewStringObj(reason, -1));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("generated_tokens", -1), Tcl_NewIntObj(generated));
    Tcl_SetObjResult(interp, result);
}

/* ----------------- VALORES POR DEFECTO ----------------- */
static void set_defaults(LlamaState *state) {
    state->temp              = 0.80f;
    state->top_k             = 40;
    state->top_p             = 0.95f;
    state->min_p             = 0.05f;
    state->repeat_penalty    = 1.10f;
    state->repeat_last_n     = 64;
    state->presence_penalty  = 0.00f;
    state->frequency_penalty = 0.00f;
    state->mirostat          = 0;
    state->mirostat_tau      = 5.00f;
    state->mirostat_eta      = 0.10f;
    state->typical_p         = 1.00f;
    state->dry_multiplier    = 0.00f;
    state->dry_base          = 1.75f;
    state->dry_allowed_length = 2;
    state->dry_penalty_last_n = 64;
    state->xtc_probability   = 0.00f;
    state->xtc_threshold     = 0.10f;
    state->temperature_delta = 0.00f;
    state->temperature_exponent = 1.00f;
    state->top_n_sigma       = 0.00f;
    state->adaptive_p_target = -1.00f;
    state->adaptive_p_decay  = 0.90f;
    state->n_predict         = -1;
    state->seed              = -1;
    state->n_past            = 0;
    state->n_ctx             = 4096;
    state->verbose           = 0;
    
    // Telemetría
    state->t_eval_ms = 0.0;
    state->t_gen_ms  = 0.0;
    state->n_eval    = 0;
    state->n_gen     = 0;
}

/* ----------------- SAMPLING OPTION PARSING -----------------
 * These are the sampling keys accepted by the current public dict syntax.
 * Parse into a copy first so a malformed dict cannot partly change a handle.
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
    options.dry_sequence_breakers = state->dry_sequence_breakers ?
        *state->dry_sequence_breakers : std::vector<std::string>();
    return options;
}

static void StoreSamplingOptions(LlamaState *state, const SamplingOptions &o) {
    state->temp = o.temp;
    state->top_k = o.top_k;
    state->top_p = o.top_p;
    state->min_p = o.min_p;
    state->repeat_penalty = o.repeat_penalty;
    state->repeat_last_n = o.repeat_last_n;
    state->frequency_penalty = o.frequency_penalty;
    state->presence_penalty = o.presence_penalty;
    state->n_predict = o.n_predict;
    state->mirostat = o.mirostat;
    state->mirostat_tau = o.mirostat_tau;
    state->mirostat_eta = o.mirostat_eta;
    state->seed = o.seed;
    *state->grammar = o.grammar;
    *state->json_schema = o.json_schema;
    *state->logit_bias = o.logit_bias;
    *state->dry_sequence_breakers = o.dry_sequence_breakers;
    state->typical_p = o.typical_p;
    state->dry_multiplier = o.dry_multiplier;
    state->dry_base = o.dry_base;
    state->dry_allowed_length = o.dry_allowed_length;
    state->dry_penalty_last_n = o.dry_penalty_last_n;
    state->xtc_probability = o.xtc_probability;
    state->xtc_threshold = o.xtc_threshold;
    state->temperature_delta = o.temperature_delta;
    state->temperature_exponent = o.temperature_exponent;
    state->top_n_sigma = o.top_n_sigma;
    state->adaptive_p_target = o.adaptive_p_target;
    state->adaptive_p_decay = o.adaptive_p_decay;
}

/* Restore handle defaults without allocating after the active context is swapped. */
static void SwapSamplingOptions(LlamaState *state, SamplingOptions *o) {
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

static bool SameLogitBias(const std::vector<llama_logit_bias> &left,
                          const std::vector<llama_logit_bias> &right) {
    if (left.size() != right.size()) return false;
    for (size_t i = 0; i < left.size(); ++i) {
        if (left[i].token != right[i].token || left[i].bias != right[i].bias) return false;
    }
    return true;
}

static bool SameStrings(const std::vector<std::string> &left,
                        const std::vector<std::string> &right) {
    return left == right;
}

static bool DryEnabled(const SamplingOptions &o) {
    return o.dry_multiplier > 0.0f && o.dry_penalty_last_n > 0;
}

static bool XtcEnabled(const SamplingOptions &o) {
    return o.xtc_probability > 0.0f;
}

static bool ExtraSamplersEnabled(const SamplingOptions &o) {
    return o.typical_p < 1.0f || DryEnabled(o) || XtcEnabled(o) ||
        o.top_n_sigma > 0.0f;
}

static bool AdaptivePEnabled(const SamplingOptions &o) {
    return o.adaptive_p_target >= 0.0f;
}

static int ParseOptionFloat(Tcl_Interp *interp, const char *name, Tcl_Obj *value,
                            float *target, double minimum, double maximum) {
    double number;
    if (Tcl_GetDoubleFromObj(interp, value, &number) != TCL_OK) return TCL_ERROR;
    if (!std::isfinite(number) || number < minimum || number > maximum) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf(
            "option \"%s\" must be between %.6g and %.6g", name, minimum, maximum));
        return TCL_ERROR;
    }
    *target = (float)number;
    return TCL_OK;
}

static int ParseOptionInt(Tcl_Interp *interp, const char *name, Tcl_Obj *value,
                          int32_t *target, int minimum, int maximum) {
    int number;
    if (Tcl_GetIntFromObj(interp, value, &number) != TCL_OK) return TCL_ERROR;
    if (number < minimum || number > maximum) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf(
            "option \"%s\" must be between %d and %d", name, minimum, maximum));
        return TCL_ERROR;
    }
    *target = (int32_t)number;
    return TCL_OK;
}

static int ParseLogitBias(Tcl_Interp *interp, Tcl_Obj *dict, int n_vocab,
                          std::vector<llama_logit_bias> *biases) {
    int count;
    Tcl_Obj **elements;
    std::vector<llama_logit_bias> parsed;
    if (Tcl_ListObjGetElements(interp, dict, &count, &elements) != TCL_OK) return TCL_ERROR;
    if (count % 2 != 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "logit_bias must be a dictionary of token IDs and values", -1));
        return TCL_ERROR;
    }
    if (count / 2 > 4096 || count / 2 > n_vocab) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("logit_bias has too many entries", -1));
        return TCL_ERROR;
    }
    for (int i = 0; i < count; i += 2) {
        int token;
        if (Tcl_GetIntFromObj(interp, elements[i], &token) != TCL_OK) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                "logit_bias token ID \"%s\" must be an integer", Tcl_GetString(elements[i])));
            return TCL_ERROR;
        }
        if (token < 0 || token >= n_vocab) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                "logit_bias token ID must be between 0 and %d", n_vocab - 1));
            return TCL_ERROR;
        }
        for (size_t j = 0; j < parsed.size(); ++j) {
            if (parsed[j].token == token) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                    "duplicate logit_bias token ID %d", token));
                return TCL_ERROR;
            }
        }
        float bias;
        if (strcmp(Tcl_GetString(elements[i + 1]), "suppress") == 0) {
            bias = -std::numeric_limits<float>::infinity();
        } else {
            double value;
            if (Tcl_GetDoubleFromObj(interp, elements[i + 1], &value) != TCL_OK) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                    "logit_bias for token %d must be a finite number or suppress", token));
                return TCL_ERROR;
            }
            if (!std::isfinite(value) || value < -100.0 || value > 100.0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
                    "finite logit_bias values must be between -100 and 100", -1));
                return TCL_ERROR;
            }
            bias = (float)value;
        }
        parsed.push_back({token, bias});
    }
    *biases = parsed;
    return TCL_OK;
}

static int ParseSamplingDict(Tcl_Interp *interp, Tcl_Obj *dict,
                             int n_vocab, SamplingOptions *options) {
    int count;
    Tcl_Obj **elements;
    std::vector<std::string> seen;
    if (Tcl_ListObjGetElements(interp, dict, &count, &elements) != TCL_OK) return TCL_ERROR;
    if (count % 2 != 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("-options value must be a key-value dictionary", -1));
        return TCL_ERROR;
    }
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
            if ((int)strlen(text) != length) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("grammar must not contain NUL", -1));
                return TCL_ERROR;
            }
            if (strcmp(name, "grammar") == 0) options->grammar.assign(text, length);
            else options->json_schema.assign(text, length);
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
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
                    "dry_sequence_breakers accepts at most 64 entries", -1));
                return TCL_ERROR;
            }
            for (int j = 0; j < breaker_count; ++j) {
                int length;
                const char *text = Tcl_GetStringFromObj(breaker_objects[j], &length);
                if (length == 0 || (int)strlen(text) != length || length > 40) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj(
                        "each dry_sequence_breaker must contain 1 to 40 bytes and no NUL", -1));
                    return TCL_ERROR;
                }
                std::string breaker(text, (size_t)length);
                for (size_t k = 0; k < breakers.size(); ++k) {
                    if (breakers[k] == breaker) {
                        Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                            "duplicate dry_sequence_breaker at index %d", j));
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
            code = ParseOptionFloat(interp, name, value, &options->temperature_delta, 0.0, std::numeric_limits<float>::max());
        else if (strcmp(name, "temperature_exponent") == 0)
            code = ParseOptionFloat(interp, name, value, &options->temperature_exponent, 0.000001, std::numeric_limits<float>::max());
        else if (strcmp(name, "top_n_sigma") == 0)
            code = ParseOptionFloat(interp, name, value, &options->top_n_sigma, 0.0, std::numeric_limits<float>::max());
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
        if (code != TCL_OK) return TCL_ERROR;
    }
    if (!options->grammar.empty() && !options->json_schema.empty()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("grammar and json_schema are mutually exclusive", -1));
        return TCL_ERROR;
    }
    if (options->dry_multiplier > 0.0f && options->dry_penalty_last_n == 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "dry_multiplier requires dry_penalty_last_n greater than zero", -1));
        return TCL_ERROR;
    }
    if (options->mirostat != 0 && ExtraSamplersEnabled(*options)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "typical_p, DRY, XTC and top_n_sigma cannot be combined with Mirostat; disable them or set mirostat 0", -1));
        return TCL_ERROR;
    }
    if (options->mirostat != 0 && (options->temperature_delta > 0.0f || AdaptivePEnabled(*options))) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "dynamic temperature and adaptive_p cannot be combined with Mirostat", -1));
        return TCL_ERROR;
    }
    if (options->temperature_delta > 0.0f && options->temp <= 0.0f) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "temperature_delta requires temperature greater than zero", -1));
        return TCL_ERROR;
    }
    if (options->temperature_delta > 0.0f &&
        (double)options->temp + (double)options->temperature_delta >
            (double)std::numeric_limits<float>::max()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "temperature plus temperature_delta must fit in finite float32", -1));
        return TCL_ERROR;
    }
    if (options->adaptive_p_target < 0.0f && options->adaptive_p_target != -1.0f) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "adaptive_p_target must be -1 (disabled) or between 0 and 1", -1));
        return TCL_ERROR;
    }
    if (AdaptivePEnabled(*options) && options->temp <= 0.0f) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "adaptive_p requires temperature greater than zero", -1));
        return TCL_ERROR;
    }
    if (options->n_predict == 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "option \"num_predict\" must be -1 or a positive integer", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

static int AddSampler(struct llama_sampler *chain, struct llama_sampler *sampler) {
    if (!sampler) return 0;
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> pending(
        sampler, llama_sampler_free);
    llama_sampler_chain_add(chain, sampler);
    pending.release();
    return 1;
}

static struct llama_sampler *CreateSampler(const LlamaState *state,
                                            const SamplingOptions &o) {
    std::string effective_grammar = o.json_schema.empty() ? o.grammar : ConvertJsonSchema(o.json_schema);
    struct llama_sampler_chain_params params = llama_sampler_chain_default_params();
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(params), llama_sampler_free);
    if (!sampler) return NULL;
    if (!effective_grammar.empty() && !AddSampler(sampler.get(),
            llama_sampler_init_grammar(state->vocab, effective_grammar.c_str(), "root"))) {
        return NULL;
    }
    if (!o.logit_bias.empty() && !AddSampler(sampler.get(),
            llama_sampler_init_logit_bias(llama_vocab_n_tokens(state->vocab),
                (int32_t)o.logit_bias.size(), o.logit_bias.data()))) {
        return NULL;
    }
    if (!AddSampler(sampler.get(), llama_sampler_init_penalties(
            llama_vocab_n_tokens(state->vocab), o.repeat_last_n, o.repeat_penalty,
            o.frequency_penalty, o.presence_penalty))) {
        return NULL;
    }
    if (DryEnabled(o)) {
        std::vector<const char *> breakers;
        breakers.reserve(o.dry_sequence_breakers.size());
        for (size_t i = 0; i < o.dry_sequence_breakers.size(); ++i) {
            breakers.push_back(o.dry_sequence_breakers[i].c_str());
        }
        const char **breaker_data = breakers.empty() ? NULL : breakers.data();
        if (!AddSampler(sampler.get(), llama_sampler_init_dry(state->vocab,
                o.dry_multiplier, o.dry_base, o.dry_allowed_length,
                o.dry_penalty_last_n, breaker_data, breakers.size()))) {
            return NULL;
        }
    }
    if (o.mirostat == 0) {
        if ((o.top_n_sigma > 0.0f && !AddSampler(sampler.get(),
                llama_sampler_init_top_n_sigma(o.top_n_sigma))) ||
            !AddSampler(sampler.get(), llama_sampler_init_top_k(o.top_k)) ||
            (o.typical_p < 1.0f && !AddSampler(sampler.get(),
                llama_sampler_init_typical(o.typical_p, 1))) ||
            !AddSampler(sampler.get(), llama_sampler_init_top_p(o.top_p, 1)) ||
            !AddSampler(sampler.get(), llama_sampler_init_min_p(o.min_p, 1)) ||
            (XtcEnabled(o) && !AddSampler(sampler.get(), llama_sampler_init_xtc(
                o.xtc_probability, o.xtc_threshold, 1, o.seed))) ||
            !AddSampler(sampler.get(), o.temperature_delta > 0.0f ?
                llama_sampler_init_temp_ext(o.temp, o.temperature_delta, o.temperature_exponent) :
                llama_sampler_init_temp(o.temp)) ||
            !AddSampler(sampler.get(), AdaptivePEnabled(o) ?
                llama_sampler_init_adaptive_p(o.adaptive_p_target, o.adaptive_p_decay,
                    (uint32_t)o.seed) :
                (o.temp == 0.0f ? llama_sampler_init_greedy() : llama_sampler_init_dist(o.seed)))) {
            return NULL;
        }
    } else if (o.mirostat == 1) {
        if (!AddSampler(sampler.get(), llama_sampler_init_temp(o.temp))) {
            return NULL;
        }
        if (!AddSampler(sampler.get(), llama_sampler_init_mirostat(
                llama_vocab_n_tokens(state->vocab), o.seed, o.mirostat_tau, o.mirostat_eta, 100))) {
            return NULL;
        }
    } else if (o.mirostat == 2) {
        if (!AddSampler(sampler.get(), llama_sampler_init_temp(o.temp))) {
            return NULL;
        }
        if (!AddSampler(sampler.get(), llama_sampler_init_mirostat_v2(
                o.seed, o.mirostat_tau, o.mirostat_eta))) {
            return NULL;
        }
    }
    return sampler.release();
}

struct ParsedCallOptions {
    GenerationControl control;
    SamplingOptions sampling;
    const char *callback;
    const char *system;
    int reset;
    int has_sampling;
    std::vector<llama_token> stop_ids;
};

/* Parse all command switches before applying settings or touching model state. */
static int ParseCallOptions(Tcl_Interp *interp, int objc, Tcl_Obj *const objv[],
                            LlamaState *state, int chat, ParsedCallOptions *parsed) {
    parsed->sampling = SamplingOptionsFromState(state);
    parsed->callback = NULL;
    parsed->system = NULL;
    parsed->reset = 0;
    parsed->has_sampling = 0;
    std::vector<std::string> seen;
    int saw_max_tokens = 0;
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
            if (ParseGenerationControl(interp, name, objv[i+1], &parsed->control) != TCL_OK) return TCL_ERROR;
        } else if (strcmp(name, "-callback") == 0) {
            parsed->callback = Tcl_GetString(objv[i + 1]);
            if (!parsed->callback[0]) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("option \"-callback\" must not be empty", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(name, "-options") == 0) {
            if (ParseSamplingDict(interp, objv[i + 1],
                    llama_vocab_n_tokens(state->vocab), &parsed->sampling) != TCL_OK) {
                return TCL_ERROR;
            }
            parsed->has_sampling = 1;
        } else if (strcmp(name, "-reset") == 0 && !chat) {
            if (Tcl_GetBooleanFromObj(interp, objv[i + 1], &parsed->reset) != TCL_OK) {
                return TCL_ERROR;
            }
        } else if (strcmp(name, "-system") == 0 && !chat) {
            parsed->system = Tcl_GetString(objv[i + 1]);
        } else if (strcmp(name, "-max_tokens") == 0) {
            int32_t max_tokens = parsed->sampling.n_predict;
            if (ParseOptionInt(interp, name, objv[i + 1], &max_tokens, -1, INT32_MAX) != TCL_OK) {
                return TCL_ERROR;
            }
            if (max_tokens == 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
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
                if (Tcl_GetIntFromObj(interp, elements[j], &id) != TCL_OK) return TCL_ERROR;
                if (id < 0 || id >= vocab_size) {
                    Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                        "stop token ID must be between 0 and %d", vocab_size - 1));
                    return TCL_ERROR;
                }
                parsed->stop_ids.push_back((llama_token)id);
            }
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown option \"%s\"", name));
            return TCL_ERROR;
        }
    }
    if (saw_max_tokens) {
        for (int i = 3; i < objc; i += 2) {
            if (strcmp(Tcl_GetString(objv[i]), "-options") == 0) {
                Tcl_Obj *value = NULL;
                Tcl_Obj *key = Tcl_NewStringObj("num_predict", -1);
                Tcl_IncrRefCount(key);
                int code = Tcl_DictObjGet(interp, objv[i + 1], key, &value);
                Tcl_DecrRefCount(key);
                if (code != TCL_OK) return TCL_ERROR;
                if (value) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj(
                        "-max_tokens and -options num_predict cannot be used together", -1));
                    return TCL_ERROR;
                }
            }
        }
    }
    return TCL_OK;
}

static int CommitCallSampling(Tcl_Interp *interp, LlamaState *state,
                              const ParsedCallOptions &parsed) {
    if (!parsed.has_sampling) return TCL_OK;
    const SamplingOptions &o = parsed.sampling;
    const bool same_temperature = state->temperature_delta == o.temperature_delta &&
        (o.temperature_delta == 0.0f ||
         state->temperature_exponent == o.temperature_exponent);
    const bool same_adaptive_p = state->adaptive_p_target == o.adaptive_p_target &&
        (!AdaptivePEnabled(o) || state->adaptive_p_decay == o.adaptive_p_decay);
    if (state->temp == o.temp && state->top_k == o.top_k && state->top_p == o.top_p &&
        state->min_p == o.min_p && state->repeat_penalty == o.repeat_penalty &&
        state->repeat_last_n == o.repeat_last_n && state->frequency_penalty == o.frequency_penalty &&
        state->presence_penalty == o.presence_penalty && state->mirostat == o.mirostat &&
        state->mirostat_tau == o.mirostat_tau && state->mirostat_eta == o.mirostat_eta &&
        same_temperature &&
        state->top_n_sigma == o.top_n_sigma &&
        same_adaptive_p &&
        state->seed == o.seed && *state->grammar == o.grammar && *state->json_schema == o.json_schema &&
        SameLogitBias(*state->logit_bias, o.logit_bias) &&
        state->typical_p == o.typical_p && state->dry_multiplier == o.dry_multiplier &&
        state->dry_base == o.dry_base && state->dry_allowed_length == o.dry_allowed_length &&
        state->dry_penalty_last_n == o.dry_penalty_last_n &&
        state->xtc_probability == o.xtc_probability && state->xtc_threshold == o.xtc_threshold &&
        SameStrings(*state->dry_sequence_breakers, o.dry_sequence_breakers)) {
        state->n_predict = o.n_predict;
        /* Inactive sampler parameters are persistent options, not sampler state. */
        state->temperature_exponent = o.temperature_exponent;
        state->adaptive_p_decay = o.adaptive_p_decay;
        return TCL_OK;
    }
    struct llama_sampler *sampler;
    try { sampler = CreateSampler(state, parsed.sampling); }
    catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
        return TCL_ERROR;
    }
    if (!sampler) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create sampler or invalid grammar", -1));
        return TCL_ERROR;
    }
    struct llama_sampler *previous = state->sampler;
    state->sampler = sampler;
    StoreSamplingOptions(state, parsed.sampling);
    if (previous) llama_sampler_free(previous);
    return TCL_OK;
}

static void fill_batch(struct llama_batch & batch, llama_token id, int pos, bool logits) {
    batch.token[batch.n_tokens] = id;
    batch.pos[batch.n_tokens]   = pos;
    batch.n_seq_id[batch.n_tokens] = 1;
    batch.seq_id[batch.n_tokens][0] = 0;
    batch.logits[batch.n_tokens] = logits;
    batch.n_tokens++;
}

/* Discard inference history while retaining the handle's configured options. */
static void ResetInferenceState(LlamaState *state) {
    llama_memory_clear(llama_get_memory(state->ctx), true);
    llama_sampler_reset(state->sampler);
    state->n_past = 0;
    state->sequence_fork_pending = false;
    state->native_state_only = 0;
    if (state->sequence_positions) {
        for (int &position : *state->sequence_positions) if (position >= 0) position = 0;
    }
    if (state->sequence_sampling) {
        for (SequenceSampling *s : *state->sequence_sampling) if (s) {
            if (s->sampler) llama_sampler_reset(s->sampler);
            s->logits.clear(); s->started = s->finished = false;
        }
    }
}

static int RequireSingleSequence(Tcl_Interp *interp, LlamaState *state) {
    if (state->sequence_positions) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Operation unavailable in multi-sequence prefill mode", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

/* Keep native restores blocked unless the binding can reconcile positions. */
static int RequireSynchronizedBindingState(Tcl_Interp *interp,
                                           const LlamaState *state) {
    if (!state->native_state_only) return TCL_OK;
    Tcl_SetObjResult(interp, Tcl_NewStringObj(
        "Native state cannot be continued safely by this handle; use llama::clear_cache or restore a tclllama snapshot", -1));
    return TCL_ERROR;
}

/* Return the next contiguous position for conventional decoder memories only. */
static bool NativeContinuationPosition(LlamaState *state,
                                      llama_context *context,
                                      llama_seq_id sequence_id,
                                      int *position) {
    if (!state || !context || !position || llama_model_is_recurrent(state->model) ||
        llama_model_is_hybrid(state->model) || llama_model_n_swa(state->model) != 0) {
        return false;
    }
    char architecture[64];
    const int length = llama_model_meta_val_str(state->model, "general.architecture",
                                                architecture, sizeof(architecture));
    if (length <= 0 || length >= (int)sizeof(architecture) ||
        (strcmp(architecture, "llama") != 0 && strcmp(architecture, "qwen3") != 0)) {
        return false;
    }
    llama_memory_t memory = llama_get_memory(context);
    if (!memory) return false;
    const llama_pos minimum = llama_memory_seq_pos_min(memory, sequence_id);
    const llama_pos maximum = llama_memory_seq_pos_max(memory, sequence_id);
    if (minimum == -1 && maximum == -1) {
        *position = 0;
        return true;
    }
    if (minimum != 0 || maximum < 0 || maximum == std::numeric_limits<llama_pos>::max()) {
        return false;
    }
    const llama_pos next = maximum + 1;
    if ((uint64_t)next > (uint64_t)llama_n_ctx_seq(context) ||
        next > std::numeric_limits<int>::max()) {
        return false;
    }
    *position = (int)next;
    return true;
}

/* Prepare a fresh sampler from persistent options; native state has no sampler history. */
static llama_sampler *CreateContinuationSampler(LlamaState *state,
                                                const SamplingOptions &options) {
    return CreateSampler(state, options);
}

/* Reconcile one full sequence restore without claiming sampler-history recovery. */
static int PrepareSequenceContinuation(LlamaState *state,
                                       llama_context *context,
                                       int sequence_id,
                                       llama_state_seq_flags flags,
                                       size_t token_count,
                                       bool check_token_count,
                                       int *position,
                                       llama_sampler **handle_sampler,
                                       std::unique_ptr<SequenceSampling> *sequence_sampler) {
    if (!state || !context || !position || !handle_sampler || !sequence_sampler ||
        flags != LLAMA_STATE_SEQ_FLAGS_NONE || state->native_state_only ||
        !NativeContinuationPosition(state, context, (llama_seq_id)sequence_id, position)) {
        return 0;
    }
    if (check_token_count && token_count != (size_t)*position) return 0;

    if (!state->sequence_positions) {
        if (sequence_id != 0 || llama_n_seq_max(context) != 1) return 0;
        try {
            *handle_sampler = CreateContinuationSampler(state, SamplingOptionsFromState(state));
        } catch (...) {
            return -1;
        }
        return *handle_sampler != NULL ? 1 : -1;
    }

    if (!state->sequence_sampling) return 1;
    SequenceSampling *current = (*state->sequence_sampling)[sequence_id];
    const SamplingOptions options = current ? current->options : SamplingOptionsFromState(state);
    try {
        sequence_sampler->reset(new SequenceSampling(options));
        sequence_sampler->get()->sampler = CreateContinuationSampler(state, options);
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

/* Commit a sequence restore and reset only binding metadata for its destination. */
static void ReplaceContextWithNativeSequenceState(
        LlamaState *state, llama_context *replacement, bool synchronized,
        int sequence_id, int next_position, llama_sampler *fresh_handle_sampler,
        std::unique_ptr<SequenceSampling> *fresh_sequence_sampler) {
    llama_context *old_context = state->ctx;
    state->ctx = replacement;
    state->native_state_only = !synchronized;
    state->sequence_fork_pending = false;
    state->t_eval_ms = state->t_gen_ms = 0.0;
    state->n_eval = state->n_gen = 0;
    if (synchronized) {
        if (!state->sequence_positions) {
            llama_sampler *old_sampler = state->sampler;
            state->sampler = fresh_handle_sampler;
            state->n_past = next_position;
            if (old_sampler) llama_sampler_free(old_sampler);
        } else {
            (*state->sequence_positions)[sequence_id] = next_position;
            if (sequence_id == 0) state->n_past = next_position;
            if (state->sequence_sampling) {
                SequenceSampling *old_sampling = (*state->sequence_sampling)[sequence_id];
                (*state->sequence_sampling)[sequence_id] = fresh_sequence_sampler->release();
                delete old_sampling;
            }
        }
    }
    llama_free(old_context);
}

/* Decode contiguous tokens in sequence 0; caller validates capacity and owns recovery. */
static int DecodePromptBatch(LlamaState *state, const llama_token *tokens, int count, int past) {
    struct llama_batch batch = llama_batch_init(count, 0, 1);
    for (int i = 0; i < count; ++i) {
        fill_batch(batch, tokens[i], past + i, i == count - 1);
    }
    int result = llama_decode(state->ctx, batch);
    if(result==0) state->sequence_fork_pending=false;
    llama_batch_free(batch);
    return result;
}

/* Append explicit token IDs as prompt input to the only supported sequence. */
static int Llama_Prefill_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) { Tcl_WrongNumArgs(interp, 1, objv, "handle tokenIds"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK) return TCL_ERROR;
    if (RequireSingleSequence(interp, state) != TCL_OK) return TCL_ERROR;
    int count = 0;
    Tcl_Obj **items = NULL;
    if (Tcl_ListObjGetElements(interp, objv[2], &count, &items) != TCL_OK) return TCL_ERROR;
    if (count <= 0 || (uint32_t)count > llama_n_batch(state->ctx)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("token list must contain between 1 and n_batch tokens", -1)); return TCL_ERROR;
    }
    if (count >= state->n_ctx - state->n_past) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("token list exceeds remaining context capacity", -1)); return TCL_ERROR;
    }
    std::vector<llama_token> tokens;
    tokens.reserve(count);
    for (int i = 0; i < count; ++i) {
        int id;
        if (Tcl_GetIntFromObj(interp, items[i], &id) != TCL_OK) return TCL_ERROR;
        if (id < 0 || id >= llama_vocab_n_tokens(state->vocab)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token ID", -1)); return TCL_ERROR;
        }
        tokens.push_back(id);
    }
    LlamaOperation operation(state);
    if (DecodePromptBatch(state, tokens.data(), count, state->n_past) != 0) {
        ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed; inference state reset", -1)); return TCL_ERROR;
    }
    state->n_past += count;
    Tcl_SetObjResult(interp, Tcl_NewIntObj(state->n_past));
    return TCL_OK;
}

/* Deliver exactly the same ordered bytes to the result and the callback. */
static int DeliverText(Tcl_Interp *interp, LlamaState *state, const char *callback,
                       Tcl_DString *response, const std::string &text) {
    if (text.empty()) return TCL_OK;
    Tcl_DStringAppend(response, text.data(), (int)text.size());
    if (callback && InvokeCallback(interp, state, callback, text.data(), (int)text.size()) != TCL_OK) {
        ResetInferenceState(state);
        return GenerationError(interp, "callback_error");
    }
    return TCL_OK;
}

/* Restricted sampling validates each intermediate candidate set before the
 * native selector accepts a token. This also protects logit-bias suppression. */
static int SampleFromLogits(Tcl_Interp *interp, llama_sampler *sampler, int n,
                            const float *logits, llama_token *out) {
    if (!logits || n <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Sampling logits unavailable", -1));
        return TCL_ERROR;
    }
    try {
        std::vector<llama_token_data> data;
        data.reserve(n);
        for (int i = 0; i < n; ++i) data.push_back({i, logits[i], 0.0f});
        llama_token_data_array candidates = {data.data(), data.size(), -1, false};
        int count = llama_sampler_chain_n(sampler);
        for (int i = 0; i < count; ++i) {
            // Keep a stray NaN or positive infinity out of native selectors.
            for (size_t j = 0; j < candidates.size; ++j) {
                if (std::isnan(candidates.data[j].logit) ||
                    candidates.data[j].logit == std::numeric_limits<float>::infinity()) {
                    candidates.data[j].logit = -std::numeric_limits<float>::infinity();
                    candidates.sorted = false;
                }
            }
            llama_sampler_apply(llama_sampler_chain_get(sampler, i), &candidates);
            if (!HasSelectableCandidate(candidates)) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Sampling has no selectable candidates", -1));
                return TCL_ERROR;
            }
        }
        if (!HasValidSelection(candidates)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Sampling selected an invalid candidate", -1));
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

static int SampleWithValidatedChain(Tcl_Interp *interp, LlamaState *state, llama_token *out) {
    return SampleFromLogits(interp, state->sampler, llama_vocab_n_tokens(state->vocab),
                            llama_get_logits_ith(state->ctx, -1), out);
}

/* --------------------- CORE GENERATION LOOP (Universal + Buffer) -------------------- */
static int run_inference(Tcl_Interp *interp, LlamaState *state, const char *cb_name, 
                        std::vector<llama_token> & stop_ids, const GenerationControl &control) {
    Tcl_DString resp;
    Tcl_DStringInit(&resp);
    
    const bool restricted_sampling = !state->grammar->empty() ||
        !state->json_schema->empty() || !state->logit_bias->empty() ||
        ExtraSamplersEnabled(SamplingOptionsFromState(state));
    TextBuffer text_buffer(state->grammar->empty() && state->json_schema->empty());
    
    auto t_start_gen = std::chrono::high_resolution_clock::now();
    
    int max_tokens = (state->n_predict > 0) ? state->n_predict : 4096;
    int p_cnt = 0;
    const char *reason = "token_limit";
    
    while (p_cnt < max_tokens) {
        if (state->n_past >= state->n_ctx) { reason = "context_limit"; break; }
        bool cancelled;
        if (PollGenerationControl(interp, state, control, p_cnt, &cancelled) != TCL_OK) {
            ResetInferenceState(state); Tcl_DStringFree(&resp); return TCL_ERROR;
        }
        if (cancelled) { reason = "cancelled"; break; }
        
        llama_token id;
        if (!restricted_sampling) id = llama_sampler_sample(state->sampler, state->ctx, -1);
        else if (SampleWithValidatedChain(interp, state, &id) != TCL_OK) {
            ResetInferenceState(state);
            Tcl_DStringFree(&resp);
            return GenerationError(interp, "sampling_error");
        }
        
        // DEBUG: Si verbose está activado, mostrar info del token
        if (state->verbose) {
            enum llama_token_attr attr = llama_vocab_get_attr(state->vocab, id);
            char debug_piece[64];
            int debug_n = llama_token_to_piece(state->vocab, id, debug_piece, 63, 0, false);
            if (debug_n > 0) debug_piece[debug_n] = 0;
            else debug_piece[0] = 0;
            
            fprintf(stderr, "[tclllama DEBUG] token=%d, attr=%d, piece='%s', is_eog=%d, is_control=%d\n",
                    id, attr, debug_piece, 
                    llama_vocab_is_eog(state->vocab, id),
                    (attr & LLAMA_TOKEN_ATTR_CONTROL) ? 1 : 0);
        }
        
        // --- ESCUDO NIVEL 1: TOKENS OFICIALES DE CONTROL ---
        
        // 1a. EOG nativo (funciona para la mayoría)
        if (llama_vocab_is_eog(state->vocab, id)) { reason = "eog"; break; }
        
        // 1b. Token marcado como CONTROL (Llama3, Mistral, Qwen bien configurados)
        if (llama_vocab_get_attr(state->vocab, id) & LLAMA_TOKEN_ATTR_CONTROL) { reason = "control_token"; break; }
        
        // --- ESCUDO NIVEL 2: STOP IDS MANUALES ---
        bool s_stop = false;
        for (auto s : stop_ids) {
            if (id == s) {
                s_stop = true;
                break;
            }
        }
        if (s_stop) { reason = "stop_id"; break; }
        
        char small_piece[512];
        int n = llama_token_to_piece(state->vocab, id, small_piece, sizeof(small_piece), 0, false);
        std::vector<char> large_piece;
        const char *piece = small_piece;
        if (n < 0) {
            large_piece.resize((size_t)-n);
            n = llama_token_to_piece(state->vocab, id, large_piece.data(), large_piece.size(), 0, false);
            piece = large_piece.data();
        }
        if (n < 0) {
            ResetInferenceState(state);
            Tcl_DStringFree(&resp);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Token conversion failed", -1));
            return GenerationError(interp, "conversion_error");
        }
        if (n > 0 && DeliverText(interp, state, cb_name, &resp,
                                 text_buffer.push(piece, (size_t)n)) != TCL_OK) {
            Tcl_DStringFree(&resp);
            return TCL_ERROR;
        }
        if (text_buffer.stopped()) { reason = "text_marker"; break; }

        struct llama_batch b = llama_batch_init(1, 0, 1);
        fill_batch(b, id, state->n_past, true);
        
        if (llama_decode(state->ctx, b) != 0) {
            llama_batch_free(b);
            Tcl_DStringFree(&resp);
            ResetInferenceState(state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed during generation", -1));
            return GenerationError(interp, "decode_error");
        }
        llama_batch_free(b);
        state->n_past++;
        p_cnt++;
    }
    
    if (DeliverText(interp, state, cb_name, &resp, text_buffer.finish()) != TCL_OK) {
        Tcl_DStringFree(&resp);
        return TCL_ERROR;
    }

    auto t_end_gen = std::chrono::high_resolution_clock::now();
    state->t_gen_ms = std::chrono::duration<double, std::milli>(t_end_gen - t_start_gen).count();
    state->n_gen = p_cnt;
    
    SetGenerationResult(interp, Tcl_NewStringObj(Tcl_DStringValue(&resp), Tcl_DStringLength(&resp)), control, reason, p_cnt);
    Tcl_DStringFree(&resp);
    return TCL_OK;
}

/* ----------------- LLAMA::GENERATE (Stateful) ----------------- */
static int Llama_Generate_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc < 3) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::generate handle prompt ?-callback proc? ?-control commandPrefix? ?-details bool? ?-options dict? ?-reset bool? ?-stop_ids list? ?-system string? ?-max_tokens int?", -1));
        return TCL_ERROR;
    }
    
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK) return TCL_ERROR;
    if (RequireSingleSequence(interp, state) != TCL_OK) return TCL_ERROR;
    LlamaOperation operation(state);

    const char *prompt = Tcl_GetString(objv[2]);
    ParsedCallOptions parsed;
    if (ParseCallOptions(interp, objc, objv, state, 0, &parsed) != TCL_OK) return TCL_ERROR;
    const int past = parsed.reset ? 0 : state->n_past;
    
    // Construir prompt con system message si existe
    std::string full_prompt;
    if (parsed.system && parsed.system[0] && past == 0) {
        full_prompt = std::string(parsed.system) + "\n\n" + std::string(prompt);
    } else {
        full_prompt = std::string(prompt);
    }
    
    std::vector<llama_token> tokens(full_prompt.length() + 256);
    int n_tok = llama_tokenize(state->vocab, full_prompt.c_str(), full_prompt.length(), 
                                tokens.data(), tokens.size(), (past == 0), false);
    
    if (n_tok < 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Tokenization failed", -1));
        return TCL_ERROR;
    }

    if(state->sequence_fork_pending && !parsed.reset && n_tok==0){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("new prompt tokens required after native memory editing",-1));return TCL_ERROR;
    }
    // Verificar overflow de contexto
    if (past + n_tok >= state->n_ctx) {
        char msg[256];
        snprintf(msg, sizeof(msg), "Context overflow: n_past=%d + n_tok=%d >= n_ctx=%d", 
                 past, n_tok, state->n_ctx);
        Tcl_SetObjResult(interp, Tcl_NewStringObj(msg, -1));
        return TCL_ERROR;
    }

    if (CommitCallSampling(interp, state, parsed) != TCL_OK) return TCL_ERROR;
    if (parsed.reset) {
        ResetInferenceState(state);
    }

    // Telemetría: medir tiempo de ingestión del prompt
    auto t_start_eval = std::chrono::high_resolution_clock::now();
    
    if (DecodePromptBatch(state, tokens.data(), n_tok, past) != 0) {
        ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed", -1));
        return TCL_ERROR;
    }
    state->n_past = past + n_tok;
    
    auto t_end_eval = std::chrono::high_resolution_clock::now();
    state->t_eval_ms = std::chrono::duration<double, std::milli>(t_end_eval - t_start_eval).count();
    state->n_eval = n_tok;

    return run_inference(interp, state, parsed.callback, parsed.stop_ids, parsed.control);
}

/* ----------------- LLAMA::CHAT (Stateless) ----------------- */
static int Llama_Chat(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc < 3) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::chat handle messages ?-callback proc? ?-control commandPrefix? ?-details bool? ?-options dict? ?-stop_ids list? ?-max_tokens int?", -1));
        return TCL_ERROR;
    }
    
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK) return TCL_ERROR;
    if (RequireSingleSequence(interp, state) != TCL_OK) return TCL_ERROR;
    LlamaOperation operation(state);

    int n_msgs;
    Tcl_Obj **msgs_elems;
    if (Tcl_ListObjGetElements(interp, objv[2], &n_msgs, &msgs_elems) != TCL_OK) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid messages list", -1));
        return TCL_ERROR;
    }
    if (n_msgs == 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("messages must contain at least one message", -1));
        return TCL_ERROR;
    }

    ParsedCallOptions parsed;
    if (ParseCallOptions(interp, objc, objv, state, 1, &parsed) != TCL_OK) return TCL_ERROR;
    
    std::vector<llama_chat_message> cmsgs;
    std::vector<char*> allocated_strings;
    
    for (int i = 0; i < n_msgs; i++) {
        Tcl_Obj *v_role, *v_content;
        Tcl_Obj *role_key = Tcl_NewStringObj("role", -1);
        Tcl_Obj *content_key = Tcl_NewStringObj("content", -1);
        
        Tcl_IncrRefCount(role_key);
        Tcl_IncrRefCount(content_key);
        
        int role_code = Tcl_DictObjGet(interp, msgs_elems[i], role_key, &v_role);
        int content_code = Tcl_DictObjGet(interp, msgs_elems[i], content_key, &v_content);
        
        Tcl_DecrRefCount(role_key);
        Tcl_DecrRefCount(content_key);
        
        if (role_code != TCL_OK || content_code != TCL_OK || !v_role || !v_content ||
            Tcl_GetCharLength(v_role) == 0) {
            for (auto ptr : allocated_strings) free(ptr);
            Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                "message %d must be a dict with non-empty role and content fields", i));
            return TCL_ERROR;
        }
        if (v_role && v_content) {
            char* role_str = strdup(Tcl_GetString(v_role));
            char* content_str = strdup(Tcl_GetString(v_content));
            
            if (!role_str || !content_str) {
                // Cleanup on allocation failure
                for (auto ptr : allocated_strings) free(ptr);
                free(role_str);
                free(content_str);
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
                return TCL_ERROR;
            }
            
            allocated_strings.push_back(role_str);
            allocated_strings.push_back(content_str);
            cmsgs.push_back({role_str, content_str});
        }
    }

    // Obtener template del modelo con buffer dinámico
    char tmpl_buffer[256];
    int tmpl_ret = llama_model_meta_val_str(state->model, "tokenizer.chat_template", 
                                             tmpl_buffer, sizeof(tmpl_buffer));
    
    std::string tmpl;
    if (tmpl_ret > 0 && tmpl_ret < (int)sizeof(tmpl_buffer)) {
        tmpl = std::string(tmpl_buffer);
    } else if (tmpl_ret > (int)sizeof(tmpl_buffer)) {
        // Template es más grande, usar buffer dinámico
        std::vector<char> large_buffer(tmpl_ret + 1);
        llama_model_meta_val_str(state->model, "tokenizer.chat_template", 
                                  large_buffer.data(), large_buffer.size());
        tmpl = std::string(large_buffer.data());
    } else {
        // Sin template, usar fallback simple
        tmpl = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}";
    }

    int32_t fmt_len = llama_chat_apply_template(tmpl.c_str(), cmsgs.data(), cmsgs.size(), 
                                                  true, NULL, 0);
    
    if (fmt_len < 0) {
        for (auto ptr : allocated_strings) free(ptr);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Template application failed", -1));
        return TCL_ERROR;
    }
    
    std::vector<char> formatted(fmt_len + 1);
    llama_chat_apply_template(tmpl.c_str(), cmsgs.data(), cmsgs.size(), true, 
                               formatted.data(), fmt_len + 1);
    
    // Liberar strings asignados
    for (auto ptr : allocated_strings) free(ptr);

    std::vector<llama_token> tokens(fmt_len + 1024);
    int n_tok = llama_tokenize(state->vocab, formatted.data(), fmt_len,
                                tokens.data(), tokens.size(), true, true);
    
    if (n_tok < 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Tokenization failed", -1));
        return TCL_ERROR;
    }

    if (n_tok >= state->n_ctx) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Context overflow in chat", -1));
        return TCL_ERROR;
    }
    if (CommitCallSampling(interp, state, parsed) != TCL_OK) return TCL_ERROR;
    // Chat has always used an independent context; clear only after all input
    // parsing, template preparation and tokenization have succeeded.
    ResetInferenceState(state);

    // Telemetría: medir tiempo de ingestión
    auto t_start_eval = std::chrono::high_resolution_clock::now();
    
    struct llama_batch batch = llama_batch_init(n_tok, 0, 1);
    for (int i = 0; i < n_tok; i++) {
        fill_batch(batch, tokens[i], i, (i == n_tok - 1));
    }
    
    if (llama_decode(state->ctx, batch) != 0) {
        llama_batch_free(batch);
        ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed", -1));
        return TCL_ERROR;
    }
    llama_batch_free(batch);
    state->n_past = n_tok;
    
    auto t_end_eval = std::chrono::high_resolution_clock::now();
    state->t_eval_ms = std::chrono::duration<double, std::milli>(t_end_eval - t_start_eval).count();
    state->n_eval = n_tok;

    return run_inference(interp, state, parsed.callback, parsed.stop_ids, parsed.control);
}

/* ----------------- LLAMA::DETOKENIZE — legacy and native paths -----------
 * The two-argument command keeps the historical per-token rendering. The
 * explicit -native path returns the exact native byte sequence as a Tcl
 * ByteArray, because llama_detokenize returns bytes and does not promise that
 * every model vocabulary yields valid UTF-8.
 */
static int Llama_Detokenize_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv,
            "handle token_list ?-native? ?-remove_special boolean? ?-unparse_special boolean?");
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state) return TCL_ERROR;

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
            if (Tcl_GetBooleanFromObj(interp, objv[i + 1], &parsed_boolean) != TCL_OK) return TCL_ERROR;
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

    if (native) {
        const int32_t n_vocab = llama_vocab_n_tokens(state->vocab);
        std::vector<llama_token> tokens;
        std::vector<char> output;
        try {
            tokens.reserve(static_cast<size_t>(n_tokens));
            for (int i = 0; i < n_tokens; ++i) {
                int token_id;
                if (Tcl_GetIntFromObj(interp, token_elems[i], &token_id) != TCL_OK) return TCL_ERROR;
                if (token_id < 0 || token_id >= n_vocab) {
                    Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                        "token ID must be between 0 and %d", n_vocab - 1));
                    return TCL_ERROR;
                }
                tokens.push_back(static_cast<llama_token>(token_id));
            }

            // A modest initial buffer avoids a sizing pass for common cases.
            // llama_detokenize reports the exact required byte count if short.
            const int64_t estimate = std::max<int64_t>(32, static_cast<int64_t>(n_tokens) * 8);
            output.resize(static_cast<size_t>(std::min<int64_t>(estimate, 1024 * 1024)));
        } catch (const std::exception &) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Unable to allocate detokenization buffers", -1));
            return TCL_ERROR;
        }

        int32_t n_bytes = llama_detokenize(state->vocab, tokens.data(), n_tokens,
            output.data(), static_cast<int32_t>(output.size()), remove_special, unparse_special);
        if (n_bytes == INT32_MIN) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Native detokenization size overflow", -1));
            return TCL_ERROR;
        }
        if (n_bytes < 0) {
            const int32_t required = -n_bytes;
            try {
                output.resize(static_cast<size_t>(required));
            } catch (const std::exception &) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Unable to allocate native detokenization output", -1));
                return TCL_ERROR;
            }
            n_bytes = llama_detokenize(state->vocab, tokens.data(), n_tokens,
                output.data(), required, remove_special, unparse_special);
            if (n_bytes < 0 || n_bytes > required) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Native detokenization failed after buffer resize", -1));
                return TCL_ERROR;
            }
        }
        if (static_cast<size_t>(n_bytes) > output.size()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Native detokenization returned an invalid byte count", -1));
            return TCL_ERROR;
        }
        Tcl_SetObjResult(interp, Tcl_NewByteArrayObj(
            reinterpret_cast<const unsigned char *>(output.data()), n_bytes));
        return TCL_OK;
    }

    if (seen_remove || seen_unparse) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "-remove_special and -unparse_special require -native", -1));
        return TCL_ERROR;
    }

    Tcl_DString result;
    Tcl_DStringInit(&result);
    
    for (int i = 0; i < n_tokens; i++) {
        int token_id;
        if (Tcl_GetIntFromObj(interp, token_elems[i], &token_id) != TCL_OK) {
            Tcl_DStringFree(&result);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token ID", -1));
            return TCL_ERROR;
        }

        if (token_id < 0 || token_id >= llama_vocab_n_tokens(state->vocab)) {
            Tcl_DStringFree(&result);
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("token ID must be between 0 and %d",
                llama_vocab_n_tokens(state->vocab) - 1));
            return TCL_ERROR;
        }
        
        char piece[256];
        int n = llama_token_to_piece(state->vocab, token_id, piece, sizeof(piece) - 1, 0, false);
        if (n > 0) {
            piece[n] = 0;
            Tcl_DStringAppend(&result, piece, n);
        }
    }
    
    Tcl_SetObjResult(interp, Tcl_NewStringObj(Tcl_DStringValue(&result), -1));
    Tcl_DStringFree(&result);
    return TCL_OK;
}

static const char *VocabTypeName(enum llama_vocab_type type);

/* ----------------- LLAMA::VOCAB — Public vocabulary queries -----------------
 * Results are copied into Tcl values; no pointer outlives this call. Token text
 * is native vocabulary bytes, distinct from llama_token_to_piece display text.
 */
static int Llama_Vocab_Cmd(ClientData cd, Tcl_Interp *interp, int objc,
                           Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle info|token id|special|suppress");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state) return TCL_ERROR;
    const char *operation = Tcl_GetString(objv[2]);
    const llama_vocab *vocab = state->vocab;
    if (!strcmp(operation, "token")) {
        if (objc != 4) { Tcl_WrongNumArgs(interp, 3, objv, "tokenId"); return TCL_ERROR; }
        int id;
        if (Tcl_GetIntFromObj(interp, objv[3], &id) != TCL_OK) return TCL_ERROR;
        if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("token ID must be between 0 and %d", llama_vocab_n_tokens(vocab)-1));
            return TCL_ERROR;
        }
        const char *text = llama_vocab_get_text(vocab, (llama_token)id);
        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_DictObjPut(interp,result,Tcl_NewStringObj("id",-1),Tcl_NewIntObj(id));
        if (text) Tcl_DictObjPut(interp,result,Tcl_NewStringObj("text",-1),Tcl_NewStringObj(text,-1));
        Tcl_DictObjPut(interp,result,Tcl_NewStringObj("score",-1),Tcl_NewDoubleObj(llama_vocab_get_score(vocab,id)));
        Tcl_DictObjPut(interp,result,Tcl_NewStringObj("attr",-1),Tcl_NewIntObj((int)llama_vocab_get_attr(vocab,id)));
        Tcl_DictObjPut(interp,result,Tcl_NewStringObj("eog",-1),Tcl_NewBooleanObj(llama_vocab_is_eog(vocab,id)));
        Tcl_DictObjPut(interp,result,Tcl_NewStringObj("control",-1),Tcl_NewBooleanObj(llama_vocab_is_control(vocab,id)));
        Tcl_SetObjResult(interp,result); return TCL_OK;
    }
    if (!strcmp(operation,"info")) {
        if(objc!=3){Tcl_WrongNumArgs(interp,3,objv,"");return TCL_ERROR;}
        Tcl_Obj *result=Tcl_NewDictObj();
        Tcl_DictObjPut(interp,result,Tcl_NewStringObj("n_vocab",-1),Tcl_NewIntObj(llama_vocab_n_tokens(vocab)));
        Tcl_DictObjPut(interp,result,Tcl_NewStringObj("type",-1),Tcl_NewStringObj(VocabTypeName(llama_vocab_type(vocab)),-1));
        Tcl_SetObjResult(interp,result);return TCL_OK;
    }
    if (!strcmp(operation,"special")) {
        if(objc!=3){Tcl_WrongNumArgs(interp,3,objv,"");return TCL_ERROR;}
        struct Special { const char *name; llama_token (*get)(const llama_vocab *); };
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
        Tcl_SetObjResult(interp,result);return TCL_OK;
    }
    if (!strcmp(operation,"suppress")) {
        if(objc!=3){Tcl_WrongNumArgs(interp,3,objv,"");return TCL_ERROR;}
        int32_t count=0;const llama_token *ids=llama_vocab_get_suppress_tokens(vocab,&count);
        Tcl_Obj *result=Tcl_NewListObj(0,NULL);
        if(ids && count>0)for(int32_t i=0;i<count;++i)Tcl_ListObjAppendElement(interp,result,Tcl_NewIntObj(ids[i]));
        Tcl_SetObjResult(interp,result);return TCL_OK;
    }
    Tcl_SetObjResult(interp,Tcl_NewStringObj("expected info, token, special or suppress",-1));return TCL_ERROR;
}

/** @brief Return the Tcl package version, edition, and compilation timestamp.
 * @param[in] cd Unused command client data.
 * @param[in,out] interp Interpreter that receives the result or usage error.
 * @param[in] objc Number of arguments, including the command name.
 * @param[in] objv Tcl argument vector. The command accepts no additional arguments.
 * @retval TCL_OK The result is a dictionary with version, edition, and compiled.
 * @retval TCL_ERROR The argument count is incorrect.
 */
static int Llama_Version_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 1) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::version", -1));
        return TCL_ERROR;
    }
    
    Tcl_Obj *dict = Tcl_NewDictObj();
    
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("version", -1),
                   Tcl_NewStringObj(TCLLLAMA_PACKAGE_VERSION, -1));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("edition", -1),
                   Tcl_NewStringObj("Universal Edition", -1));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("compiled", -1),
                   Tcl_NewStringObj(__DATE__ " " __TIME__, -1));
    
    Tcl_SetObjResult(interp, dict);
    return TCL_OK;
}

/* Return general llama.cpp build/runtime information without loading a model.
 * The version is upstream's llama.cpp version, distinct from llama::version. */
static int Llama_EngineInfo_Cmd(ClientData cd, Tcl_Interp *interp,
                                int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }

    const char *version = llama_version();
    const char *system_info = llama_print_system_info();
    const size_t max_sequences = llama_max_parallel_sequences();
    const size_t max_buft_overrides = llama_max_tensor_buft_overrides();
    const size_t tcl_wide_max = (size_t)std::numeric_limits<Tcl_WideInt>::max();
    if (max_sequences > tcl_wide_max || max_buft_overrides > tcl_wide_max) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "native engine limits exceed Tcl wide-integer range", -1));
        return TCL_ERROR;
    }

    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("version", -1),
        Tcl_NewStringObj(version ? version : "", -1));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("system_info", -1),
        Tcl_NewStringObj(system_info ? system_info : "", -1));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("max_parallel_sequences", -1),
        Tcl_NewWideIntObj((Tcl_WideInt)max_sequences));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("max_tensor_buft_overrides", -1),
        Tcl_NewWideIntObj((Tcl_WideInt)max_buft_overrides));
    Tcl_SetObjResult(interp, result);
    return TCL_OK;
}

/* Copy llama.cpp's process-wide built-in template names into a Tcl list. */
static int Llama_ChatTemplates_Cmd(ClientData cd, Tcl_Interp *interp,
                                   int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }

    const int32_t count = llama_chat_builtin_templates(NULL, 0);
    if (count < 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "could not query native chat template count", -1));
        return TCL_ERROR;
    }
    try {
        std::vector<const char *> templates((size_t)count, NULL);
        const int32_t actual = count == 0 ? 0 :
            llama_chat_builtin_templates(templates.data(), templates.size());
        if (actual != count) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "native chat template count changed during query", -1));
            return TCL_ERROR;
        }

        Tcl_Obj *result = Tcl_NewListObj(0, NULL);
        for (int32_t i = 0; i < count; ++i) {
            if (!templates[(size_t)i]) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
                    "native chat template list contains a null name", -1));
                return TCL_ERROR;
            }
            Tcl_ListObjAppendElement(interp, result,
                Tcl_NewStringObj(templates[(size_t)i], -1));
        }
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
        return TCL_ERROR;
    }
}

/* Query the native default or a named chat template from a loaded model.
 * Returned pointers are borrowed, so the template is copied into Tcl at once. */
static int Llama_ModelTemplate_Cmd(ClientData cd, Tcl_Interp *interp,
                                   int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2 && objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "model_handle ?template_name?");
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner) return TCL_ERROR;

    const char *name = NULL;
    bool named = objc == 3;
    if (named) {
        int length = 0;
        name = Tcl_GetStringFromObj(objv[2], &length);
        if (length == 0) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "template name must not be empty", -1));
            return TCL_ERROR;
        }
        bool contains_nul = memchr(name, '\0', (size_t)length) != NULL;
        /* Tcl 8.6's modified UTF-8 encodes embedded U+0000 as C0 80. */
        for (int i = 0; !contains_nul && i + 1 < length; ++i) {
            contains_nul =
                (unsigned char)name[i] == 0xC0 &&
                (unsigned char)name[i + 1] == 0x80;
        }
        if (contains_nul) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "template name must not contain NUL bytes", -1));
            return TCL_ERROR;
        }
    }

    const char *value = llama_model_chat_template(owner->model, name);
    if (!value) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(named ?
            "named chat template is not available in model" :
            "model has no default chat template", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj(value, -1));
    return TCL_OK;
}

/* Add an optional scalar GGUF value without manufacturing a fallback value. */
static void PutModelMeta(Tcl_Interp *interp, Tcl_Obj *dict,
                         const struct llama_model *model,
                         const char *field, const char *metadata_key) {
    char small[256];
    int32_t length = llama_model_meta_val_str(model, metadata_key, small, sizeof(small));
    if (length < 0) return;
    Tcl_Obj *value;
    if ((size_t)length < sizeof(small)) {
        value = Tcl_NewStringObj(small, length);
    } else {
        std::vector<char> buffer((size_t)length + 1);
        int32_t actual = llama_model_meta_val_str(model, metadata_key, buffer.data(), buffer.size());
        if (actual < 0) return;
        value = Tcl_NewStringObj(buffer.data(), actual);
    }
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj(field, -1), value);
}

static const char *VocabTypeName(enum llama_vocab_type type) {
    switch (type) {
        case LLAMA_VOCAB_TYPE_NONE: return "none";
        case LLAMA_VOCAB_TYPE_SPM: return "spm";
        case LLAMA_VOCAB_TYPE_BPE: return "bpe";
        case LLAMA_VOCAB_TYPE_WPM: return "wpm";
        case LLAMA_VOCAB_TYPE_UGM: return "ugm";
        case LLAMA_VOCAB_TYPE_RWKV: return "rwkv";
        case LLAMA_VOCAB_TYPE_PLAMO2: return "plamo2";
        case LLAMA_VOCAB_TYPE_TEST: return "test";
        case LLAMA_VOCAB_TYPE_PLAMO3: return "plamo3";
    }
    return NULL;
}

/* ----------------- LLAMA::INFO - Model metadata and effective context ----------------- */
static int Llama_Info_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::info handle", -1));
        return TCL_ERROR;
    }
    
    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state) return TCL_ERROR;
    
    Tcl_Obj *dict = Tcl_NewDictObj();
    
    // Información del contexto (v6.9)
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_seq_max", -1), Tcl_NewIntObj(llama_n_seq_max(state->ctx)));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_ctx_seq", -1), Tcl_NewIntObj(llama_n_ctx_seq(state->ctx)));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("native_state_only", -1),
                   Tcl_NewBooleanObj(state->native_state_only));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("sequence_mode", -1),
                   Tcl_NewStringObj(state->sequence_generation ? "independent" :
                       (state->sequence_positions ? "prefill_only" : "single"), -1));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("context_kind", -1),
                   Tcl_NewStringObj(state->embedding_context ? "embedding" : "generation", -1));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_ctx", -1), 
                   Tcl_NewIntObj(llama_n_ctx(state->ctx)));
    int n_past = state->n_past;
    if (state->native_state_only) {
        llama_memory_t memory = llama_get_memory(state->ctx);
        llama_pos max_position = memory ? llama_memory_seq_pos_max(memory, 0) : -1;
        n_past = max_position < 0 ? 0 : (int)max_position + 1;
    }
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_past", -1), Tcl_NewIntObj(n_past));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_ctx_used", -1),
                   Tcl_NewIntObj(n_past));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_ctx_available", -1),
                   Tcl_NewIntObj(state->n_ctx - n_past));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_batch", -1),
                   Tcl_NewIntObj(llama_n_batch(state->ctx)));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_ubatch", -1),
                   Tcl_NewIntObj(llama_n_ubatch(state->ctx)));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_threads", -1),
                   Tcl_NewIntObj(llama_n_threads(state->ctx)));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_threads_batch", -1),
                   Tcl_NewIntObj(llama_n_threads_batch(state->ctx)));
    
    // Información del modelo (v6.9)
    char model_desc[256];
    llama_model_desc(state->model, model_desc, sizeof(model_desc));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("model_desc", -1),
                   Tcl_NewStringObj(model_desc, -1));
    
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("n_vocab", -1),
                   Tcl_NewIntObj(llama_vocab_n_tokens(state->vocab)));
    
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("model_size", -1),
                   Tcl_NewWideIntObj(llama_model_size(state->model)));
    
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("model_n_params", -1),
                   Tcl_NewWideIntObj(llama_model_n_params(state->model)));

    Tcl_Obj *model_info = Tcl_NewDictObj();
    PutModelMeta(interp, model_info, state->model, "architecture", "general.architecture");
    PutModelMeta(interp, model_info, state->model, "name", "general.name");
    PutModelMeta(interp, model_info, state->model, "description", "general.description");
    PutModelMeta(interp, model_info, state->model, "basename", "general.basename");
    PutModelMeta(interp, model_info, state->model, "finetune", "general.finetune");
    PutModelMeta(interp, model_info, state->model, "size_label", "general.size_label");
    PutModelMeta(interp, model_info, state->model, "tokenizer_model", "tokenizer.ggml.model");
    PutModelMeta(interp, model_info, state->model, "tokenizer_pre", "tokenizer.ggml.pre");
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("file_type", -1),
                   Tcl_NewStringObj(llama_ftype_name(llama_model_ftype(state->model)), -1));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_ctx_train", -1),
                   Tcl_NewIntObj(llama_model_n_ctx_train(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_embd", -1),
                   Tcl_NewIntObj(llama_model_n_embd(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_embd_inp", -1),
                   Tcl_NewIntObj(llama_model_n_embd_inp(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_embd_out", -1),
                   Tcl_NewIntObj(llama_model_n_embd_out(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_layer", -1),
                   Tcl_NewIntObj(llama_model_n_layer(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_head", -1),
                   Tcl_NewIntObj(llama_model_n_head(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_head_kv", -1),
                   Tcl_NewIntObj(llama_model_n_head_kv(state->model)));
    const char *vocab_type = VocabTypeName(llama_vocab_type(state->vocab));
    if (vocab_type) {
        Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("vocab_type", -1),
                       Tcl_NewStringObj(vocab_type, -1));
    }
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("has_encoder", -1),
                   Tcl_NewBooleanObj(llama_model_has_encoder(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("has_decoder", -1),
                   Tcl_NewBooleanObj(llama_model_has_decoder(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("is_recurrent", -1),
                   Tcl_NewBooleanObj(llama_model_is_recurrent(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("is_hybrid", -1),
                   Tcl_NewBooleanObj(llama_model_is_hybrid(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("is_diffusion", -1),
                   Tcl_NewBooleanObj(llama_model_is_diffusion(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_layer_nextn", -1),Tcl_NewIntObj(llama_model_n_layer_nextn(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("n_swa", -1),Tcl_NewIntObj(llama_model_n_swa(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("rope_type", -1),Tcl_NewIntObj(llama_model_rope_type(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("rope_freq_scale_train", -1),Tcl_NewDoubleObj(llama_model_rope_freq_scale_train(state->model)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("decoder_start_token", -1),Tcl_NewIntObj(llama_model_decoder_start_token(state->model)));
    const char *chat_template=llama_model_chat_template(state->model,NULL);
    if(chat_template)Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("chat_template", -1),Tcl_NewStringObj(chat_template,-1));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("token_bos", -1),
                   Tcl_NewIntObj(llama_vocab_bos(state->vocab)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("token_eos", -1),
                   Tcl_NewIntObj(llama_vocab_eos(state->vocab)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("token_eot", -1),
                   Tcl_NewIntObj(llama_vocab_eot(state->vocab)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("tokenizer_add_bos", -1),
                   Tcl_NewBooleanObj(llama_vocab_get_add_bos(state->vocab)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("tokenizer_add_eos", -1),
                   Tcl_NewBooleanObj(llama_vocab_get_add_eos(state->vocab)));
    Tcl_DictObjPut(interp, model_info, Tcl_NewStringObj("tokenizer_add_sep", -1),
                   Tcl_NewBooleanObj(llama_vocab_get_add_sep(state->vocab)));
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("model", -1), model_info);
    
    // Preserve requested creation values separately from public native getters.
    Tcl_Obj *configuration=Tcl_NewDictObj(),*requested=Tcl_NewDictObj(),*effective=Tcl_NewDictObj();
    const llama_context_params &cp=state->context_params;
#define REQUEST_INT(field) Tcl_DictObjPut(interp,requested,Tcl_NewStringObj(#field,-1),Tcl_NewWideIntObj(cp.field))
#define REQUEST_FLOAT(field) Tcl_DictObjPut(interp,requested,Tcl_NewStringObj(#field,-1),Tcl_NewDoubleObj(cp.field))
#define REQUEST_BOOL(field) Tcl_DictObjPut(interp,requested,Tcl_NewStringObj(#field,-1),Tcl_NewBooleanObj(cp.field))
    REQUEST_INT(n_ctx); REQUEST_INT(n_batch); REQUEST_INT(n_ubatch); REQUEST_INT(n_seq_max);
    REQUEST_INT(n_threads); REQUEST_INT(n_threads_batch);
    REQUEST_INT(n_outputs_max); REQUEST_INT(n_outputs_max_per_seq);
    REQUEST_INT(rope_scaling_type); REQUEST_INT(pooling_type); REQUEST_INT(attention_type); REQUEST_INT(flash_attn_type);
    REQUEST_FLOAT(rope_freq_base); REQUEST_FLOAT(rope_freq_scale); REQUEST_FLOAT(yarn_ext_factor);
    REQUEST_FLOAT(yarn_attn_factor); REQUEST_FLOAT(yarn_beta_fast); REQUEST_FLOAT(yarn_beta_slow); REQUEST_INT(yarn_orig_ctx);
    REQUEST_BOOL(no_perf); REQUEST_BOOL(offload_kqv); REQUEST_BOOL(op_offload); REQUEST_BOOL(swa_full); REQUEST_BOOL(kv_unified);
#undef REQUEST_INT
#undef REQUEST_FLOAT
#undef REQUEST_BOOL
    Tcl_DictObjPut(interp,requested,Tcl_NewStringObj("type_k",-1),Tcl_NewStringObj(ggml_type_name(cp.type_k),-1));
    Tcl_DictObjPut(interp,requested,Tcl_NewStringObj("type_v",-1),Tcl_NewStringObj(ggml_type_name(cp.type_v),-1));
#define EFFECTIVE_INT(key, value) Tcl_DictObjPut(interp,effective,Tcl_NewStringObj(key,-1),Tcl_NewWideIntObj(value))
    EFFECTIVE_INT("n_ctx",llama_n_ctx(state->ctx)); EFFECTIVE_INT("n_batch",llama_n_batch(state->ctx));
    EFFECTIVE_INT("n_ubatch",llama_n_ubatch(state->ctx)); EFFECTIVE_INT("n_seq_max",llama_n_seq_max(state->ctx));
    EFFECTIVE_INT("n_ctx_seq",llama_n_ctx_seq(state->ctx)); EFFECTIVE_INT("pooling_type",llama_pooling_type(state->ctx));
    EFFECTIVE_INT("n_threads",llama_n_threads(state->ctx)); EFFECTIVE_INT("n_threads_batch",llama_n_threads_batch(state->ctx));
#undef EFFECTIVE_INT
    Tcl_DictObjPut(interp,effective,Tcl_NewStringObj("causal_attn",-1),Tcl_NewBooleanObj(llama_get_causal_attn(state->ctx)));
    Tcl_DictObjPut(interp,configuration,Tcl_NewStringObj("requested",-1),requested);
    Tcl_DictObjPut(interp,configuration,Tcl_NewStringObj("effective",-1),effective);
    Tcl_DictObjPut(interp,dict,Tcl_NewStringObj("context",-1),configuration);

    // Parámetros de sampling actuales (v6.9)
    Tcl_Obj *sampling = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("temperature", -1),
                   Tcl_NewDoubleObj(state->temp));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("temperature_delta", -1),
                   Tcl_NewDoubleObj(state->temperature_delta));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("temperature_exponent", -1),
                   Tcl_NewDoubleObj(state->temperature_exponent));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("top_k", -1),
                   Tcl_NewIntObj(state->top_k));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("top_p", -1),
                   Tcl_NewDoubleObj(state->top_p));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("min_p", -1),
                   Tcl_NewDoubleObj(state->min_p));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("top_n_sigma", -1),
                   Tcl_NewDoubleObj(state->top_n_sigma));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("adaptive_p_target", -1),
                   Tcl_NewDoubleObj(state->adaptive_p_target));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("adaptive_p_decay", -1),
                   Tcl_NewDoubleObj(state->adaptive_p_decay));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("typical_p", -1),
                   Tcl_NewDoubleObj(state->typical_p));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("repeat_penalty", -1),
                   Tcl_NewDoubleObj(state->repeat_penalty));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("dry_multiplier", -1),
                   Tcl_NewDoubleObj(state->dry_multiplier));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("dry_base", -1),
                   Tcl_NewDoubleObj(state->dry_base));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("dry_allowed_length", -1),
                   Tcl_NewIntObj(state->dry_allowed_length));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("dry_penalty_last_n", -1),
                   Tcl_NewIntObj(state->dry_penalty_last_n));
    Tcl_Obj *breakers = Tcl_NewListObj(0, NULL);
    for (size_t i = 0; i < state->dry_sequence_breakers->size(); ++i) {
        const std::string &breaker = (*state->dry_sequence_breakers)[i];
        Tcl_ListObjAppendElement(interp, breakers,
            Tcl_NewStringObj(breaker.data(), (int)breaker.size()));
    }
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("dry_sequence_breakers", -1), breakers);
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("xtc_probability", -1),
                   Tcl_NewDoubleObj(state->xtc_probability));
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("xtc_threshold", -1),
                   Tcl_NewDoubleObj(state->xtc_threshold));
    Tcl_Obj *bias_info = Tcl_NewDictObj();
    for (size_t i = 0; i < state->logit_bias->size(); ++i) {
        const llama_logit_bias &entry = (*state->logit_bias)[i];
        Tcl_Obj *value = std::isinf(entry.bias) ? Tcl_NewStringObj("suppress", -1) :
            Tcl_NewDoubleObj(entry.bias);
        Tcl_DictObjPut(interp, bias_info, Tcl_NewIntObj(entry.token), value);
    }
    Tcl_DictObjPut(interp, sampling, Tcl_NewStringObj("logit_bias", -1), bias_info);
    
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("sampling", -1), sampling);
    
    // Telemetría (v7.0) - Con protección contra división por cero
    Tcl_Obj *telemetry = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("t_eval_ms", -1),
                   Tcl_NewDoubleObj(state->t_eval_ms));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("t_gen_ms", -1),
                   Tcl_NewDoubleObj(state->t_gen_ms));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("n_eval", -1),
                   Tcl_NewIntObj(state->n_eval));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("n_gen", -1),
                   Tcl_NewIntObj(state->n_gen));
    
    // TPS con protección contra división por cero
    double eval_tps = (state->t_eval_ms > 0.0) 
        ? (state->n_eval / (state->t_eval_ms / 1000.0)) 
        : 0.0;
    double gen_tps = (state->t_gen_ms > 0.0) 
        ? (state->n_gen / (state->t_gen_ms / 1000.0)) 
        : 0.0;
    
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("eval_tps", -1),
                   Tcl_NewDoubleObj(eval_tps));
    Tcl_DictObjPut(interp, telemetry, Tcl_NewStringObj("gen_tps", -1),
                   Tcl_NewDoubleObj(gen_tps));
    
    Tcl_DictObjPut(interp, dict, Tcl_NewStringObj("telemetry", -1), telemetry);
    
    Tcl_SetObjResult(interp, dict);
    return TCL_OK;
}

/* ----------------- LLAMA::VERBOSE - Control de verbosidad ----------------- */
static int Llama_Verbose_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc < 2 || objc > 3) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::verbose handle ?0|1?", -1));
        return TCL_ERROR;
    }
    
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    
    if (objc == 3) {
        // Set verbose
        int verbose;
        if (Tcl_GetBooleanFromObj(interp, objv[2], &verbose) != TCL_OK) {
            return TCL_ERROR;
        }
        state->verbose = verbose;
    }
    
    // Return current verbose state
    Tcl_SetObjResult(interp, Tcl_NewIntObj(state->verbose));
    return TCL_OK;
}

/* ----------------- DIAGNÓSTICO: LLAMA::GET_CONTEXT ----------------- */
static int Llama_GetContext_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::get_context handle", -1));
        return TCL_ERROR;
    }
    
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    
    int position = state->n_past;
    if (state->native_state_only) {
        llama_memory_t memory = llama_get_memory(state->ctx);
        llama_pos max_position = memory ? llama_memory_seq_pos_max(memory, 0) : -1;
        position = max_position < 0 ? 0 : (int)max_position + 1;
    }
    Tcl_SetObjResult(interp, Tcl_NewIntObj(position));
    return TCL_OK;
}

/* Inspect the single sequence used by this binding; positions are native KV positions. */
static int Llama_MemoryInfo_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) { Tcl_WrongNumArgs(interp, 1, objv, "handle"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    llama_memory_t mem = llama_get_memory(state->ctx);
    if (!mem) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Model has no inference memory", -1)); return TCL_ERROR; }
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("sequence", -1), Tcl_NewIntObj(0));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("pos_min", -1), Tcl_NewIntObj(llama_memory_seq_pos_min(mem, 0)));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("pos_max", -1), Tcl_NewIntObj(llama_memory_seq_pos_max(mem, 0)));
    int n_past = state->n_past;
    if (state->native_state_only) {
        llama_pos max_position = llama_memory_seq_pos_max(mem, 0);
        n_past = max_position < 0 ? 0 : (int)max_position + 1;
    }
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("n_past", -1), Tcl_NewIntObj(n_past));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("can_shift", -1), Tcl_NewBooleanObj(llama_memory_can_shift(mem)));
    Tcl_SetObjResult(interp, result);
    return TCL_OK;
}

/* Truncate a suffix in a temporary native context, preserving active state on failure. */
static int Llama_MemoryTruncate_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) { Tcl_WrongNumArgs(interp, 1, objv, "handle position"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (RequireSingleSequence(interp, state) != TCL_OK) return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK) return TCL_ERROR;
    if(state->sequence_fork_pending){Tcl_SetObjResult(interp,Tcl_NewStringObj("pending native memory update; prefill before truncation",-1));return TCL_ERROR;}
    int position;
    if (Tcl_GetIntFromObj(interp, objv[2], &position) != TCL_OK) return TCL_ERROR;
    if (position < 0 || position > state->n_past) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("position must be between 0 and n_past", -1)); return TCL_ERROR;
    }
    if (position == state->n_past) { Tcl_SetObjResult(interp, Tcl_NewIntObj(position)); return TCL_OK; }
    llama_memory_t active = llama_get_memory(state->ctx);
    if (!active) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Model has no inference memory", -1)); return TCL_ERROR; }
    int min = llama_memory_seq_pos_min(active, 0);
    int max = llama_memory_seq_pos_max(active, 0);
    if (position && (min != 0 || max != state->n_past - 1)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot truncate non-contiguous or windowed memory", -1)); return TCL_ERROR;
    }
    LlamaOperation operation(state);
    size_t size = llama_state_get_size(state->ctx);
    unsigned char *data = size ? (unsigned char *)malloc(size) : NULL;
    if (!data) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot allocate temporary context state", -1)); return TCL_ERROR; }
    struct llama_context *context = NULL;
    if (llama_state_get_data(state->ctx, data, size) == size) context = CreateConfiguredContext(state);
    bool ok = context && llama_n_ctx(context) == llama_n_ctx(state->ctx) &&
        llama_state_set_data(context, data, size) == size;
    free(data);
    llama_memory_t memory = ok ? llama_get_memory(context) : NULL;
    if (memory) ok = llama_memory_seq_rm(memory, 0, position, -1);
    else ok = false;
    if (!ok) {
        if (context) llama_free(context);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot truncate this model's inference memory", -1)); return TCL_ERROR;
    }
    struct llama_context *previous = state->ctx;
    state->ctx = context;
    state->n_past = position;
    llama_sampler_reset(state->sampler);
    state->t_eval_ms = state->t_gen_ms = 0.0;
    state->n_eval = state->n_gen = 0;
    llama_free(previous);
    Tcl_SetObjResult(interp, Tcl_NewIntObj(position));
    return TCL_OK;
}

/* ----------------- SOPORTE E INIT ----------------- */
static int Llama_Tokenize_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle text ?-add_special boolean? ?-parse_special boolean?");
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state) return TCL_ERROR;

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
        if (Tcl_GetBooleanFromObj(interp, objv[i + 1], &parsed_boolean) != TCL_OK) return TCL_ERROR;
        *value = parsed_boolean != 0;
        *seen = true;
        i += 2;
    }

    int text_len = 0;
    const char *text = Tcl_GetStringFromObj(objv[2], &text_len);
    if (text_len < 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Tokenization input length is not representable", -1));
        return TCL_ERROR;
    }
    const int32_t initial_capacity = std::max<int32_t>(16,
        std::min<int32_t>(text_len > INT32_MAX - 2 ? INT32_MAX : text_len + 2, 4096));
    std::vector<llama_token> tokens;
    try {
        tokens.resize(static_cast<size_t>(initial_capacity));
    } catch (const std::exception &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Unable to allocate tokenization buffer", -1));
        return TCL_ERROR;
    }
    int32_t n = llama_tokenize(state->vocab, text, static_cast<int32_t>(text_len),
        tokens.data(), initial_capacity, add_special, parse_special);
    if (n == INT32_MIN) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Tokenization result exceeds the native token limit", -1));
        return TCL_ERROR;
    }
    if (n < 0) {
        const int32_t required = -n;
        try {
            tokens.resize(static_cast<size_t>(required));
        } catch (const std::exception &) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Unable to allocate complete tokenization buffer", -1));
            return TCL_ERROR;
        }
        n = llama_tokenize(state->vocab, text, static_cast<int32_t>(text_len),
            tokens.data(), required, add_special, parse_special);
        if (n < 0 || n > required) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Tokenization failed after buffer resize", -1));
            return TCL_ERROR;
        }
    }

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

static int Llama_ClearCache_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::clear_cache handle", -1));
        return TCL_ERROR;
    }
    
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    
    ResetInferenceState(state);
    
    // Reset telemetría
    state->t_eval_ms = 0.0;
    state->t_gen_ms = 0.0;
    state->n_eval = 0;
    state->n_gen = 0;
    
    return TCL_OK;
}

static bool SupportsMultiSequenceSnapshot(const llama_model *model) {
    char architecture[64];
    const int length = llama_model_meta_val_str(model, "general.architecture",
                                                architecture, sizeof(architecture));
    return length > 0 && length < (int)sizeof(architecture) &&
        (!strcmp(architecture, "llama") || !strcmp(architecture, "qwen3")) &&
        !llama_model_is_recurrent(model) && !llama_model_is_hybrid(model) &&
        llama_model_n_swa(model) == 0;
}

/* Multi-sequence snapshots require contiguous, materialized decoder memory. */
static bool ValidateSequenceMemory(const llama_context *context,
                                   const std::vector<int> &positions) {
    if (positions.size() != llama_n_seq_max(context)) return false;
    llama_memory_t memory = llama_get_memory(context);
    if (!memory) return false;
    for (size_t id = 0; id < positions.size(); ++id) {
        const int position = positions[id];
        if (position < -1 || position > (int)llama_n_ctx_seq(context)) return false;
        const int min = llama_memory_seq_pos_min(memory, (llama_seq_id)id);
        const int max = llama_memory_seq_pos_max(memory, (llama_seq_id)id);
        if (position <= 0) {
            if (min != -1 || max != -1) return false;
        } else if (min != 0 || max != position - 1) {
            return false;
        }
    }
    return true;
}

static void DeleteSequenceSamplingTable(std::vector<SequenceSampling *> *table) {
    if (!table) return;
    for (SequenceSampling *sampling : *table) delete sampling;
    delete table;
}

struct InferenceSnapshotDeleter {
    void operator()(InferenceSnapshot *snapshot) const { FreeSnapshot(snapshot); }
};

struct SnapshotSamplerDeleter {
    void operator()(llama_sampler *sampler) const {
        if (sampler) llama_sampler_free(sampler);
    }
};

struct SnapshotContextDeleter {
    void operator()(llama_context *context) const {
        if (context) llama_free(context);
    }
};

struct SequenceSamplingTableDeleter {
    void operator()(std::vector<SequenceSampling *> *table) const {
        DeleteSequenceSamplingTable(table);
    }
};

/* Each command operates on the owning handle's single private snapshot. */
static int Llama_SnapshotSave_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) { Tcl_WrongNumArgs(interp, 1, objv, "handle"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (AdaptivePEnabled(SamplingOptionsFromState(state))) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Adaptive-P snapshots are unavailable: llama_sampler_clone in the pinned engine does not preserve its RNG state", -1));
        return TCL_ERROR;
    }
    const bool multisequence = state->sequence_positions != NULL;
    if(state->sequence_fork_pending){Tcl_SetObjResult(interp,Tcl_NewStringObj("cannot save snapshot while a native KV copy/shift is pending",-1));return TCL_ERROR;}
    if (state->native_state_only) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Cannot save a tclllama snapshot after loading native-only state", -1));
        return TCL_ERROR;
    }
    if (multisequence) {
        if (state->sequence_generation != (state->sequence_sampling != NULL)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid sequence sampler table", -1));
            return TCL_ERROR;
        }
        if (state->sequence_fork_pending) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "Cannot save a multisequence snapshot while a fork copy is pending", -1));
            return TCL_ERROR;
        }
        if (!SupportsMultiSequenceSnapshot(state->model)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "Multisequence snapshots support only tested llama/qwen3 decoder memory", -1));
            return TCL_ERROR;
        }
        if (!ValidateSequenceMemory(state->ctx, *state->sequence_positions) ||
            state->n_past != (*state->sequence_positions)[0]) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "Cannot snapshot inconsistent multisequence positions or memory", -1));
            return TCL_ERROR;
        }
    }
    LlamaOperation operation(state);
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
        snapshot->size = size;
        snapshot->multisequence = multisequence;
        snapshot->sequence_generation = state->sequence_generation;
        snapshot->fork_pending = state->sequence_fork_pending;
        snapshot->n_past = state->n_past;
        snapshot->options = SamplingOptionsFromState(state);
        if (!snapshot->data || llama_state_get_data(state->ctx, snapshot->data, size) != size) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to save native context state", -1));
            return TCL_ERROR;
        }
        snapshot->sampler = llama_sampler_clone(state->sampler);
        if (!snapshot->sampler) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to clone handle sampler", -1));
            return TCL_ERROR;
        }

        if (multisequence) {
            snapshot->sequence_positions = *state->sequence_positions;
            if (state->sequence_generation) {
                if (!state->sequence_sampling ||
                    state->sequence_sampling->size() != snapshot->sequence_positions.size()) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid sequence sampler table", -1));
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
                        (snapshot->sequence_positions[id] > 0 && active->logits.size() != vocabulary) ||
                        (active->started && !active->sampler)))) {
                        Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                            "Sequence %d has inconsistent sampler state", (int)id));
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
                            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                                "Sequence snapshot allocation failed", -1));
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
                                Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                                    "Failed to clone sampler for sequence %d", (int)id));
                                return TCL_ERROR;
                            }
                        }
                    }
                    snapshot->sequences.push_back(std::move(saved));
                }
            }
        }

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

static int Llama_SnapshotRestore_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) { Tcl_WrongNumArgs(interp, 1, objv, "handle"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    LlamaOperation operation(state);
    InferenceSnapshot *snapshot = state->snapshot;
    if (!snapshot) { Tcl_SetObjResult(interp, Tcl_NewStringObj("No snapshot saved for handle", -1)); return TCL_ERROR; }
    if (!snapshot->data || !snapshot->size || snapshot->n_past < 0 || snapshot->n_past > state->n_ctx) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid snapshot", -1)); return TCL_ERROR;
    }
    const bool multisequence = state->sequence_positions != NULL;
    if (snapshot->multisequence != multisequence ||
        snapshot->sequence_generation != state->sequence_generation) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Snapshot mode does not match this handle", -1));
        return TCL_ERROR;
    }
    if (multisequence && (snapshot->fork_pending ||
        snapshot->sequence_positions.size() != state->sequence_positions->size() ||
        (snapshot->sequence_generation &&
            snapshot->sequences.size() != snapshot->sequence_positions.size()) ||
        snapshot->sequence_generation != (state->sequence_sampling != NULL) ||
        (snapshot->sequence_generation && snapshot->sequences.size() != state->sequence_sampling->size()) ||
        !SupportsMultiSequenceSnapshot(state->model))) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid or incompatible multisequence snapshot", -1));
        return TCL_ERROR;
    }

    try {
        SamplingOptions restored_options = snapshot->options;
        std::unique_ptr<llama_sampler, SnapshotSamplerDeleter> sampler(
            llama_sampler_clone(snapshot->sampler));
        if (!sampler) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to clone snapshot sampler", -1));
            return TCL_ERROR;
        }

        std::vector<int> restored_positions;
        std::unique_ptr<std::vector<SequenceSampling *>, SequenceSamplingTableDeleter> restored_sequences;
        if (multisequence) {
            restored_positions = snapshot->sequence_positions;
            if (restored_positions.empty() || restored_positions[0] != snapshot->n_past ||
                restored_positions[0] < 0 || restored_positions[0] > (int)llama_n_ctx_seq(state->ctx)) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid positions in multisequence snapshot", -1));
                return TCL_ERROR;
            }
            if (snapshot->sequence_generation) {
                restored_sequences.reset(new std::vector<SequenceSampling *>(
                    snapshot->sequences.size(), NULL));
                const size_t vocabulary = (size_t)llama_vocab_n_tokens(state->vocab);
                for (size_t id = 0; id < snapshot->sequences.size(); ++id) {
                    const SequenceSnapshot *saved = snapshot->sequences[id].get();
                    const int position = restored_positions[id];
                    if (!saved) {
                        if (position > 0) {
                            Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                                "Sequence %d has prefill but no saved sampler state", (int)id));
                            restored_sequences.reset();
                            return TCL_ERROR;
                        }
                        continue;
                    }
                    if (!saved->present || position < 0 ||
                        (position == 0 && (saved->started || saved->finished ||
                            !saved->logits.empty())) ||
                        (position > 0 && saved->logits.size() != vocabulary) ||
                        (saved->started && !saved->sampler)) {
                        Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                            "Invalid saved sampler state for sequence %d", (int)id));
                        restored_sequences.reset();
                        return TCL_ERROR;
                    }
                    std::unique_ptr<SequenceSampling> active(
                        new (std::nothrow) SequenceSampling(saved->options));
                    if (!active) {
                        Tcl_SetObjResult(interp, Tcl_NewStringObj(
                            "Sequence restore allocation failed", -1));
                        restored_sequences.reset();
                        return TCL_ERROR;
                    }
                    active->logits = saved->logits;
                    active->started = saved->started;
                    active->finished = saved->finished;
                    if (saved->sampler) {
                        active->sampler = llama_sampler_clone(saved->sampler);
                        if (!active->sampler) {
                            Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                                "Failed to clone saved sampler for sequence %d", (int)id));
                            restored_sequences.reset();
                            return TCL_ERROR;
                        }
                    }
                    (*restored_sequences)[id] = active.release();
                }
            }
        }

        std::unique_ptr<llama_context, SnapshotContextDeleter> context(
            CreateConfiguredContext(state));
        if (!context) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create restore context", -1));
            return TCL_ERROR;
        }
#ifdef TCLLLAMA_TESTING
        const bool injected_state_restore_failure = ConsumeTestFailure("snapshot_state_restore");
#else
        const bool injected_state_restore_failure = false;
#endif
        if (llama_n_ctx(context.get()) != llama_n_ctx(state->ctx) ||
            injected_state_restore_failure ||
            llama_state_set_data(context.get(), snapshot->data, snapshot->size) != snapshot->size ||
            (multisequence && !ValidateSequenceMemory(context.get(), restored_positions))) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to restore or validate snapshot state", -1));
            return TCL_ERROR;
        }

#ifdef TCLLLAMA_TESTING
        if (ConsumeTestFailure("snapshot_before_swap")) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "Injected failure before replacing active context", -1));
            return TCL_ERROR;
        }
#endif

        llama_context *old_context = state->ctx;
        llama_sampler *old_sampler = state->sampler;
        std::vector<SequenceSampling *> *old_sequences = state->sequence_sampling;
        state->ctx = context.release();
        state->sampler = sampler.release();
        if (multisequence) {
            state->sequence_positions->swap(restored_positions);
            state->n_past = state->sequence_positions->at(0);
            if (snapshot->sequence_generation) state->sequence_sampling = restored_sequences.release();
            state->sequence_fork_pending = false;
        } else {
            state->n_past = snapshot->n_past;
        }
        SwapSamplingOptions(state, &restored_options);
        state->t_eval_ms = state->t_gen_ms = 0.0;
        state->n_eval = state->n_gen = 0;
        llama_sampler_free(old_sampler);
        llama_free(old_context);
        if (multisequence && snapshot->sequence_generation) DeleteSequenceSamplingTable(old_sequences);
        state->native_state_only = 0;
        return TCL_OK;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Failed to restore snapshot: %s", e.what()));
        return TCL_ERROR;
    }
}

static int Llama_SnapshotDiscard_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) { Tcl_WrongNumArgs(interp, 1, objv, "handle"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (!state->snapshot) { Tcl_SetObjResult(interp, Tcl_NewStringObj("No snapshot saved for handle", -1)); return TCL_ERROR; }
    FreeSnapshot(state->snapshot);
    state->snapshot = NULL;
    return TCL_OK;
}

/* Native state operations use temporary contexts for transactional restore. */
struct NativeContextDeleter {
    void operator()(llama_context *context) const {
        if (context) llama_free(context);
    }
};

typedef std::unique_ptr<llama_context, NativeContextDeleter> NativeContextPtr;

static bool NativeStateSequenceIdValid(const LlamaState *state, int id) {
    const int limit = state->sequence_positions
        ? (int)state->sequence_positions->size() : 1;
    return id >= 0 && id < limit;
}

static int ParseNativeStateFlags(Tcl_Interp *interp, Tcl_Obj *obj,
                                 llama_state_seq_flags *flags) {
    const char *name = Tcl_GetString(obj);
    if (!strcmp(name, "none")) {
        *flags = LLAMA_STATE_SEQ_FLAGS_NONE;
        return TCL_OK;
    }
    if (!strcmp(name, "partial_only") || !strcmp(name, "swa_only")) {
        *flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        return TCL_OK;
    }
    Tcl_SetObjResult(interp, Tcl_ObjPrintf(
        "unsupported sequence state flags \"%s\"; use none or partial_only", name));
    return TCL_ERROR;
}

static int ParseNativeStateFlagsOption(Tcl_Interp *interp, int objc,
                                       Tcl_Obj *const objv[], int base,
                                       llama_state_seq_flags *flags) {
    *flags = LLAMA_STATE_SEQ_FLAGS_NONE;
    if (objc == base) return TCL_OK;
    if (objc != base + 2 || strcmp(Tcl_GetString(objv[base]), "-flags")) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("expected ?-flags none|partial_only?", -1));
        return TCL_ERROR;
    }
    return ParseNativeStateFlags(interp, objv[base + 1], flags);
}

static int ParseNativeTokens(Tcl_Interp *interp, LlamaState *state,
                             Tcl_Obj *obj, int capacity,
                             std::vector<llama_token> *tokens) {
    int count = 0;
    Tcl_Obj **items = NULL;
    if (Tcl_ListObjGetElements(interp, obj, &count, &items) != TCL_OK) return TCL_ERROR;
    if (count > capacity || (uint64_t)count > UINT32_MAX) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("token list exceeds native session capacity", -1));
        return TCL_ERROR;
    }
    try {
        tokens->reserve((size_t)count);
        const int vocabulary = llama_vocab_n_tokens(state->vocab);
        for (int i = 0; i < count; ++i) {
            int id;
            if (Tcl_GetIntFromObj(interp, items[i], &id) != TCL_OK) return TCL_ERROR;
            if (id < 0 || id >= vocabulary) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                    "token ID at index %d is outside the model vocabulary", i));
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

static bool NativeTokensValid(LlamaState *state,
                              const std::vector<llama_token> &tokens) {
    const int vocabulary = llama_vocab_n_tokens(state->vocab);
    for (llama_token token : tokens) {
        if (token < 0 || token >= vocabulary) return false;
    }
    return true;
}

static int CheckNativeStatePath(Tcl_Interp *interp, Tcl_Obj *obj,
                                const char **path) {
    *path = Tcl_GetString(obj);
    if (!(*path)[0]) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("session path must not be empty", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

static int SetNativeBytesResult(Tcl_Interp *interp,
                                const std::vector<uint8_t> &bytes) {
    if (bytes.size() > (size_t)std::numeric_limits<int>::max()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "native state exceeds Tcl 8.6 byte-array length", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewByteArrayObj(
        bytes.empty() ? NULL : bytes.data(), (int)bytes.size()));
    return TCL_OK;
}

static NativeContextPtr NewNativeContext(LlamaState *state) {
    return NativeContextPtr(CreateConfiguredContext(state));
}

static NativeContextPtr CloneNativeContext(LlamaState *state) {
    try {
        const size_t size = llama_state_get_size(state->ctx);
        if (!size || size > (size_t)std::numeric_limits<int>::max()) return NativeContextPtr();
        std::vector<uint8_t> bytes(size);
        const size_t written = llama_state_get_data(state->ctx, bytes.data(), bytes.size());
        if (written != size) return NativeContextPtr();
        NativeContextPtr context = NewNativeContext(state);
        if (!context || llama_state_set_data(context.get(), bytes.data(), bytes.size()) != size) {
            return NativeContextPtr();
        }
        return context;
    } catch (const std::bad_alloc &) {
        return NativeContextPtr();
    }
}

static void ReplaceContextWithNativeState(LlamaState *state,
                                          NativeContextPtr *replacement,
                                          bool synchronized = false,
                                          int next_position = 0,
                                          llama_sampler *fresh_sampler = NULL) {
    llama_context *old_context = state->ctx;
    state->ctx = replacement->release();
    state->native_state_only = !synchronized;
    state->sequence_fork_pending = false;
    state->t_eval_ms = state->t_gen_ms = 0.0;
    state->n_eval = state->n_gen = 0;
    if (synchronized) {
        llama_sampler *old_sampler = state->sampler;
        state->sampler = fresh_sampler;
        state->n_past = next_position;
        if (old_sampler) llama_sampler_free(old_sampler);
    }
    llama_free(old_context);
}

static int Llama_State_Size_Cmd(ClientData cd, Tcl_Interp *interp,
                                int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) { Tcl_WrongNumArgs(interp, 1, objv, "handle"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot query native state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    LlamaOperation operation(state);
    const size_t size = llama_state_get_size(state->ctx);
    if (!size || size > (size_t)std::numeric_limits<Tcl_WideInt>::max()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not represent native context state size", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)size));
    return TCL_OK;
}

static int Llama_State_Get_Cmd(ClientData cd, Tcl_Interp *interp,
                               int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) { Tcl_WrongNumArgs(interp, 1, objv, "handle"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot read native state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    LlamaOperation operation(state);
    try {
        const size_t size = llama_state_get_size(state->ctx);
        if (!size || size > (size_t)std::numeric_limits<int>::max()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "native context state is empty or exceeds Tcl 8.6 byte-array capacity", -1));
            return TCL_ERROR;
        }
        std::vector<uint8_t> bytes(size);
        const size_t written = llama_state_get_data(state->ctx, bytes.data(), bytes.size());
        if (written != size) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp returned an unexpected context-state size", -1));
            return TCL_ERROR;
        }
        return SetNativeBytesResult(interp, bytes);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
}

static int Llama_State_Set_Cmd(ClientData cd, Tcl_Interp *interp,
                               int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) { Tcl_WrongNumArgs(interp, 1, objv, "handle byteArray"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    int byte_count = 0;
    unsigned char *source = Tcl_GetByteArrayFromObj(objv[2], &byte_count);
    if (byte_count <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("native context state must not be empty", -1));
        return TCL_ERROR;
    }
    LlamaOperation operation(state);
    NativeContextPtr context = NewNativeContext(state);
    if (!context) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create temporary context for native state restore", -1));
        return TCL_ERROR;
    }
    const size_t read = llama_state_set_data(context.get(), source, (size_t)byte_count);
    if (read != (size_t)byte_count) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp rejected or incompletely read native context state", -1));
        return TCL_ERROR;
    }
    int next_position = 0;
    const bool can_continue = !state->sequence_positions &&
        llama_n_seq_max(context.get()) == 1 &&
        NativeContinuationPosition(state, context.get(), 0, &next_position);
    llama_sampler *fresh_sampler = NULL;
    if (can_continue) {
        try {
            fresh_sampler = CreateContinuationSampler(state, SamplingOptionsFromState(state));
        } catch (const std::exception &error) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
            return TCL_ERROR;
        }
        if (!fresh_sampler) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not initialize a fresh sampler for native state continuation", -1));
            return TCL_ERROR;
        }
    }
    ReplaceContextWithNativeState(state, &context, can_continue, next_position, fresh_sampler);
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)read));
    return TCL_OK;
}

static int Llama_State_Save_File_Cmd(ClientData cd, Tcl_Interp *interp,
                                     int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 4) { Tcl_WrongNumArgs(interp, 1, objv, "handle path tokens"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot save native state while a fork copy is pending", -1));
        return TCL_ERROR;
    }
    const char *path;
    if (CheckNativeStatePath(interp, objv[2], &path) != TCL_OK) return TCL_ERROR;
    std::vector<llama_token> tokens;
    if (ParseNativeTokens(interp, state, objv[3], state->n_ctx, &tokens) != TCL_OK) return TCL_ERROR;
    LlamaOperation operation(state);
    const bool saved = llama_state_save_file(state->ctx, path,
        tokens.empty() ? NULL : tokens.data(), tokens.size());
    if (!saved) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp failed to save native session file", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)tokens.size()));
    return TCL_OK;
}

static int Llama_State_Load_File_Cmd(ClientData cd, Tcl_Interp *interp,
                                     int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) { Tcl_WrongNumArgs(interp, 1, objv, "handle path"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    const char *path;
    if (CheckNativeStatePath(interp, objv[2], &path) != TCL_OK) return TCL_ERROR;
    LlamaOperation operation(state);
    NativeContextPtr context = NewNativeContext(state);
    if (!context) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create temporary context for native session load", -1));
        return TCL_ERROR;
    }
    try {
        std::vector<llama_token> tokens((size_t)state->n_ctx);
        size_t count = 0;
        if (!llama_state_load_file(context.get(), path, tokens.data(), tokens.size(), &count)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp failed to load native session file", -1));
            return TCL_ERROR;
        }
        if (count > tokens.size()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp returned an invalid session token count", -1));
            return TCL_ERROR;
        }
        tokens.resize(count);
        if (!NativeTokensValid(state, tokens)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("native session file contains token IDs outside this model vocabulary", -1));
            return TCL_ERROR;
        }
        int next_position = 0;
        bool can_continue = !state->sequence_positions &&
            llama_n_seq_max(context.get()) == 1 &&
            NativeContinuationPosition(state, context.get(), 0, &next_position) &&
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
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not initialize a fresh sampler for native session continuation", -1));
                return TCL_ERROR;
            }
        }
        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_Obj *token_list = Tcl_NewListObj(0, NULL);
        for (llama_token token : tokens) Tcl_ListObjAppendElement(interp, token_list, Tcl_NewIntObj(token));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("tokens", -1), token_list);
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("token_count", -1), Tcl_NewWideIntObj((Tcl_WideInt)count));
        ReplaceContextWithNativeState(state, &context, can_continue, next_position, fresh_sampler);
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
}

static int Llama_State_Seq_Size_Cmd(ClientData cd, Tcl_Interp *interp,
                                    int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3 && objc != 5) { Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceId ?-flags none|partial_only?"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    int id;
    if (Tcl_GetIntFromObj(interp, objv[2], &id) != TCL_OK) return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, id)) { Tcl_SetObjResult(interp, Tcl_NewStringObj("sequence ID is outside this context's n_seq_max", -1)); return TCL_ERROR; }
    if (state->sequence_fork_pending) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot query sequence state while a fork copy is pending", -1)); return TCL_ERROR; }
    llama_state_seq_flags flags;
    if (ParseNativeStateFlagsOption(interp, objc, objv, 3, &flags) != TCL_OK) return TCL_ERROR;
    LlamaOperation operation(state);
    const size_t size = llama_state_seq_get_size_ext(state->ctx, (llama_seq_id)id, flags);
    if (!size || size > (size_t)std::numeric_limits<Tcl_WideInt>::max()) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not determine native sequence state size", -1)); return TCL_ERROR; }
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)size));
    return TCL_OK;
}

static int Llama_State_Seq_Get_Cmd(ClientData cd, Tcl_Interp *interp,
                                   int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3 && objc != 5) { Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceId ?-flags none|partial_only?"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    int id;
    if (Tcl_GetIntFromObj(interp, objv[2], &id) != TCL_OK) return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, id)) { Tcl_SetObjResult(interp, Tcl_NewStringObj("sequence ID is outside this context's n_seq_max", -1)); return TCL_ERROR; }
    if (state->sequence_fork_pending) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot read sequence state while a fork copy is pending", -1)); return TCL_ERROR; }
    llama_state_seq_flags flags;
    if (ParseNativeStateFlagsOption(interp, objc, objv, 3, &flags) != TCL_OK) return TCL_ERROR;
    LlamaOperation operation(state);
    try {
        const size_t size = llama_state_seq_get_size_ext(state->ctx, (llama_seq_id)id, flags);
        if (!size || size > (size_t)std::numeric_limits<int>::max()) { Tcl_SetObjResult(interp, Tcl_NewStringObj("native sequence state exceeds Tcl 8.6 byte-array capacity", -1)); return TCL_ERROR; }
        std::vector<uint8_t> bytes(size);
        const size_t written = llama_state_seq_get_data_ext(state->ctx, bytes.data(), bytes.size(), (llama_seq_id)id, flags);
        if (written != size) { Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp returned an unexpected sequence-state size", -1)); return TCL_ERROR; }
        return SetNativeBytesResult(interp, bytes);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
}

static int Llama_State_Seq_Set_Cmd(ClientData cd, Tcl_Interp *interp,
                                   int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 4 && objc != 6) { Tcl_WrongNumArgs(interp, 1, objv, "handle destinationSequenceId byteArray ?-flags none|partial_only?"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    int dest;
    if (Tcl_GetIntFromObj(interp, objv[2], &dest) != TCL_OK) return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, dest)) { Tcl_SetObjResult(interp, Tcl_NewStringObj("destination sequence ID is outside this context's n_seq_max", -1)); return TCL_ERROR; }
    llama_state_seq_flags flags;
    if (ParseNativeStateFlagsOption(interp, objc, objv, 4, &flags) != TCL_OK) return TCL_ERROR;
    int byte_count = 0;
    unsigned char *source = Tcl_GetByteArrayFromObj(objv[3], &byte_count);
    if (byte_count <= 0) { Tcl_SetObjResult(interp, Tcl_NewStringObj("native sequence state must not be empty", -1)); return TCL_ERROR; }
    if (state->sequence_fork_pending) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot restore sequence state while a fork copy is pending", -1)); return TCL_ERROR; }
    LlamaOperation operation(state);
    NativeContextPtr context = CloneNativeContext(state);
    if (!context) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to clone context for native sequence-state restore", -1)); return TCL_ERROR; }
    size_t read = 0;
    try {
        read = llama_state_seq_set_data_ext(context.get(), source,
            (size_t)byte_count, (llama_seq_id)dest, flags);
    } catch (const std::exception &error) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf(
            "llama.cpp raised while restoring native sequence state: %s", error.what()));
        return TCL_ERROR;
    } catch (...) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "llama.cpp raised an unknown error while restoring native sequence state", -1));
        return TCL_ERROR;
    }
    if (read != (size_t)byte_count) { Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp rejected or incompletely read native sequence state", -1)); return TCL_ERROR; }
    int next_position = 0;
    llama_sampler *fresh_handle_sampler = NULL;
    std::unique_ptr<SequenceSampling> fresh_sequence_sampler;
    const int continuation_status = PrepareSequenceContinuation(state, context.get(), dest,
        flags, 0, false, &next_position, &fresh_handle_sampler, &fresh_sequence_sampler);
    if (continuation_status < 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not prepare fresh sampler for native sequence continuation", -1));
        return TCL_ERROR;
    }
    ReplaceContextWithNativeSequenceState(state, context.release(), continuation_status == 1, dest,
        next_position, fresh_handle_sampler, &fresh_sequence_sampler);
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)read));
    return TCL_OK;
}

static int Llama_State_Seq_Save_File_Cmd(ClientData cd, Tcl_Interp *interp,
                                         int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 5) { Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceId path tokens"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    int id;
    if (Tcl_GetIntFromObj(interp, objv[2], &id) != TCL_OK) return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, id)) { Tcl_SetObjResult(interp, Tcl_NewStringObj("sequence ID is outside this context's n_seq_max", -1)); return TCL_ERROR; }
    if (state->sequence_fork_pending) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot save sequence state while a fork copy is pending", -1)); return TCL_ERROR; }
    const char *path;
    if (CheckNativeStatePath(interp, objv[3], &path) != TCL_OK) return TCL_ERROR;
    std::vector<llama_token> tokens;
    if (ParseNativeTokens(interp, state, objv[4], (int)llama_n_ctx_seq(state->ctx), &tokens) != TCL_OK) return TCL_ERROR;
    LlamaOperation operation(state);
    const size_t written = llama_state_seq_save_file(state->ctx, path, (llama_seq_id)id,
        tokens.empty() ? NULL : tokens.data(), tokens.size());
    if (!written) { Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp failed to save native sequence-state file", -1)); return TCL_ERROR; }
    if (written > (size_t)std::numeric_limits<Tcl_WideInt>::max()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("native sequence-state file size exceeds Tcl integer range", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewWideIntObj((Tcl_WideInt)written));
    return TCL_OK;
}

static int Llama_State_Seq_Load_File_Cmd(ClientData cd, Tcl_Interp *interp,
                                         int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 4) { Tcl_WrongNumArgs(interp, 1, objv, "handle destinationSequenceId path"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    int dest;
    if (Tcl_GetIntFromObj(interp, objv[2], &dest) != TCL_OK) return TCL_ERROR;
    if (!NativeStateSequenceIdValid(state, dest)) { Tcl_SetObjResult(interp, Tcl_NewStringObj("destination sequence ID is outside this context's n_seq_max", -1)); return TCL_ERROR; }
    if (state->sequence_fork_pending) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Cannot restore sequence state while a fork copy is pending", -1)); return TCL_ERROR; }
    const char *path;
    if (CheckNativeStatePath(interp, objv[3], &path) != TCL_OK) return TCL_ERROR;
    LlamaOperation operation(state);
    NativeContextPtr context = CloneNativeContext(state);
    if (!context) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to clone context for native sequence-file restore", -1)); return TCL_ERROR; }
    try {
        std::vector<llama_token> tokens((size_t)llama_n_ctx_seq(state->ctx));
        size_t count = 0;
        const size_t read = llama_state_seq_load_file(context.get(), path, (llama_seq_id)dest,
            tokens.data(), tokens.size(), &count);
        if (!read || count > tokens.size()) { Tcl_SetObjResult(interp, Tcl_NewStringObj("llama.cpp failed to load native sequence-state file", -1)); return TCL_ERROR; }
        if (read > (size_t)std::numeric_limits<Tcl_WideInt>::max()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("native sequence-state file size exceeds Tcl integer range", -1));
            return TCL_ERROR;
        }
        tokens.resize(count);
        if (!NativeTokensValid(state, tokens)) { Tcl_SetObjResult(interp, Tcl_NewStringObj("native sequence file contains token IDs outside this model vocabulary", -1)); return TCL_ERROR; }
        int next_position = 0;
        llama_sampler *fresh_handle_sampler = NULL;
        std::unique_ptr<SequenceSampling> fresh_sequence_sampler;
        const int continuation_status = PrepareSequenceContinuation(state, context.get(), dest,
            LLAMA_STATE_SEQ_FLAGS_NONE, count, true, &next_position,
            &fresh_handle_sampler, &fresh_sequence_sampler);
        if (continuation_status < 0) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not prepare fresh sampler for native sequence-file continuation", -1));
            return TCL_ERROR;
        }
        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_Obj *token_list = Tcl_NewListObj(0, NULL);
        for (llama_token token : tokens) Tcl_ListObjAppendElement(interp, token_list, Tcl_NewIntObj(token));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("bytes_read", -1), Tcl_NewWideIntObj((Tcl_WideInt)read));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("tokens", -1), token_list);
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("token_count", -1), Tcl_NewWideIntObj((Tcl_WideInt)count));
        ReplaceContextWithNativeSequenceState(state, context.release(), continuation_status == 1, dest,
            next_position, fresh_handle_sampler, &fresh_sequence_sampler);
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
}

struct InitOptions {
    llama_context_params extra = llama_context_default_params();
    bool flash_type_set = false;
    bool devices_set = false;
    bool tensor_split_set = false;
    std::vector<ggml_backend_dev_t> devices;
    std::vector<float> tensor_split;
    std::vector<llama_model_kv_override> overrides;
    int use_extra_bufts, no_host, load_mtp, op_offload, swa_full, kv_unified;
    int split_mode, load_mode, lazy_mode;
    int sequence_sampling;
    int n_seq_max;
    int n_threads;
    int n_threads_batch;
    int n_batch;
    int n_ubatch;
    int n_gpu_layers;
    int main_gpu;
    int check_tensors;
    int offload_kqv;
    int flash_attn;
    InitOptions() : use_extra_bufts(-1), no_host(-1), load_mtp(-1), op_offload(-1), swa_full(-1), kv_unified(-1), split_mode(-1), load_mode(-2), lazy_mode(-1), sequence_sampling(0), n_seq_max(1), n_threads(0), n_threads_batch(0), n_batch(2048),
        n_ubatch(0), n_gpu_layers(-2), main_gpu(-1), check_tensors(-1),
        offload_kqv(-1), flash_attn(-1) {}
};

enum InitOptionScope { INIT_OPTIONS_ALL, INIT_OPTIONS_MODEL, INIT_OPTIONS_CONTEXT };

static int ParseInitOptions(Tcl_Interp *interp, Tcl_Obj *obj, InitOptions *options,
                            InitOptionScope scope = INIT_OPTIONS_ALL,
                            bool embedding_context = false) {
    try {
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
        if (!strcmp(key,"devices")) {
            int n; Tcl_Obj **ids;
            if (Tcl_ListObjGetElements(interp,items[i+1],&n,&ids)!=TCL_OK) return TCL_ERROR;
            if (n>llama_max_devices()) { Tcl_SetObjResult(interp,Tcl_NewStringObj("too many selected devices",-1));return TCL_ERROR; }
            for (int j=0;j<n;++j) {
                int index;
                if(Tcl_GetIntFromObj(interp,ids[j],&index)!=TCL_OK)return TCL_ERROR;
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
        // Context-only scalar fields: defaults come directly from the pinned engine.
        uint32_t *unsigned_target=NULL;
        if(!strcmp(key,"n_outputs_max"))unsigned_target=&options->extra.n_outputs_max;
        if(!strcmp(key,"n_outputs_max_per_seq"))unsigned_target=&options->extra.n_outputs_max_per_seq;
        if(!strcmp(key,"yarn_orig_ctx"))unsigned_target=&options->extra.yarn_orig_ctx;
        if(unsigned_target){
            int value;
            if(Tcl_GetIntFromObj(interp,items[i+1],&value)!=TCL_OK)return TCL_ERROR;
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
            } else if (Tcl_GetIntFromObj(interp, items[i+1], &value) != TCL_OK) {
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
            if (Tcl_GetIntFromObj(interp, items[i + 1], &value) != TCL_OK) return TCL_ERROR;
            if (value < minimum || value > maximum) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("option \"%s\" must be between %d and %d", key, minimum, maximum));
                return TCL_ERROR;
            }
            *target = value;
        }
    }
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

/* Create one independent context handle while retaining its model owner. */
static int CreateContextHandle(Tcl_Interp *interp, LlamaModelOwner *owner,
                               int n_ctx, const InitOptions &init_options,
                               bool embedding_context = false) {
    // The pinned engine mutates shared model metadata for custom YaRN scales.
    // Only a training-scale YaRN context is admissible in this binding.
    const auto &extra=init_options.extra;
    const float training_scale=llama_model_rope_freq_scale_train(owner->model);
    if(extra.rope_freq_scale>0 && extra.rope_freq_scale!=training_scale &&
       (extra.rope_scaling_type==LLAMA_ROPE_SCALING_TYPE_YARN ||
        extra.rope_scaling_type==LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED)){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("custom scale requires explicit none/linear RoPE; YaRN may mutate the shared model in this pinned engine",-1));
        return TCL_ERROR;
    }
    LlamaState *state = (LlamaState *)ckalloc(sizeof(LlamaState));
    memset(state, 0, sizeof(LlamaState));
    state->model_owner = owner;
    ModelOwnerRetainContext(owner);
    state->model = owner->model;
    state->grammar = new (std::nothrow) std::string();
    state->json_schema = new (std::nothrow) std::string();
    state->logit_bias = new (std::nothrow) std::vector<llama_logit_bias>();
    state->dry_sequence_breakers = new (std::nothrow) std::vector<std::string>();
    if (!state->grammar || !state->json_schema || !state->logit_bias ||
        !state->dry_sequence_breakers) {
        LlamaStateFree((char *)state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
        return TCL_ERROR;
    }
    *state->dry_sequence_breakers = {"\n", ":", "\"", "*"};
    state->interp = interp;
    set_defaults(state);
    state->n_ctx = n_ctx;
    state->embedding_context = embedding_context;

    llama_context_params cparams = init_options.extra;
    cparams.n_ctx = n_ctx;
    cparams.n_seq_max = init_options.n_seq_max;
    cparams.n_batch = embedding_context
        ? (uint32_t)std::min<int>(init_options.n_batch, n_ctx)
        : (uint32_t)init_options.n_batch;
    if (init_options.n_ubatch) cparams.n_ubatch = embedding_context
        ? std::min<uint32_t>(init_options.n_ubatch, cparams.n_batch)
        : init_options.n_ubatch;
    else if (cparams.n_ubatch > cparams.n_batch) cparams.n_ubatch = cparams.n_batch;
    if (embedding_context) {
        cparams.embeddings = true;
        cparams.n_seq_max = (uint32_t)init_options.n_seq_max;
    }
    if (init_options.n_threads) cparams.n_threads = init_options.n_threads;
    if (init_options.n_threads_batch) cparams.n_threads_batch = init_options.n_threads_batch;
    if (init_options.offload_kqv >= 0) cparams.offload_kqv = init_options.offload_kqv;
    if (init_options.flash_attn >= 0) cparams.flash_attn_type = init_options.flash_attn ?
        LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if(init_options.op_offload>=0)cparams.op_offload=init_options.op_offload;
    if(init_options.swa_full>=0)cparams.swa_full=init_options.swa_full;
    if(init_options.kv_unified>=0)cparams.kv_unified=init_options.kv_unified;
    state->context_params = cparams;
    state->ctx = llama_init_from_model(state->model, cparams);
    if (!state->ctx) {
        LlamaStateFree((char *)state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create context", -1));
        return TCL_ERROR;
    }

    state->vocab = llama_model_get_vocab(state->model);
    if (!embedding_context && init_options.n_seq_max > 1) {
        try { state->sequence_positions = new std::vector<int>(init_options.n_seq_max, -1); }
        catch (const std::exception &) { state->sequence_positions = NULL; }
        if (!state->sequence_positions) {
            LlamaStateFree((char *)state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1));
            return TCL_ERROR;
        }
        (*state->sequence_positions)[0] = 0;
        if (init_options.sequence_sampling) {
            try { state->sequence_sampling = new std::vector<SequenceSampling *>(init_options.n_seq_max, NULL); }
            catch (const std::exception &) {
                LlamaStateFree((char *)state);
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
            LlamaStateFree((char *)state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
            return TCL_ERROR;
        } catch (...) {
            LlamaStateFree((char *)state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create sampler", -1));
            return TCL_ERROR;
        }
        if (!state->sampler) {
            LlamaStateFree((char *)state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create sampler", -1));
            return TCL_ERROR;
        }
    }

    char handle[64];
    for (;;) {
        unsigned long long id = next_handle_id.load();
        if (id == std::numeric_limits<unsigned long long>::max()) {
            LlamaStateFree((char *)state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle identity space exhausted", -1));
            return TCL_ERROR;
        }
        if (!next_handle_id.compare_exchange_weak(id, id + 1)) continue;
        snprintf(handle, sizeof(handle), "::llama%llu", id);
        if (!Tcl_FindCommand(interp, handle, NULL, TCL_GLOBAL_ONLY)) break;
    }
    state->command = Tcl_CreateObjCommand(interp, handle, LlamaHandleCmd, state, LlamaHandleDelete);
    if (!state->command) {
        LlamaStateFree((char *)state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create context handle", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj(handle, -1));
    return TCL_OK;
}

static LlamaModelOwner *LoadModelOwner(Tcl_Interp *interp, const char *model_path,
                                       const InitOptions &options) {
    try {
    std::unique_ptr<LlamaModelOwner> owner(new LlamaModelOwner(interp,NULL));
    owner->load_devices=options.devices;
    owner->load_devices.push_back(NULL);
    owner->load_tensor_split=options.tensor_split;
    if(options.tensor_split_set)owner->load_tensor_split.resize(llama_max_devices(),0.0f);
    owner->load_overrides=options.overrides;
    owner->load_overrides.push_back(llama_model_kv_override{});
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
    struct llama_model *model = llama_model_load_from_file(model_path, params);
    if (!model) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to load model", -1));
        return NULL;
    }
    owner->model=model;
    return owner.release();
    }catch(const std::exception &error){
        Tcl_SetObjResult(interp,Tcl_NewStringObj(error.what(),-1));return NULL;
    }
}

static int Llama_ModelLoad_Cmd(ClientData cd, Tcl_Interp *interp,
                               int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2 && objc != 4) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Usage: llama::model_load model_path ?-options modelOptions?", -1));
        return TCL_ERROR;
    }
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
        if (ParseInitOptions(interp, objv[3], &options, INIT_OPTIONS_MODEL) != TCL_OK) return TCL_ERROR;
    }
    LlamaModelOwner *owner = LoadModelOwner(interp, model_path, options);
    if (!owner) return TCL_ERROR;
    char handle[64];
    for (;;) {
        unsigned long long id = next_handle_id.load();
        if (id == std::numeric_limits<unsigned long long>::max()) {
            ModelOwnerRelease(owner);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Handle identity space exhausted", -1));
            return TCL_ERROR;
        }
        if (!next_handle_id.compare_exchange_weak(id, id + 1)) continue;
        snprintf(handle, sizeof(handle), "::llamaModel%llu", id);
        if (!Tcl_FindCommand(interp, handle, NULL, TCL_GLOBAL_ONLY)) break;
    }
    owner->command = Tcl_CreateObjCommand(interp, handle, LlamaModelHandleCmd,
                                           owner, LlamaModelHandleDelete);
    if (!owner->command) {
        ModelOwnerRelease(owner);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to create model handle", -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj(handle, -1));
    return TCL_OK;
}

static int Llama_ContextCreate_Cmd(ClientData cd, Tcl_Interp *interp,
                                   int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 2 || objc > 5) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Usage: llama::context_create model_handle ?n_ctx? ?-options contextOptions?", -1));
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner) return TCL_ERROR;
    int n_ctx = 4096;
    int next_arg = 2;
    if (next_arg < objc && strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0) {
        if (Tcl_GetIntFromObj(interp, objv[next_arg], &n_ctx) != TCL_OK) return TCL_ERROR;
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
        if (ParseInitOptions(interp, objv[next_arg + 1], &options,
                             INIT_OPTIONS_CONTEXT) != TCL_OK) return TCL_ERROR;
    }
    return CreateContextHandle(interp, owner, n_ctx, options);
}

/* Create a model-owned context configured for native vector output. Encoder
 * and decoder-only models use different evaluation calls in llama.cpp. */
static int Llama_EmbeddingContextCreate_Cmd(ClientData cd, Tcl_Interp *interp,
                                            int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 2 || objc > 5) {
        Tcl_WrongNumArgs(interp, 1, objv, "model_handle ?n_ctx? ?-options contextOptions?");
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner) return TCL_ERROR;

    const bool encoder = llama_model_has_encoder(owner->model);
    const bool decoder = llama_model_has_decoder(owner->model);
    if (encoder == decoder) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "embedding contexts currently require an encoder-only or decoder-only model", -1));
        return TCL_ERROR;
    }

    const int32_t n_ctx_train = llama_model_n_ctx_train(owner->model);
    if (n_ctx_train <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("model has no usable training context length", -1));
        return TCL_ERROR;
    }
    int n_ctx = n_ctx_train;
    int next_arg = 2;
    if (next_arg < objc && strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0) {
        if (Tcl_GetIntFromObj(interp, objv[next_arg], &n_ctx) != TCL_OK) return TCL_ERROR;
        if (n_ctx < 1 || n_ctx > n_ctx_train) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("n_ctx must be between 1 and the model training context (%d)", n_ctx_train));
            return TCL_ERROR;
        }
        ++next_arg;
    }
    InitOptions options;
    if (next_arg < objc) {
        if (strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0 || next_arg + 2 != objc) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("expected -options contextOptions", -1));
            return TCL_ERROR;
        }
        if (ParseInitOptions(interp, objv[next_arg + 1], &options, INIT_OPTIONS_CONTEXT, true) != TCL_OK)
            return TCL_ERROR;
    }
    if (options.sequence_sampling) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "sequence_sampling is not applicable to embedding contexts", -1));
        return TCL_ERROR;
    }
    if (options.n_seq_max > std::min(options.n_batch, n_ctx)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "embedding n_seq_max cannot exceed the effective n_batch or n_ctx", -1));
        return TCL_ERROR;
    }
    return CreateContextHandle(interp, owner, n_ctx, options, true);
}

/* Tokenize and evaluate one text, then copy the native sequence vector into
 * Tcl-owned values. Context memory is cleared both before and after each call. */
static Tcl_Obj *EmbeddingVectorObjFromData(const float *values, size_t count,
                                           const char *format) {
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

static Tcl_Obj *EmbeddingVectorObj(const std::vector<float> &values,
                                  const char *format) {
    return EmbeddingVectorObjFromData(values.data(), values.size(), format);
}

/* Estimate a first token buffer without overflowing the Tcl int string length. */
static int EmbeddingInitialTokenCapacity(int text_length, int max_tokens) {
    const int reserve = std::min(8, max_tokens);
    const int capacity = text_length >= max_tokens - reserve
        ? max_tokens : text_length + reserve;
    return std::max(1, std::min(max_tokens, capacity));
}

/* The native embedding buffers are invalidated by the next evaluation or
 * memory clear; this guard clears them on every exit after evaluation starts. */
struct EmbeddingMemoryGuard {
    llama_memory_t memory;
    explicit EmbeddingMemoryGuard(llama_context *ctx) : memory(llama_get_memory(ctx)) {
        if (memory) llama_memory_clear(memory, true);
    }
    ~EmbeddingMemoryGuard() {
        if (memory) llama_memory_clear(memory, true);
    }
};

/* Owns arrays allocated by llama_batch_init, including error exits from Tcl. */
struct EmbeddingBatchGuard {
    llama_batch batch;
    explicit EmbeddingBatchGuard(int32_t n_tokens) : batch(llama_batch_init(n_tokens, 0, 1)) {}
    ~EmbeddingBatchGuard() { llama_batch_free(batch); }
};

static int Llama_Embed_Cmd(ClientData cd, Tcl_Interp *interp,
                           int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "embedding_handle text ?-normalize none|l2? ?-format list|f32le? ?-add_special boolean? ?-parse_special boolean?");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state) return TCL_ERROR;
    if (!state->embedding_context) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("llama::embed requires an embedding context", -1));
        return TCL_ERROR;
    }

    const char *normalization = "none";
    const char *format = "list";
    bool add_special = true, parse_special = false;
    bool seen_normalize = false, seen_format = false, seen_add = false, seen_parse = false;
    for (int i = 3; i < objc;) {
        const char *option = Tcl_GetString(objv[i++]);
        if (i >= objc) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("missing value for %s", option));
            return TCL_ERROR;
        }
        if (strcmp(option, "-normalize") == 0) {
            if (seen_normalize) { Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -normalize", -1)); return TCL_ERROR; }
            seen_normalize = true;
            normalization = Tcl_GetString(objv[i++]);
            if (strcmp(normalization, "none") != 0 && strcmp(normalization, "l2") != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-normalize must be none or l2", -1)); return TCL_ERROR;
            }
        } else if (strcmp(option, "-format") == 0) {
            if (seen_format) { Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -format", -1)); return TCL_ERROR; }
            seen_format = true;
            format = Tcl_GetString(objv[i++]);
            if (strcmp(format, "list") != 0 && strcmp(format, "f32le") != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-format must be list or f32le", -1)); return TCL_ERROR;
            }
        } else if (strcmp(option, "-add_special") == 0 || strcmp(option, "-parse_special") == 0) {
            bool *seen = strcmp(option, "-add_special") == 0 ? &seen_add : &seen_parse;
            bool *target = strcmp(option, "-add_special") == 0 ? &add_special : &parse_special;
            if (*seen) { Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate %s", option)); return TCL_ERROR; }
            *seen = true;
            int boolean_value;
            if (Tcl_GetBooleanFromObj(interp, objv[i++], &boolean_value) != TCL_OK) return TCL_ERROR;
            *target = boolean_value != 0;
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown embed option: %s", option));
            return TCL_ERROR;
        }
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
        ? std::numeric_limits<int>::max() : (int)capacity;
    if (max_tokens <= 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding context has no token capacity", -1));
        return TCL_ERROR;
    }
    const int initial_capacity = EmbeddingInitialTokenCapacity(text_length, max_tokens);
    std::vector<llama_token> tokens;
    try { tokens.resize((size_t)initial_capacity); }
    catch (const std::bad_alloc &) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1)); return TCL_ERROR; }
    int32_t token_count = llama_tokenize(state->vocab, text, text_length,
        tokens.data(), (int32_t)tokens.size(), add_special, parse_special);
    if (token_count < 0) {
        const int64_t needed = -(int64_t)token_count;
        if (needed <= 0 || needed > max_tokens) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("input text exceeds embedding context or batch capacity", -1));
            return TCL_ERROR;
        }
        try { tokens.resize((size_t)needed); }
        catch (const std::bad_alloc &) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed", -1)); return TCL_ERROR; }
        token_count = llama_tokenize(state->vocab, text, text_length,
            tokens.data(), (int32_t)tokens.size(), add_special, parse_special);
    }
    if (token_count <= 0 || token_count > max_tokens) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("tokenization produced no tokens or exceeded embedding capacity", -1));
        return TCL_ERROR;
    }
    tokens.resize((size_t)token_count);

    const enum llama_pooling_type pooling = llama_pooling_type(state->ctx);
    if (pooling == LLAMA_POOLING_TYPE_RANK) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("RANK pooling produces reranking scores, not a text embedding vector", -1));
        return TCL_ERROR;
    }
    if (pooling == LLAMA_POOLING_TYPE_NONE) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("pooling_type NONE produces per-token vectors; this command returns one vector per text", -1));
        return TCL_ERROR;
    }
    if (pooling != LLAMA_POOLING_TYPE_MEAN && pooling != LLAMA_POOLING_TYPE_CLS &&
        pooling != LLAMA_POOLING_TYPE_LAST) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding context has no supported sequence pooling type", -1));
        return TCL_ERROR;
    }
    const int dimension = llama_model_n_embd_out(state->model);
    if (dimension <= 0 || (size_t)dimension > std::numeric_limits<size_t>::max() / sizeof(float)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("model reports an invalid embedding dimension", -1));
        return TCL_ERROR;
    }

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
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed while preparing embedding batch", -1));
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
    const bool use_encoder = llama_model_has_encoder(state->model) ||
        !llama_get_causal_attn(state->ctx);
    EmbeddingMemoryGuard memory_guard(state->ctx);
 #ifdef TCLLLAMA_TESTING
    ++tclllama_test_embedding_eval_calls;
#endif
    int native_status = use_encoder
        ? llama_encode(state->ctx, batch) : llama_decode(state->ctx, batch);

    std::vector<float> output;
    if (native_status == 0) {
        float *native_vector = llama_get_embeddings_seq(state->ctx, 0);
        if (native_vector) {
            try { output.assign(native_vector, native_vector + dimension); }
            catch (const std::bad_alloc &) { native_status = -1000; }
        } else {
            native_status = -1001;
        }
    }
    if (native_status != 0) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("embedding evaluation or extraction failed (native status %d)", native_status));
        return TCL_ERROR;
    }
    double norm_squared = 0.0;
    for (float value : output) {
        if (!std::isfinite(value)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("native embedding contains a non-finite value", -1));
            return TCL_ERROR;
        }
        norm_squared += (double)value * (double)value;
    }
    if (strcmp(normalization, "l2") == 0) {
        if (!(norm_squared > 0.0) || !std::isfinite(norm_squared)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("cannot L2-normalize a zero or non-finite embedding", -1));
            return TCL_ERROR;
        }
        const double norm = std::sqrt(norm_squared);
        for (float &value : output) value = (float)((double)value / norm);
    }
    try {
        Tcl_SetObjResult(interp, EmbeddingVectorObj(output, format));
    } catch (const std::exception &error) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

/* Evaluate a collection in one native encode/decode call. Inputs are fully
 * tokenized and capacity-checked before the context's native state is cleared. */
static int Llama_EmbedBatch_Cmd(ClientData cd, Tcl_Interp *interp,
                                int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv,
            "embedding_handle texts ?-normalize none|l2? ?-format list|f32le? ?-add_special boolean? ?-parse_special boolean?");
        return TCL_ERROR;
    }
    LlamaState *state = GetLlamaState(interp, objv[1], false, true);
    if (!state) return TCL_ERROR;
    if (!state->embedding_context) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("llama::embed_batch requires an embedding context", -1));
        return TCL_ERROR;
    }

    const char *normalization = "none";
    const char *format = "list";
    bool add_special = true, parse_special = false;
    bool seen_normalize = false, seen_format = false, seen_add = false, seen_parse = false;
    for (int i = 3; i < objc;) {
        const char *option = Tcl_GetString(objv[i++]);
        if (i >= objc) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("missing value for %s", option));
            return TCL_ERROR;
        }
        if (strcmp(option, "-normalize") == 0) {
            if (seen_normalize) { Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -normalize", -1)); return TCL_ERROR; }
            seen_normalize = true;
            normalization = Tcl_GetString(objv[i++]);
            if (strcmp(normalization, "none") != 0 && strcmp(normalization, "l2") != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-normalize must be none or l2", -1)); return TCL_ERROR;
            }
        } else if (strcmp(option, "-format") == 0) {
            if (seen_format) { Tcl_SetObjResult(interp, Tcl_NewStringObj("duplicate -format", -1)); return TCL_ERROR; }
            seen_format = true;
            format = Tcl_GetString(objv[i++]);
            if (strcmp(format, "list") != 0 && strcmp(format, "f32le") != 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("-format must be list or f32le", -1)); return TCL_ERROR;
            }
        } else if (strcmp(option, "-add_special") == 0 || strcmp(option, "-parse_special") == 0) {
            bool *seen = strcmp(option, "-add_special") == 0 ? &seen_add : &seen_parse;
            bool *target = strcmp(option, "-add_special") == 0 ? &add_special : &parse_special;
            if (*seen) { Tcl_SetObjResult(interp, Tcl_ObjPrintf("duplicate %s", option)); return TCL_ERROR; }
            *seen = true;
            int boolean_value;
            if (Tcl_GetBooleanFromObj(interp, objv[i++], &boolean_value) != TCL_OK) return TCL_ERROR;
            *target = boolean_value != 0;
        } else {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("unknown embed_batch option: %s", option));
            return TCL_ERROR;
        }
    }

    int n_texts = 0;
    Tcl_Obj **text_objects = NULL;
    if (Tcl_ListObjGetElements(interp, objv[2], &n_texts, &text_objects) != TCL_OK) return TCL_ERROR;
    if (n_texts == 0) {
        Tcl_SetObjResult(interp, Tcl_NewListObj(0, NULL));
        return TCL_OK;
    }
    const uint32_t n_seq_max = llama_n_seq_max(state->ctx);
    if (n_texts > (int)n_seq_max) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("batch has %d texts but context n_seq_max is %u", n_texts, n_seq_max));
        return TCL_ERROR;
    }
    const enum llama_pooling_type pooling = llama_pooling_type(state->ctx);
    if (pooling == LLAMA_POOLING_TYPE_RANK) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("RANK pooling produces reranking scores, not text embedding vectors", -1));
        return TCL_ERROR;
    }
    if (pooling == LLAMA_POOLING_TYPE_NONE) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("pooling_type NONE produces per-token vectors; this command returns one vector per text", -1));
        return TCL_ERROR;
    }
    if (pooling != LLAMA_POOLING_TYPE_MEAN && pooling != LLAMA_POOLING_TYPE_CLS &&
        pooling != LLAMA_POOLING_TYPE_LAST) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding context has no supported sequence pooling type", -1));
        return TCL_ERROR;
    }
    const int dimension = llama_model_n_embd_out(state->model);
    if (dimension <= 0 || (size_t)dimension > std::numeric_limits<size_t>::max() / sizeof(float)) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("model reports an invalid embedding dimension", -1));
        return TCL_ERROR;
    }

    uint32_t per_sequence_capacity = std::min<uint32_t>(llama_n_ctx(state->ctx), llama_n_ctx_seq(state->ctx));
    per_sequence_capacity = std::min<uint32_t>(per_sequence_capacity, llama_n_batch(state->ctx));
    per_sequence_capacity = std::min<uint32_t>(per_sequence_capacity, llama_n_ubatch(state->ctx));
    uint32_t total_capacity = std::min<uint32_t>(llama_n_ctx(state->ctx), llama_n_batch(state->ctx));
    total_capacity = std::min<uint32_t>(total_capacity, llama_n_ubatch(state->ctx));
    if (per_sequence_capacity == 0 || total_capacity == 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding context has no batch capacity", -1));
        return TCL_ERROR;
    }

    std::vector<std::vector<llama_token> > token_lists;
    std::vector<llama_seq_id> sequence_storage;
    std::vector<float> outputs;
    try {
        token_lists.resize((size_t)n_texts);
        sequence_storage.resize((size_t)n_texts);
        if ((size_t)n_texts > std::numeric_limits<size_t>::max() / (size_t)dimension) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding result size overflows size_t", -1));
            return TCL_ERROR;
        }
        outputs.resize((size_t)n_texts * (size_t)dimension);
    } catch (const std::bad_alloc &) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed while preparing embedding batch", -1));
        return TCL_ERROR;
    }
    size_t total_tokens = 0;
    for (int i = 0; i < n_texts; ++i) {
        int text_length = 0;
        const char *text = Tcl_GetStringFromObj(text_objects[i], &text_length);
        if (text_length <= 0) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("embedding text at index %d must not be empty", i));
            return TCL_ERROR;
        }
        int max_tokens = per_sequence_capacity > (uint32_t)std::numeric_limits<int>::max()
            ? std::numeric_limits<int>::max() : (int)per_sequence_capacity;
        int initial_capacity = EmbeddingInitialTokenCapacity(text_length, max_tokens);
        try { token_lists[(size_t)i].resize((size_t)initial_capacity); }
        catch (const std::bad_alloc &) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed while tokenizing embedding batch", -1)); return TCL_ERROR; }
        int32_t count = llama_tokenize(state->vocab, text, text_length,
            token_lists[(size_t)i].data(), (int32_t)token_lists[(size_t)i].size(), add_special, parse_special);
        if (count < 0) {
            int64_t needed = -(int64_t)count;
            if (needed <= 0 || needed > max_tokens) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("text at index %d exceeds per-sequence embedding capacity", i));
                return TCL_ERROR;
            }
            try { token_lists[(size_t)i].resize((size_t)needed); }
            catch (const std::bad_alloc &) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Memory allocation failed while tokenizing embedding batch", -1)); return TCL_ERROR; }
            count = llama_tokenize(state->vocab, text, text_length,
                token_lists[(size_t)i].data(), (int32_t)token_lists[(size_t)i].size(), add_special, parse_special);
        }
        if (count <= 0 || count > max_tokens) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("tokenization at index %d failed or exceeded per-sequence capacity", i));
            return TCL_ERROR;
        }
        token_lists[(size_t)i].resize((size_t)count);
        if (total_tokens > (size_t)total_capacity - (size_t)count) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                "combined batch needs more than the context's %u-token n_ctx/n_batch/n_ubatch capacity; automatic sub-batching is disabled",
                total_capacity));
            return TCL_ERROR;
        }
        total_tokens += (size_t)count;
        sequence_storage[(size_t)i] = (llama_seq_id)i;
    }
    if (total_tokens > (size_t)std::numeric_limits<int32_t>::max()) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("embedding batch exceeds native int32 token capacity", -1));
        return TCL_ERROR;
    }

    LlamaOperation operation(state);
    EmbeddingBatchGuard batch_guard((int32_t)total_tokens);
    llama_batch &batch = batch_guard.batch;
    if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("llama_batch_init failed to allocate native batch arrays", -1));
        return TCL_ERROR;
    }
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
    const bool use_encoder = llama_model_has_encoder(state->model) ||
        !llama_get_causal_attn(state->ctx);
    EmbeddingMemoryGuard memory_guard(state->ctx);
 #ifdef TCLLLAMA_TESTING
    ++tclllama_test_embedding_eval_calls;
#endif
    const int native_status = use_encoder
        ? llama_encode(state->ctx, batch) : llama_decode(state->ctx, batch);
    if (native_status != 0) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("native embedding batch evaluation failed (status %d)", native_status));
        return TCL_ERROR;
    }
    for (int i = 0; i < n_texts; ++i) {
        float *native_vector = llama_get_embeddings_seq(state->ctx, (llama_seq_id)i);
        if (!native_vector) {
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("native embedding output is missing for batch sequence %d", i));
            return TCL_ERROR;
        }
        std::copy(native_vector, native_vector + dimension,
                  outputs.begin() + (size_t)i * (size_t)dimension);
    }
    for (int i = 0; i < n_texts; ++i) {
        float *begin = outputs.data() + (size_t)i * (size_t)dimension;
        double norm_squared = 0.0;
        for (int j = 0; j < dimension; ++j) {
            if (!std::isfinite(begin[j])) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("native embedding for batch sequence %d contains a non-finite value", i));
                return TCL_ERROR;
            }
            norm_squared += (double)begin[j] * (double)begin[j];
        }
        if (strcmp(normalization, "l2") == 0) {
            if (!(norm_squared > 0.0) || !std::isfinite(norm_squared)) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("cannot L2-normalize zero or non-finite batch embedding %d", i));
                return TCL_ERROR;
            }
            const double norm = std::sqrt(norm_squared);
            for (int j = 0; j < dimension; ++j) begin[j] = (float)((double)begin[j] / norm);
        }
    }
    Tcl_Obj *result = Tcl_NewListObj(0, NULL);
    try {
        for (int i = 0; i < n_texts; ++i) {
            Tcl_ListObjAppendElement(interp, result, EmbeddingVectorObjFromData(
                outputs.data() + (size_t)i * (size_t)dimension,
                (size_t)dimension, format));
        }
    } catch (const std::exception &error) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(error.what(), -1));
        return TCL_ERROR;
    }
    Tcl_SetObjResult(interp, result);
    return TCL_OK;
}

static int Llama_Init_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 2 || objc > 5) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::init model_path ?n_ctx? ?-options dict?", -1));
        return TCL_ERROR;
    }
    const char *model_path = Tcl_GetString(objv[1]);
    if (!model_path[0]) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("model_path must not be empty", -1));
        return TCL_ERROR;
    }
    int n_ctx = 4096;
    int next_arg = 2;
    if (next_arg < objc && strcmp(Tcl_GetString(objv[next_arg]), "-options") != 0) {
        if (Tcl_GetIntFromObj(interp, objv[next_arg], &n_ctx) != TCL_OK) return TCL_ERROR;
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
        if (ParseInitOptions(interp, objv[next_arg + 1], &options) != TCL_OK) return TCL_ERROR;
    }
    LlamaModelOwner *owner = LoadModelOwner(interp, model_path, options);
    if (!owner) return TCL_ERROR;
    int result = CreateContextHandle(interp, owner, n_ctx, options);
    ModelOwnerRelease(owner);  /* Drop the temporary reference used by init. */
    return result;
}

static int Llama_Free_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Usage: llama::free handle", -1));
        return TCL_ERROR;
    }
    
    LlamaState *state = GetLlamaState(interp, objv[1], true, true);
    if (!state) return TCL_ERROR;
    Tcl_DeleteCommandFromToken(interp, state->command);
    return TCL_OK;
}

static int Llama_ContextFree_Cmd(ClientData cd, Tcl_Interp *interp,
                                 int objc, Tcl_Obj *const objv[]) {
    return Llama_Free_Cmd(cd, interp, objc, objv);
}

static int Llama_ModelFree_Cmd(ClientData cd, Tcl_Interp *interp,
                               int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "model_handle");
        return TCL_ERROR;
    }
    LlamaModelOwner *owner = GetLlamaModelOwner(interp, objv[1]);
    if (!owner) return TCL_ERROR;
    if (owner->context_count != 0 || owner->references != 1) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "Cannot free model while contexts or adapters still reference it", -1));
        return TCL_ERROR;
    }
    Tcl_DeleteCommandFromToken(interp, owner->command);
    return TCL_OK;
}

/* Temporary Tcl values must also be released if a C++ allocation throws. */
struct ScopedTclValue {
    Tcl_Obj *obj;
    explicit ScopedTclValue(Tcl_Obj *value) : obj(value) { Tcl_IncrRefCount(obj); }
    ~ScopedTclValue() { Tcl_DecrRefCount(obj); }
};

/* LoRA ownership is interpreter-local; context attachments survive command deletion. */
static LoraOwner *GetLora(Tcl_Interp *interp,Tcl_Obj *obj) {
    Tcl_CmdInfo info;
    if (Tcl_GetCommandInfo(interp,Tcl_GetString(obj),&info) && info.objProc==LoraHandleCmd) return (LoraOwner *)info.objClientData;
    Tcl_SetObjResult(interp,Tcl_NewStringObj("invalid LoRA handle",-1)); return NULL;
}
static int Llama_Lora_Cmd(ClientData,Tcl_Interp *interp,int objc,Tcl_Obj *const objv[]) {
    if(objc<3){Tcl_WrongNumArgs(interp,1,objv,"load|free|info|apply handle ?args?");return TCL_ERROR;}
    const char *op=Tcl_GetString(objv[1]);
    try {
        if(!strcmp(op,"load") && objc==4){
            LlamaModelOwner *m=GetLlamaModelOwner(interp,objv[2]);if(!m)return TCL_ERROR;
            std::unique_ptr<LoraOwner> a(new LoraOwner{m,NULL,1});
            a->adapter=llama_adapter_lora_init(m->model,Tcl_GetString(objv[3]));
            if(!a->adapter){Tcl_SetObjResult(interp,Tcl_NewStringObj("native LoRA load failed",-1));return TCL_ERROR;}
            std::unique_ptr<llama_adapter_lora,NativeLoraDeleter> guard(a->adapter);
            static uint64_t serial=0;std::string name;
            do { name="::llama::lora_"+std::to_string(++serial); } while(Tcl_FindCommand(interp,name.c_str(),NULL,0));
            guard.release();
            ++m->references;
            Tcl_CreateObjCommand(interp,name.c_str(),LoraHandleCmd,a.release(),DeleteLora);
            Tcl_SetObjResult(interp,Tcl_NewStringObj(name.c_str(),-1));return TCL_OK;
        }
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
            std::unique_ptr<llama_context,decltype(&llama_free)> replacement(CreateConfiguredContext(state),llama_free);
            if(!replacement) {Tcl_SetObjResult(interp,Tcl_NewStringObj("could not prepare replacement context",-1));return TCL_ERROR;}
            if(llama_set_adapters_lora(replacement.get(),native.data(),native.size(),scales.data())!=0){Tcl_SetObjResult(interp,Tcl_NewStringObj("native adapter application failed",-1));return TCL_ERROR;}
            for(auto &a:*next)++a.first->refs;
            llama_context *old=state->ctx; state->ctx=replacement.release(); llama_free(old);
            if(state->adapters){for(auto &a:*state->adapters)ReleaseLora(a.first);delete state->adapters;}
            state->adapters=next.release();
            return TCL_OK;
        }
        LoraOwner *a=GetLora(interp,objv[2]);if(!a)return TCL_ERROR;
        if(a->model->busy){Tcl_SetObjResult(interp,Tcl_NewStringObj("model is busy",-1));return TCL_ERROR;}
        if(!strcmp(op,"free") && objc==3){
            if(a->refs!=1){Tcl_SetObjResult(interp,Tcl_NewStringObj("adapter is attached to contexts",-1));return TCL_ERROR;}
            Tcl_DeleteCommand(interp,Tcl_GetString(objv[2]));return TCL_OK;
        }
        if(!strcmp(op,"info") && objc==3){
            uint64_t count=llama_adapter_get_alora_n_invocation_tokens(a->adapter);
            const llama_token *ids=llama_adapter_get_alora_invocation_tokens(a->adapter);
            if(count>(uint64_t)std::numeric_limits<int>::max()){Tcl_SetObjResult(interp,Tcl_NewStringObj("invocation tokens exceed Tcl limits",-1));return TCL_ERROR;}
            ScopedTclValue result(Tcl_NewDictObj());
            Tcl_Obj *d=result.obj,*tokens=Tcl_NewListObj(0,NULL);
            for(uint64_t i=0;i<count;++i)Tcl_ListObjAppendElement(interp,tokens,Tcl_NewIntObj(ids[i]));
            Tcl_DictObjPut(interp,d,Tcl_NewStringObj("invocation_tokens",-1),tokens);
            Tcl_Obj *meta=Tcl_NewDictObj();
            Tcl_DictObjPut(interp,d,Tcl_NewStringObj("metadata",-1),meta);
            for(int i=0;i<llama_adapter_meta_count(a->adapter);++i){
                int k=llama_adapter_meta_key_by_index(a->adapter,i,NULL,0),v=llama_adapter_meta_val_str_by_index(a->adapter,i,NULL,0);
                if(k<0||v<0)continue;
                std::vector<char>kb(k+1),vb(v+1);
                llama_adapter_meta_key_by_index(a->adapter,i,kb.data(),kb.size());llama_adapter_meta_val_str_by_index(a->adapter,i,vb.data(),vb.size());
                Tcl_DictObjPut(interp,meta,Tcl_NewStringObj(kb.data(),k),Tcl_NewStringObj(vb.data(),v));
            }
            Tcl_DictObjPut(interp,d,Tcl_NewStringObj("metadata",-1),meta);Tcl_SetObjResult(interp,d);return TCL_OK;
        }
    }catch(const std::exception &e){Tcl_SetObjResult(interp,Tcl_NewStringObj(e.what(),-1));return TCL_ERROR;}
    Tcl_SetObjResult(interp,Tcl_NewStringObj("invalid lora operation or arguments",-1));return TCL_ERROR;
}

/* Context controls use the existing busy/model guard and retain no Tcl objects. */
static int Llama_ContextControl_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc < 3) { Tcl_WrongNumArgs(interp, 1, objv, "handle threads|synchronize|causal_attn|control_vector ?args?"); return TCL_ERROR; }
    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    const char *op = Tcl_GetString(objv[2]);
    if (strcmp(op, "causal_attn") == 0 && objc == 3) {
        Tcl_SetObjResult(interp,Tcl_NewBooleanObj(llama_get_causal_attn(state->ctx)));return TCL_OK;
    }
    if (strcmp(op, "synchronize") == 0 && objc == 3) {
        llama_synchronize(state->ctx); return TCL_OK;
    }
    if (strcmp(op, "threads") == 0 && (objc == 3 || objc == 5)) {
        if (objc == 5) {
            int a, b;
            if (Tcl_GetIntFromObj(interp,objv[3],&a) != TCL_OK || Tcl_GetIntFromObj(interp,objv[4],&b) != TCL_OK) return TCL_ERROR;
            if (a < 1 || a > 256 || b < 1 || b > 256) { Tcl_SetObjResult(interp,Tcl_NewStringObj("threads must be between 1 and 256",-1)); return TCL_ERROR; }
            llama_set_n_threads(state->ctx,a,b);
            state->context_params.n_threads=a; state->context_params.n_threads_batch=b;
        }
        Tcl_Obj *items[] = {Tcl_NewIntObj(llama_n_threads(state->ctx)), Tcl_NewIntObj(llama_n_threads_batch(state->ctx))};
        Tcl_SetObjResult(interp,Tcl_NewListObj(2,items)); return TCL_OK;
    }
    if (strcmp(op,"control_vector") == 0 && (objc == 4 || objc == 6)) {
        if (state->native_state_only || state->sequence_fork_pending || state->snapshot) {
            Tcl_SetObjResult(interp,Tcl_NewStringObj("control vector changes require synchronized memory and no snapshot or pending fork",-1)); return TCL_ERROR;
        }
        for (uint32_t i=0;i<llama_n_seq_max(state->ctx);++i) {
            if (llama_memory_seq_pos_max(llama_get_memory(state->ctx),i) >= 0) {
                Tcl_SetObjResult(interp,Tcl_NewStringObj("clear_cache before changing control vectors",-1)); return TCL_ERROR;
            }
        }
        int count; Tcl_Obj **items;
        if (Tcl_ListObjGetElements(interp,objv[3],&count,&items) != TCL_OK) return TCL_ERROR;
        const int layers=llama_model_n_layer(state->model), dim=llama_model_n_embd(state->model);
        int first=1,last=layers-1;
        if (objc == 6 && (Tcl_GetIntFromObj(interp,objv[4],&first) != TCL_OK || Tcl_GetIntFromObj(interp,objv[5],&last) != TCL_OK)) return TCL_ERROR;
        if ((count && (size_t)count != (size_t)dim*(layers-1)) || first < 1 || last < first || last >= layers) {
            Tcl_SetObjResult(interp,Tcl_NewStringObj("expected n_embd * (n_layer - 1) floats and layers 1 <= first <= last < n_layer",-1)); return TCL_ERROR;
        }
        try {
            std::unique_ptr<std::vector<float> > data(new std::vector<float>(count));
            for (int i=0;i<count;++i) {
                double value;
                if (Tcl_GetDoubleFromObj(interp,items[i],&value) != TCL_OK) return TCL_ERROR;
                if (!std::isfinite(value) || fabs(value)>std::numeric_limits<float>::max()) { Tcl_SetObjResult(interp,Tcl_NewStringObj("control values must be finite float32 numbers",-1)); return TCL_ERROR; }
                (*data)[i]=(float)value;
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
        } catch (const std::exception &e) { Tcl_SetObjResult(interp,Tcl_NewStringObj(e.what(),-1)); return TCL_ERROR; }
    }
    Tcl_SetObjResult(interp,Tcl_NewStringObj("invalid context_control operation or arguments",-1)); return TCL_ERROR;
}

/* Scalar metadata API: dynamic buffers preserve complete native strings. */
static int Llama_ModelMeta_Cmd(ClientData cd,Tcl_Interp *interp,int objc,Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3 && objc != 4) { Tcl_WrongNumArgs(interp,1,objv,"model_handle count|keys|get|index ?keyOrIndex?"); return TCL_ERROR; }
    LlamaModelOwner *owner=GetLlamaModelOwner(interp,objv[1]); if (!owner) return TCL_ERROR;
    const char *op=Tcl_GetString(objv[2]); int count=llama_model_meta_count(owner->model);
    if (!strcmp(op,"count") && objc==3) { Tcl_SetObjResult(interp,Tcl_NewIntObj(count)); return TCL_OK; }
    try {
        auto value=[&](int index,bool key) -> Tcl_Obj * {
            int n= key ? llama_model_meta_key_by_index(owner->model,index,NULL,0) : llama_model_meta_val_str_by_index(owner->model,index,NULL,0);
            if(n<0) return Tcl_NewStringObj("",0);
            std::vector<char> b((size_t)n+1);
            if(key) llama_model_meta_key_by_index(owner->model,index,b.data(),b.size()); else llama_model_meta_val_str_by_index(owner->model,index,b.data(),b.size());
            return Tcl_NewStringObj(b.data(),n);
        };
        if (!strcmp(op,"keys") && objc==3) {
            ScopedTclValue result(Tcl_NewListObj(0,NULL)); Tcl_Obj *list=result.obj; for(int i=0;i<count;++i) Tcl_ListObjAppendElement(interp,list,value(i,true)); Tcl_SetObjResult(interp,list); return TCL_OK;
        }
        if (!strcmp(op,"index") && objc==4) {
            int i; if(Tcl_GetIntFromObj(interp,objv[3],&i)!=TCL_OK)return TCL_ERROR;
            if(i<0||i>=count){Tcl_SetObjResult(interp,Tcl_NewStringObj("metadata index out of range",-1));return TCL_ERROR;}
            Tcl_Obj *pair[]={value(i,true),value(i,false)};Tcl_SetObjResult(interp,Tcl_NewListObj(2,pair));return TCL_OK;
        }
        if (!strcmp(op,"get") && objc==4) {
            const char *key=Tcl_GetString(objv[3]);int n=llama_model_meta_val_str(owner->model,key,NULL,0);
            if(n<0){Tcl_SetObjResult(interp,Tcl_NewStringObj("metadata key absent or not scalar",-1));return TCL_ERROR;}
            std::vector<char>b((size_t)n+1);llama_model_meta_val_str(owner->model,key,b.data(),b.size());Tcl_SetObjResult(interp,Tcl_NewStringObj(b.data(),n));return TCL_OK;
        }
    } catch(const std::exception &e){Tcl_SetObjResult(interp,Tcl_NewStringObj(e.what(),-1));return TCL_ERROR;}
    Tcl_SetObjResult(interp,Tcl_NewStringObj("invalid model_meta operation or arguments",-1));return TCL_ERROR;
}

/* GGUF handles are interpreter-local commands and own parsed metadata only. */
static std::atomic<unsigned long long> next_gguf_handle_id(1);

static int GgufHandleCmd(ClientData, Tcl_Interp *interp, int, Tcl_Obj *const[]) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj("GGUF handle is not directly callable", -1));
    return TCL_ERROR;
}

static void GgufHandleDelete(ClientData data) {
    GgufOwner *owner = (GgufOwner *)data;
    delete owner;
}

static GgufOwner *GetGgufOwner(Tcl_Interp *interp, Tcl_Obj *name) {
    Tcl_Command command = Tcl_GetCommandFromObj(interp, name);
    Tcl_CmdInfo info;
    if (command && Tcl_GetCommandInfoFromToken(command, &info) &&
        info.isNativeObjectProc && info.objProc == GgufHandleCmd &&
        info.deleteProc == GgufHandleDelete && info.objClientData &&
        info.deleteData == info.objClientData) {
        GgufOwner *owner = (GgufOwner *)info.objClientData;
        if (owner->interp == interp && owner->command == command && owner->gguf) {
            return owner;
        }
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid GGUF handle", -1));
    return NULL;
}

static const char *GgufTypeName(enum gguf_type type) {
    switch (type) {
        case GGUF_TYPE_UINT8: return "uint8";
        case GGUF_TYPE_INT8: return "int8";
        case GGUF_TYPE_UINT16: return "uint16";
        case GGUF_TYPE_INT16: return "int16";
        case GGUF_TYPE_UINT32: return "uint32";
        case GGUF_TYPE_INT32: return "int32";
        case GGUF_TYPE_FLOAT32: return "float32";
        case GGUF_TYPE_BOOL: return "bool";
        case GGUF_TYPE_STRING: return "string";
        case GGUF_TYPE_ARRAY: return "array";
        case GGUF_TYPE_UINT64: return "uint64";
        case GGUF_TYPE_INT64: return "int64";
        case GGUF_TYPE_FLOAT64: return "float64";
        default: return NULL;
    }
}

static bool GgufTclObjectHasNul(Tcl_Obj *obj) {
    int length = 0;
    const Tcl_UniChar *characters = Tcl_GetUnicodeFromObj(obj, &length);
    for (int i = 0; i < length; ++i) {
        if (characters[i] == 0) return true;
    }
    return false;
}

static Tcl_Obj *GgufUInt64Obj(uint64_t value) {
    const std::string decimal = std::to_string(value);
    return Tcl_NewStringObj(decimal.data(), (int)decimal.size());
}

static Tcl_Obj *GgufSizeObj(size_t value) {
    return GgufUInt64Obj((uint64_t)value);
}

static void GgufReadArrayElement(const void *data, size_t index, size_t size, void *value) {
    memcpy(value, (const unsigned char *)data + index * size, size);
}

static Tcl_Obj *GgufScalarValue(const struct gguf_context *gguf, int64_t key_id,
                               enum gguf_type type) {
    switch (type) {
        case GGUF_TYPE_UINT8: return Tcl_NewIntObj(gguf_get_val_u8(gguf, key_id));
        case GGUF_TYPE_INT8: return Tcl_NewIntObj(gguf_get_val_i8(gguf, key_id));
        case GGUF_TYPE_UINT16: return Tcl_NewIntObj(gguf_get_val_u16(gguf, key_id));
        case GGUF_TYPE_INT16: return Tcl_NewIntObj(gguf_get_val_i16(gguf, key_id));
        case GGUF_TYPE_UINT32: return Tcl_NewWideIntObj((Tcl_WideInt)gguf_get_val_u32(gguf, key_id));
        case GGUF_TYPE_INT32: return Tcl_NewIntObj(gguf_get_val_i32(gguf, key_id));
        case GGUF_TYPE_FLOAT32: return Tcl_NewDoubleObj((double)gguf_get_val_f32(gguf, key_id));
        case GGUF_TYPE_BOOL: return Tcl_NewBooleanObj(gguf_get_val_bool(gguf, key_id));
        case GGUF_TYPE_STRING: {
            const char *value = gguf_get_val_str(gguf, key_id);
            return value ? Tcl_NewStringObj(value, -1) : NULL;
        }
        case GGUF_TYPE_UINT64: return GgufUInt64Obj(gguf_get_val_u64(gguf, key_id));
        case GGUF_TYPE_INT64: return Tcl_NewWideIntObj((Tcl_WideInt)gguf_get_val_i64(gguf, key_id));
        case GGUF_TYPE_FLOAT64: return Tcl_NewDoubleObj(gguf_get_val_f64(gguf, key_id));
        default: return NULL;
    }
}

static Tcl_Obj *GgufArrayElement(const void *data, enum gguf_type type, size_t index) {
    switch (type) {
        case GGUF_TYPE_UINT8: { uint8_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewIntObj(v); }
        case GGUF_TYPE_INT8: { int8_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewIntObj(v); }
        case GGUF_TYPE_UINT16: { uint16_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewIntObj(v); }
        case GGUF_TYPE_INT16: { int16_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewIntObj(v); }
        case GGUF_TYPE_UINT32: { uint32_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewWideIntObj((Tcl_WideInt)v); }
        case GGUF_TYPE_INT32: { int32_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewIntObj(v); }
        case GGUF_TYPE_FLOAT32: { float v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewDoubleObj((double)v); }
        case GGUF_TYPE_BOOL: { int8_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewBooleanObj(v != 0); }
        case GGUF_TYPE_UINT64: { uint64_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return GgufUInt64Obj(v); }
        case GGUF_TYPE_INT64: { int64_t v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewWideIntObj((Tcl_WideInt)v); }
        case GGUF_TYPE_FLOAT64: { double v; GgufReadArrayElement(data,index,sizeof(v),&v); return Tcl_NewDoubleObj(v); }
        default: return NULL;
    }
}

static int GgufParseRange(Tcl_Interp *interp, int objc, Tcl_Obj *const objv[],
                          int first_option, Tcl_WideInt *offset, Tcl_WideInt *limit,
                          bool *range_specified) {
    bool saw_offset = false;
    bool saw_limit = false;
    *offset = 0;
    *limit = 100;
    *range_specified = false;
    if ((objc - first_option) % 2 != 0) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("options must be -offset value and/or -limit value", -1));
        return TCL_ERROR;
    }
    for (int i = first_option; i < objc; i += 2) {
        const char *option = Tcl_GetString(objv[i]);
        Tcl_WideInt value;
        if (Tcl_GetWideIntFromObj(interp, objv[i + 1], &value) != TCL_OK) return TCL_ERROR;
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
        Tcl_SetObjResult(interp, Tcl_NewStringObj("limit cannot exceed 10000 values per query", -1));
        return TCL_ERROR;
    }
    return TCL_OK;
}

/* Open one GGUF metadata index without loading model tensor storage. */
static int Llama_GgufOpen_Cmd(ClientData, Tcl_Interp *interp, int objc,
                              Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "path");
        return TCL_ERROR;
    }
    if (GgufTclObjectHasNul(objv[1])) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("GGUF path cannot contain NUL", -1));
        return TCL_ERROR;
    }
    if (Tcl_FSConvertToPathType(interp, objv[1]) != TCL_OK) return TCL_ERROR;
    const char *native_path = (const char *)Tcl_FSGetNativePath(objv[1]);
    if (!native_path) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("could not convert GGUF path", -1));
        return TCL_ERROR;
    }
    struct gguf_init_params params = { true, NULL };
    struct gguf_context *gguf = gguf_init_from_file(native_path, params);
    if (!gguf) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("failed to open or parse GGUF metadata", -1));
        return TCL_ERROR;
    }
    std::unique_ptr<GgufOwner> owner(new (std::nothrow) GgufOwner{interp, NULL, gguf});
    if (!owner) {
        gguf_free(gguf);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("memory allocation failed", -1));
        return TCL_ERROR;
    }
    std::string handle;
    for (;;) {
        const unsigned long long id = next_gguf_handle_id.fetch_add(1);
        if (id == std::numeric_limits<unsigned long long>::max()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("GGUF handle identity space exhausted", -1));
            return TCL_ERROR;
        }
        handle = "::llama::gguf" + std::to_string(id);
        if (!Tcl_FindCommand(interp, handle.c_str(), NULL, TCL_GLOBAL_ONLY)) break;
    }
    owner->command = Tcl_CreateObjCommand(interp, handle.c_str(), GgufHandleCmd,
                                           owner.get(), GgufHandleDelete);
    if (!owner->command) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("failed to create GGUF handle", -1));
        return TCL_ERROR;
    }
    owner.release();
    Tcl_SetObjResult(interp, Tcl_NewStringObj(handle.data(), (int)handle.size()));
    return TCL_OK;
}

/* Release a metadata handle; interpreter teardown invokes the same delete proc. */
static int Llama_GgufClose_Cmd(ClientData, Tcl_Interp *interp, int objc,
                               Tcl_Obj *const objv[]) {
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "gguf_handle");
        return TCL_ERROR;
    }
    GgufOwner *owner = GetGgufOwner(interp, objv[1]);
    if (!owner) return TCL_ERROR;
    Tcl_DeleteCommandFromToken(interp, owner->command);
    return TCL_OK;
}

/* Read immutable file metadata with native types and bounded array slices. */
static int Llama_Gguf_Cmd(ClientData, Tcl_Interp *interp, int objc,
                          Tcl_Obj *const objv[]) {
    if (objc < 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "gguf_handle info|keys|get ?key? ?-offset value? ?-limit value?");
        return TCL_ERROR;
    }
    GgufOwner *owner = GetGgufOwner(interp, objv[1]);
    if (!owner) return TCL_ERROR;
    const char *operation = Tcl_GetString(objv[2]);
    const int64_t key_count = gguf_get_n_kv(owner->gguf);
    try {
        if (!strcmp(operation, "info") && objc == 3) {
            Tcl_Obj *result = Tcl_NewDictObj();
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("version", -1),
                           Tcl_NewWideIntObj((Tcl_WideInt)gguf_get_version(owner->gguf)));
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("alignment", -1),
                           GgufSizeObj(gguf_get_alignment(owner->gguf)));
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("key_count", -1),
                           Tcl_NewWideIntObj((Tcl_WideInt)key_count));
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("tensor_count", -1),
                           Tcl_NewWideIntObj((Tcl_WideInt)gguf_get_n_tensors(owner->gguf)));
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("data_offset", -1),
                           GgufSizeObj(gguf_get_data_offset(owner->gguf)));
            Tcl_SetObjResult(interp, result);
            return TCL_OK;
        }
        if (!strcmp(operation, "keys")) {
            Tcl_WideInt offset, limit;
            bool range_specified;
            if (GgufParseRange(interp, objc, objv, 3, &offset, &limit, &range_specified) != TCL_OK) return TCL_ERROR;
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
                if (!key) throw std::runtime_error("GGUF returned a null metadata key");
                Tcl_ListObjAppendElement(interp, list, Tcl_NewStringObj(key, -1));
            }
            Tcl_SetObjResult(interp, list);
            return TCL_OK;
        }
        if (!strcmp(operation, "get") && objc >= 4) {
            if (GgufTclObjectHasNul(objv[3])) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("GGUF keys cannot contain NUL", -1));
                return TCL_ERROR;
            }
            const char *key = Tcl_GetString(objv[3]);
            Tcl_WideInt offset, limit;
            bool range_specified;
            if (GgufParseRange(interp, objc, objv, 4, &offset, &limit, &range_specified) != TCL_OK) return TCL_ERROR;
            const int64_t key_id = gguf_find_key(owner->gguf, key);
            if (key_id < 0 || key_id >= key_count) {
                Tcl_SetObjResult(interp, Tcl_ObjPrintf("GGUF key not found: %s", key));
                return TCL_ERROR;
            }
            const enum gguf_type type = gguf_get_kv_type(owner->gguf, key_id);
            const char *type_name = GgufTypeName(type);
            if (!type_name) throw std::runtime_error("GGUF contains an unsupported metadata type");
            if (type != GGUF_TYPE_ARRAY) {
                if (range_specified) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("-offset and -limit apply only to arrays", -1));
                    return TCL_ERROR;
                }
                Tcl_Obj *value = GgufScalarValue(owner->gguf, key_id, type);
                if (!value) throw std::runtime_error("GGUF scalar type has no safe Tcl representation");
                Tcl_Obj *result = Tcl_NewDictObj();
                Tcl_DictObjPut(interp, result, Tcl_NewStringObj("type", -1), Tcl_NewStringObj(type_name, -1));
                Tcl_DictObjPut(interp, result, Tcl_NewStringObj("value", -1), value);
                Tcl_SetObjResult(interp, result);
                return TCL_OK;
            }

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
            const size_t amount = std::min<size_t>((size_t)limit, available);
            Tcl_Obj *values = Tcl_NewListObj(0, NULL);
            if (element_type == GGUF_TYPE_STRING) {
                for (size_t i = 0; i < amount; ++i) {
                    const char *value = gguf_get_arr_str(owner->gguf, key_id, start + i);
                    if (!value) throw std::runtime_error("GGUF returned a null array string");
                    Tcl_ListObjAppendElement(interp, values, Tcl_NewStringObj(value, -1));
                }
            } else {
                size_t element_size = 0;
                switch (element_type) {
                    case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: element_size = 1; break;
                    case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: element_size = 2; break;
                    case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: element_size = 4; break;
                    case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: element_size = 8; break;
                    default: break;
                }
                if (!element_size || count > std::numeric_limits<size_t>::max() / element_size) {
                    throw std::runtime_error("GGUF array size is invalid or overflows addressable memory");
                }
                const void *data = gguf_get_arr_data(owner->gguf, key_id);
                if (count && !data) throw std::runtime_error("GGUF returned null array data");
                for (size_t i = 0; i < amount; ++i) {
                    Tcl_Obj *value = GgufArrayElement(data, element_type, start + i);
                    if (!value) throw std::runtime_error("GGUF array type has no safe Tcl representation");
                    Tcl_ListObjAppendElement(interp, values, value);
                }
            }
            Tcl_Obj *result = Tcl_NewDictObj();
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("type", -1), Tcl_NewStringObj("array", -1));
            Tcl_DictObjPut(interp, result, Tcl_NewStringObj("element_type", -1), Tcl_NewStringObj(element_name, -1));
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

/* Report registered devices without loading a model or initializing a device. */
static int Llama_Devices_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 1) { Tcl_WrongNumArgs(interp, 1, objv, ""); return TCL_ERROR; }
    Tcl_Obj *devices = Tcl_NewListObj(0, NULL);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (!device) continue;
        struct ggml_backend_dev_props p = {};
        ggml_backend_dev_get_props(device, &p);
        const char *type = "unknown";
        switch (p.type) {
            case GGML_BACKEND_DEVICE_TYPE_CPU: type = "cpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_GPU: type = "gpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU: type = "igpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_ACCEL: type = "accelerator"; break;
            case GGML_BACKEND_DEVICE_TYPE_META: type = "meta"; break;
        }
        Tcl_Obj *entry = Tcl_NewDictObj();
        Tcl_Obj *caps = Tcl_NewDictObj();
#define DEVICE_PUT(obj, key, val) Tcl_DictObjPut(interp, obj, Tcl_NewStringObj(key, -1), val)
        DEVICE_PUT(entry, "index", Tcl_NewWideIntObj((Tcl_WideInt)i));
        DEVICE_PUT(entry, "type", Tcl_NewStringObj(type, -1));
        if (p.name) DEVICE_PUT(entry, "name", Tcl_NewStringObj(p.name, -1));
        if (p.description) DEVICE_PUT(entry, "description", Tcl_NewStringObj(p.description, -1));
        if (p.device_id) DEVICE_PUT(entry, "device_id", Tcl_NewStringObj(p.device_id, -1));
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        const char *backend = reg ? ggml_backend_reg_name(reg) : NULL;
        if (backend) DEVICE_PUT(entry, "backend", Tcl_NewStringObj(backend, -1));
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

/* Expose upstream registry names, advertised feature strings and support queries. */
static int Llama_BackendInfo_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 1) { Tcl_WrongNumArgs(interp, 1, objv, ""); return TCL_ERROR; }
    Tcl_Obj *result = Tcl_NewDictObj();
    Tcl_Obj *backends = Tcl_NewListObj(0, NULL);
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        if (!reg) continue;
        Tcl_Obj *entry = Tcl_NewDictObj();
        const char *name = ggml_backend_reg_name(reg);
        if (name) Tcl_DictObjPut(interp, entry, Tcl_NewStringObj("name", -1), Tcl_NewStringObj(name, -1));
        Tcl_Obj *features = Tcl_NewDictObj();
        ggml_backend_get_features_t get_features = (ggml_backend_get_features_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
        if (get_features) {
            struct ggml_backend_feature *list = get_features(reg);
            if (list) for (struct ggml_backend_feature *f = list; f->name; ++f) {
                Tcl_DictObjPut(interp, features, Tcl_NewStringObj(f->name, -1), Tcl_NewStringObj(f->value ? f->value : "", -1));
            }
        }
        Tcl_DictObjPut(interp, entry, Tcl_NewStringObj("features", -1), features);
        Tcl_ListObjAppendElement(interp, backends, entry);
    }
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("backends", -1), backends);
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("mmap", -1), Tcl_NewBooleanObj(llama_supports_mmap()));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("mlock", -1), Tcl_NewBooleanObj(llama_supports_mlock()));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("gpu_offload", -1), Tcl_NewBooleanObj(llama_supports_gpu_offload()));
    Tcl_DictObjPut(interp, result, Tcl_NewStringObj("rpc", -1), Tcl_NewBooleanObj(llama_supports_rpc()));
    Tcl_SetObjResult(interp, result);
    return TCL_OK;
}

/* Create a sequence-local configuration from immutable handle defaults, never another sequence. */
static SequenceSampling *SequenceSamplingState(LlamaState *state, int id) {
    SequenceSampling *&sampling = (*state->sequence_sampling)[id];
    if (!sampling) sampling = new SequenceSampling(SamplingOptionsFromState(state));
    return sampling;
}

struct SequenceResponseBuffer {
    Tcl_DString value;
    SequenceResponseBuffer() { Tcl_DStringInit(&value); }
    ~SequenceResponseBuffer() { Tcl_DStringFree(&value); }
};

struct TclObjectReference {
    Tcl_Obj *value;
    explicit TclObjectReference(Tcl_Obj *obj) : value(obj) { Tcl_IncrRefCount(value); }
    ~TclObjectReference() { Tcl_DecrRefCount(value); }
};

/* Generate independently, returning raw IDs or buffered text for one sequence. */
static int GenerateSequence(Tcl_Interp *interp, LlamaState *state, int id,
                            int objc, Tcl_Obj *const objv[], bool text_output) {
    if (!state->sequence_generation) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Requires sequence_sampling true at initialization", -1)); return TCL_ERROR;
    }
    if ((objc - 4) % 2) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Expected option-value pairs", -1)); return TCL_ERROR; }
    SequenceSampling *s = SequenceSamplingState(state, id);
    SamplingOptions options = s->options;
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
            if (ParseGenerationControl(interp, key, objv[i+1], &control) != TCL_OK) return TCL_ERROR;
        } else if (strcmp(key, "-options") == 0 && !configure) {
            if (s->started) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Sampling options are frozen after generation starts; clear_cache or recreate sequence", -1)); return TCL_ERROR; }
            if (ParseSamplingDict(interp, objv[i+1], llama_vocab_n_tokens(state->vocab), &options) != TCL_OK) return TCL_ERROR;
            configure = true;
        } else if (strcmp(key, "-max_tokens") == 0 && !saw_max) {
            if (ParseOptionInt(interp, key, objv[i+1], &maximum, 1, 4096) != TCL_OK) return TCL_ERROR;
            saw_max = true;
        } else if (strcmp(key, "-callback") == 0 && text_output) {
            callback = Tcl_GetString(objv[i+1]);
            if (!callback[0]) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("option \"-callback\" must not be empty", -1));
                return TCL_ERROR;
            }
        } else if (strcmp(key, "-stop_ids") == 0 && text_output) {
            int count;
            Tcl_Obj **items;
            if (Tcl_ListObjGetElements(interp, objv[i+1], &count, &items) != TCL_OK) return TCL_ERROR;
            const int vocabulary = llama_vocab_n_tokens(state->vocab);
            for (int j = 0; j < count; ++j) {
                int token;
                if (Tcl_GetIntFromObj(interp, items[j], &token) != TCL_OK) return TCL_ERROR;
                if (token < 0 || token >= vocabulary) {
                    Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                        "stop token ID must be between 0 and %d", vocabulary - 1));
                    return TCL_ERROR;
                }
                stop_ids.push_back((llama_token)token);
            }
        } else { Tcl_SetObjResult(interp, Tcl_NewStringObj("Unknown or duplicate sequence generation option", -1)); return TCL_ERROR; }
    }
    if (configure && options.n_predict != s->options.n_predict) {
        if (saw_max) { Tcl_SetObjResult(interp, Tcl_NewStringObj("num_predict and -max_tokens cannot be combined", -1)); return TCL_ERROR; }
        maximum = options.n_predict > 0 ? options.n_predict : 1;
    }
    if (s->logits.empty()) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence requires prefill before generation", -1)); return TCL_ERROR; }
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
        if (!sampler) { Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid sequence sampler or grammar", -1)); return TCL_ERROR; }
        if (s->sampler) llama_sampler_free(s->sampler);
        s->sampler = sampler; std::swap(s->options, options);
    }
    LlamaOperation operation(state);
    TclObjectReference token_result(Tcl_NewListObj(0, NULL));
    SequenceResponseBuffer response;
    TextBuffer text_buffer(text_output && s->options.grammar.empty() &&
                           s->options.json_schema.empty());
    int &position = (*state->sequence_positions)[id];
    int vocabulary = llama_vocab_n_tokens(state->vocab);
    int generated = 0;
    const char *reason = s->finished ? "already_finished" : "token_limit";
    for (int i = 0; i < maximum && !s->finished && position < (int)llama_n_ctx_seq(state->ctx); ++i) {
        bool cancelled;
        if (PollGenerationControl(interp, state, control, generated, &cancelled) != TCL_OK) {
            ResetInferenceState(state); return TCL_ERROR;
        }
        if (cancelled) { reason = "cancelled"; break; }
        llama_token token;
        s->started = true;
        if (SampleFromLogits(interp, s->sampler, vocabulary, s->logits.data(), &token) != TCL_OK) {
            ResetInferenceState(state); return GenerationError(interp, "sampling_error");
        }
        if (llama_vocab_is_eog(state->vocab, token) ||
            (llama_vocab_get_attr(state->vocab, token) & LLAMA_TOKEN_ATTR_CONTROL)) {
            reason = llama_vocab_is_eog(state->vocab, token) ? "eog" : "control_token";
            s->finished = true; break;
        }
        if (text_output) {
            if (std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end()) { reason = "stop_id"; break; }

            char small_piece[512];
            int piece_size = llama_token_to_piece(state->vocab, token, small_piece,
                                                   sizeof(small_piece), 0, false);
            std::vector<char> large_piece;
            const char *piece = small_piece;
            if (piece_size < 0) {
                large_piece.resize((size_t)-piece_size);
                piece_size = llama_token_to_piece(state->vocab, token, large_piece.data(),
                                                   large_piece.size(), 0, false);
                piece = large_piece.data();
            }
            if (piece_size < 0) {
                ResetInferenceState(state);
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Token conversion failed", -1));
                return GenerationError(interp, "conversion_error");
            }
            if (piece_size > 0 && DeliverText(interp, state, callback, &response.value,
                    text_buffer.push(piece, (size_t)piece_size)) != TCL_OK) return TCL_ERROR;
            if (text_buffer.stopped()) { reason = "text_marker"; break; }
        }
        struct llama_batch batch = llama_batch_init(1, 0, 1);
        fill_batch(batch, token, position, true);
        batch.seq_id[0][0] = id;
        int status;
#ifdef TCLLLAMA_TESTING
        status = ConsumeTestFailure("sequence_decode") ? -1 : llama_decode(state->ctx, batch);
#else
        status = llama_decode(state->ctx, batch);
#endif
        llama_batch_free(batch);
        if (status == 0) state->sequence_fork_pending = false;
        const float *logits = status == 0 ? llama_get_logits_ith(state->ctx, -1) : NULL;
        if (!logits) {
            ResetInferenceState(state);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed; all sequences reset", -1)); return GenerationError(interp, "decode_error");
        }
        s->logits.assign(logits, logits + vocabulary);
        ++position;
        ++generated;
        if (id == 0) state->n_past = position;
        if (text_output) {
            /* Text was delivered before decode, matching legacy streaming. */
        } else {
            Tcl_ListObjAppendElement(interp, token_result.value, Tcl_NewIntObj(token));
        }
    }
    if (!s->finished && !strcmp(reason, "token_limit") && generated < maximum &&
        position >= (int)llama_n_ctx_seq(state->ctx)) reason = "context_limit";
    if (text_output && !text_buffer.stopped() &&
        DeliverText(interp, state, callback, &response.value, text_buffer.finish()) != TCL_OK) {
        return TCL_ERROR;
    }
    if (text_output) {
        SetGenerationResult(interp, Tcl_NewStringObj(Tcl_DStringValue(&response.value),
                                                  Tcl_DStringLength(&response.value)), control, reason, generated);
    } else {
        SetGenerationResult(interp, token_result.value, control, reason, generated);
    }
    return TCL_OK;
}

/* Native KV editing is deliberately distinct from sequence fork/sampling.
 * All edits prepare a compatible context; only validated metadata is committed. */
static int Llama_SequenceMemory(Tcl_Interp *interp, LlamaState *state,
                              int objc, Tcl_Obj *const objv[]) {
    if (objc < 5) { Tcl_WrongNumArgs(interp, 3, objv, "info|rm|cp|keep|add|div sequenceId ?args?"); return TCL_ERROR; }
    const std::string op=Tcl_GetString(objv[3]);
    const bool query=op=="info", remove=op=="rm", copy=op=="cp", keep=op=="keep", add=op=="add", divide=op=="div";
    if ((!query&&!remove&&!copy&&!keep&&!add&&!divide) ||
        ((query||keep)&&objc!=5) || (remove&&objc!=7) ||
        ((copy||add||divide)&&objc!=8)) {
        Tcl_SetObjResult(interp,Tcl_NewStringObj("expected memory info id, rm id p0 p1, cp src dst p0 p1, keep id, add id p0 p1 delta, or div id p0 p1 divisor",-1)); return TCL_ERROR;
    }
    const int count=(int)llama_n_seq_max(state->ctx);
    auto registered=[&](int id) {return id>=0 && id<count && (!state->sequence_positions ? id==0 : (*state->sequence_positions)[id]>=0);};
    int id;
    if(Tcl_GetIntFromObj(interp,objv[4],&id)!=TCL_OK)return TCL_ERROR;
    if(!(remove&&id==-1) && !registered(id)) {
        Tcl_SetObjResult(interp,Tcl_NewStringObj("sequence ID is out of range or unregistered",-1));return TCL_ERROR;
    }
    llama_memory_t active=llama_get_memory(state->ctx);
    if(!active){Tcl_SetObjResult(interp,Tcl_NewStringObj("model has no inference memory",-1));return TCL_ERROR;}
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
    if(RequireSynchronizedBindingState(interp,state)!=TCL_OK)return TCL_ERROR;
    if(state->sequence_fork_pending){Tcl_SetObjResult(interp,Tcl_NewStringObj("pending native KV update; decode new tokens before editing memory",-1));return TCL_ERROR;}
    if(!SupportsMultiSequenceSnapshot(state->model)){
        Tcl_SetObjResult(interp,Tcl_NewStringObj("memory editing requires conventional llama/qwen3 decoder memory without recurrent, hybrid or SWA state",-1));return TCL_ERROR;
    }
    const int capacity=(int)llama_n_ctx_seq(state->ctx);
    std::vector<int> before(count,-1),after(count,-1);
    std::vector<bool> affected(count,false);
    for(int s=0;s<count;++s)if(registered(s)){
        before[s]=state->sequence_positions?(*state->sequence_positions)[s]:state->n_past;
        int lo=llama_memory_seq_pos_min(active,s),hi=llama_memory_seq_pos_max(active,s);
        if((before[s]==0 && (lo!=-1||hi!=-1)) || (before[s]>0 && (lo!=0||hi!=before[s]-1))){
            Tcl_SetObjResult(interp,Tcl_NewStringObj("logical/native memory positions cannot be reconciled",-1));return TCL_ERROR;
        }
    }
    after=before;
    int dest=-1,p0=-1,p1=-1,value=0;
    if(copy){
        if(Tcl_GetIntFromObj(interp,objv[5],&dest)!=TCL_OK)return TCL_ERROR;
        if(!registered(dest)||dest==id||before[dest]!=0){Tcl_SetObjResult(interp,Tcl_NewStringObj("copy destination must be a different registered empty sequence",-1));return TCL_ERROR;}
    }
    if(!keep){
        int offset=copy?6:5;
        if(Tcl_GetIntFromObj(interp,objv[offset],&p0)!=TCL_OK || Tcl_GetIntFromObj(interp,objv[offset+1],&p1)!=TCL_OK)return TCL_ERROR;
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
        if(Tcl_GetIntFromObj(interp,objv[7],&value)!=TCL_OK)return TCL_ERROR;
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
    LlamaOperation operation(state);
    NativeContextPtr context=CloneNativeContext(state);
    if(!context){Tcl_SetObjResult(interp,Tcl_NewStringObj("could not prepare temporary memory context",-1));return TCL_ERROR;}
    llama_memory_t memory=llama_get_memory(context.get());
    if(remove){if(!llama_memory_seq_rm(memory,id,p0,p1)){Tcl_SetObjResult(interp,Tcl_NewStringObj("native sequence range removal rejected",-1));return TCL_ERROR;}}
    else if(copy)llama_memory_seq_cp(memory,id,dest,p0,p1);
    else if(keep){
        llama_memory_seq_keep(memory,id);
        // Native keep touches the selected stream; explicitly clear the other streams.
        for(int s=0;s<count;++s)if(s!=id && !llama_memory_seq_rm(memory,s,-1,-1))throw std::runtime_error("native sequence cleanup rejected");
    }else if(add)llama_memory_seq_add(memory,id,p0,p1,value);
    else llama_memory_seq_div(memory,id,p0,p1,value);
    // Void native operations have no success code; only observable position postconditions are checked.
    for(int s=0;s<count;++s)if(registered(s)){
        int lo=llama_memory_seq_pos_min(memory,s),hi=llama_memory_seq_pos_max(memory,s);
        if(synchronized && ((after[s]==0&&(lo!=-1||hi!=-1)) || (after[s]>0&&(lo!=0||hi!=after[s]-1)))){
            Tcl_SetObjResult(interp,Tcl_NewStringObj("native position postconditions failed; active context preserved",-1));return TCL_ERROR;
        }
        if(!synchronized)after[s]=hi+1;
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

/* Dispatch sequence operations; exceptions never cross the Tcl command boundary. */
static int Llama_Sequence_Cmd(ClientData cd, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    try {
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
    if (Tcl_GetIntFromObj(interp, objv[3], &id) != TCL_OK) return TCL_ERROR;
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
    if (fork) {
        if (state->sequence_fork_pending) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork copy pending; decode a token or clear_cache first", -1)); return TCL_ERROR;
        }
        int dest;
        if (Tcl_GetIntFromObj(interp, objv[4], &dest) != TCL_OK) return TCL_ERROR;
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
        char architecture[64];
        int archlen = llama_model_meta_val_str(state->model, "general.architecture", architecture, sizeof(architecture));
        if (archlen <= 0 || archlen >= (int)sizeof(architecture) ||
            (strcmp(architecture, "llama") && strcmp(architecture, "qwen3"))) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork is not supported for this model architecture", -1)); return TCL_ERROR;
        }
        if (llama_model_is_recurrent(state->model) || llama_model_is_hybrid(state->model) ||
            llama_model_n_swa(state->model) != 0) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork does not support recurrent, hybrid or sliding-window memory", -1)); return TCL_ERROR;
        }
        int min = llama_memory_seq_pos_min(memory, id), max = llama_memory_seq_pos_max(memory, id);
        if (min != 0 || max != position - 1) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork requires contiguous memory from position zero", -1)); return TCL_ERROR;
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
                if (ConsumeTestFailure("fork_sampler_clone")) {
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
        LlamaOperation operation(state);
        try {
            llama_memory_seq_cp(memory, id, dest, -1, -1);
        } catch (...) {
            Tcl_DeleteCommandFromToken(interp, state->command);
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Native fork failed; handle closed", -1)); return TCL_ERROR;
        }
#ifdef TCLLLAMA_TESTING
        const bool injected_copy_verification_failure = ConsumeTestFailure("fork_after_kv_copy");
#else
        const bool injected_copy_verification_failure = false;
#endif
        if (injected_copy_verification_failure ||
            llama_memory_seq_pos_min(memory, dest) != min ||
            llama_memory_seq_pos_max(memory, dest) != max) {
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
        if (Tcl_GetIntFromObj(interp, items[i], &token) != TCL_OK) return TCL_ERROR;
        if (token < 0 || token >= llama_vocab_n_tokens(state->vocab)) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token ID", -1)); return TCL_ERROR;
        }
        tokens[i] = token;
    }
    SequenceSampling *sampling = state->sequence_sampling ? SequenceSamplingState(state, id) : NULL;
    if (sampling && sampling->started) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Prefill after generation requires clear_cache or sequence recreation", -1)); return TCL_ERROR;
    }
    if (sampling) sampling->logits.resize(llama_vocab_n_tokens(state->vocab));
    struct llama_batch batch = llama_batch_init(count, 0, 1);
    for (int i = 0; i < count; ++i) {
        fill_batch(batch, tokens[i], position + i, i == count - 1);
        batch.seq_id[i][0] = id;
    }
    int status = llama_decode(state->ctx, batch);
    llama_batch_free(batch);
    if (status == 0) state->sequence_fork_pending = false;
    if (status != 0) {
        ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Decode failed; all sequences reset", -1)); return TCL_ERROR;
    }
    if (sampling) {
        const float *logits = llama_get_logits_ith(state->ctx, -1);
        if (!logits) { ResetInferenceState(state); Tcl_SetObjResult(interp, Tcl_NewStringObj("Logits unavailable; all sequences reset", -1)); return TCL_ERROR; }
        std::copy(logits, logits + sampling->logits.size(), sampling->logits.begin());
    }
    position += count;
    if (id == 0) state->n_past = position;
    Tcl_SetObjResult(interp, Tcl_NewIntObj(position)); return TCL_OK;
    } catch (const std::exception &e) {
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Sequence operation failed: %s", e.what())); return TCL_ERROR;
    }
}

struct BatchPrefillEntry {
    int id;
    int start_index;
    int last_index;
    int position;
    std::vector<llama_token> tokens;
    std::vector<float> logits;
    SequenceSampling *sampling;
    std::unique_ptr<SequenceSampling> created_sampling;

    BatchPrefillEntry() : id(-1), start_index(0), last_index(0), position(0), sampling(NULL) {}
};

struct LlamaBatchGuard {
    struct llama_batch batch;
    explicit LlamaBatchGuard(int token_count) : batch(llama_batch_init(token_count, 0, 1)) {}
    ~LlamaBatchGuard() { llama_batch_free(batch); }
};

/* Decode multiple sequence-prefill lists in exactly one native llama_decode call. */
static int Llama_Batch_Prefill_Cmd(ClientData cd, Tcl_Interp *interp,
                                  int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceTokenLists");
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (!state->sequence_positions) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Requires initialization with n_seq_max greater than 1", -1));
        return TCL_ERROR;
    }
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK) return TCL_ERROR;
    if (state->sequence_fork_pending) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("Fork copy pending; decode a token or clear_cache first", -1));
        return TCL_ERROR;
    }

    bool decode_attempted = false;
    try {
        int entry_count;
        Tcl_Obj **entry_objects;
        if (Tcl_ListObjGetElements(interp, objv[2], &entry_count, &entry_objects) != TCL_OK) return TCL_ERROR;
        if (entry_count < 2 || entry_count > (int)state->sequence_positions->size()) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Batch prefill requires at least two distinct sequence entries", -1));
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
            if (Tcl_ListObjGetElements(interp, entry_objects[entry_index], &field_count, &fields) != TCL_OK) return TCL_ERROR;
            if (field_count != 2) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Each batch entry must contain a sequence ID and token list", -1));
                return TCL_ERROR;
            }

            BatchPrefillEntry entry;
            if (Tcl_GetIntFromObj(interp, fields[0], &entry.id) != TCL_OK) return TCL_ERROR;
            if (entry.id < 0 || entry.id >= (int)state->sequence_positions->size()) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence ID out of range", -1));
                return TCL_ERROR;
            }
            if (std::find(seen_ids.begin(), seen_ids.end(), entry.id) != seen_ids.end()) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Duplicate sequence ID in batch prefill", -1));
                return TCL_ERROR;
            }
            seen_ids.push_back(entry.id);

            entry.position = (*state->sequence_positions)[entry.id];
            if (entry.position < 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Sequence is not registered", -1));
                return TCL_ERROR;
            }
            entry.sampling = state->sequence_sampling ? (*state->sequence_sampling)[entry.id] : NULL;
            if (entry.sampling && entry.sampling->started) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Batch prefill after generation requires clear_cache or sequence recreation", -1));
                return TCL_ERROR;
            }

            int token_count;
            Tcl_Obj **token_objects;
            if (Tcl_ListObjGetElements(interp, fields[1], &token_count, &token_objects) != TCL_OK) return TCL_ERROR;
            if (token_count <= 0) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Each sequence token list must be nonempty", -1));
                return TCL_ERROR;
            }
            if ((size_t)token_count > (size_t)n_batch - total_tokens) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Combined token count exceeds n_batch", -1));
                return TCL_ERROR;
            }
            if (token_count >= n_ctx_seq - entry.position) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Token count exceeds sequence capacity; one position must remain", -1));
                return TCL_ERROR;
            }

            entry.start_index = (int)total_tokens;
            entry.last_index = entry.start_index + token_count - 1;
            entry.tokens.reserve(token_count);
            for (int token_index = 0; token_index < token_count; ++token_index) {
                int token;
                if (Tcl_GetIntFromObj(interp, token_objects[token_index], &token) != TCL_OK) return TCL_ERROR;
                if (token < 0 || token >= vocabulary) {
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("Invalid token ID", -1));
                    return TCL_ERROR;
                }
                entry.tokens.push_back(token);
            }

            if (state->sequence_sampling) {
                if (!entry.sampling) {
                    entry.created_sampling.reset(new SequenceSampling(SamplingOptionsFromState(state)));
                    entry.sampling = entry.created_sampling.get();
                }
                entry.logits.resize(vocabulary);
            }
            total_tokens += (size_t)token_count;
            entries.push_back(std::move(entry));
        }

        LlamaBatchGuard batch_guard((int)total_tokens);
        struct llama_batch &batch = batch_guard.batch;
        if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to allocate native token batch", -1));
            return TCL_ERROR;
        }
        for (int i = 0; i < (int)total_tokens; ++i) {
            if (!batch.seq_id[i]) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to allocate native batch sequence IDs", -1));
                return TCL_ERROR;
            }
        }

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
        const int status = llama_decode(state->ctx, batch);
        if (status != 0) {
            ResetInferenceState(state);
            Tcl_SetObjResult(interp, Tcl_ObjPrintf("Batch decode failed (status %d); all sequences reset", status));
            return TCL_ERROR;
        }
        state->sequence_fork_pending = false;

        if (state->sequence_sampling) {
            for (BatchPrefillEntry &entry : entries) {
                const float *logits = llama_get_logits_ith(state->ctx, entry.last_index);
                if (!logits) {
                    ResetInferenceState(state);
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("Batch logits unavailable; all sequences reset", -1));
                    return TCL_ERROR;
                }
                std::copy(logits, logits + vocabulary, entry.logits.begin());
            }
        }

        Tcl_Obj *positions = Tcl_NewDictObj();
        for (BatchPrefillEntry &entry : entries) {
            const int new_position = entry.position + (int)entry.tokens.size();
            (*state->sequence_positions)[entry.id] = new_position;
            if (entry.id == 0) state->n_past = new_position;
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
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("n_tokens", -1), Tcl_NewWideIntObj((Tcl_WideInt)total_tokens));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("native_decode_calls", -1), Tcl_NewIntObj(native_decode_calls));
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::exception &e) {
        if (decode_attempted) ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Batch prefill failed: %s", e.what()));
        return TCL_ERROR;
    }
}

struct BatchStepSamplerDeleter {
    void operator()(llama_sampler *sampler) const {
        if (sampler) llama_sampler_free(sampler);
    }
};

struct BatchStepEntry {
    int id;
    int position;
    llama_token token;
    int batch_index;
    bool generated;
    bool terminal;
    bool context_full;
    bool configure;
    SamplingOptions options;
    SequenceSampling *sampling;
    std::unique_ptr<llama_sampler, BatchStepSamplerDeleter> sampler;
    std::vector<float> next_logits;

    BatchStepEntry() : id(-1), position(0), token(-1), batch_index(-1),
        generated(false), terminal(false), context_full(false), configure(false), sampling(NULL) {}
};

/* Sample one token per registered sequence, then decode ordinary tokens together. */
static int Llama_Batch_Step_Cmd(ClientData cd, Tcl_Interp *interp,
                               int objc, Tcl_Obj *const objv[]) {
    (void)cd;
    if (objc != 3 && objc != 5) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle sequenceIds ?-options optionsBySequence?");
        return TCL_ERROR;
    }

    LlamaState *state = GetLlamaState(interp, objv[1]);
    if (!state) return TCL_ERROR;
    if (RequireSynchronizedBindingState(interp, state) != TCL_OK) return TCL_ERROR;
    if (!state->sequence_generation || !state->sequence_sampling) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj(
            "batch_step requires sequence_sampling true at initialization", -1));
        return TCL_ERROR;
    }
    bool decode_attempted = false;
    try {
        int count = 0;
        Tcl_Obj **items = NULL;
        if (Tcl_ListObjGetElements(interp, objv[2], &count, &items) != TCL_OK) return TCL_ERROR;
        const int n_batch = (int)llama_n_batch(state->ctx);
        if (count <= 0 || count > (int)state->sequence_positions->size() || count > n_batch) {
            Tcl_SetObjResult(interp, Tcl_NewStringObj(
                "sequenceIds must contain between 1 and min(n_seq_max, n_batch) IDs", -1));
            return TCL_ERROR;
        }

        std::vector<int> requested_ids;
        requested_ids.reserve(count);
        for (int i = 0; i < count; ++i) {
            int id;
            if (Tcl_GetIntFromObj(interp, items[i], &id) != TCL_OK) return TCL_ERROR;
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
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Expected -options optionsBySequence", -1));
                return TCL_ERROR;
            }
            Tcl_DictSearch search;
            Tcl_Obj *key, *value;
            int done;
            if (Tcl_DictObjFirst(interp, objv[4], &search, &key, &value, &done) != TCL_OK) return TCL_ERROR;
            while (!done) {
                int id;
                if (Tcl_GetIntFromObj(interp, key, &id) != TCL_OK) {
                    Tcl_DictObjDone(&search);
                    return TCL_ERROR;
                }
                if (std::find(requested_ids.begin(), requested_ids.end(), id) == requested_ids.end()) {
                    Tcl_DictObjDone(&search);
                    Tcl_SetObjResult(interp, Tcl_NewStringObj(
                        "optionsBySequence may contain only requested sequence IDs", -1));
                    return TCL_ERROR;
                }
                SamplingOptions options = SamplingOptionsFromState(state);
                SequenceSampling *existing = (*state->sequence_sampling)[id];
                if (existing) options = existing->options;
                if (existing && (existing->started || existing->finished)) {
                    Tcl_DictObjDone(&search);
                    Tcl_SetObjResult(interp, Tcl_NewStringObj(
                        "Sampling options are frozen after generation starts", -1));
                    return TCL_ERROR;
                }
                if (ParseSamplingDict(interp, value, vocabulary, &options) != TCL_OK) {
                    Tcl_DictObjDone(&search);
                    return TCL_ERROR;
                }
                configured_options[id] = options;
                Tcl_DictObjNext(&search, &key, &value, &done);
            }
            Tcl_DictObjDone(&search);
        }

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
                Tcl_SetObjResult(interp, Tcl_NewStringObj(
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

            std::map<int, SamplingOptions>::const_iterator configured = configured_options.find(entry.id);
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
            llama_sampler *candidate = entry.configure
                ? CreateSampler(state, entry.options)
                : (entry.sampling->sampler
                    ? llama_sampler_clone(entry.sampling->sampler)
                    : CreateSampler(state, entry.options));
            if (!candidate) {
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Could not clone or create sequence sampler", -1));
                return TCL_ERROR;
            }
            entry.sampler.reset(candidate);
            if (SampleFromLogits(interp, entry.sampler.get(), vocabulary,
                                 entry.sampling->logits.data(), &entry.token) != TCL_OK) {
                return TCL_ERROR;
            }
            entry.generated = true;
            entry.terminal = llama_vocab_is_eog(state->vocab, entry.token) ||
                (llama_vocab_get_attr(state->vocab, entry.token) & LLAMA_TOKEN_ATTR_CONTROL);
            if (!entry.terminal) {
                entry.next_logits.resize(vocabulary);
                entry.batch_index = (int)std::count_if(entries.begin(), entries.end(),
                    [](const BatchStepEntry &prior) { return prior.generated && !prior.terminal; });
            }
            entries.push_back(std::move(entry));
        }

        int ordinary_count = 0;
        for (const BatchStepEntry &entry : entries) {
            if (entry.generated && !entry.terminal) ++ordinary_count;
        }

        int native_decode_calls = 0;
        LlamaOperation operation(state);
        if (ordinary_count > 0) {
            struct llama_batch batch = llama_batch_init(ordinary_count, 0, 1);
            if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
                llama_batch_free(batch);
                Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to allocate native token batch", -1));
                return TCL_ERROR;
            }
            for (int i = 0; i < ordinary_count; ++i) {
                if (!batch.seq_id[i]) {
                    llama_batch_free(batch);
                    Tcl_SetObjResult(interp, Tcl_NewStringObj("Failed to allocate native batch sequence IDs", -1));
                    return TCL_ERROR;
                }
            }
            for (BatchStepEntry &entry : entries) {
                if (!entry.generated || entry.terminal) continue;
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
            const int status = ConsumeTestFailure("batch_step_decode")
                ? -1 : llama_decode(state->ctx, batch);
#else
            const int status = llama_decode(state->ctx, batch);
#endif
            llama_batch_free(batch);
            if (status != 0) {
                ResetInferenceState(state);
                Tcl_SetObjResult(interp, Tcl_ObjPrintf(
                    "Batch step decode failed (status %d); all sequences reset", status));
                return TCL_ERROR;
            }
            state->sequence_fork_pending = false;

            for (BatchStepEntry &entry : entries) {
                if (!entry.generated || entry.terminal) continue;
                const float *logits = llama_get_logits_ith(state->ctx, entry.batch_index);
                if (!logits) {
                    ResetInferenceState(state);
                    Tcl_SetObjResult(interp, Tcl_NewStringObj(
                        "Batch step logits unavailable; all sequences reset", -1));
                    return TCL_ERROR;
                }
                std::copy(logits, logits + vocabulary, entry.next_logits.begin());
            }
        }

        Tcl_Obj *sequence_results = Tcl_NewDictObj();
        for (BatchStepEntry &entry : entries) {
            SequenceSampling *sampling = entry.sampling;
            if (entry.generated) {
                if (sampling->sampler) llama_sampler_free(sampling->sampler);
                sampling->sampler = entry.sampler.release();
                if (entry.configure) std::swap(sampling->options, entry.options);
                sampling->started = true;
                if (entry.terminal) sampling->finished = true;
                else {
                    sampling->logits.swap(entry.next_logits);
                    ++(*state->sequence_positions)[entry.id];
                    if (entry.id == 0) state->n_past = (*state->sequence_positions)[entry.id];
                }
            } else if (entry.context_full) {
                sampling->finished = true;
            }

            const bool finished = sampling->finished;
            Tcl_Obj *item = Tcl_NewDictObj();
            Tcl_DictObjPut(interp, item, Tcl_NewStringObj("token", -1),
                entry.generated ? Tcl_NewIntObj(entry.token) : Tcl_NewObj());
            Tcl_DictObjPut(interp, item, Tcl_NewStringObj("finished", -1), Tcl_NewBooleanObj(finished));
            Tcl_DictObjPut(interp, item, Tcl_NewStringObj("position", -1),
                Tcl_NewIntObj((*state->sequence_positions)[entry.id]));
            const char *status = entry.generated ? (entry.terminal ? "terminal" : "generated")
                : (entry.context_full ? "context_full" : "already_finished");
            Tcl_DictObjPut(interp, item, Tcl_NewStringObj("status", -1), Tcl_NewStringObj(status, -1));
            Tcl_DictObjPut(interp, sequence_results, Tcl_NewIntObj(entry.id), item);
        }

        Tcl_Obj *result = Tcl_NewDictObj();
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("sequences", -1), sequence_results);
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("decoded_tokens", -1), Tcl_NewIntObj(ordinary_count));
        Tcl_DictObjPut(interp, result, Tcl_NewStringObj("native_decode_calls", -1), Tcl_NewIntObj(native_decode_calls));
        Tcl_SetObjResult(interp, result);
        return TCL_OK;
    } catch (const std::exception &e) {
        if (decode_attempted) ResetInferenceState(state);
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Batch step failed: %s", e.what()));
        return TCL_ERROR;
    }
}

int Tclllama_Init(Tcl_Interp *interp) {
    if (Tcl_InitStubs(interp, "8.6", 0) == NULL) {
        return TCL_ERROR;
    }

    if (Tcl_FindNamespace(interp, "::llama", NULL, 0) == NULL &&
        Tcl_CreateNamespace(interp, "::llama", NULL, NULL) == NULL) {
        return TCL_ERROR;
    }
#ifdef TCLLLAMA_TESTING
    if (Tcl_FindNamespace(interp, "::tclllama::test", NULL, 0) == NULL) {
        if (Tcl_FindNamespace(interp, "::tclllama", NULL, 0) == NULL &&
            Tcl_CreateNamespace(interp, "::tclllama", NULL, NULL) == NULL) {
            return TCL_ERROR;
        }
        if (Tcl_CreateNamespace(interp, "::tclllama::test", NULL, NULL) == NULL) {
            return TCL_ERROR;
        }
    }
#endif
    llama_backend_init();
    
    Tcl_CreateObjCommand(interp, "llama::lora", Llama_Lora_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::context_control", Llama_ContextControl_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::model_meta", Llama_ModelMeta_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::gguf_open", Llama_GgufOpen_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::gguf_close", Llama_GgufClose_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::gguf", Llama_Gguf_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::version", Llama_Version_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::engine_info", Llama_EngineInfo_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::chat_templates", Llama_ChatTemplates_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::model_template", Llama_ModelTemplate_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::devices", Llama_Devices_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::backend_info", Llama_BackendInfo_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::init", Llama_Init_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::free", Llama_Free_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::model_load", Llama_ModelLoad_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::model_free", Llama_ModelFree_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::context_create", Llama_ContextCreate_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::embedding_context_create", Llama_EmbeddingContextCreate_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::embed", Llama_Embed_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::embed_batch", Llama_EmbedBatch_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::context_free", Llama_ContextFree_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::generate", Llama_Generate_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::prefill", Llama_Prefill_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::sequence", Llama_Sequence_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::batch_prefill", Llama_Batch_Prefill_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::batch_step", Llama_Batch_Step_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::chat", Llama_Chat, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::vocab", Llama_Vocab_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::tokenize", Llama_Tokenize_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::detokenize", Llama_Detokenize_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::clear_cache", Llama_ClearCache_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::snapshot_save", Llama_SnapshotSave_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::snapshot_restore", Llama_SnapshotRestore_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::snapshot_discard", Llama_SnapshotDiscard_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_size", Llama_State_Size_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_get", Llama_State_Get_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_set", Llama_State_Set_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_save_file", Llama_State_Save_File_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_load_file", Llama_State_Load_File_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_seq_size", Llama_State_Seq_Size_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_seq_get", Llama_State_Seq_Get_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_seq_set", Llama_State_Seq_Set_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_seq_save_file", Llama_State_Seq_Save_File_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::state_seq_load_file", Llama_State_Seq_Load_File_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::get_context", Llama_GetContext_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::memory_info", Llama_MemoryInfo_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::memory_truncate", Llama_MemoryTruncate_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::info", Llama_Info_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "llama::verbose", Llama_Verbose_Cmd, NULL, NULL);
#ifdef TCLLLAMA_TESTING
    Tcl_CreateObjCommand(interp, "::tclllama::test::fail_next",
        Llama_Test_FailNext_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "::tclllama::test::same_model",
        Llama_Test_SameModel_Cmd, NULL, NULL);
    Tcl_CreateObjCommand(interp, "::tclllama::test::embedding_eval_calls",
        Llama_Test_EmbeddingEvalCalls_Cmd, NULL, NULL);
#endif
    
    return Tcl_PkgProvide(interp, "tclllama", TCLLLAMA_PACKAGE_VERSION);
}

#ifdef __cplusplus
}
#endif
