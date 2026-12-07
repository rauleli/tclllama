/**
 * ========================================================================
 * @file vision_media.cpp
 * @brief Own bounded RGB bitmaps and CPU projectors for Tcl.
 * Project: Tcl-Llama
 * Module: Vision media
 * License: MIT (repository LICENSE).
 * Public API: See vision_media.h.
 * Dependencies: Tcl Stubs, pinned MTMD/GGUF, and pinned stb_image.
 * Lifecycle: One reservation per retained bitmap or projector.
 * Restrictions: Local interpreter thread and trusted native projector files.
 * ========================================================================
 */

#include "vision_media.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <utility>

#include "chat_render.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

/* ========================================================================
 * Namespace: tclllama_vision
 * Description: Bound the private PNG/JPEG decoder and publish media commands.
 * Public API: See vision_media.h for the external adapters.
 * Internal groups: Decode budget, handle identity, image and projector commands.
 * State: Interpreter-owned retention counters and thread-local decode scope.
 * Dependencies: Tcl Stubs and pinned MTMD, GGUF, and stb_image.
 * Lifecycle: Registry and handles independently retain the interpreter budget.
 * Restrictions: Native operations run synchronously and invoke no Tcl callbacks.
 * ======================================================================== */
namespace tclllama_vision {

constexpr int axis_limit = 2048;
constexpr size_t pixel_limit = 1024 * 1024;
constexpr size_t encoded_limit = 4 * 1024 * 1024;
constexpr size_t rgb_limit = 32 * 1024 * 1024;
constexpr size_t decode_limit = 32 * 1024 * 1024;
constexpr size_t projector_limit = 2;
constexpr int thread_limit = 8;

/** @brief Account for all heap allocations made by one stb_image operation. */
struct DecodeBudget {
    size_t used = 0;
    bool refused = false;
};

static thread_local DecodeBudget *decode_budget = nullptr;

/** @brief Keep allocator metadata and maximum native alignment. */
struct alignas(std::max_align_t) DecodeBlock {
    size_t bytes;
    DecodeBudget *budget;
};

/**
 * @brief Allocate private decoder heap space, charging allocator headers.
 * @param[in] bytes Requested payload bytes.
 * @return Aligned storage or null when the allocation is refused.
 */
static void *decode_alloc(size_t bytes) {
    if (bytes > decode_limit - decode_budget->used ||
            sizeof(DecodeBlock) > decode_limit - decode_budget->used - bytes) {
        decode_budget->refused = true;
        return nullptr;
    }
    const size_t total = bytes + sizeof(DecodeBlock);
    auto *block = static_cast<DecodeBlock *>(std::malloc(total));
    if (!block) {
        return nullptr;
    }
    new (block) DecodeBlock{bytes, decode_budget};
    decode_budget->used += total;
    return block + 1;
}

/**
 * @brief Free decoder storage and return its charge.
 * @param[in] data Null or a pointer returned by the decoder allocator.
 */
static void decode_free(void *data) {
    if (data) {
        auto *block = static_cast<DecodeBlock *>(data) - 1;
        block->budget->used -= block->bytes + sizeof(DecodeBlock);
        std::free(block);
    }
}

/**
 * @brief Grow decoder storage while accounting for both simultaneously live blocks.
 * @param[in] data Null or a previously allocated decoder block.
 * @param[in] bytes Requested new payload size.
 * @return New payload or null with the original still owned by the decoder.
 */
static void *decode_resize(void *data, size_t bytes) {
    auto *replacement = decode_alloc(bytes);
    if (replacement && data) {
        const auto *block = static_cast<const DecodeBlock *>(data) - 1;
        std::memcpy(replacement, data, bytes < block->bytes ? bytes : block->bytes);
        decode_free(data);
    }
    return replacement;
}

/** @brief Bind a scratch budget for the lifetime of one synchronous decode. */
struct DecodeScope {
    DecodeBudget budget;
    DecodeBudget *previous = decode_budget;

    /** @brief Install this operation's budget before calling stb_image. */
    DecodeScope() { decode_budget = &budget; }

    /** @brief Restore the previous scope after the decoder storage is freed. */
    ~DecodeScope() { decode_budget = previous; }
};

} // namespace tclllama_vision

// This private decoder has its own allocator and does not use MTMD media dispatch.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_MALLOC(bytes) tclllama_vision::decode_alloc(bytes)
#define STBI_REALLOC(data, bytes) tclllama_vision::decode_resize(data, bytes)
#define STBI_FREE(data) tclllama_vision::decode_free(data)
#include <stb_image.h>

// See the primary tclllama_vision namespace contract above.
namespace tclllama_vision {

/** @brief Track retained media per interpreter, independently of Tcl teardown order. */
struct MediaBudget {
    size_t rgb = 0;
    size_t projectors = 0;
    size_t preparing = 0;
};

/** @brief Keep one charge until the final native owner goes away. */
struct Reservation {
    std::shared_ptr<MediaBudget> budget;
    size_t MediaBudget::*counter;
    size_t amount;

    /**
     * @brief Charge a validated reservation.
     * @param[in] state Interpreter's media budget.
     * @param[in] field Selected accounting counter.
     * @param[in] charge Bytes or handles, already checked against its budget.
     */
    Reservation(std::shared_ptr<MediaBudget> state, size_t MediaBudget::*field, size_t charge)
        : budget(std::move(state)), counter(field), amount(charge) {
        budget.get()->*counter += amount;
    }

    /** @brief Release the charge after its native resource is destroyed. */
    ~Reservation() { budget.get()->*counter -= amount; }

    /** @brief Charges have exactly one owner. */
    Reservation(const Reservation &) = delete;
};

/** @brief Own the immutable bitmap and its quota reservation in release order. */
struct Image {
    Reservation reservation;
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap{nullptr, mtmd_bitmap_free};
};

/** @brief Record command identity independently of a renameable Tcl name. */
struct Handle {
    Tcl_Interp *interp = nullptr;
    Tcl_ThreadId thread = Tcl_GetCurrentThread();
    Tcl_Command token = nullptr;
};

/** @brief Share native image storage between a Tcl command and future plan holders. */
struct ImageHandle : Handle {
    std::shared_ptr<Image> image;
};

/** @brief Retain all projector resources until command deletion. */
struct Projector : Handle {
    Reservation reservation;
    VisionModel owner;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> context{nullptr, mtmd_free};
    int threads;
    int64_t load_us = 0; ///< Elapsed native projector initialization wall time.
    std::string model_name;
    std::string model_source;
    std::string projector_name;
    std::string projector_source;
    std::string projector_type;
    bool smolvlm_layout = false; ///< Projector metadata matches the bounded Idefics3 tiler.

    /**
     * @brief Reserve a projector slot and retain the model owner.
     * @param[in] budget Interpreter budget with capacity for one projector.
     * @param[in] model Retained, eligible decoder model and its owner identity.
     * @param[in] workers CPU worker count.
     */
    Projector(std::shared_ptr<MediaBudget> budget, VisionModel model, int workers)
        : reservation(std::move(budget), &MediaBudget::projectors, 1),
          owner(std::move(model)), threads(workers) {}
};

/** @brief Hold exclusive use of the decoder owner during native projector open. */
struct ModelUse {
    bool &busy;

    /**
     * @brief Mark the model busy for a synchronous native operation.
     * @param[in,out] flag Clear busy flag from a retained owner.
     */
    explicit ModelUse(bool &flag) : busy(flag) { busy = true; }

    /** @brief Restore availability after success or failure. */
    ~ModelUse() { busy = false; }
};

/**
 * @brief Assign a structured vision diagnostic.
 * @param[in,out] interp Interpreter receiving the diagnostic.
 * @param[in] reason Constant error category.
 * @param[in] message NUL-terminated diagnostic, copied into Tcl.
 * @return TCL_ERROR.
 */
static int fail(Tcl_Interp *interp, const char *reason, const char *message) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj(message, -1));
    Tcl_SetErrorCode(interp, "TCLLLAMA", "VISION", reason, nullptr);
    return TCL_ERROR;
}

/**
 * @brief Borrow a Tcl string with its full length.
 * @param[in,out] value Tcl object that may acquire a string representation.
 * @return View valid while the object's string representation is unchanged.
 */
static std::string_view word(Tcl_Obj *value) {
    int length;
    const char *data = Tcl_GetStringFromObj(value, &length);
    return {data, static_cast<size_t>(length)};
}

/**
 * @brief Release the association's reference to the budget.
 * @param[in] data Owned shared-reference wrapper.
 * @param[in] interp Unused deleting interpreter.
 */
static void delete_budget(ClientData data, Tcl_Interp *) {
    delete static_cast<std::shared_ptr<MediaBudget> *>(data);
}

/**
 * @brief Obtain the private budget associated with this interpreter.
 * @param[in,out] interp Owning interpreter, on its own thread.
 * @return Shared budget, created lazily.
 */
static std::shared_ptr<MediaBudget> media_budget(Tcl_Interp *interp) {
    constexpr char key[] = "tclllama::vision_media_budget";
    auto *stored = static_cast<std::shared_ptr<MediaBudget> *>(
        Tcl_GetAssocData(interp, key, nullptr));
    if (!stored) {
        auto holder = std::make_unique<std::shared_ptr<MediaBudget>>(
            std::make_shared<MediaBudget>());
        stored = holder.get();
        Tcl_SetAssocData(interp, key, delete_budget, holder.release());
    }
    return *stored;
}

/**
 * @brief Release the native owner attached to a Tcl command.
 * @tparam T ImageHandle or Projector.
 * @param[in] data Owner allocated by the publisher.
 */
template <typename T>
static void delete_handle(ClientData data) {
    delete static_cast<T *>(data);
}

/**
 * @brief Destroy a projector after Tcl releases all active preserves.
 * @param[in] data Previously allocated projector.
 */
static void free_projector(char *data) {
    delete reinterpret_cast<Projector *>(data);
}

/**
 * @brief Invalidate the public command and defer destruction while generation uses it.
 * @param[in] data Owned projector command client data.
 */
template <>
void delete_handle<Projector>(ClientData data) {
    auto *projector = static_cast<Projector *>(data);
    projector->token = nullptr;
    Tcl_EventuallyFree(data, free_projector);
}

/**
 * @brief Confirm interpreter, thread and current command token identity.
 * @tparam T ImageHandle or Projector.
 * @param[in] handle Borrowed command owner.
 * @param[in] interp Interpreter dispatching the method.
 * @param[in] proc Expected command dispatcher.
 * @return True for the original command, including after rename.
 */
template <typename T>
static bool valid_handle(T *handle, Tcl_Interp *interp, Tcl_ObjCmdProc *proc) {
    Tcl_CmdInfo info;
    return handle->interp == interp && handle->thread == Tcl_GetCurrentThread() &&
        Tcl_GetCommandInfoFromToken(handle->token, &info) && info.isNativeObjectProc &&
        info.objProc == proc && info.objClientData == handle &&
        info.deleteProc == delete_handle<T> && info.deleteData == handle;
}

/**
 * @brief Transfer a completed resource to a new, unique Tcl command.
 * @tparam T ImageHandle or Projector.
 * @param[in,out] interp Interpreter receiving the command name.
 * @param[in] handle Owned resource to transfer on success.
 * @param[in] prefix Absolute name prefix.
 * @param[in] proc Tcl method dispatcher.
 * @retval TCL_OK The command owns the resource.
 * @retval TCL_ERROR The resource is released without leaving a command.
 */
template <typename T>
static int publish(Tcl_Interp *interp, std::unique_ptr<T> handle, const char *prefix,
    Tcl_ObjCmdProc *proc) {
    std::string name;
    do {
        unsigned long long id;
        if (!tclllama_vision_handle_id(id)) {
            return fail(interp, "LIMIT", "Media handle identity space exhausted");
        }
        name = prefix + std::to_string(id);
    } while (Tcl_FindCommand(interp, name.c_str(), nullptr, TCL_GLOBAL_ONLY));
    handle->interp = interp;
    handle->token = Tcl_CreateObjCommand(interp, name.c_str(), proc, handle.get(), delete_handle<T>);
    if (!handle->token) {
        return fail(interp, "NATIVE", "Could not register media command");
    }
    handle.release();
    Tcl_SetObjResult(interp, Tcl_NewStringObj(name.c_str(), -1));
    return TCL_OK;
}

/**
 * @brief Append a key and value to a fresh result dictionary.
 * @param[in,out] dict Unshared Tcl dictionary.
 * @param[in] key Constant key string.
 * @param[in] value New Tcl value adopted by the dictionary.
 */
static void put(Tcl_Obj *dict, const char *key, Tcl_Obj *value) {
    Tcl_DictObjPut(nullptr, dict, Tcl_NewStringObj(key, -1), value);
}

/**
 * @brief Implement image methods: info, rgb and close.
 * @param[in] data Command's image owner.
 * @param[in,out] interp Owning interpreter and result destination.
 * @param[in] objc Expected command and method words.
 * @param[in] objv Borrowed command arguments.
 * @retval TCL_OK Copied RGB24/metadata or an empty result after closing.
 * @retval TCL_ERROR Invalid dispatch or method with a vision diagnostic.
 */
static int image_command(ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    auto *handle = static_cast<ImageHandle *>(data);
    if (!valid_handle(handle, interp, image_command)) {
        return fail(interp, "HANDLE", "Expected a local image command");
    }
    if (objc != 2) {
        return fail(interp, "INPUT", "Expected image info, rgb or close");
    }
    const auto method = word(objv[1]);
    if (method == "close") {
        Tcl_DeleteCommandFromToken(interp, handle->token);
        Tcl_ResetResult(interp);
        return TCL_OK;
    }
    const auto *bitmap = handle->image->bitmap.get();
    const int bytes = static_cast<int>(mtmd_bitmap_get_n_bytes(bitmap));
    if (method == "rgb") {
        Tcl_SetObjResult(interp, Tcl_NewByteArrayObj(mtmd_bitmap_get_data(bitmap), bytes));
        return TCL_OK;
    }
    if (method != "info") {
        return fail(interp, "INPUT", "Unknown image method");
    }
    auto *info = Tcl_NewDictObj();
    put(info, "width", Tcl_NewIntObj(mtmd_bitmap_get_nx(bitmap)));
    put(info, "height", Tcl_NewIntObj(mtmd_bitmap_get_ny(bitmap)));
    put(info, "format", Tcl_NewStringObj("rgb24", -1));
    put(info, "byteCount", Tcl_NewIntObj(bytes));
    Tcl_SetObjResult(interp, info);
    return TCL_OK;
}

/**
 * @brief Implement projector info and close.
 * @param[in] data Command's projector owner.
 * @param[in,out] interp Owning interpreter and result destination.
 * @param[in] objc Expected command and method words.
 * @param[in] objv Borrowed command arguments.
 * @retval TCL_OK Copied diagnostics or an empty result after closing.
 * @retval TCL_ERROR Invalid dispatch or method with a vision diagnostic.
 */
static int projector_command(ClientData data, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) {
    auto *handle = static_cast<Projector *>(data);
    if (!valid_handle(handle, interp, projector_command)) {
        return fail(interp, "HANDLE", "Expected a local projector command");
    }
    if (objc != 2) {
        return fail(interp, "INPUT", "Expected projector info or close");
    }
    const auto method = word(objv[1]);
    if (method == "close") {
        Tcl_DeleteCommandFromToken(interp, handle->token);
        Tcl_ResetResult(interp);
        return TCL_OK;
    }
    if (method != "info") {
        return fail(interp, "INPUT", "Unknown projector method");
    }
    const auto *context = handle->context.get();
    auto *info = Tcl_NewDictObj();
    put(info, "backend", Tcl_NewStringObj("cpu", -1));
    put(info, "threads", Tcl_NewIntObj(handle->threads));
    put(info, "load_us", Tcl_NewWideIntObj(handle->load_us));
    put(info, "vision", Tcl_NewBooleanObj(true));
    put(info, "opened", Tcl_NewBooleanObj(true));
    put(info, "structuralCompatible", Tcl_NewBooleanObj(true));
    put(info, "pairing", Tcl_NewStringObj("unverified", -1));
    put(info, "embeddingWidth", Tcl_NewIntObj(llama_model_n_embd_inp(handle->owner.model.get())));
    put(info, "mrope", Tcl_NewBooleanObj(mtmd_decode_use_mrope(context)));
    put(info, "nonCausal", Tcl_NewBooleanObj(mtmd_decode_use_non_causal(context, nullptr)));
    put(info, "modelName", Tcl_NewStringObj(handle->model_name.c_str(), -1));
    put(info, "modelSource", Tcl_NewStringObj(handle->model_source.c_str(), -1));
    put(info, "projectorName", Tcl_NewStringObj(handle->projector_name.c_str(), -1));
    put(info, "projectorSource", Tcl_NewStringObj(handle->projector_source.c_str(), -1));
    put(info, "projectorType", Tcl_NewStringObj(handle->projector_type.c_str(), -1));
    Tcl_SetObjResult(interp, info);
    return TCL_OK;
}

/**
 * @brief Check dimensions before computing a safe RGB24 length.
 * @param[in] width Image width in pixels.
 * @param[in] height Image height in pixels.
 * @return RGB24 payload size or zero for dimensions outside the supported bounds.
 */
static size_t rgb_size(int width, int height) {
    static_assert(pixel_limit <= SIZE_MAX / 3, "RGB length must fit in size_t");
    if (width <= 0 || height <= 0 || width > axis_limit || height > axis_limit ||
            static_cast<size_t>(width) > pixel_limit / static_cast<size_t>(height)) {
        return 0;
    }
    return 3 * static_cast<size_t>(width) * static_cast<size_t>(height);
}

/**
 * @brief Require PNG or JPEG framing before asking stb_image to inspect the header.
 * @param[in] bytes Borrowed encoded ByteArray storage.
 * @param[in] length ByteArray length in bytes.
 * @return True for either supported signature with its expected final marker.
 */
static bool encoded_frame(const unsigned char *bytes, int length) {
    constexpr unsigned char png[] = {137, 80, 78, 71, 13, 10, 26, 10};
    constexpr unsigned char iend[] = {0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130};
    const bool png_frame = length >= 20 && std::memcmp(bytes, png, sizeof(png)) == 0 &&
        std::memcmp(bytes + length - sizeof(iend), iend, sizeof(iend)) == 0;
    const bool jpeg_frame = length >= 5 && bytes[0] == 255 && bytes[1] == 216 && bytes[2] == 255 &&
        bytes[length - 2] == 255 && bytes[length - 1] == 217;
    return png_frame || jpeg_frame;
}

/**
 * @brief Compare one required uint32 value before admitting a known layout.
 * @param[in] meta Projector header.
 * @param[in] key Constant GGUF metadata key.
 * @param[in] expected Value required by the reviewed tiler layout.
 * @return True if the key exists with the exact type and value.
 */
static bool match_u32(const gguf_context *meta, const char *key, uint32_t expected) {
    const auto index = gguf_find_key(meta, key);
    return index >= 0 && gguf_get_kv_type(meta, index) == GGUF_TYPE_UINT32 &&
        gguf_get_val_u32(meta, index) == expected;
}

/**
 * @brief Copy an optional bounded GGUF string for projector diagnostics.
 * @param[in] meta Parsed metadata with tensor data omitted.
 * @param[in] key Constant GGUF key.
 * @return Copied value, empty if absent, non-string, or larger than 1023 bytes.
 */
static std::string gguf_string(const gguf_context *meta, const char *key) {
    const int64_t id = gguf_find_key(meta, key);
    if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_STRING) {
        return {};
    }
    const char *value = gguf_get_val_str(meta, id);
    return strnlen(value, 1024) < 1024 ? value : "";
}

/**
 * @brief Copy an optional bounded decoder metadata string.
 * @param[in] model Live native decoder.
 * @param[in] key Constant GGUF key.
 * @return Copied value, empty if absent or larger than 1023 bytes.
 */
static std::string model_string(const llama_model *model, const char *key) {
    char value[1024];
    const int length = llama_model_meta_val_str(model, key, value, sizeof(value));
    return length >= 0 && length < static_cast<int>(sizeof(value)) ? value : "";
}

/**
 * @brief Validate the closed projector options dictionary.
 * @param[in,out] interp Interpreter receiving diagnostics.
 * @param[in,out] options Dictionary of at most one threads key.
 * @param[out] threads Worker count on success.
 * @retval TCL_OK Valid dictionary; empty dictionaries preserve the default.
 * @retval TCL_ERROR Invalid dictionary, key or worker count.
 */
static int parse_options(Tcl_Interp *interp, Tcl_Obj *options, int &threads) {
    int size;
    if (Tcl_DictObjSize(interp, options, &size) != TCL_OK || size > 1) {
        return fail(interp, "INPUT", "Expected a dictionary containing only threads");
    }
    if (size == 0) {
        return TCL_OK;
    }
    Tcl_Obj *key = Tcl_NewStringObj("threads", -1);
    Tcl_IncrRefCount(key);
    Tcl_Obj *value = nullptr;
    const int status = Tcl_DictObjGet(interp, options, key, &value);
    Tcl_DecrRefCount(key);
    if (status != TCL_OK || !value || Tcl_GetIntFromObj(interp, value, &threads) != TCL_OK ||
            threads < 1 || threads > thread_limit) {
        return fail(interp, "INPUT", "Projector threads must be an integer from 1 to 8");
    }
    return TCL_OK;
}

/**
 * @brief Convert a Tcl path to a trusted local regular file path for native IO.
 * @param[in,out] interp Interpreter used for path conversion.
 * @param[in,out] obj Tcl path, potentially acquiring a native representation.
 * @param[out] bytes Initial regular file size on success.
 * @return Copied native path or an empty string for an invalid path.
 */
static std::string projector_path(Tcl_Interp *interp, Tcl_Obj *obj, uintmax_t &bytes) {
    int units;
    const Tcl_UniChar *text = Tcl_GetUnicodeFromObj(obj, &units);
    if (units == 0) {
        return {};
    }
    for (int i = 0; i < units; ++i) {
        if (text[i] == 0) {
            return {};
        }
    }
    if (Tcl_FSConvertToPathType(interp, obj) != TCL_OK) {
        return {};
    }
    const auto *path = static_cast<const char *>(Tcl_FSGetNativePath(obj));
    struct stat status;
    if (!path || stat(path, &status) != 0 || !S_ISREG(status.st_mode) || status.st_size < 0) {
        return {};
    }
    bytes = static_cast<uintmax_t>(status.st_size);
    return path;
}

/**
 * @brief Verify that the final tensor's payload lies within the projector file.
 * @param[in] meta Parsed GGUF metadata with validated ordered tensor offsets.
 * @param[in] bytes File size observed before opening the trusted path.
 * @return True if all actual tensor data is present, including the final payload.
 */
static bool projector_payload_present(const gguf_context *meta, uintmax_t bytes) {
    const int64_t count = gguf_get_n_tensors(meta);
    if (count <= 0) {
        return false;
    }
    const uintmax_t data_offset = gguf_get_data_offset(meta);
    const uintmax_t tensor_offset = gguf_get_tensor_offset(meta, count - 1);
    return data_offset <= bytes && tensor_offset <= bytes - data_offset &&
        gguf_get_tensor_size(meta, count - 1) <= bytes - data_offset - tensor_offset;
}

} // namespace tclllama_vision

/*
 * Function: tclllama_vision_image
 * Contract: vision_media.h, tclllama_vision_image.
 * Description: Resolve the registered token and alias the bitmap in its shared owner.
 */
std::shared_ptr<const mtmd_bitmap> tclllama_vision_image(Tcl_Interp *interp, Tcl_Obj *name) {
    using namespace tclllama_vision;
    const Tcl_Command token = Tcl_GetCommandFromObj(interp, name);
    Tcl_CmdInfo info;
    if (!token || !Tcl_GetCommandInfoFromToken(token, &info) ||
            info.objProc != image_command || !info.objClientData) {
        return {};
    }
    auto *handle = static_cast<ImageHandle *>(info.objClientData);
    if (handle->token != token || !valid_handle(handle, interp, image_command)) {
        return {};
    }
    return {handle->image, handle->image->bitmap.get()};
}

/*
 * Function: tclllama_image_create
 * Contract: vision_media.h, tclllama_image_create.
 * Description: Check the Tcl representation and image bounds before any payload copy.
 * Processing flow:
 * - P1. Validate the arguments and inspect the encoded header if present.
 * - P2. Reserve retained bytes, decode if necessary, then make the native RGB copy.
 * - P3. Publish only a verified bitmap.
 */
int tclllama_image_create(ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    using namespace tclllama_vision;
    const auto mode = objc > 1 ? word(objv[1]) : std::string_view{};
    const bool encoded = mode == "encoded";
    if (!(encoded && objc == 3) && !(mode == "rgb24" && objc == 5)) {
        return fail(interp, "INPUT", "Expected image_create rgb24 width height bytes or encoded bytes");
    }
    int width = 0;
    int height = 0;
    if (!encoded && (Tcl_GetIntFromObj(interp, objv[2], &width) != TCL_OK ||
            Tcl_GetIntFromObj(interp, objv[3], &height) != TCL_OK)) {
        return fail(interp, "INPUT", "Image dimensions must be integers");
    }
    auto *input = objv[objc - 1];
    if (input->typePtr != Tcl_GetObjType("bytearray")) {
        return fail(interp, "INPUT", "Image data must be a Tcl ByteArray");
    }
    int length;
    const unsigned char *bytes = Tcl_GetByteArrayFromObj(input, &length);
    if (encoded && static_cast<size_t>(length) > encoded_limit) {
        return fail(interp, "LIMIT", "Encoded image exceeds 4 MiB");
    }
    DecodeScope scratch;
    if (encoded) {
        int channels;
        if (!encoded_frame(bytes, length) ||
                !stbi_info_from_memory(bytes, length, &width, &height, &channels)) {
            return fail(interp, "FORMAT", "Expected a complete PNG or JPEG with a valid header");
        }
    }
    const size_t size = rgb_size(width, height);
    if (size == 0) {
        return fail(interp, "LIMIT", "Image dimensions exceed allowed axes or pixel count");
    }
    if (!encoded && size != static_cast<size_t>(length)) {
        return fail(interp, "INPUT", "RGB24 length does not match the image dimensions");
    }
    auto budget = media_budget(interp);
    if (size > rgb_limit - budget->rgb) {
        return fail(interp, "LIMIT", "Interpreter retained RGB quota exceeded");
    }
    // C++17 aggregate initialization constructs the noncopyable reservation in place.
    auto image = std::shared_ptr<Image>(new Image{{budget, &MediaBudget::rgb, size}});
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> decoded(nullptr, stbi_image_free);
    if (encoded) {
        int decoded_width;
        int decoded_height;
        int channels;
        decoded.reset(stbi_load_from_memory(bytes, length, &decoded_width, &decoded_height,
            &channels, 3));
        if (!decoded || decoded_width != width || decoded_height != height ||
                rgb_size(decoded_width, decoded_height) != size) {
            return scratch.budget.refused
                ? fail(interp, "LIMIT", "Image decoder exceeded its temporary heap budget")
                : fail(interp, "FORMAT", "Image data or decoded dimensions are invalid");
        }
        bytes = decoded.get();
    }
    image->bitmap.reset(mtmd_bitmap_init(width, height, bytes));
    if (!image->bitmap || mtmd_bitmap_get_n_bytes(image->bitmap.get()) != size) {
        return fail(interp, "NATIVE", "Could not create an RGB24 bitmap");
    }
    auto handle = std::make_unique<ImageHandle>();
    handle->image = std::move(image);
    return publish(interp, std::move(handle), "::llama::image", image_command);
} catch (const std::exception &error) {
    return tclllama_vision::fail(interp, "NATIVE", error.what());
} catch (...) {
    return tclllama_vision::fail(interp, "NATIVE", "Unknown image error");
}

/*
 * Function: tclllama_projector_open
 * Contract: vision_media.h, tclllama_projector_open.
 * Description: Reserve a slot and exclusively borrow the retained decoder
 * while MTMD checks dimensions and opens the native visual encoder.
 */
int tclllama_projector_open(ClientData, Tcl_Interp *interp, int objc, Tcl_Obj *const objv[]) try {
    using namespace tclllama_vision;
    if (objc != 3 && !(objc == 5 && word(objv[3]) == "-options")) {
        return fail(interp, "INPUT", "Expected projector_open modelHandle path ?-options dict?");
    }
    int threads = 2;
    if (objc == 5 && parse_options(interp, objv[4], threads) != TCL_OK) {
        return TCL_ERROR;
    }
    uintmax_t file_bytes = 0;
    const std::string path = projector_path(interp, objv[2], file_bytes);
    if (path.empty()) {
        return fail(interp, "PATH", "Projector requires a readable native regular file");
    }
    auto model = tclllama_vision_model(interp, objv[1]);
    if (!model.model) {
        return fail(interp, "HANDLE", "Expected a live local decoder model command");
    }
    if (*model.busy) {
        return fail(interp, "BUSY", "Model is busy");
    }
    auto budget = media_budget(interp);
    if (budget->projectors >= projector_limit) {
        return fail(interp, "LIMIT", "Interpreter projector quota exceeded");
    }
    auto handle = std::make_unique<Projector>(budget, model, threads);
    ModelUse use(*model.busy);
    const llama_model *native_model = model.model.get();
    if (!llama_model_has_decoder(native_model)) {
        return fail(interp, "PROJECTOR", "The model must have a decoder");
    }
    handle->model_name = model_string(native_model, "general.name");
    handle->model_source = model_string(native_model, "general.source.url");
    if (handle->model_source.empty()) {
        handle->model_source = model_string(native_model, "general.url");
    }
    {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
            gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
        if (!meta) {
            return fail(interp, "PROJECTOR", "Could not read projector GGUF metadata");
        }
        const int64_t vision = gguf_find_key(meta.get(), "clip.has_vision_encoder");
        if (gguf_string(meta.get(), "general.architecture") != "clip" || vision < 0 ||
                gguf_get_kv_type(meta.get(), vision) != GGUF_TYPE_BOOL ||
                !gguf_get_val_bool(meta.get(), vision)) {
            return fail(interp, "PROJECTOR", "GGUF must declare a visual projector");
        }
        if (!projector_payload_present(meta.get(), file_bytes)) {
            return fail(interp, "PROJECTOR", "Projector GGUF tensor data is incomplete");
        }
        handle->projector_name = gguf_string(meta.get(), "general.name");
        handle->projector_source = gguf_string(meta.get(), "general.source.url");
        if (handle->projector_source.empty()) {
            handle->projector_source = gguf_string(meta.get(), "general.url");
        }
        handle->projector_type = gguf_string(meta.get(), "clip.projector_type");
        handle->smolvlm_layout = handle->projector_type == "idefics3" &&
            match_u32(meta.get(), "clip.vision.image_size", 512) &&
            match_u32(meta.get(), "clip.vision.patch_size", 16) &&
            match_u32(meta.get(), "clip.vision.projector.scale_factor", 4) &&
            match_u32(meta.get(), "clip.vision.projection_dim", 576) &&
            gguf_find_key(meta.get(), "clip.vision.preproc_image_size") < 0;
    }
    auto params = mtmd_context_params_default();
    params.use_gpu = false;
    params.warmup = false;
    params.print_timings = false;
    params.n_threads = threads;
    const int64_t start_load = ggml_time_us();
    handle->context.reset(mtmd_init_from_file(path.c_str(), native_model, params));
    handle->load_us = ggml_time_us() - start_load;
    if (!handle->context || !mtmd_support_vision(handle->context.get())) {
        return fail(interp, "PROJECTOR", "MTMD could not open a compatible visual projector");
    }
    return publish(interp, std::move(handle), "::llama::projector", projector_command);
} catch (const std::exception &error) {
    return tclllama_vision::fail(interp, "NATIVE", error.what());
} catch (...) {
    return tclllama_vision::fail(interp, "NATIVE", "Unknown projector error");
}


// See the primary tclllama_vision namespace contract above.
namespace tclllama_vision {

constexpr size_t prepare_chunks = 64;
constexpr size_t prepare_tiles = 16;
constexpr size_t prepare_rows = 2048;
constexpr size_t prepare_positions = 2048;
constexpr size_t prepare_visual_rows = 1024;
constexpr size_t rows_per_tile = 64;

/** @brief Validated dimensions and origin of one borrowed native chunk. */
struct PreparedChunk {
    const mtmd_input_chunk *chunk;
    size_t rows;
    size_t positions;
    int slot;
};

/**
 * @brief Return a structured prepare diagnostic.
 * @param[in,out] interp Interpreter receiving the error.
 * @param[in] reason Static failure category.
 * @param[in] message NUL-terminated diagnostic.
 * @param[in] stage Public operation reporting the failure.
 * @return TCL_ERROR.
 */
static int prepare_error(Tcl_Interp *interp, const char *reason, const char *message,
    const char *stage = "PREPARE") {
    Tcl_SetObjResult(interp, Tcl_NewStringObj(message, -1));
    Tcl_SetErrorCode(interp, "TCLLLAMA", "ADVANCED", stage, reason, nullptr);
    return TCL_ERROR;
}

/**
 * @brief Predict the pin's unscaled Idefics3 crop grid plus overview.
 * @param[in] bitmap Retained RGB24 image, with axes bounded by image creation.
 * @return Number of visual chunks, including the overview.
 */
static size_t smolvlm_tiles(const mtmd_bitmap *bitmap) {
    const auto cols = std::max(1u, (mtmd_bitmap_get_nx(bitmap) + 256) / 512);
    const auto rows = std::max(1u, (mtmd_bitmap_get_ny(bitmap) + 256) / 512);
    return cols * rows + 1;
}

/**
 * @brief Create copied diagnostics from verified native chunks.
 * @param[in] chunks Validated ordered chunk views, live until the copy completes.
 * @param[in] vocab Vocabulary supplying global BOS/EOS policy.
 * @param[in] vision_rows Total rows of visual inputs.
 * @param[in] tiles Number of visual chunks including overviews.
 * @param[in] images Number of original image appearances.
 * @return New unreferenced Tcl dictionary.
 */
static Tcl_Obj *describe_prepared(const std::vector<PreparedChunk> &chunks,
    const llama_vocab *vocab, size_t vision_rows, size_t tiles, size_t images) {
    auto *result = Tcl_NewDictObj();
    auto *items = Tcl_NewListObj(0, nullptr);
    size_t row = 0;
    size_t position = 0;
    size_t text_tokens = 0;
    for (const auto &entry : chunks) {
        auto *item = Tcl_NewDictObj();
        put(item, "rowStart", Tcl_NewWideIntObj(row));
        put(item, "rows", Tcl_NewWideIntObj(entry.rows));
        put(item, "positionStart", Tcl_NewWideIntObj(position));
        put(item, "positions", Tcl_NewWideIntObj(entry.positions));
        if (entry.slot < 0) {
            put(item, "type", Tcl_NewStringObj("text", -1));
            auto *tokens = Tcl_NewListObj(0, nullptr);
            size_t count = 0;
            const auto *ids = mtmd_input_chunk_get_tokens_text(entry.chunk, &count);
            for (size_t i = 0; i < count; ++i) {
                Tcl_ListObjAppendElement(nullptr, tokens, Tcl_NewIntObj(ids[i]));
            }
            text_tokens += count;
            put(item, "tokenIds", tokens);
        } else {
            put(item, "type", Tcl_NewStringObj("image", -1));
            put(item, "slot", Tcl_NewIntObj(entry.slot));
        }
        row += entry.rows;
        position += entry.positions;
        Tcl_ListObjAppendElement(nullptr, items, item);
    }
    put(result, "chunks", items);
    put(result, "chunkCount", Tcl_NewWideIntObj(chunks.size()));
    put(result, "rows", Tcl_NewWideIntObj(row));
    put(result, "positions", Tcl_NewWideIntObj(position));
    put(result, "textTokens", Tcl_NewWideIntObj(text_tokens));
    put(result, "imageRows", Tcl_NewWideIntObj(vision_rows));
    put(result, "tiles", Tcl_NewWideIntObj(tiles));
    put(result, "imageCount", Tcl_NewWideIntObj(images));
    put(result, "addSpecial", Tcl_NewBooleanObj(true));
    put(result, "addBos", Tcl_NewBooleanObj(llama_vocab_get_add_bos(vocab)));
    put(result, "addEos", Tcl_NewBooleanObj(llama_vocab_get_add_eos(vocab)));
    return result;
}

} // namespace tclllama_vision

/** @brief Own one reserved projector and the native chunks of one invocation. */
struct VisionExecution {
    std::shared_ptr<tclllama_vision::Projector> projector;
    tclllama_vision::Reservation reservation;
    const char *stage;
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> native{
        nullptr, mtmd_input_chunks_free};
    std::vector<tclllama_vision::PreparedChunk> chunks;
    size_t rows = 0;
    size_t image_rows = 0;
    size_t tiles = 0;
    size_t images = 0;

    /**
     * @brief Hold the interpreter preparation slot and deferred projector lifetime.
     * @param[in] handle Projector preserved before any native processing or callbacks.
     * @param[in] operation Static Tcl operation name for diagnostic errors.
     */
    VisionExecution(std::shared_ptr<tclllama_vision::Projector> handle, const char *operation)
        : projector(std::move(handle)),
          reservation(projector->reservation.budget, &tclllama_vision::MediaBudget::preparing, 1),
          stage(operation) {}
};

/**
 * @brief Resolve and reserve an eligible projector for the selected operation.
 * @param[in,out] interp Owner interpreter.
 * @param[in] name Borrowed Tcl projector name.
 * @param[in] owner Required model identity.
 * @param[in] generating True when the caller already owns the model busy flag.
 * @return Exclusive reservation or empty with a diagnostic.
 */
static std::shared_ptr<VisionExecution> acquire_vision(Tcl_Interp *interp, Tcl_Obj *name,
    LlamaModelOwner *owner, bool generating) {
    using namespace tclllama_vision;
    const char *stage = generating ? "GENERATE" : "PREPARE";
    const auto token = Tcl_GetCommandFromObj(interp, name);
    Tcl_CmdInfo info;
    if (!token || !Tcl_GetCommandInfoFromToken(token, &info) ||
            info.objProc != projector_command || !info.objClientData) {
        prepare_error(interp, "HANDLE", "expected a live local projector command", stage);
        return {};
    }
    auto *projector = static_cast<Projector *>(info.objClientData);
    if (projector->token != token || !valid_handle(projector, interp, projector_command)) {
        prepare_error(interp, "HANDLE", "expected a live local projector command", stage);
        return {};
    }
    if (!owner || projector->owner.identity != owner) {
        prepare_error(interp, "OWNER", "plan and projector require the same model owner", stage);
        return {};
    }
    const auto *context = projector->context.get();
    if (!projector->smolvlm_layout || mtmd_decode_use_mrope(context) ||
            mtmd_decode_use_non_causal(context, nullptr)) {
        prepare_error(interp, "UNSUPPORTED", "prepare requires the accredited causal Idefics3 layout", stage);
        return {};
    }
    const auto budget = projector->reservation.budget;
    if (*projector->owner.busy != generating || budget->preparing != 0) {
        prepare_error(interp, "BUSY", "the interpreter or model is already preparing or executing", stage);
        return {};
    }
    Tcl_Preserve(projector);
    /** @brief Release the deferred projector lifetime after the caller stops using it. */
    const auto release = [](Projector *saved) { Tcl_Release(saved); };
    return std::make_shared<VisionExecution>(std::shared_ptr<Projector>(projector, release), stage);
}

/*
 * Function: tclllama_vision_acquire
 * Contract: vision_media.h, tclllama_vision_acquire.
 * Description: Reserve generation's projector before any user callbacks.
 */
std::shared_ptr<VisionExecution> tclllama_vision_acquire(Tcl_Interp *interp, Tcl_Obj *name,
    LlamaModelOwner *owner) {
    return acquire_vision(interp, name, owner, true);
}

/*
 * Function: tclllama_vision_alive
 * Contract: vision_media.h, tclllama_vision_alive.
 * Description: Observe invalidation without resolving a renameable Tcl name.
 */
bool tclllama_vision_alive(const VisionExecution *execution) {
    return !execution || execution->projector->token;
}

/*
 * Function: tclllama_vision_build
 * Contract: vision_media.h, tclllama_vision_build.
 * Description: Bound crop work, prepare ordered MTMD inputs and move verified chunks into the invocation.
 */
int tclllama_vision_build(Tcl_Interp *interp, VisionExecution &execution,
    const std::vector<VisionPart> &parts) try {
    using namespace tclllama_vision;
    const auto *context = execution.projector->context.get();
    /** @brief Report an error under the operation that requested the native chunks. */
    const auto error = [&](const char *reason, const char *message) {
        return prepare_error(interp, reason, message, execution.stage);
    };
    // --- P2. Check scratch work before cloning or preprocessing the images
    std::vector<size_t> slot_tiles;
    size_t expected_tiles = 0;
    for (const auto &part : parts) {
        if (part.image) {
            const auto tiles = smolvlm_tiles(part.image);
            if (slot_tiles.size() >= vision_image_limit || tiles > prepare_tiles - expected_tiles) {
                return error("LIMIT", "visual preparation exceeds its image or tile budget");
            }
            expected_tiles += tiles;
            slot_tiles.push_back(tiles);
        }
    }
    if (slot_tiles.empty()) {
        return error("INTEGRITY", "visual plan has no image appearances");
    }

    using Bitmap = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;
    std::vector<Bitmap> bitmaps;
    bitmaps.reserve(slot_tiles.size());
    std::vector<mtmd_input_text> text(parts.size());
    std::vector<mtmd_input_part> native(parts.size());
    std::vector<const mtmd_input_part *> ordered;
    ordered.reserve(parts.size());
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto &part = parts[i];
        if (part.image) {
            const auto slot = std::to_string(bitmaps.size());
            const auto *source = part.image;
            Bitmap bitmap(mtmd_bitmap_init(mtmd_bitmap_get_nx(source), mtmd_bitmap_get_ny(source),
                mtmd_bitmap_get_data(source)), mtmd_bitmap_free);
            mtmd_bitmap_set_id(bitmap.get(), slot.c_str());
            native[i] = {nullptr, bitmap.get()};
            bitmaps.push_back(std::move(bitmap));
        } else {
            text[i] = {part.text, part.length, false, part.parse_special};
            native[i] = {&text[i], nullptr};
        }
        ordered.push_back(&native[i]);
    }

    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> native_chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    if (!native_chunks || mtmd_tokenize_from_parts(context, native_chunks.get(),
            ordered.data(), ordered.size(), true) != 0) {
        return error("NATIVE", "MTMD could not prepare the typed prompt");
    }

    // --- P3. Check causal positions, per-slot ordering and totals before copying
    const size_t count = mtmd_input_chunks_size(native_chunks.get());
    if (count == 0 || count > prepare_chunks) {
        return error("LIMIT", "prepared chunk count exceeds the diagnostic budget");
    }
    std::vector<PreparedChunk> chunks;
    chunks.reserve(count);
    size_t rows = 0;
    size_t positions = 0;
    size_t visual_rows = 0;
    size_t current_slot = 0;
    size_t in_slot = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto *chunk = mtmd_input_chunks_get(native_chunks.get(), i);
        const auto type = mtmd_input_chunk_get_type(chunk);
        const auto n_rows = mtmd_input_chunk_get_n_tokens(chunk);
        const auto n_pos = mtmd_input_chunk_get_n_pos(chunk);
        if (n_rows == 0 || n_pos <= 0 || n_rows > prepare_rows - rows ||
                static_cast<size_t>(n_pos) > prepare_positions - positions) {
            return error("LIMIT", "prepared rows or positions exceed 2048");
        }
        if (static_cast<size_t>(n_pos) != n_rows) {
            return error("UNSUPPORTED", "prepared positions require a different layout");
        }
        int slot = -1;
        if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            const char *id = mtmd_input_chunk_get_id(chunk);
            if (current_slot >= slot_tiles.size() || !id || id != std::to_string(current_slot) ||
                    n_rows != rows_per_tile || mtmd_decode_use_non_causal(context, chunk)) {
                return error("INTEGRITY", "unexpected visual chunk identity, order or layout");
            }
            if (n_rows > prepare_visual_rows - visual_rows) {
                return error("LIMIT", "prepared visual rows exceed 1024");
            }
            slot = static_cast<int>(current_slot);
            visual_rows += n_rows;
            if (++in_slot == slot_tiles[current_slot]) {
                ++current_slot;
                in_slot = 0;
            }
        } else if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t text_count = 0;
            if (!mtmd_input_chunk_get_tokens_text(chunk, &text_count) || text_count != n_rows) {
                return error("INTEGRITY", "invalid prepared text chunk");
            }
        } else {
            return error("INTEGRITY", "unexpected modality in prepared chunks");
        }
        chunks.push_back({chunk, n_rows, static_cast<size_t>(n_pos), slot});
        rows += n_rows;
        positions += n_pos;
    }
    if (current_slot != slot_tiles.size() || in_slot != 0) {
        return error("INTEGRITY", "missing planned visual chunks");
    }
    execution.native = std::move(native_chunks);
    execution.chunks = std::move(chunks);
    execution.rows = rows;
    execution.image_rows = visual_rows;
    execution.tiles = expected_tiles;
    execution.images = slot_tiles.size();
    return TCL_OK;
} catch (const std::exception &error) {
    return tclllama_vision::prepare_error(interp, "NATIVE", error.what(), execution.stage);
} catch (...) {
    return tclllama_vision::prepare_error(interp, "NATIVE", "unknown multimodal preparation failure",
        execution.stage);
}

/*
 * Function: tclllama_vision_rows
 * Contract: vision_media.h, tclllama_vision_rows.
 * Description: Return the bounded prompt size checked before prefill.
 */
int tclllama_vision_rows(const VisionExecution &execution) {
    return static_cast<int>(execution.rows);
}

/*
 * Function: tclllama_vision_diagnostics
 * Contract: vision_media.h, tclllama_vision_diagnostics.
 * Description: Copy chunk metadata before releasing native chunks.
 */
Tcl_Obj *tclllama_vision_diagnostics(const VisionExecution &execution) {
    return tclllama_vision::describe_prepared(execution.chunks,
        llama_model_get_vocab(execution.projector->owner.model.get()),
        execution.image_rows, execution.tiles, execution.images);
}

/*
 * Function: tclllama_vision_release_chunks
 * Contract: vision_media.h, tclllama_vision_release_chunks.
 * Description: Drop all borrowed chunk views and their owning native storage.
 */
void tclllama_vision_release_chunks(VisionExecution &execution) {
    execution.chunks.clear();
    execution.native.reset();
}

/*
 * Function: tclllama_vision_prepare
 * Contract: vision_media.h, tclllama_vision_prepare.
 * Description: Use the same native preparation as generation without allocating a decoder.
 */
int tclllama_vision_prepare(Tcl_Interp *interp, Tcl_Obj *name, LlamaModelOwner *owner,
    const std::vector<VisionPart> &parts) try {
    auto execution = acquire_vision(interp, name, owner, false);
    if (!execution) {
        return TCL_ERROR;
    }
    tclllama_vision::ModelUse use(*execution->projector->owner.busy);
    const int code = tclllama_vision_build(interp, *execution, parts);
    if (code == TCL_OK) {
        Tcl_SetObjResult(interp, tclllama_vision_diagnostics(*execution));
    }
    return code;
} catch (const std::exception &error) {
    return tclllama_vision::prepare_error(interp, "NATIVE", error.what());
} catch (...) {
    return tclllama_vision::prepare_error(interp, "NATIVE", "unknown multimodal preparation failure");
}

/*
 * Function: tclllama_vision_prefill
 * Contract: vision_media.h, tclllama_vision_prefill.
 * Description: Prefill ordered text or image chunks with a final textual logits row.
 * Processing flow:
 * - P1. Require a textual tail and check the pre-mutation fault boundary.
 * - P2. Poll before a chunk and after projection, before borrowing any embeddings.
 * - P3. Decode immediately, verify position advancement and expose successful work.
 */
int tclllama_vision_prefill(Tcl_Interp *interp, VisionExecution &execution,
    llama_context *context, const std::function<int(int, bool &)> &checkpoint,
    TextGenerationProgress &progress) {
    using namespace tclllama_vision;
    /** @brief Preserve Tcl completion options and latch successful cancellation. */
    const auto poll = [&](bool &keep) {
        const int code = checkpoint(0, keep);
        if (code == TCL_OK && !keep) {
            progress.reason = "cancelled";
        }
        return code;
    };
    if (execution.chunks.empty() || execution.chunks.back().slot >= 0) {
        return prepare_error(interp, "UNSUPPORTED", "visualization requires a final textual logits row",
            execution.stage);
    }
    if (tclllama_vision_fault(interp, "vision_before_prefill")) {
        return prepare_error(interp, "PREFILL", "injected visual fault before KV mutation", execution.stage);
    }
    auto *projector = execution.projector->context.get();
    for (size_t i = 0; i < execution.chunks.size(); ++i) {
        const auto &entry = execution.chunks[i];
        bool keep = true;
        int code = poll(keep);
        if (code != TCL_OK || !keep) {
            return code;
        }
        if (entry.slot >= 0) {
            if (!tclllama_execution_checkpoint(interp, "visionEncodeEnter")) {
                progress.reason = "cancelled";
                return TCL_OK;
            }
            const auto start = ggml_time_us();
            const int encoded = mtmd_encode_chunk(projector, entry.chunk);
            const bool keep_encoding = tclllama_execution_checkpoint(interp, "visionEncodeReturn");
            progress.encode_us += ggml_time_us() - start;
            if (!keep_encoding) {
                progress.reason = "cancelled";
                return TCL_OK;
            }
            if (encoded != 0 || tclllama_vision_fault(interp, "vision_after_encode")) {
                return prepare_error(interp, "ENCODE", "visual projection failed", execution.stage);
            }
            code = poll(keep);
            if (code != TCL_OK || !keep) {
                return code;
            }
        }
        const int position = progress.positions;
        llama_pos next = position;
        const auto start = ggml_time_us();
        int decoded;
        if (entry.slot < 0) {
            decoded = mtmd_helper_eval_chunk_single(projector, context, entry.chunk, position, 0,
                progress.batch, i + 1 == execution.chunks.size(), &next);
        } else {
            float *embedding = mtmd_get_output_embd(projector);
            if (!embedding) {
                return prepare_error(interp, "ENCODE", "projector produced no embeddings", execution.stage);
            }
            decoded = mtmd_helper_decode_image_chunk(projector, context, entry.chunk, embedding,
                position, 0, progress.batch, &next, nullptr, nullptr);
        }
        progress.prefill_us += ggml_time_us() - start;
        if (decoded != 0 || next != position + static_cast<int>(entry.positions)) {
            return prepare_error(interp, "PREFILL", "visual plan prefill failed or advanced unexpectedly",
                execution.stage);
        }
        progress.rows += static_cast<int>(entry.rows);
        progress.positions = next;
        progress.batches += (static_cast<int>(entry.rows) + progress.batch - 1) / progress.batch;
        if (entry.slot >= 0) {
            progress.image_rows += static_cast<int>(entry.rows);
            progress.image_slots.push_back(entry.slot);
        }
        if (i == 0 && tclllama_vision_fault(interp, "vision_after_prefill")) {
            return prepare_error(interp, "PREFILL", "injected visual fault after KV mutation", execution.stage);
        }
    }
    return TCL_OK;
}
