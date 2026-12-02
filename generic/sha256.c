/**
 * ========================================================================
 * @file sha256.c
 * @brief Expose OpenSSL EVP SHA-256 to Tcl.
 * Project: Tcl-Llama
 * Module: SHA-256 extension
 * License: MIT (see LICENSE).
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Sha256_Init(), sha256 2.0, ::sha256::{file,init,update,final,data,cleanup}
 *     and the legacy global sha256file command.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Tcl 8.6, OpenSSL EVP, POSIX threads.
 *     The direct build uses C11; the TEA build uses C++11 with Tcl Stubs.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Files:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     The file command reads a native filesystem path using fopen in binary mode.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Load the module with load $library Sha256, then call ::sha256::data $bytes
 *     or ::sha256::file $path. For streaming, use init, update and final in order.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Each interpreter owns its incremental registry. Final consumes one context,
 *     cleanup releases all its contexts, and interpreter deletion frees the registry.
 *     A failed EVP update also consumes its slot.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Use each interpreter in its owning thread. Each registry has 256 slots.
 *     Use one native provider image per process.
 *     The file command uses stdio, outside Tcl VFS.
 *
 * ========================================================================
 */
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include <openssl/evp.h>
#include <tcl.h>

#ifdef __cplusplus
#include <atomic>
#include <new>
typedef std::atomic<unsigned long> Sha256AtomicId;
#define SHA256_THREAD_LOCAL thread_local
using std::atomic_compare_exchange_weak_explicit;
using std::atomic_load_explicit;
using std::memory_order_relaxed;
#else
#include <stdatomic.h>
typedef _Atomic unsigned long Sha256AtomicId;
#define SHA256_THREAD_LOCAL _Thread_local
#endif

/* ========================================================================
 * Module: incremental digests
 * Description: Hash byte arrays and native files using OpenSSL EVP.
 * Public API: Tcl commands in the sha256 namespace and ::sha256file.
 * Internal groups: Slot ownership, handle parsing, EVP and Tcl callbacks.
 * State: A per-interpreter registry with locally owned slots and a shared
 *     atomic counter in the single active image.
 * Dependencies: Tcl 8.6 and OpenSSL EVP.
 * Lifecycle: A slot is acquired on init and consumed by final or failed
 *     update. Cleanup and interpreter teardown release remaining slots.
 * Restrictions: Each Tcl interpreter and its slots stay on their owning
 *     thread. Native file hashing bypasses the Tcl VFS.
 * ======================================================================== */

#define SHA256_MAX_CONTEXTS 256
#define SHA256_BYTES 32
#define SHA256_HANDLE_PREFIX "sha256ctx_"

typedef struct {
    unsigned long id;
    EVP_MD_CTX *ctx;
} Sha256Context;

typedef struct {
    Sha256Context slots[SHA256_MAX_CONTEXTS];
} Sha256Registry;

static const char registry_key[] = "tclllama::sha256::registry";
static Sha256AtomicId next_id = {1};

/**
 * @brief Set a SHA-256 Tcl diagnostic.
 * @param[in,out] interp Interpreter receiving the error code and message.
 * @param[in] kind Error class appended to the SHA256 prefix.
 * @param[in] message NUL-terminated diagnostic text copied into the Tcl result.
 * @retval TCL_ERROR A typed error and its message are installed.
 */
static int sha256_error(Tcl_Interp *interp, const char *kind, const char *message) {
    Tcl_SetErrorCode(interp, "SHA256", kind, NULL);
    Tcl_SetObjResult(interp, Tcl_NewStringObj(message, -1));
    return TCL_ERROR;
}

/**
 * @brief Reserve one unused positive handle ID in the active image.
 * @return A value in 1..ULONG_MAX, or zero after permanent exhaustion.
 * @par Concurrency
 * Relaxed atomic compare-and-exchange provides uniqueness. Only the
 * numeric sequence is shared. The caller publishes its own slot.
 */
static unsigned long reserve_id(void) {
    unsigned long id = atomic_load_explicit(&next_id, memory_order_relaxed);
    while (id != 0) {
        unsigned long successor = id == ULONG_MAX ? 0 : id + 1;
        if (atomic_compare_exchange_weak_explicit(
                &next_id, &id, successor, memory_order_relaxed, memory_order_relaxed)) {
            return id;
        }
    }
    return 0;
}

/**
 * @brief Release a live slot and reset its ID to zero.
 * @param[in,out] slot Interpreter-owned slot containing an active EVP digest.
 * @par Ownership
 * Destroys the owned EVP_MD_CTX. The slot stays in its owner's array.
 */
static void release_context(Sha256Context *slot) {
    EVP_MD_CTX_free(slot->ctx);
    slot->ctx = NULL;
    slot->id = 0;
}

/**
 * @brief Release every live EVP context in the given registry.
 * @param[in,out] registry The calling interpreter's live slot array.
 * @return The number of contexts released, in the range 0..256.
 */
static int clear_registry(Sha256Registry *registry) {
    int released = 0;
    for (int i = 0; i < SHA256_MAX_CONTEXTS; ++i) {
        if (registry->slots[i].ctx) {
            release_context(&registry->slots[i]);
            ++released;
        }
    }
    return released;
}

/**
 * @brief Destroy an interpreter's SHA-256 registry.
 * @param[in] data Associated data owning its storage and live slots.
 * @param[in] interp Interpreter that Tcl is deleting, unused here.
 * @par Ownership
 * Releases the EVP contexts and the Tcl-allocated registry.
 * @par Execution cycle
 * Tcl invokes this callback once on interpreter deletion. Initialization
 * rollback can also invoke it for its own detached allocation.
 */
static void delete_registry(ClientData data, Tcl_Interp *interp) {
    Sha256Registry *registry = (Sha256Registry *) data;
    (void) interp;
    clear_registry(registry);
    Tcl_Free((char *) registry);
}

/**
 * @brief Resolve a canonical handle only in the invoking interpreter.
 * @param[in,out] interp Interpreter receiving SHA256 HANDLE on failure.
 * @param[in,out] registry The calling interpreter's slot table.
 * @param[in] handle Borrowed Tcl string object with the complete handle.
 * @return Borrowed live slot or NULL for invalid syntax or unknown ID.
 * @par Ownership
 * The result stays valid only while its slot remains live.
 * @par Processing flow
 * P1. Parse the positive decimal value and reject overflow or trailing bytes.
 * P2. Look up the ID in this interpreter's registry.
 */
static Sha256Context *find_context(Tcl_Interp *interp, Sha256Registry *registry,
    Tcl_Obj *handle) {
    // --- P1. Parse the complete canonical handle
    int length;
    const char *bytes = Tcl_GetStringFromObj(handle, &length);
    const int prefix_length = sizeof(SHA256_HANDLE_PREFIX) - 1;
    unsigned long id = 0;

    if (length <= prefix_length ||
        memcmp(bytes, SHA256_HANDLE_PREFIX, prefix_length) != 0 ||
        bytes[prefix_length] < '1' || bytes[prefix_length] > '9') {
        sha256_error(interp, "HANDLE", "Invalid handle");
        return NULL;
    }
    for (int i = prefix_length; i < length; ++i) {
        int digit = bytes[i] - '0';
        if (digit < 0 || digit > 9 || id > (ULONG_MAX - digit) / 10) {
            sha256_error(interp, "HANDLE", "Invalid handle");
            return NULL;
        }
        id = id * 10 + digit;
    }
    // --- P2. Look up the ID in the calling interpreter
    for (int i = 0; i < SHA256_MAX_CONTEXTS; ++i) {
        if (registry->slots[i].id == id) {
            return &registry->slots[i];
        }
    }
    sha256_error(interp, "HANDLE", "Context not found");
    return NULL;
}

/**
 * @brief Allocate and initialize a temporary OpenSSL SHA-256 digest.
 * @param[in,out] interp Interpreter receiving SHA256 EVP on failure.
 * @return Caller-owned EVP context on success, or NULL on an EVP failure.
 * @par Ownership
 * Frees an incomplete allocation. The caller owns a successful result.
 */
static EVP_MD_CTX *create_digest(Tcl_Interp *interp) {
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) {
        sha256_error(interp, "EVP", "Failed to create digest context");
        return NULL;
    }
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), NULL) != 1) {
        EVP_MD_CTX_free(ctx);
        sha256_error(interp, "EVP", "Failed to initialize digest");
        return NULL;
    }
    return ctx;
}

/**
 * @brief Finalize a borrowed EVP digest and publish the checked hex result.
 * @param[in,out] interp Interpreter receiving the result or diagnostic.
 * @param[in,out] ctx A live EVP context, consumed logically but not freed.
 * @retval TCL_OK The result is a 64-character lowercase hex digest.
 * @retval TCL_ERROR SHA256 EVP if finalization fails or gives another length.
 * @par Ownership
 * The caller owns and releases ctx after this attempt.
 */
static int finish_digest(Tcl_Interp *interp, EVP_MD_CTX *ctx) {
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int length = 0;
    static const char digits[] = "0123456789abcdef";
    char hex[2 * SHA256_BYTES];

    if (EVP_DigestFinal_ex(ctx, hash, &length) != 1 || length != SHA256_BYTES) {
        return sha256_error(interp, "EVP", "Failed to finalize digest");
    }

    for (unsigned int i = 0; i < length; ++i) {
        hex[2 * i] = digits[hash[i] >> 4];
        hex[2 * i + 1] = digits[hash[i] & 15];
    }
    Tcl_SetObjResult(interp, Tcl_NewStringObj(hex, sizeof(hex)));
    return TCL_OK;
}

/**
 * @brief Hash a file through ::sha256::file filename or ::sha256file filename.
 * @param[in] data The registered client data, as described below.
 * @param[in,out] interp Calling interpreter receiving the result or error.
 * @param[in] objc Number of arguments, including the command name.
 * @param[in] objv Borrowed Tcl argument array. No Tcl objects are retained.
 * @retval TCL_OK A 64-character lowercase hexadecimal digest.
 * @retval TCL_ERROR TCL WRONGARGS, SHA256 FILE or SHA256 EVP.
 * @par Ownership
 * Ignores data. Owns the FILE and temporary digest until return.
 * @par Execution cycle
 * Tcl calls synchronously on the owning thread, with no deferred work.
 * @par Processing flow
 * P1. Validate the native path and open the stream.
 * P2. Read, update and finalize. Release the temporary digest on every path.
 * P3. Close the stream. Preserve a primary failure over a close error.
 */
static int Sha256File_Cmd(ClientData data, Tcl_Interp *interp,
    int objc, Tcl_Obj *const objv[]) {
    (void) data;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "filename");
        return TCL_ERROR;
    }
    // --- P1. Validate the native path and open the stream
    int filename_length;
    const char *filename = Tcl_GetStringFromObj(objv[1], &filename_length);
    if (filename_length == 0 ||
        (size_t) filename_length != strlen(filename) ||
        strstr(filename, "\xC0\x80")) {
        return sha256_error(interp, "FILE", "Invalid native file path");
    }
    FILE *file = fopen(filename, "rb");
    if (!file) {
        Tcl_SetErrorCode(interp, "SHA256", "FILE", NULL);
        Tcl_SetObjResult(interp, Tcl_ObjPrintf("Cannot open file: %s", filename));
        return TCL_ERROR;
    }

    // --- P2. Digest the stream and release the temporary EVP context
    EVP_MD_CTX *ctx = create_digest(interp);
    int status = TCL_ERROR;
    if (ctx) {
        unsigned char buffer[65536];
        size_t count;
        while ((count = fread(buffer, 1, sizeof(buffer), file)) != 0) {
            if (EVP_DigestUpdate(ctx, buffer, count) != 1) {
                sha256_error(interp, "EVP", "Failed to update digest");
                break;
            }
        }
        if (count == 0) {
            status = ferror(file) ? sha256_error(interp, "FILE", "Error reading file")
                                  : finish_digest(interp, ctx);
        }
        EVP_MD_CTX_free(ctx);
    }
    // --- P3. Close the stream while preserving any primary failure
    if (fclose(file) != 0 && status == TCL_OK) {
        return sha256_error(interp, "FILE", "Error closing file");
    }
    return status;
}

/**
 * @brief Start a stream through ::sha256::init.
 * @param[in] data The registered client data, as described below.
 * @param[in,out] interp Calling interpreter receiving the result or error.
 * @param[in] objc Number of arguments, including the command name.
 * @param[in] objv Borrowed Tcl argument array. No Tcl objects are retained.
 * @retval TCL_OK The positive decimal sha256ctx_ handle.
 * @retval TCL_ERROR TCL WRONGARGS, SHA256 CAPACITY, SHA256 EVP or SHA256 EXHAUSTED.
 * @par Ownership
 * Borrows its registry through data. On success the new slot owns the context.
 * @par Execution cycle
 * Tcl calls synchronously on the owning thread, with no deferred work.
 * @par Processing flow
 * P1. Find a vacant slot in this interpreter.
 * P2. Acquire an EVP context.
 * P3. Reserve an ID, publish the slot or release the failed allocation.
 */
static int Sha256Init_Cmd(ClientData data, Tcl_Interp *interp,
    int objc, Tcl_Obj *const objv[]) {
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }
    // --- P1. Find a vacant slot
    Sha256Registry *registry = (Sha256Registry *) data;
    Sha256Context *slot = NULL;
    for (int i = 0; i < SHA256_MAX_CONTEXTS; ++i) {
        if (!registry->slots[i].ctx) {
            slot = &registry->slots[i];
            break;
        }
    }
    if (!slot) {
        return sha256_error(interp, "CAPACITY", "Too many contexts");
    }

    // --- P2. Create the digest
    EVP_MD_CTX *ctx = create_digest(interp);
    if (!ctx) {
        return TCL_ERROR;
    }
    // --- P3. Reserve the ID and publish the slot
    unsigned long id = reserve_id();
    if (id == 0) {
        EVP_MD_CTX_free(ctx);
        return sha256_error(interp, "EXHAUSTED", "Context identifiers exhausted");
    }
    slot->ctx = ctx;
    slot->id = id;

    char handle[sizeof(SHA256_HANDLE_PREFIX) + sizeof(id) * CHAR_BIT];
    int length = snprintf(handle, sizeof(handle), SHA256_HANDLE_PREFIX "%lu", id);
    Tcl_SetObjResult(interp, Tcl_NewStringObj(handle, length));
    return TCL_OK;
}

/**
 * @brief Append bytes through ::sha256::update handle data.
 * @param[in] data The registered client data, as described below.
 * @param[in,out] interp Calling interpreter receiving the result or error.
 * @param[in] objc Number of arguments, including the command name.
 * @param[in] objv Borrowed Tcl argument array. No Tcl objects are retained.
 * @retval TCL_OK An empty Tcl result.
 * @retval TCL_ERROR TCL WRONGARGS, SHA256 HANDLE or SHA256 EVP.
 * @par Ownership
 * Borrows the registry through data. A failed EVP update destroys its slot.
 * @par Execution cycle
 * Tcl calls synchronously on the owning thread, with no deferred work.
 * @par Processing flow
 * P1. Validate arity and resolve a live handle.
 * P2. Append bytes or consume the failed slot.
 */
static int Sha256Update_Cmd(ClientData data, Tcl_Interp *interp,
      int objc, Tcl_Obj *const objv[]) {
    // --- P1. Validate the invocation and resolve the handle
    if (objc != 3) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle data");
        return TCL_ERROR;
    }
    Sha256Context *slot = find_context(interp, (Sha256Registry *) data, objv[1]);
    if (!slot) {
        return TCL_ERROR;
    }
    // --- P2. Append the bytes or consume the failed digest
    int length;
    const unsigned char *bytes = Tcl_GetByteArrayFromObj(objv[2], &length);
    if (EVP_DigestUpdate(slot->ctx, bytes, (size_t) length) != 1) {
        release_context(slot);
        return sha256_error(interp, "EVP", "Failed to update digest");
    }
    return TCL_OK;
}

/**
 * @brief Finish a stream through ::sha256::final handle.
 * @param[in] data The registered client data, as described below.
 * @param[in,out] interp Calling interpreter receiving the result or error.
 * @param[in] objc Number of arguments, including the command name.
 * @param[in] objv Borrowed Tcl argument array. No Tcl objects are retained.
 * @retval TCL_OK A 64-character lowercase hexadecimal digest.
 * @retval TCL_ERROR TCL WRONGARGS, SHA256 HANDLE or SHA256 EVP.
 * @par Ownership
 * Borrows the registry through data. Consumes the slot after either EVP result.
 * @par Execution cycle
 * Tcl calls synchronously on the owning thread, with no deferred work.
 * @par Processing flow
 * P1. Validate arity and resolve a live handle.
 * P2. Finalize EVP and release the slot.
 */
static int Sha256Final_Cmd(ClientData data, Tcl_Interp *interp,
     int objc, Tcl_Obj *const objv[]) {
    // --- P1. Validate the invocation and resolve the handle
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "handle");
        return TCL_ERROR;
    }
    Sha256Context *slot = find_context(interp, (Sha256Registry *) data, objv[1]);
    if (!slot) {
        return TCL_ERROR;
    }
    // --- P2. Finish and consume the digest
    int status = finish_digest(interp, slot->ctx);
    release_context(slot);
    return status;
}

/**
 * @brief Hash bytes through ::sha256::data data.
 * @param[in] data The registered client data, as described below.
 * @param[in,out] interp Calling interpreter receiving the result or error.
 * @param[in] objc Number of arguments, including the command name.
 * @param[in] objv Borrowed Tcl argument array. No Tcl objects are retained.
 * @retval TCL_OK A 64-character lowercase hexadecimal digest.
 * @retval TCL_ERROR TCL WRONGARGS or SHA256 EVP.
 * @par Ownership
 * Ignores data. Owns and releases the temporary EVP context.
 * @par Execution cycle
 * Tcl calls synchronously on the owning thread, with no deferred work.
 */
static int Sha256Data_Cmd(ClientData data, Tcl_Interp *interp,
    int objc, Tcl_Obj *const objv[]) {
    (void) data;
    if (objc != 2) {
        Tcl_WrongNumArgs(interp, 1, objv, "data");
        return TCL_ERROR;
    }
    int length;
    const unsigned char *bytes = Tcl_GetByteArrayFromObj(objv[1], &length);
    EVP_MD_CTX *ctx = create_digest(interp);
    if (!ctx) {
        return TCL_ERROR;
    }
    int status = EVP_DigestUpdate(ctx, bytes, (size_t) length) == 1
        ? finish_digest(interp, ctx) : sha256_error(interp, "EVP", "Failed to update digest");
    EVP_MD_CTX_free(ctx);
    return status;
}

/**
 * @brief Release active streams through ::sha256::cleanup.
 * @param[in] data The registered client data, as described below.
 * @param[in,out] interp Calling interpreter receiving the result or error.
 * @param[in] objc Number of arguments, including the command name.
 * @param[in] objv Borrowed Tcl argument array. No Tcl objects are retained.
 * @retval TCL_OK A string of the form Freed N contexts.
 * @retval TCL_ERROR TCL WRONGARGS.
 * @par Ownership
 * Borrows the registry through data. Releases its slots and keeps the registry.
 * @par Execution cycle
 * Tcl calls synchronously on the owning thread, with no deferred work.
 */
static int Sha256Cleanup_Cmd(ClientData data, Tcl_Interp *interp,
       int objc, Tcl_Obj *const objv[]) {
    if (objc != 1) {
        Tcl_WrongNumArgs(interp, 1, objv, "");
        return TCL_ERROR;
    }
    int released = clear_registry((Sha256Registry *) data);
    Tcl_SetObjResult(interp, Tcl_ObjPrintf("Freed %d contexts", released));
    return TCL_OK;
}

static const struct {
    const char *name;
    Tcl_ObjCmdProc *proc;
} commands[] = {
    {"::sha256::file", Sha256File_Cmd},
    {"::sha256::init", Sha256Init_Cmd},
    {"::sha256::update", Sha256Update_Cmd},
    {"::sha256::final", Sha256Final_Cmd},
    {"::sha256::data", Sha256Data_Cmd},
    {"::sha256::cleanup", Sha256Cleanup_Cmd},
    {"::sha256file", Sha256File_Cmd}
};

// ---------- Tcl package initialization ----------

#ifdef USE_TCL_STUBS
static pthread_mutex_t stubs_mutex = PTHREAD_MUTEX_INITIALIZER;
static const TclStubs *image_stubs;
static SHA256_THREAD_LOCAL int initializing_stubs;
#endif

/**
 * @brief Initialize Tcl Stubs once and verify the invoking runtime.
 * @param[in,out] interp The caller's interpreter on its owning thread.
 * @retval TCL_OK A Tcl 8.6-compatible API is available.
 * @retval TCL_ERROR The Tcl diagnostic is preserved for an incompatible
 *     version, or SHA256 STUBS is set for a runtime table mismatch.
 * @par Concurrency
 * In the standalone Stubs module, a mutex protects first publication.
 * A thread-local guard rejects synchronous bootstrap reentry before locking.
 * @par Processing flow
 * P1. Bootstrap the Stubs table unless the image has already published it.
 * P2. Check the Tcl version and table in the calling interpreter.
 */
static int require_tcl_api(Tcl_Interp *interp) {
#ifdef USE_TCL_STUBS
    // --- P1. Serialize first publication without blocking on recursive entry
    if (initializing_stubs) {
        /* Stubs may not be available for setting a diagnostic yet. */
        return TCL_ERROR;
    }
    pthread_mutex_lock(&stubs_mutex);
    if (!image_stubs) {
        initializing_stubs = 1;
        const char *version = Tcl_InitStubs(interp, "8.6", 0);
        initializing_stubs = 0;
        if (version) {
            image_stubs = tclStubsPtr;
        }
    }
    const TclStubs *expected = image_stubs;
    pthread_mutex_unlock(&stubs_mutex);
    if (!expected) {
        return TCL_ERROR;
    }

    // --- P2. Verify the calling interpreter against the published table
    ClientData table = NULL;
    if (!Tcl_PkgPresentEx(interp, "Tcl", "8.6", 0, &table)) {
        return TCL_ERROR;
    }
    if (table != expected) {
        return sha256_error(interp, "STUBS", "Incompatible Tcl stub table");
    }
    return TCL_OK;
#else
    return Tcl_InitStubs(interp, "8.6", 0) ? TCL_OK : TCL_ERROR;
#endif
}

/**
 * @brief Activate sha256 2.0 for one interpreter on its owning thread.
 * @param[in,out] interp Live Tcl interpreter receiving commands or a diagnostic.
 * @retval TCL_OK The seven command names are available and sha256 2.0 is provided.
 * @retval TCL_ERROR The original Tcl error or a SHA256 initialization diagnostic.
 * @par Ownership
 * The interpreter owns its registry after publication. Commands borrow it.
 * Rollback deletes only new tokens and namespace, frees a new unattached
 * registry and preserves existing state.
 * @par Concurrency
 * Distinct interpreters may initialize concurrently using the same image.
 * @par Execution cycle
 * The Tcl loader calls this synchronously during load or indexed require.
 * Multiple interpreters may independently load the same module.
 * @par Processing flow
 * P1. Verify Tcl, check the association owner and preflight command names.
 *     An already complete registration of the same image is idempotent.
 * P2. Create any missing interpreter resources.
 * P3. Register commands and provide the package.
 * P4. Commit ownership or undo the resources acquired in this attempt.
 */
#ifdef __cplusplus
extern "C"
#endif
DLLEXPORT int Sha256_Init(Tcl_Interp *interp) {
    // --- P1. Check Tcl and preserve existing command and association ownership
    if (require_tcl_api(interp) != TCL_OK) {
        return TCL_ERROR;
    }
    if (Tcl_InterpDeleted(interp)) {
        return sha256_error(interp, "INIT", "Cannot initialize SHA-256 in a deleted interpreter");
    }
    Tcl_ResetResult(interp);
    Tcl_InterpDeleteProc *owner = NULL;
    Sha256Registry *registry = (Sha256Registry *) Tcl_GetAssocData(interp, registry_key, &owner);
    if ((registry || owner) && owner != delete_registry) {
        return sha256_error(interp, "REGISTRY", "SHA-256 registry key already in use");
    }
    size_t already_registered = 0;
    for (size_t i = 0; i < sizeof(commands) / sizeof(commands[0]); ++i) {
        Tcl_Command token = Tcl_FindCommand(interp, commands[i].name, NULL, TCL_GLOBAL_ONLY);
        if (token) {
            Tcl_CmdInfo info;
            if (!registry || !Tcl_GetCommandInfoFromToken(token, &info) ||
                info.objProc != commands[i].proc || info.objClientData != registry) {
                Tcl_SetErrorCode(interp, "SHA256", "INIT", NULL);
                Tcl_SetObjResult(interp,
                    Tcl_ObjPrintf("Cannot load sha256: command %s already exists", commands[i].name));
                return TCL_ERROR;
            }
            ++already_registered;
        }
    }
    if (already_registered == sizeof(commands) / sizeof(commands[0])) {
        /* The current interpreter already owns these registrations. */
        return Tcl_PkgProvide(interp, "sha256", "2.0");
    }
    if (already_registered != 0) {
        return sha256_error(interp, "INIT", "SHA-256 command registration is incomplete");
    }

    // --- P2. Acquire missing interpreter resources
    int owns_registry = registry == NULL;
    if (owns_registry) {
        registry = (Sha256Registry *) Tcl_AttemptAlloc(sizeof(*registry));
        if (!registry) {
            return sha256_error(interp, "REGISTRY", "Failed to allocate digest registry");
        }
#ifdef __cplusplus
        new (registry) Sha256Registry{};
#else
        memset(registry, 0, sizeof(*registry));
#endif
    }

    Tcl_Namespace *created = NULL;
    Tcl_Namespace *target = Tcl_FindNamespace(interp, "::sha256", NULL, TCL_GLOBAL_ONLY);
    if (!target) {
        target = created = Tcl_CreateNamespace(interp, "::sha256", NULL, NULL);
        if (!created && Tcl_GetStringResult(interp)[0] == '\0') {
            sha256_error(interp, "INIT", "Could not create namespace ::sha256");
        }
    }

    // --- P3. Register names by token and attempt package provision
    Tcl_Command tokens[sizeof(commands) / sizeof(commands[0])];
    size_t registered = 0;
    if (target) {
        for (; registered < sizeof(tokens) / sizeof(tokens[0]); ++registered) {
            tokens[registered] = Tcl_CreateObjCommand(interp, commands[registered].name,
                commands[registered].proc, registry, NULL);
            if (!tokens[registered]) {
                if (Tcl_GetStringResult(interp)[0] == '\0') {
                    Tcl_SetErrorCode(interp, "SHA256", "INIT", NULL);
                    Tcl_SetObjResult(interp,
                        Tcl_ObjPrintf("Could not register command %s", commands[registered].name));
                }
                break;
            }
        }
    }

    // --- P4. Transfer ownership or restore the original failure
    if (registered == sizeof(tokens) / sizeof(tokens[0]) &&
        Tcl_PkgProvide(interp, "sha256", "2.0") == TCL_OK) {
        if (owns_registry) {
            Tcl_SetAssocData(interp, registry_key, delete_registry, registry);
        }
        return TCL_OK;
    }

    Tcl_InterpState error = Tcl_SaveInterpState(interp, TCL_ERROR);
    while (registered) {
        Tcl_DeleteCommandFromToken(interp, tokens[--registered]);
    }
    if (created) {
        Tcl_DeleteNamespace(created);
    }
    if (owns_registry) {
        delete_registry(registry, interp);
    }
    return Tcl_RestoreInterpState(interp, error);
}
