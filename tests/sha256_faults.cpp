/**
 * ========================================================================
 * @file sha256_faults.cpp
 * @brief Exercise SHA-256 ownership, rollback and concurrent loading.
 * Project: Tcl-Llama
 * Module: Native SHA-256 regression
 * License: MIT (see LICENSE).
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Public API:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Command-line fixture only.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Dependencies:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     C++11, Tcl 8.6 with threads, OpenSSL EVP.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Files:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Reads the executable as a synthetic hash fixture in faults mode and
 *     loads the selected shared module in threaded mode.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Configuration:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Choose --faults, --threads module. There are no environment overrides.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Usage:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     sha256-faults --faults, --threads module.
 *     Success exits 0, argument or runtime mismatch exits 2, failed checks abort.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Lifecycle:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Initialize Tcl, run the selected fixture, destroy interpreters and finalize.
 *     The two modes run separately so the injected image cannot mask load contention.
 *
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 * @par Restrictions:
 * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 *     Use the instrumented fixture in one thread. The real module may use
 *     multiple threads that each own a Tcl interpreter.
 *
 * ========================================================================
 */
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>

#include <openssl/evp.h>
#include <tcl.h>

/* ========================================================================
 * Module: private fault-injection image
 * Description: Exercise the real implementation with replaced allocator,
 *     registration, EVP and stream operations.
 * Public API: None.
 * Internal groups: Fault shims and counter-based assertions.
 * State: Fault selection and ownership counters, used by a single thread.
 * Dependencies: Tcl, OpenSSL EVP and the included SHA-256 implementation.
 * Lifecycle: Set a fault for one operation group. Tear down the interpreter
 *     and verify all owned resources return to baseline.
 * Restrictions: The replacement functions are private to this executable.
 * ======================================================================== */

#define SHA256_CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::abort(); \
    } \
} while (false)

enum class Fault {
    none, stubs, registry, create, init, update, final, file_close, name_space, command, provide
};
static Fault fault = Fault::none;
static int command_countdown = 0;
static int live_digests = 0;
static int live_registries = 0;
static int open_files = 0;

/**
 * @brief Inject a recoverable registry allocation failure.
 * @param[in] size Allocation size in bytes.
 * @return Owned Tcl allocation, or null after the selected fault.
 * @par Side effects
 * Counts successful allocations until release.
 */
static char *attempt_alloc(unsigned int size) {
    if (fault == Fault::registry) {
        return nullptr;
    }
    char *memory = Tcl_AttemptAlloc(size);
    if (memory) {
        ++live_registries;
    }
    return memory;
}

/**
 * @brief Release the counted Tcl allocation.
 * @param[in] memory Owned allocation received from attempt_alloc().
 */
static void release_registry_memory(char *memory) {
    --live_registries;
    Tcl_Free(memory);
}

/**
 * @brief Obtain and count an EVP context unless its allocation fault is set.
 * @return An owned EVP context or a null pointer.
 */
static EVP_MD_CTX *new_digest() {
    if (fault == Fault::create) {
        return nullptr;
    }
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (ctx) {
        ++live_digests;
    }
    return ctx;
}

/**
 * @brief Release and uncount one acquired digest.
 * @param[in] ctx Owned non-null EVP context.
 */
static void free_digest(EVP_MD_CTX *ctx) {
    SHA256_CHECK(ctx != nullptr);
    --live_digests;
    EVP_MD_CTX_free(ctx);
}

/**
 * @brief Forward EVP initialization unless its failure is selected.
 * @param[in,out] ctx Owned EVP context.
 * @param[in] md Digest algorithm.
 * @param[in] engine Implementation engine or null.
 * @return OpenSSL status or zero when the fault is injected.
 */
static int init_digest(EVP_MD_CTX *ctx, const EVP_MD *md, ENGINE *engine) {
    return fault == Fault::init ? 0 : EVP_DigestInit_ex(ctx, md, engine);
}

/**
 * @brief Forward bytes to EVP unless its update failure is selected.
 * @param[in,out] ctx Live EVP context.
 * @param[in] data Borrowed input bytes.
 * @param[in] length Number of input bytes.
 * @return OpenSSL status or zero on injected failure.
 */
static int update_digest(EVP_MD_CTX *ctx, const void *data, size_t length) {
    return fault == Fault::update ? 0 : EVP_DigestUpdate(ctx, data, length);
}

/**
 * @brief Forward EVP finalization unless its failure is selected.
 * @param[in,out] ctx Live EVP context.
 * @param[out] hash OpenSSL output buffer.
 * @param[out] length Output byte count on success.
 * @return OpenSSL status or zero on injected failure.
 */
static int final_digest(EVP_MD_CTX *ctx, unsigned char *hash, unsigned int *length) {
    return fault == Fault::final ? 0 : EVP_DigestFinal_ex(ctx, hash, length);
}

/**
 * @brief Open and count a native stream.
 * @param[in] path Native file path.
 * @param[in] mode Stdio mode string.
 * @return Owned stream or null on open failure.
 */
static FILE *open_file(const char *path, const char *mode) {
    FILE *file = std::fopen(path, mode);
    if (file) {
        ++open_files;
    }
    return file;
}

/**
 * @brief Close and uncount a stream, optionally simulating a close failure.
 * @param[in] file Owned open stream.
 * @return Stdio status, or EOF after simulated failure.
 */
static int close_file(FILE *file) {
    --open_files;
    int result = std::fclose(file);
    return fault == Fault::file_close ? EOF : result;
}

/**
 * @brief Forward namespace registration, with an optional failure.
 * @param[in,out] interp Owner interpreter.
 * @param[in] name Namespace name.
 * @param[in] data Client data to register.
 * @param[in] proc Tcl deletion callback or null.
 * @return Namespace owned by Tcl or null on failure.
 */
static Tcl_Namespace *create_namespace(Tcl_Interp *interp, const char *name,
                                      ClientData data, Tcl_NamespaceDeleteProc *proc) {
    return fault == Fault::name_space ? nullptr : Tcl_CreateNamespace(interp, name, data, proc);
}

/**
 * @brief Fail a chosen registration ordinal or delegate to Tcl.
 * @param[in,out] interp Owner interpreter.
 * @param[in] name Absolute command name.
 * @param[in] proc Object callback.
 * @param[in] data Borrowed command client data.
 * @param[in] release Deletion callback or null.
 * @return Tcl command token or null on failure.
 */
static Tcl_Command create_command(Tcl_Interp *interp, const char *name,
                                 Tcl_ObjCmdProc *proc, ClientData data, Tcl_CmdDeleteProc *release) {
    return fault == Fault::command && --command_countdown == 0 ? nullptr
        : Tcl_CreateObjCommand(interp, name, proc, data, release);
}

/**
 * @brief Provide a Tcl package, optionally injecting its diagnostic.
 * @param[in,out] interp Interpreter receiving the registration result.
 * @param[in] name Package name.
 * @param[in] version Package version.
 * @return The Tcl status. The selected failure sets a diagnostic and returns TCL_ERROR.
 */
static int provide_package(Tcl_Interp *interp, const char *name, const char *version) {
    if (fault == Fault::provide) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("injected package failure", -1));
        return TCL_ERROR;
    }
    return Tcl_PkgProvide(interp, name, version);
}

/**
 * @brief Simulate an unavailable Tcl runtime before registration.
 * @param[in,out] interp Receives the injected Tcl error.
 * @param[in] version Required Tcl version.
 * @param[in] exact Exact-version flag forwarded to Tcl.
 * @return The Tcl version or null after failure.
 */
static const char *initialize_stubs(Tcl_Interp *interp, const char *version, int exact) {
    if (fault == Fault::stubs) {
        Tcl_SetObjResult(interp, Tcl_NewStringObj("injected Tcl compatibility failure", -1));
        return nullptr;
    }
    return Tcl_InitStubs(interp, version, exact);
}

#undef Tcl_InitStubs
#define Tcl_InitStubs initialize_stubs
#define Tcl_AttemptAlloc attempt_alloc
#define Tcl_Free release_registry_memory
#define EVP_MD_CTX_new new_digest
#define EVP_MD_CTX_free free_digest
#define EVP_DigestInit_ex init_digest
#define EVP_DigestUpdate update_digest
#define EVP_DigestFinal_ex final_digest
#define fopen open_file
#define fclose close_file
#define Tcl_CreateNamespace create_namespace
#define Tcl_CreateObjCommand create_command
#undef Tcl_PkgProvide
#define Tcl_PkgProvide provide_package
#include "../generic/sha256.c"
#undef Tcl_CreateObjCommand
#undef Tcl_CreateNamespace
#undef fclose
#undef fopen

static constexpr int registration_count = sizeof(commands) / sizeof(commands[0]);
static const char empty_hash[] = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
static const char abc_hash[] = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

/**
 * @brief Check a Tcl result and return its text.
 * @param[in,out] interp Calling interpreter.
 * @param[in] script A Tcl script.
 * @param[in] status Expected Tcl return code.
 * @param[in] expected Expected result or null to ignore it.
 * @return A copy of Tcl's result. A mismatch aborts the test process.
 */
static std::string eval_script(Tcl_Interp *interp, const std::string &script,
                        int status = TCL_OK, const char *expected = nullptr) {
    int actual = Tcl_Eval(interp, script.c_str());
    std::string result = Tcl_GetStringResult(interp);
    if (actual != status || (expected && result != expected)) {
        std::fprintf(stderr, "Tcl [%s] returned %d: %s\n", script.c_str(), actual, result.c_str());
        std::abort();
    }
    return result;
}

/**
 * @brief Verify initialization failure, rollback and successful retry.
 * @param[in] step Site to fail.
 * @param[in] command One-based command ordinal when applicable.
 * @par Processing flow
 * P1. Inject the selected failure and verify the original state.
 * P2. Retry, create a context and verify its destructor balances allocations.
 */
static void check_registration(Fault step, int command = 0) {
    // --- P1. Inject the failure and verify rollback
    Tcl_Interp *interp = Tcl_CreateInterp();
    eval_script(interp, "proc ::unrelated {} {return original}");
    fault = step;
    command_countdown = command;
    SHA256_CHECK(Sha256_Init(interp) == TCL_ERROR);
    SHA256_CHECK(Tcl_GetStringResult(interp)[0] != '\0');
    if (step == Fault::provide) {
        SHA256_CHECK(std::strcmp(Tcl_GetStringResult(interp), "injected package failure") == 0);
    }
    SHA256_CHECK(live_registries == 0);
    SHA256_CHECK(Tcl_GetAssocData(interp, registry_key, nullptr) == nullptr);
    eval_script(interp, "list [namespace exists ::sha256] [info commands ::sha256file] "
                 "[package provide sha256] [unrelated]", TCL_OK, "0 {} {} original");
    // --- P2. Retry and let Tcl destroy the remaining context
    fault = Fault::none;
    SHA256_CHECK(Sha256_Init(interp) == TCL_OK);
    SHA256_CHECK(live_registries == 1);
    eval_script(interp, "::sha256::init");
    SHA256_CHECK(live_digests == 1);
    Tcl_DeleteInterp(interp);
    SHA256_CHECK(live_digests == 0 && live_registries == 0);
}

/**
 * @brief Verify retries preserve an existing live digest and unrelated commands.
 * @par Processing flow
 * P1. Create a real digest and deliberately remove the registered names.
 * P2. Fail restoration and check the original state.
 * P3. Restore and finish the original digest.
 */
static void check_existing_registry() {
    // --- P1. Prepare an existing registry and remove its names
    Tcl_Interp *interp = Tcl_CreateInterp();
    SHA256_CHECK(Sha256_Init(interp) == TCL_OK);
    eval_script(interp, "set h [::sha256::init]; ::sha256::update $h abc");
    eval_script(interp, "foreach c [info commands ::sha256::*] {rename $c {}}; rename ::sha256file {}; "
                 "namespace eval ::sha256 {proc keep {} {return original}}");
    // --- P2. Fail registration and check the previous state
    ClientData before = Tcl_GetAssocData(interp, registry_key, nullptr);
    fault = Fault::command;
    command_countdown = registration_count;
    SHA256_CHECK(Sha256_Init(interp) == TCL_ERROR);
    SHA256_CHECK(Tcl_GetAssocData(interp, registry_key, nullptr) == before);
    SHA256_CHECK(live_registries == 1 && live_digests == 1);
    eval_script(interp, "list [package provide sha256] [info commands ::sha256::*] [::sha256::keep]",
         TCL_OK, "2.0 ::sha256::keep original");
    // --- P3. Restore registration and verify the original digest
    fault = Fault::none;
    SHA256_CHECK(Sha256_Init(interp) == TCL_OK);
    eval_script(interp, "::sha256::final $h", TCL_OK, abc_hash);
    Tcl_DeleteInterp(interp);
    SHA256_CHECK(live_registries == 0 && live_digests == 0);
}

/**
 * @brief Assert that an existing association owned by someone else survives.
 */
static void check_foreign_registry() {
    Tcl_Interp *interp = Tcl_CreateInterp();
    int foreign = 42;
    Tcl_SetAssocData(interp, registry_key, nullptr, &foreign);
    SHA256_CHECK(Sha256_Init(interp) == TCL_ERROR);
    SHA256_CHECK(Tcl_GetAssocData(interp, registry_key, nullptr) == &foreign);
    SHA256_CHECK(foreign == 42 && live_registries == 0);
    eval_script(interp, "list [namespace exists ::sha256] [package provide sha256]",
         TCL_OK, "0 {}");
    Tcl_DeleteInterp(interp);
}

/**
 * @brief Check EVP and file failure cleanup with one unrelated active stream.
 * @param[in] file_path Readable native fixture path.
 * @par Processing flow
 * P1. Test acquisition, one-shot failures and close accounting.
 * P2. Prove update and final failures consume only the selected handle.
 * P3. Finalize the unrelated stream and check teardown.
 */
static void check_digest_failures(const char *file_path) {
    // --- P1. Exercise transient faults and file close accounting
    Tcl_Interp *interp = Tcl_CreateInterp();
    SHA256_CHECK(Sha256_Init(interp) == TCL_OK);
    Tcl_SetVar(interp, "fixture", file_path, TCL_GLOBAL_ONLY);
    eval_script(interp, "set survivor [::sha256::init]; ::sha256::update $survivor abc");
    for (Fault failure : {Fault::create, Fault::init, Fault::update, Fault::final}) {
        fault = failure;
        if (failure == Fault::create || failure == Fault::init) {
            eval_script(interp, "::sha256::init", TCL_ERROR);
        }
        eval_script(interp, "::sha256::data abc", TCL_ERROR);
        eval_script(interp, "::sha256file $fixture", TCL_ERROR);
        SHA256_CHECK(live_digests == 1 && open_files == 0);
    }
    fault = Fault::file_close;
    eval_script(interp, "::sha256file $fixture", TCL_ERROR, "Error closing file");
    SHA256_CHECK(live_digests == 1 && open_files == 0);
    fault = Fault::none;
    eval_script(interp, "set h [::sha256::init]");
    // --- P2. Verify failures consume the selected live handle
    fault = Fault::update;
    eval_script(interp, "::sha256::update $h abc", TCL_ERROR, "Failed to update digest");
    SHA256_CHECK(live_digests == 1);
    fault = Fault::none;
    eval_script(interp, "::sha256::final $h", TCL_ERROR, "Context not found");
    eval_script(interp, "set h [::sha256::init]");
    fault = Fault::final;
    eval_script(interp, "::sha256::final $h", TCL_ERROR, "Failed to finalize digest");
    SHA256_CHECK(live_digests == 1);
    fault = Fault::none;
    eval_script(interp, "::sha256::final $h", TCL_ERROR, "Context not found");
    // --- P3. Finalize the unrelated digest and verify teardown
    eval_script(interp, "::sha256::final $survivor", TCL_OK, abc_hash);
    Tcl_DeleteInterp(interp);
    SHA256_CHECK(live_registries == 0 && live_digests == 0);
}

/**
 * @brief Verify that ULONG_MAX survives parsing and the next acquisition fails.
 */
static void check_exhaustion() {
    Tcl_Interp *interp = Tcl_CreateInterp();
    SHA256_CHECK(Sha256_Init(interp) == TCL_OK);
    next_id.store(ULONG_MAX);
    std::string handle = eval_script(interp, "set h [::sha256::init]");
    SHA256_CHECK(handle == "sha256ctx_" + std::to_string(ULONG_MAX));
    eval_script(interp, "::sha256::init", TCL_ERROR, "Context identifiers exhausted");
    SHA256_CHECK(live_digests == 1);
    eval_script(interp, "::sha256::final $h", TCL_OK, empty_hash);
    eval_script(interp, "::sha256::init", TCL_ERROR, "Context identifiers exhausted");
    Tcl_DeleteInterp(interp);
    SHA256_CHECK(live_registries == 0 && live_digests == 0);
}

/**
 * @brief Load and hash in eight separate Tcl interpreters in the real module.
 * @param[in] module Absolute loadable module path.
 * @par Concurrency
 * Workers publish first handles at a barrier and later join before aggregating IDs.
 * @par Processing flow
 * P1. Launch workers and synchronize their loads and first handle acquisitions.
 * P2. Reject foreign handles, digest data and tear down each interpreter.
 * P3. Join workers and verify the combined set has no duplicates.
 */
static void check_threads(const char *module) {
    constexpr int worker_count = 8;
    constexpr int iterations = 200;
    std::thread workers[worker_count];
    std::string first_handle[worker_count];
    std::set<std::string> ids[worker_count];
    std::atomic<int> ready{0};
    std::atomic<int> initialized{0};

    // --- P1. Start workers with synchronized initialization
    for (int worker = 0; worker < worker_count; ++worker) {
        // Each worker owns its interpreter, publishes its first handle before
        // the peer reads it, and retires the Tcl thread after hashing.
        workers[worker] = std::thread([&, worker] {
            Tcl_Interp *interp = Tcl_CreateInterp();
            Tcl_SetVar(interp, "module", module, TCL_GLOBAL_ONLY);
            ++ready;
            while (ready.load() != worker_count) {
                std::this_thread::yield();
            }
            eval_script(interp, "load $module Sha256; package require -exact sha256 2.0",
                 TCL_OK, "2.0");
            first_handle[worker] = eval_script(interp, "set own [::sha256::init]");
            ++initialized;
            while (initialized.load() != worker_count) {
                std::this_thread::yield();
            }
            // --- P2. Verify foreign rejection and concurrent digests
            Tcl_SetVar(interp, "foreign", first_handle[(worker + 1) % worker_count].c_str(),
                       TCL_GLOBAL_ONLY);
            eval_script(interp, "::sha256::final $foreign", TCL_ERROR, "Context not found");
            eval_script(interp, "::sha256::final $own", TCL_OK, empty_hash);
            ids[worker].insert(first_handle[worker]);

            for (int i = 0; i < iterations; ++i) {
                SHA256_CHECK(ids[worker].insert(eval_script(interp, "set h [::sha256::init]")).second);
                eval_script(interp, "::sha256::update $h a; ::sha256::update $h bc; ::sha256::final $h",
                     TCL_OK, abc_hash);
            }
            eval_script(interp, "::sha256::init");
            Tcl_DeleteInterp(interp);
            Tcl_FinalizeThread();
        });
    }
    // --- P3. Join and verify cross-thread uniqueness
    std::set<std::string> unique;
    for (int worker = 0; worker < worker_count; ++worker) {
        workers[worker].join();
        unique.insert(ids[worker].begin(), ids[worker].end());
    }
    SHA256_CHECK(unique.size() == worker_count * (iterations + 1));
}

/**
 * @brief Run one native regression group in an isolated process.
 * @param[in] argc Two arguments for faults, three for threads.
 * @param[in] argv Executable name, switch and optional native module path.
 * @return Zero after a successful group, two for unsupported invocation or a
 *     nonthreaded Tcl runtime. A failed invariant aborts with a diagnostic.
 * @par Processing flow
 * P1. Select the mode and initialize Tcl process facilities.
 * P2. Exercise the included fault fixture or run the requested threaded check.
 * P3. Finalize Tcl and return the selected status.
 */
int main(int argc, char **argv) {
    // --- P1. Validate the arguments and initialize the Tcl runtime
    const bool faults = argc == 2 && std::strcmp(argv[1], "--faults") == 0;
    const bool threads = argc == 3 && std::strcmp(argv[1], "--threads") == 0;
    if (!faults && !threads) {
        std::fputs("usage: sha256-faults --faults | --threads module\n",
            stderr);
        return 2;
    }
    Tcl_FindExecutable(argv[0]);

    // --- P2. Run the selected group in this process
    int status = 0;
    if (faults) {
        check_registration(Fault::stubs);
        check_registration(Fault::provide);
        check_registration(Fault::registry);
        check_registration(Fault::name_space);
        for (int index = 1; index <= registration_count; ++index) {
            check_registration(Fault::command, index);
        }
        check_existing_registry();
        check_foreign_registry();
        check_digest_failures(argv[0]);
        check_exhaustion();
        std::puts("SHA-256 fault injection and exhaustion passed");
    } else {
        Tcl_Interp *probe = Tcl_CreateInterp();
        const bool threaded = eval_script(probe,
            "expr {[info exists tcl_platform(threaded)] && $tcl_platform(threaded)}") == "1";
        Tcl_DeleteInterp(probe);
        if (threaded) {
            check_threads(argv[2]);
            std::puts("SHA-256 threaded loading passed");
        } else {
            std::fputs("SHA-256 threaded loading requires a threaded Tcl runtime\n", stderr);
            status = 2;
        }
    }

    // --- P3. Finalize Tcl after interpreter and worker teardown
    Tcl_Finalize();
    return status;
}
