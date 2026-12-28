# Building and testing tclllama

## Verified build configuration

The verified Linux x86_64 builds use llama.cpp commit
`1719dbb0ee7bdaf56de083079d3613bb670160a5` and its static
position-independent libraries. `Makefile.local` compiles the binding as
C++11, compiles the selected llama.cpp `common` sources and JSON Schema adapter
as C++17, and links `build/local/tclllama.so`.

The adapter uses the original `common/json`, `json-schema`,
`json-schema-to-grammar`, `unicode`, `common` and `trie` sources from that
checkout; they are compiled with PIC. Hidden visibility, function/data
sections and the GNU linker's `--gc-sections` retain only the needed utilities
from those common objects. The converter is not copied or reimplemented.

The makefile defaults point to the prepared sibling dependency checkout and
Tcl headers used for this build. For another directory layout, override them:

```sh
make -f Makefile.local -j2 \
    LLAMA_DIR=/path/to/llama.cpp \
    LLAMA_BUILD=/path/to/llama.cpp/build-static-pic \
    TCL_INCLUDE=/path/to/tcl/include
```

For distribution, build the static engine archives from the pinned revision
in a clean directory. With GCC, map the absolute source and build prefixes to
relative names using `-ffile-prefix-map=OLD=NEW` in both CMake C and C++ flags.
Use the same mapping for absolute paths in the binding build via
`CXX` for `Makefile.local` or `CFLAGS` for TEA. Inspect the final shared
library for local paths, including assertion strings from the static archives,
and check its dynamic section for local runpaths.

The Tcl headers must match Tcl 8.6 or later. The tested environment used Tcl
8.6.14 and GCC 15.3.1. The llama.cpp build used Release mode, `GGML_NATIVE=ON`,
OpenMP and PIC with static libraries.

The development package version is `0.1.0`. TEA uses this value consistently
for `PACKAGE_VERSION`, the versioned shared-library name, package install
directory and generated `pkgIndex.tcl`. The historic internal value `7.5` is
not used as current package metadata. Public version `1.0.0` remains reserved
for the joint tclllama and `tclllama-server` release.

## Local catalog checks

The TEA install and the local development build both place the Tcl catalog
beside the package index. The catalog requires Tcl 8.6 and `rl_json` 0.15.7
or a compatible 0.x release. The current development environment uses
`rl_json` 0.17.8. The producer deliberately selected 0.15.7 before
Tcl-Llama, and the matrix retains it as a historical compatibility
profile. Dependency updates prefer recent stable releases after deliberate
selection and verification. The matrix exercises native SHA-256 2.0
and Tcllib SHA-256 1.0.4. To exercise the installed
package with isolated fixture stores,
point `TCLLIBPATH` at the package directory.

```sh
TCLLIBPATH=/path/to/lib/tclllama0.1.0 tclsh tests/model_catalog.test
TCLLIBPATH=/path/to/lib/tclllama0.1.0 tclsh tests/catalog_mutations.test
TCLLIBPATH=/path/to/lib/tclllama0.1.0 tclsh tests/catalog_pull.test
TCLLIBPATH=/path/to/lib/tclllama0.1.0 tclsh tests/catalog_push.test
TCLLIBPATH=/path/to/lib/tclllama0.1.0 tclsh tests/catalog_create.test
TCLLIBPATH=/path/to/lib/tclllama0.1.0 tclsh tests/catalog_blobs.test
TCLLIBPATH=/path/to/lib/tclllama0.1.0 tclsh tests/catalog_integration.test
```

Set `TCLLLAMA_TEST_GGUF_FIXTURE` to the executable produced by the
`gguf-fixture` target in `Makefile.local` to include the native metadata case.
The reader test generates a synthetic file and uses the package from
`TCLLIBPATH`. Run the mutation suite as an unprivileged Linux user with
util-linux `flock`. The suite uses only temporary stores, including for
the lock, permission and process-termination cases. The pull suite also
requires Tcl HTTP 2.9.8 and Python for a fixture registry bound to loopback.
The push and integration suites use Tcl HTTP 2.9.8, Tcl TLS 1.7.22,
the `openssl` executable and Python 3.9 or later. They generate disposable
certificates and use fictitious credentials. The integration suite verifies
two separate flat store layouts through authenticated push and pull.
The verified Fedora 43 environment loaded Tcl HTTP 2.9.8 and Tcl TLS 1.7.22.
Tcl TLS reported OpenSSL 3.4.0, and the certificate identity tool reported
OpenSSL 3.5.9. The tests use synthetic bytes and make no external registry
requests. To select a provider and `rl_json` version, require those packages in
a clean `tclsh` before sourcing the suite. See
[MODEL_CATALOG.md](MODEL_CATALOG.md#registry-tls-and-authorization) for runtime
trust settings.

Local GGUF import needs the N5A native GGUF reader from the installed binding,
the shared catalog SHA-256 provider, and Linux `flock`. Derivation from an
existing verified manifest uses the Tcl catalog and does not load the binding.
The creation suite builds a small synthetic GGUF in Tcl and exercises
process interruption with `SIGKILL`. Run with
`TCLLLAMA_TEST_CREATE_SHA=0` to select Tcllib instead of the native provider,
and with `TCLLLAMA_TEST_CREATE_JSON=0.15.7` or `0.17.8` to select a specific
installed `rl_json` release. A trained inference check requires a separate
authorized GGUF and an isolated store. See [MODEL_CATALOG.md](MODEL_CATALOG.md)
for the local creation and inspection examples.

Blob inspection and reception use the catalog and SHA-256 with Linux
`flock` for writes. The blob suite also uses N5A to check creation from a
previously received synthetic GGUF. Select Tcllib using
`TCLLLAMA_TEST_BLOB_SHA=0`, or an installed JSON provider version using
`TCLLLAMA_TEST_BLOB_JSON`. The standalone receipt example works from a
clean tclsh with the installed package and a local binary fixture. The
receiver takes a per-transfer byte limit and owns no input channel.

## TEA configuration, installation and load check

The TEA configure flow has been verified on Fedora 43 with ActiveTcl 8.6.14
and the pinned llama.cpp static PIC build. It installs a versioned package
directory, a generated `pkgIndex.tcl`, the shared extension and the Tcl library
scripts. Build in a directory separate from the source checkout and select the
Tcl config, llama.cpp source tree and existing llama.cpp build explicitly:

```sh
mkdir -p build/tea
cd build/tea
../../configure \
    --prefix="$HOME/.local" \
    --with-tcl=/opt/ActiveTcl-8.6/lib \
    --with-llama=/path/to/llama.cpp \
    --with-llama-build=/path/to/llama.cpp/build-1719dbb-static-pic
make -j2
make install
```

The Tcl package version is `0.1.0`; the public release target remains `1.0.0`.
From any working directory, discover it with `TCLLIBPATH`
or add the package directory to `auto_path`:

```sh
TCLLIBPATH="$HOME/.local/lib/tclllama0.1.0" tclsh <<'TCL'
package require tclllama 0.1.0
puts [llama::engine_info]
TCL
```

Run `make uninstall` from the configured build directory to remove only the
package-owned module, index and Tcl scripts. The target removes the package
directory only when empty, preserving unrelated files. Re-running `make
install` replaces the package files in the same prefix.

The module statically includes the pinned llama.cpp/ggml archives and the
selected `common` support objects. Its Linux runtime dependencies include
OpenSSL `libcrypto`, the C/C++ runtimes, OpenMP and standard system libraries;
these are not copied into the prefix. No checkout or build-directory RPATH is
embedded. This is a Fedora/ActiveTcl validation, not a cross-platform package
or universal binary claim. The llama.cpp archives must be PIC-enabled and
compatible with the target CPU. Use `--with-tcl` to point at a directory
containing `tclConfig.sh` when Tcl is outside standard system paths.

### Opt-in static common/chat profile on Linux ELF

`--enable-static-common` composes the pinned upstream `llama-common` with
the same llama.cpp and ggml CPU archives. A verified CMake build with both
`GGML_CPU=ON` and `GGML_CUDA=ON` is also supported: configure adds the pinned
`ggml-cuda` archive and resolves CUDA runtime, cuBLAS, cuBLASLt and driver
link inputs from that build's CMake cache. CUDA remains an optional backend;
the CPU-only receipt and link inputs retain their existing form. The Tcl JSON Schema adapter uses
that single provider in place of the six conventional support objects.
The opt-in profile adds `llama::chat_render`, its text plan commands, and
`llama::generate_plan`.
Check availability with `info commands ::llama::chat_render` after loading
the package. The conventional profile keeps the legacy command set, and both
profiles keep the legacy chat behavior and `llama::engine_info` keys. The
advanced module exports `Tclllama_Init` and uses Tcl Stubs.
See the advanced text chat section of `API.md` for the contract.

Create a separate CMake build from a clean Git checkout of llama.cpp at
`1719dbb0ee7bdaf56de083079d3613bb670160a5`. This example uses GNU tools, an
x86-64 baseline with SSE2, and the host's OpenMP runtime. Keep engine source
and build paths free of spaces and shell metacharacters.

```sh
cmake -S "$engine_src" -B "$engine_build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    '-DCMAKE_C_FLAGS=-march=x86-64 -mtune=generic' \
    '-DCMAKE_CXX_FLAGS=-march=x86-64 -mtune=generic' \
    -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_SSE42=OFF \
    -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF \
    -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_MTMD=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_SUBPROCESS=OFF -DLLAMA_LLGUIDANCE=OFF
cmake --build "$engine_build" --target llama-common --parallel 4

mkdir -p "$tea_build"
cd "$tea_build"
"$binding_src/configure" --enable-static-common --prefix="$prefix" \
    --with-tcl="$tcl_config_dir" --with-llama="$engine_src" \
    --with-llama-build="$engine_build"
make -j2
make install
```

Set the shell variables to absolute paths before running the example.
Use the same C++ compiler for both build steps. Configure checks the Git
revision, CMake source and build paths, backend cache, generated revision
markers and archive hashes. Make verifies the recorded inputs again and
the shared-library link rejects unresolved symbols and text relocations.
After rebuilding the engine archives, rerun configure to refresh the
receipt. Other CPU ISA selections use separate engine and package build
directories with flags suitable for the intended host.

The installed `native-build.txt` records the source revision, effective
CPU settings, input file hashes and the installed module hash on its last
line. From the installed package directory, run
`tail -n 1 native-build.txt | sha256sum -c -` to verify that module. The
package directory can be moved and loaded through `auto_path` as above.

The installed notices cover Tcl-Llama, llama.cpp/ggml/common (including
the llamafile SGEMM and YaRN notices) and the vendored nlohmann JSON code
(MIT). Upstream CMake builds its vendored cpp-httplib target as a
prerequisite, but the TEA link excludes that archive. The Linux runtime
uses the system C/C++ libraries, OpenMP when enabled, and the existing Tcl
runtime and OpenSSL libcrypto dependency. No HTTP or server code is
required at runtime. Use a build directory without the opt-in flag for
the conventional profile.

Run the profile and render regressions with
`tclsh tests/chat_render.test "$package_dir"`. Set
`TCLLLAMA_TEST_CHAT_PROFILE` to `static` or `conventional` to assert the
expected build, and select local GGUF fixtures through
`TCLLLAMA_TEST_CHAT_LLAMA`, `TCLLLAMA_TEST_CHAT_QWEN`, and
`TCLLLAMA_TEST_CHAT_SPM`. The SPM fixture has a named `tool_use` template,
automatic EOS, and the USER_DEFINED token `<n2_user>`.

Run `tclsh tests/chat_parser.test "$package_dir"` with the same environment
to check offline response parsing, incremental UTF-8, and command ownership.
The fixtures supply response bytes directly and require no generation.

Run `tclsh tests/generate_plan.test "$package_dir"` for disposable generation.
Set `TCLLLAMA_TEST_DECODER_MODEL` to the local synthetic decoder and
`TCLLLAMA_TEST_CHAT_LLAMA` and `TCLLLAMA_TEST_CHAT_QWEN` to the characterized
GGUFs to exercise the required Llama call and Qwen schema and parallel-call
paths with real weights. A separate TEA build configured with
`CPPFLAGS=-DTCLLLAMA_TESTING` enables the native fault cases.

### Optional static MTMD composition

Add `--enable-static-mtmd` alongside `--enable-static-common` to link the
pinned MTMD library into the advanced CPU package. Use a separate engine
build with the flags above, set `-DLLAMA_BUILD_MTMD=ON -DMTMD_VIDEO=OFF`,
and build the `llama-common` and `mtmd` CMake targets. This configuration
uses the Unix Makefiles generator and GNU static archives.

Configure and Make verify that all eight archives match the target objects
in that CMake build. The installed receipt identifies the
`static-common-mtmd` profile and records the MTMD settings and archive digests.
The package installs the pinned stb_image, miniaudio, SHA-256, and
rotate-bits notices alongside the other advanced-profile notices. Tcl Stubs and the loader-only export
map apply to this module. Install and relocate it like the advanced text
package. It adds `llama::image_create` for RGB24, PNG and JPEG and
`llama::projector_open` for trusted CPU projector GGUFs. See the native
images and projectors section of `API.md` for ownership, format limits,
and the distinction between structural checks and semantic pairing.

Run `tclsh tests/vision_media.test "$package_dir"` after installation.
Set `TCLLLAMA_TEST_VISION_PROFILE` to `conventional`, `static`, or `mtmd`
to assert command availability. In the MTMD profile,
`TCLLLAMA_TEST_VISION_PAIR` enables the load and release tests for the
local SHA-256-pinned SmolVLM-256M-Instruct Q8_0 model and projector.
The optional Thread package enables the cross-thread test.

Run `tclsh tests/vision_prepare.test "$package_dir"` with the same
profile and fixture variables to verify render and preparation using the
original SmolVLM template. The suite checks typed ranges and visual chunks
without running visual inference.

Use `tclsh examples/vision.tcl model.gguf projector.gguf image.png` with
the installed advanced MTMD package and trusted local files. Run
`tclsh tests/vision_generate.test "$package_dir"` with
`TCLLLAMA_TEST_VISION_PAIR` to exercise visual generation and cooperative
cancellation. The full suite runs multiple CPU projections. Build with
`CPPFLAGS=-DTCLLLAMA_TESTING` to enable fault injection around visual
prefill and projection.

## Local load check

```sh
TCLLIBPATH="$PWD/build/local" tclsh <<'TCL'
package require tclllama 0.1.0
puts [llama::version]
TCL
```

## Asynchronous execution smoke test

The installed package directory provides `tclllama::execution` (Tcl only)
and `tclllama::execution::thread` (Thread 2.8). It also provides
`tclllama::execution::native`, which runs directly with the binding or as a
producer for a Thread owner. From the source checkout use
an installed or relocated package directory to run the example and tests:

```sh
TCLLIBPATH="/path/to/tclllama0.1.0" tclsh examples/execution_demo.tcl
tclsh tests/execution.test /path/to/tclllama0.1.0
tclsh tests/execution_native.tcl /path/to/tclllama0.1.0 /path/to/SmolVLM-256M-Instruct-Q8_0.gguf
tclsh tests/model_resident.test /path/to/tclllama0.1.0 /path/to/text.gguf /path/to/minilm.gguf
```

The native integration probe uses the static-common profile and the small
SmolVLM fixture. To exercise the image encode checkpoint, use static-MTMD
and supply the matching projector filename as the third argument.
The resident test uses CPU text and 384-component embedding fixtures,
a temporary catalog and Linux procfs. It works with the base profile.

See [EXECUTION.md](EXECUTION.md) for the runtime contract and configuration.

## Tests

The inference regression suites use an existing GGUF path. No model is downloaded by
the tests. `TCLLLAMA_TEST_CHAT=1` enables chat-specific checks for models with a
supported chat template.

```sh
for model in llama qwen; do
    case "$model" in
        llama) model_path=/path/to/llama3.2-1b.gguf ;;
        qwen)  model_path=/path/to/qwen3-1.7b.gguf ;;
    esac
    for suite in tests/*.test; do
        case "$suite" in
            tests/failure_injection.test|tests/native_boundary.test|tests/input_validation.test|tests/execution.test|tests/model_resident.test)
                continue ;;
        esac
        TCLLLAMA_TEST_MODEL="$model_path" TCLLLAMA_TEST_CHAT=1 \
            tclsh "$suite" build/local || exit 1
    done
done
```

Run the two fixture-specific suites separately. Supply the synthetic fixtures
in the same order as the runner options below. Use the production package for
`native_boundary.test` and run `input_validation.test` with both production
and instrumented packages. Run `failure_injection.test` in the instrumented
profile.

The current Tcl suites cover arguments, compatibility, context continuity,
GBNF, lifecycle, logit bias, sampling, JSON Schema, native context/sequence
state, snapshots, strategies, prompt batching, streaming and shared native
models with independent contexts. The test names and test files are the source of truth for
coverage; passing these suites does not establish universal model
compatibility.

`tests/embeddings.test` uses `TCLLLAMA_TEST_EMBEDDING_MODEL` for its encoder or
non-causal embedding-model cases and `TCLLLAMA_TEST_DECODER_MODEL` for its
optional causal-decoder path. General model regression runs leave these
variables unset, so embedding-only cases are reported as skipped rather than
run against unrelated generative fixtures.

`tests/embeddings_batch.test` exercises native batching and Float32 output with
the same embedding-model variable; set `TCLLLAMA_TEST_DECODER_MODEL` to run its
causal decoder batch case. The repeatable CPU benchmark writes TSV to stdout:

```sh
tclsh tests/embeddings_benchmark.tcl build/local /path/to/model.gguf model-label 7
tclsh tests/embeddings_benchmark.tcl build/local /path/to/nomic.gguf nomic 7 'search_document: '
```

Use at least five repetitions. The benchmark separates model load, context
creation, token-count probing, first inference and warm end-to-end operations;
it records model hash, effective capacities, median/MAD, throughput, native
call count by API contract, and Linux RSS/HWM when `/proc` is available. It
does not split tokenization, native evaluation and extraction inside an
inference operation, and its CPU results are not portable performance claims.
Pass an optional sixth argument to select the context thread count:

```sh
tclsh tests/embeddings_benchmark.tcl build/local /path/to/model.gguf minilm 7 {} 4
```

## Standalone SHA-256 extension

The native `sha256` 2.0 package uses Tcl 8.6 and OpenSSL EVP to accelerate
checksums of downloaded GGUF files. Build and test it without llama.cpp or a model:

```sh
make -f Makefile.local test-sha256
```

For a system Tcl installation, set `TCL_INCLUDE` to its headers and
`TCL_LIB_DIR` to its library directory. The directed tests use a threaded Tcl
with Tcltest, Tcllib SHA-256 1.x and Tcl TLS.

The local build puts `sha256.so` and the test driver `sha256-faults` in
`build/local`. Load the module explicitly with `load /path/to/sha256.so Sha256`.
After an ordinary local build or TEA install, add the containing package
directory to `auto_path` or `TCLLIBPATH` and run:

```tcl
package require -exact sha256 2.0
::sha256::data abc
```

TEA installs the autonomous Stubs provider with the package index. The binding
can load independently. Migrate historical `load /path/to/libtclllama0.1.0.so Sha256`
calls to `load /path/to/sha256.so Sha256` or use the exact package request above.
The `::sha256file` command remains available after either supported load.
Use a fresh process when switching versions or builds. A configured
`make test-sha256` builds the provider without engine artifacts.

Ollama honors a usable provider already active in the interpreter. Otherwise
it tries the sibling module, the native index and Tcllib SHA-256 1.x in that
order. Consumers of `::sha2` must require `sha256 1` explicitly, since Tcl can
select the higher version from the native index.

Handles have the form `sha256ctx_<id>` and belong to their creating interpreter.
Load a single native provider image per process and use the same module path
in each interpreter. Handles are local to their creating interpreter and
are not transferable. Finalization and failed EVP updates consume their
handle. Cleanup and interpreter deletion release their own remaining contexts.

The ordinary lab regression runs the SHA-256 suite once before processing
model cases and requires all 18 directed cases. It reports a missing native
module or test driver as an artifact failure.

## Reusable host/lab runner

`scripts/lab/inspect.tcl` reports OS, CPU flags (including individual
AVX/AVX-512 subsets), RAM/swap, compiler, Tcl, optional GPU diagnostic tools,
and llama.cpp backend/device information when given a package directory.
Unavailable tools are marked `unsupported`; missing GPU diagnostics do not
stop the report. It detects advertised capabilities only and does not prove
that a backend can load or execute a model.

`scripts/lab/run.tcl` reuses the existing test suites, native checks, embedding
benchmark, and a short generation/chat/shared-round benchmark. Results and
logs default under the ignored `build/lab-results/` directory. Benchmark
stdout is TSV and diagnostics are saved in a separate `.stderr` file. In the
generation benchmark, `units` is the median number of decoded tokens for
generation and chat, `requested_tokens` records the limit, and throughput is
the median decoded count divided by the median end-to-end time. Other rows
retain their existing units and report `NA` for the requested-token field.
Example for a fresh CPU host, after checking the flags reported by `inspect.tcl`:

```sh
tclsh scripts/lab/inspect.tcl -output build/lab-results/environment.tsv
tclsh scripts/lab/run.tcl -scenarios engine-build \
    -llama-build-dir build/llama-lab -cc gcc -cxx g++ \
    -engine-options '-DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON'
tclsh scripts/lab/run.tcl -scenarios 'build regression testing native sanitizers benchmark' \
    -build-dir build/lab-cpu -test-build-dir build/lab-testing \
    -boundary-fixtures 'tokenizer.gguf encoder.gguf decoder.gguf llama-embed.gguf' \
    -input-fixtures 'sampling.gguf metadata.gguf templates no-template.gguf unsupported-template.gguf pieces.gguf' \
    -llama-build-dir build/llama-lab \
    -cxx g++ -cxxflags '-O2' -threads 4 -repetitions 5 -timeout 1200 \
    -results build/lab-results/cpu.tsv
```

The engine-build scenario explicitly disables native CPU ISA flags by default,
because this llama.cpp revision enables several per-ISA CMake options by
default even with `GGML_NATIVE=OFF`. Add only flags verified on the target host
through `-engine-options`; the example is valid only if AVX, AVX2, FMA and
F16C are all advertised. It produces a host-specific binary, not a generic
binary for PhenomII. The AVX-512 lab must select only the subsets reported by
that host; an available `GGML_AVX512` option does not itself verify execution.

The runner accepts explicit repository, model-store, Tcl, compiler, build,
model, scenario, repetition, thread and result paths. It resolves the four
local GGUF fixtures by their recorded SHA-256 blob names by default; it never
downloads them. Missing fixtures or GPU utilities are not silently counted as
passes. Use `-timeout N` to set each Tcltest suite's limit in whole seconds
(1–2147483647, default 1200). GNU `timeout` sends TERM at the deadline
and allows five seconds before sending KILL. The runner uses Bash to keep
supervisor diagnostics separate from suite output.
The `regression` and `native` scenarios prepare `gguf-fixture` with the
selected build directory, engine and compiler before dispatching `gguf.test`.
A failed helper build fails the campaign and skips the dependent suite while
leaving unrelated suites eligible to run.

Use `-package-path` with a Tcl list of dependency directories, including the
parent of a private `rl_json` package directory. Each child searches its selected
Tcl-Llama package first, followed by these paths and the interpreter defaults.
The runner does not use the caller's `TCLLIBPATH`. Catalog suites shared by all
models run once during regression. The `native` scenario runs the offline
registry suite with Tcllib and again with the native SHA-256 module when built.

Use `-fixtures` with a Tcl dictionary of locally qualified resource paths.
Relative paths are resolved from the repository root. A missing resource is
recorded in the TSV, and independent cases remain eligible.

| Keys | Resource |
| --- | --- |
| `embedding-decoder` | Causal embedding fixture, separate from the MiniLM and Nomic encoder fixtures. The legacy `-decoder-model` option still selects the second encoder. |
| `plan-decoder`, `logprobs-decoder` | Dedicated synthetic decoders for plan and byte-token tests. |
| `state-model`, `state-other` | Two decoders with compatible geometry and different weights, used only for the native-state identity case. |
| `fim`, `fim-bos`, `fim-oracle` | Qualified FIM GGUFs and an executable native oracle. |
| `chat-spm`, `metadata`, `catalog` | SPM chat GGUF, GGUF metadata fixture and a local catalog directory for CPU execution profiles. |
| `lora-llama`, `lora-qwen` | Architecture-matched LoRA fixtures for each generative model. |

Pass `-static-dir` with the directory containing the installed static-common
`pkgIndex.tcl` to add the advanced chat render, parser and generation-plan
suites. Pass `-static-testing-dir` with a separately installed instrumented
static-common package directory to run resident fault recovery during
`testing`. The conventional and instrumented Makefile builds retain their
own directories. Use `-sanitizer-dir` to override the separate ASan build
directory.

The TSV keeps its existing statuses and records the reason, exit status
and signal when available. Supervisor diagnostics are written to the
adjacent `.log.monitor` file.

Replace the example fixture names with paths to the matching local synthetic
GGUFs. Relative paths are resolved from the repository root. Each fixture
option takes an ordered Tcl list. The `templates` directory must contain
`template-255.gguf`, `template-256.gguf` and `template-257.gguf`. The
`regression` scenario runs the boundary and input suites once per production
package, requiring seven and eight passes respectively. The `testing`
scenario requires nine input passes, including the instrumented second-render
case, and runs the fault-injection suite. Missing special fixtures produce a
`reason=missing_fixtures` result before the child starts.
The native CPU runner does not claim AVX/AVX2, AVX-512, or GPU coverage merely
because a later host reports those features.

`scripts/lab/validate_hardware.tcl` runs bounded validation using existing lab
suites. CPU certification requires a fresh output directory, a clean static PIC
llama.cpp build, its complete verbose build log, `compile_commands.json`, Tcl
8.6, Tcllib `json`, GNU `ar`, `realpath`, `timeout`, `sha256sum`, `mktemp`, and the Llama 1B and
MiniLM blobs. Supply the log from the same build, for example:

```sh
tclsh scripts/lab/validate_hardware.tcl -profile cpu-baseline \
    -llama-build /path/to/baseline-llama-build \
    -build-log /path/to/build-logs/llama-build.log -output /private/new-run
tclsh scripts/lab/validate_hardware.tcl -profile cpu-avx2 \
    -llama-build /path/to/avx2-llama-build \
    -build-log /path/to/other-build-logs/llama-build.log -output /private/another-new-run
```

The validator resolves the source checkout recorded in `CMakeCache.txt`.
Use `-llama-src PATH` to require a specific checkout. A symbolic link to the
same checkout is accepted. Source inputs must resolve inside the verified tree
or the CMake build directory for generated files. The configure log's Git
abbreviation must resolve to the full pinned commit in that checkout.

It checks the pinned source revision, selected CMake cache and compiler command
records, matches every recorded compiler invocation to the verbose log, checks
each static archive member against its uniquely matching object, verifies the
link command, and identifies the loaded module by path and SHA-256. It checks
the two model hashes and runs compatibility, tokenization and embedding suites.
Missing or contradictory provenance prevents `profile_config` from passing.
This evidence describes the build and executed tests; it does not guarantee
compatibility with every CPU or runtime. It inventories PCI display controllers
and tests the required AVX-512 CPU flags across visible processors. OS extended
state is sampled by a baseline-compiled helper that checks CPUID XSAVE and
OSXSAVE before XGETBV, and requires XCR0 bits 1, 2, 5, 6 and 7. This samples
the executing CPU; it does not establish XCR0 on every CPU in a heterogeneous
system. On a suitable host, build a separate profile with `GGML_AVX512=ON`,
`GGML_AVX=ON`, `GGML_AVX2=ON`, `GGML_FMA=ON`, `GGML_F16C=ON` and
`GGML_BMI2=ON`, the optional AVX-512 subsets off, native ISA detection off,
and baseline architecture flags. Save the verbose build log and compilation
database, then use `-profile cpu-avx512` with that build and log. The runner
does not execute that profile unless its CPU and OS eligibility checks pass.

For a separately built GPU package, run `-profile gpu -package-dir PACKAGE_DIR
-output NEW_DIR`. The child process enumerates registered devices, selects a
GPU and attempts short inference. The supplied package must already contain a
compatible GPU backend. The pinned API does not supply conclusive same-process
GPU execution evidence, so GPU certification remains `not_run` even after a
successful inference. Its layer-offload message is derived from the requested
number of layers and cannot certify execution. Each Tcltest suite requires a
valid, internally consistent summary with at least one passing case. The
hardware validator uses the lab adapter's default of 1200 seconds per suite.

The generation baseline reports load, context creation, prefill, 16-token
sequence generation, chat, and one two-sequence `batch_step`. The embedding
baseline reuses `tests/embeddings_benchmark.tcl` for individual versus native
batch calls, including Float32 output and context/model metadata. These are
bounded characterization runs, not cross-host performance guarantees.

Select laboratory procedures according to the available hardware:

- **CPU AVX/AVX2:** inspect the actual instruction flags first, choose only a
  compatible CMake/ggml configuration (the example is valid only when AVX2 is
  advertised), build in a fresh directory, then run regression,
  testing hooks, native checks, sanitizers, and bounded benchmarks. A machine
  advertised as AVX2 is not presumed to have a GPU.
- **AVX-512:** run only if the CPU advertises the required subsets; do not reuse
  a binary built with unsupported subsets. **GPU** is a separate branch that
  requires a detected device, working driver, compiled backend, and an actual
  successful model load/offload check. AVX-512 does not imply GPU availability.

For each lab, preserve `environment.tsv`, the runner TSV, and per-suite logs
outside Git. Compare identical GGUF hashes, prompts, context/batch settings,
thread counts, warm-up policy, and repetitions. Record unavailable GPU/ISA tests
as `unsupported` or `not_run`, with their reason; neither status is a failure or
a pass. PhenomII is the CPU baseline.

`tests/shared_model.test` runs against both the normal and `TCLLLAMA_TESTING`
builds. The testing build exposes a private pointer-identity probe so the suite
can distinguish contexts using the same native `llama_model` from two models
loaded from the same GGUF path. That command is absent from normal package
builds.

Model-free native checks:

```sh
make -f Makefile.local sampler-history-test logit-bias-test \
    sampling-strategies-test schema-adapter-test
make -f Makefile.local gguf-fixture
c++ -std=c++11 tests/stream_buffer.cpp -o /tmp/tclllama-stream-buffer-test
tclsh tests/gguf.test build/local
/tmp/tclllama-stream-buffer-test
```

`gguf-fixture` builds a small GGUF header with typed metadata and two tensor
descriptors through the public GGML and GGUF APIs. It writes no tensor payloads.
`tests/gguf.test` can run without inference weights for its synthetic cases. To enable its real-model inspection case, set
`TCLLLAMA_TEST_MODEL=/path/to/model.gguf` when invoking `tclsh`.

`schema.test` uses Python 3 to parse generated JSON and check the specific
properties exercised by those cases. It is not a general JSON Schema
validator. The current test setup does not verify GPU execution.

For targeted inspection and operation-metric checks, use the same Tcl 8.6
executable and package directory as the profile build. Supply existing local
fixtures as needed:

```sh
pkg=/path/to/tclllama0.1.0
export TCLLLAMA_TEST_MODEL=/path/to/decoder.gguf
export TCLLLAMA_TEST_DECODER_MODEL="$TCLLLAMA_TEST_MODEL"
export TCLLLAMA_TEST_EMBEDDING_MODEL=/path/to/encoder.gguf
tclsh tests/context_configuration.test "$pkg"
tclsh tests/cancellation.test "$pkg"
tclsh tests/embeddings_batch.test "$pkg"
tclsh tests/generate_plan.test "$pkg"
```

The file, model, context and embedding queries run in the conventional and
both advanced profiles. Text plan inference requires the advanced build.
Use the documented MTMD fixture pair and `vision_generate.test` to verify
image rows, projection timing and cancellation after projection. The tests
check timing units, nonnegative ranges and consistency with successful work.
They make no throughput or memory-budget guarantees.

## Fill-in-the-middle checks

The conventional, advanced text and advanced MTMD CPU profiles all provide
`llama::fim`. The StarCoder2 regression uses the pinned vocabulary with small
synthetic tensors. Build the fixture generator against the same GGML archives
as the package:

```sh
pkg=/path/to/tclllama0.1.0
engine_src=/path/to/llama.cpp
engine_build=/path/to/pinned-cpu-build
fixtures=$(mktemp -d)
c++ -std=c++11 -I"$engine_src/ggml/include" tests/fim_fixture.cpp \
    -Wl,--start-group "$engine_build/ggml/src/libggml.a" \
    "$engine_build/ggml/src/libggml-base.a" "$engine_build/ggml/src/libggml-cpu.a" \
    -Wl,--end-group -fopenmp -ldl -pthread -o "$fixtures/fim-fixture"
vocab="$engine_src/models/ggml-vocab-starcoder.gguf"
"$fixtures/fim-fixture" "$vocab" "$fixtures/starcoder2.gguf"
"$fixtures/fim-fixture" "$vocab" "$fixtures/starcoder2-bos.gguf" bos
export TCLLLAMA_TEST_FIM_MODEL="$fixtures/starcoder2.gguf"
export TCLLLAMA_TEST_FIM_BOS="$fixtures/starcoder2-bos.gguf"
tclsh tests/fim.test "$pkg"
TCLLIBPATH="$pkg" tclsh examples/fim.tcl prepare "$TCLLLAMA_TEST_FIM_MODEL" 'x = ' ';'
```

Set `TCLLLAMA_TEST_DECODER_MODEL` to the ordinary decoder fixture to enable
the unsupported-model case. To enable ID comparison, set
`TCLLLAMA_TEST_FIM_ORACLE` to a driver built against the pin's unmodified
`format_prompt_infill`. The driver takes a GGUF path and two literal arguments
and writes the native PSM IDs as a space-separated list. Synthetic tensors
exercise the decoder and sampler contracts. Semantic insertion requires
compatible trained StarCoder2 weights.

## Token logprob checks

Run the numerical oracle without loading a model:

```sh
c++ -std=c++11 -Wall -Wextra -Werror tests/token_logprobs.cpp -o /tmp/tclllama-logprob-oracle
/tmp/tclllama-logprob-oracle
```

Run the Tcl cases against each installed CPU profile. Reuse the zero-weight
StarCoder2 fixture from the FIM checks and the synthetic Llama decoder:

```sh
pkg=/path/to/tclllama0.1.0
export TCLLLAMA_TEST_FIM_MODEL=/path/to/starcoder2.gguf
export TCLLLAMA_TEST_DECODER_MODEL=/path/to/decoder.gguf
# Optional. The trained comparison was verified with Llama 3.2 1B Instruct.
export TCLLLAMA_TEST_LOGPROB_TRAINED=/path/to/trained.gguf
tclsh tests/logprobs.test "$pkg"
```

The suite checks the preselection stage against the synthetic distribution,
checks seeded generation with observation on and off, and verifies the
distinct text and token callback boundaries. The trained case uses existing
local weights selected by the caller.

## AVX, AVX2 and AVX-512 validation

Tcl-Llama revision `4b6af1cfbb17772280474f6ada2dad2f8199eb5f` was tested
with llama.cpp `1719dbb0ee7bdaf56de083079d3613bb670160a5` in a Linux x86_64
AMD EPYC 9V74 virtual machine using GCC 14.2, Tcl 8.6.16 and OpenMP 4.5.
Each profile used an independent Release build with static PIC libraries,
`GGML_NATIVE=OFF` and `-march=x86-64 -mtune=generic`. The additional ISA flags
were confined to 17 CPU backend objects per build. AVX-VNNI, AMX, GPU
backends and dynamic CPU variants were disabled in all three builds.

| Profile | Additional CPU features enabled | Instruction executed in the linked engine |
| --- | --- | --- |
| AVX | AVX | `vmulps` with YMM operands |
| AVX2 | AVX, AVX2, FMA, F16C, BMI2 | `vpmaddubsw` with YMM operands and `vfmadd231ps` with YMM operands |
| AVX-512 | AVX, AVX2, FMA, F16C, BMI2, AVX-512 F/CD/DQ/BW/VL | EVEX-encoded `vfmadd231ps` with ZMM operands (AVX-512F) |

AVX2 and the higher features in the table were disabled for AVX. AVX-512
was disabled for AVX2. Optional AVX-512 VBMI, VNNI and BF16 were disabled.
The host advertised the required CPU flags and XCR0 state. Each observed
instruction was single-stepped in a kernel of the loaded engine. The
instruction traces cover the listed examples. Separate Tcl checks exercised
loading, tokenization, generation, individual embeddings and batch embeddings
with the same synthetic GGUF, and passed for all three profiles.

The published validator does not accept `-profile cpu-avx` (exit 2), so
AVX used complementary checks. For `cpu-avx2` and `cpu-avx512`, the validator
reached the static archive hash records after checking build provenance and
stopped at the missing reference Llama model (exit 1). The successful
targeted inference checks were separate from those validator runs.

| Recorded check | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Native GGUF metadata suite, per profile | 9 | 0 | 1 |
| Native offline registry suite, per profile | 19 | 0 | 1 |
| Complementary synthetic regression, per profile | 258 | 33 | 11 |

The model-free sampler, logit-bias, sampling strategies, schema adapter and
stream buffer checks also passed. The complementary regression ran 41 suites
per profile. The same 33 case IDs failed in 14 suites across all three
profiles and in the baseline control rerun of those 14 suites. This records
the observed agreement and leaves individual failure causes undetermined.

**Not run in this campaign:** regression and benchmarks with the Llama,
Qwen, MiniLM and Nomic reference weights, as well as the native-boundary,
input-validation, fault-injection and SHA-256 suites. The offline registry
suite ran in the native campaign and was not repeated in the complementary
regression.

The accepted scope covers the independent builds, the observed execution of
the listed instructions and the directed synthetic inference. The short
benchmarks describe this virtual machine and synthetic model only. They
provide neither real-model performance figures nor comparisons across CPUs.

## Build and distribution limits

- The verified builds cover the Linux CPU baseline and the AVX, AVX2 and
  AVX-512 configurations described above, within their documented scopes.
- GPU options are exposed by the API, but GPU support has not been tested on
  GPU hardware.
- `Makefile.local` and the TEA installation expect PIC-enabled llama.cpp static
  libraries. Distribution of those dependencies and cross-platform packaging
  remain outside the verified procedure.

## AddressSanitizer and LeakSanitizer on Linux

The instrumented build was verified on PhenomII with GCC 15.3.1, Tcl 8.6.14 and
Fedora's `libasan` runtime. Install `libasan` if the sanitizer link step cannot
find the runtime. Leak detection is enabled through ASan with
`detect_leaks=1`; a separate `liblsan` runtime was not required by this build.

```sh
make -f Makefile.local -j2 \
    BUILD_DIR=build/lab-asan \
    CXX='g++ -fsanitize=address' \
    CXXFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address' all

LD_PRELOAD=/usr/lib64/libasan.so.8 \
ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:alloc_dealloc_mismatch=1:strict_string_checks=1' \
TCLLIBPATH="$PWD/build/lab-asan" \
TCLLLAMA_TEST_MODEL=/path/to/model.gguf \
tclsh tests/lifecycle.test build/lab-asan
```

For the fault-injection suite, use a separate build directory and add
`-DTCLLLAMA_TESTING` to `CXXFLAGS`, then run `tests/failure_injection.test`
against that package. Do not set the test define in a normal build. Preloading
the ASan runtime is necessary when loading the extension into an uninstrumented
`tclsh` executable.

This procedure instruments `generic/tclllama.c`, the JSON Schema adapter and
the `common/*.cpp` objects compiled by this Makefile. The prebuilt static
llama.cpp/ggml archives and Tcl runtime remain uninstrumented; sanitizer
results cover the instrumented binding paths and boundary calls, not every
native dependency. Keep sanitizer artifacts separate from normal builds and
do not compare their RSS measurements with a normal build.

For adapter lifecycle tests, generate a tensor-free upstream GGUF fixture:

```sh
make -f Makefile.local BUILD_DIR=build/local lora-fixture
build/local/lora-fixture llama /tmp/empty-llama-adapter.gguf
TCLLLAMA_TEST_LORA=/tmp/empty-llama-adapter.gguf \
TCLLLAMA_TEST_MODEL=/path/to/llama-model.gguf \
  /opt/ActiveTcl-8.6/bin/tclsh tests/model_controls.test build/local
```

Use `qwen3` instead of `llama` for the local Qwen model. This fixture contains
metadata and no adapter tensors; it tests native loading, attachment and
ownership, not learned weight adaptation. It must not be presented as a real
LoRA inference fixture. The fixture is generated locally, not downloaded.

`tests/model_loading.test` exercises native device arrays and typed overrides
with either local GGUF. Run it with TCLLLAMA_TEST_MODEL as for other suites.
Directed sanitizer runs use the isolated ASan build and libasan preload already
described above; no GPU runtime or extra fixtures are needed. CPU tests do not
validate CUDA/Vulkan/ROCm distribution or nondefault direct-I/O/mlock modes.
