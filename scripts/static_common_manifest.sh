#!/bin/sh
# Validate an existing pinned CMake build and print its native link inputs.
# Usage: sh static_common_manifest.sh source-directory build-directory c++-compiler
# The receipt uses relative names and records the actual archives and cache.
# This script reads Git status, CMake build metadata and archives without rebuilding.

set -eu
export LC_ALL=C

fail() {
    printf '%s\n' "static common: $*" >&2
    exit 1
}

test "$#" -eq 3 || fail "expected source directory, build directory and C++ compiler"
test "$(uname -s)" = Linux || fail "requires a Linux ELF toolchain"
engine_source=$1
engine_build=$2
compiler=$3
pin=1719dbb0ee7bdaf56de083079d3613bb670160a5
cache=$engine_build/CMakeCache.txt

# The TEA recipes pass the archive list as Make and shell words.
for path in "$engine_source" "$engine_build"; do
    case "$path" in
        *[!a-zA-Z0-9_./+-]*) fail "unsupported characters in a build or source path" ;;
    esac
done

test "$(git -C "$engine_source" rev-parse --show-toplevel)" = "$engine_source" ||
    fail "expected the root of the llama.cpp Git checkout"
test "$(git -C "$engine_source" rev-parse HEAD)" = "$pin" ||
    fail "llama.cpp must be at $pin"
source_status=$(git -C "$engine_source" status --porcelain=v1 --untracked-files=all) ||
    fail "could not inspect llama.cpp source status"
test -z "$source_status" || fail "llama.cpp source tree has local changes"
test -r "$cache" || fail "missing CMakeCache.txt"

# Read the value without treating CMake settings as shell code.
cache_value() {
    awk -v key="$1" 'index($0, key ":") == 1 {
        sub(/^[^=]*=/, "");
        print;
        exit
    }' "$cache"
}

require_value() {
    actual=$(cache_value "$1")
    test "$actual" = "$2" || fail "$1 must be $2 (found ${actual:-unset})"
}

require_value CMAKE_HOME_DIRECTORY "$engine_source"
require_value CMAKE_CACHEFILE_DIR "$engine_build"
require_value CMAKE_POSITION_INDEPENDENT_CODE ON
require_value BUILD_SHARED_LIBS OFF
require_value LLAMA_BUILD_COMMON ON
require_value GGML_CPU ON
require_value GGML_AVAILABLE_BACKENDS ggml-cpu

for option in LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_BUILD_UI LLAMA_BUILD_MTMD \
    LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TESTS LLAMA_OPENSSL \
    LLAMA_SUBPROCESS LLAMA_LLGUIDANCE LLAMA_CONNECT LLAMA_USE_SYSTEM_GGML \
    GGML_BACKEND_DL GGML_CPU_ALL_VARIANTS GGML_CPU_HBM GGML_CPU_KLEIDIAI; do
    require_value "$option" OFF
done

compiler_path=$(command -v "$compiler") || fail "could not find C++ compiler: $compiler"
cmake_compiler=$(cache_value CMAKE_CXX_COMPILER)
test -n "$cmake_compiler" || fail "CMake cache lacks its C++ compiler"
test "$(realpath -e -- "$compiler_path")" = "$(realpath -e -- "$cmake_compiler")" ||
    fail "configure and CMake must use the same C++ compiler"

cd "$engine_build"
short_pin=$(git -C "$engine_source" rev-parse --short HEAD)
grep -Fq "LLAMA_COMMIT = \"$short_pin\"" common/build-info.cpp &&
    grep -Eq "^#define LLAMA_COMMIT +\"$short_pin\"$" src/llama-version.h &&
    grep -Eq "^#define GGML_COMMIT +\"$short_pin\"$" ggml/src/ggml-version.h ||
    fail "the generated common, llama and ggml build identities must match the source revision"

printf 'profile=static-common\nllama.cpp=%s\ncxx=%s\n' \
    "$pin" "$("$compiler_path" -dumpfullversion -dumpversion)"
awk '/^(GGML_(NATIVE|SSE42|AVX[^:]*|BMI2|F16C|FMA|AMX[^:]*|OPENMP)|CMAKE_BUILD_TYPE|CMAKE_(C|CXX)_FLAGS)(:|_)/' \
    CMakeCache.txt
sha256sum -- CMakeCache.txt \
    common/libllama-common.a common/libllama-common-base.a src/libllama.a \
    ggml/src/libggml.a ggml/src/libggml-base.a ggml/src/libggml-cpu.a
