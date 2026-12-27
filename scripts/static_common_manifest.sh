#!/bin/sh
# Validate an existing pinned CMake build and print its native link inputs.
# Usage: sh static_common_manifest.sh source-directory build-directory c++-compiler [yes|no]
# The receipt uses relative names and records the actual archives and cache.
# This script reads Git status, CMake build metadata and archives without rebuilding.

set -eu
export LC_ALL=C

fail() {
    printf '%s\n' "static common: $*" >&2
    exit 1
}

test "$#" -ge 3 && test "$#" -le 4 ||
    fail "expected source directory, build directory, C++ compiler and optional MTMD flag"
test "$(uname -s)" = Linux || fail "requires a Linux ELF toolchain"
engine_source=$1
engine_build=$2
compiler=$3
static_mtmd=${4:-no}
profile=static-common
mtmd_cache=OFF
case "$static_mtmd" in
    yes) profile=static-common-mtmd; mtmd_cache=ON ;;
    no) ;;
    *) fail "MTMD flag must be yes or no" ;;
esac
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
backends=$(cache_value GGML_AVAILABLE_BACKENDS)
case "$backends" in
    ggml-cpu)
        require_value GGML_CUDA OFF
        cuda=no
        ;;
    'ggml-cpu;ggml-cuda')
        require_value GGML_CUDA ON
        require_value GGML_BACKEND_DL OFF
        cuda=yes
        profile=static-common-cuda
        ;;
    *) fail "GGML_AVAILABLE_BACKENDS must be ggml-cpu or ggml-cpu;ggml-cuda (found ${backends:-unset})" ;;
esac

for option in LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_BUILD_UI \
    LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TESTS LLAMA_OPENSSL \
    LLAMA_SUBPROCESS LLAMA_LLGUIDANCE LLAMA_CONNECT LLAMA_USE_SYSTEM_GGML \
    GGML_BACKEND_DL GGML_CPU_ALL_VARIANTS GGML_CPU_HBM GGML_CPU_KLEIDIAI; do
    require_value "$option" OFF
done

require_value LLAMA_BUILD_MTMD "$mtmd_cache"
if test "$static_mtmd" = yes; then
    require_value MTMD_VIDEO OFF
    require_value CMAKE_GENERATOR "Unix Makefiles"
fi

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

# Compare each GNU archive with its CMake target objects in link order.
# Read an object roster from link.txt without running the generated recipe.
verify_archive() (
    archive_path="$engine_build/$1"
    cd "$engine_build/${1%/*}"
    archive=${1##*/}
    target=${archive#lib}
    target=${target%.a}
    flags="CMakeFiles/$target.dir/flags.make"
    awk '/^(C|CXX|ASM)_FLAGS =/ {
        count++;
        if ($0 !~ /(^|[[:space:]])-fPIC([[:space:]]|$)/) invalid = 1;
    }
    /^CUDA_FLAGS =/ {
        count++;
        if ($0 !~ /-Xcompiler=-fPIC([[:space:]]|$)/) invalid = 1;
    } END { exit !(count && !invalid) }' "$flags" ||
        fail "missing PIC flags for $archive"
    roster=$(sed -n '1{ s/"//g; p; }' "CMakeFiles/$target.dir/link.txt")
    set -f
    set -- $roster
    test "$#" -gt 3 && test "$2" = qc && test "$3" = "$archive" ||
        fail "unsupported archive recipe for $archive"
    shift 3
    for object do
        case "$object" in
            "CMakeFiles/$target.dir/"*.o) ;;
            *) fail "unexpected object for $archive: $object" ;;
        esac
        printf '%s\n' "${object##*/}"
    done > "$scratch/expected"
    "$cmake_ar" t "$archive" > "$scratch/actual" &&
        cmp -s "$scratch/expected" "$scratch/actual" ||
        fail "$archive does not match its CMake member list"

    # Archive member names can repeat when target objects are in different
    # directories. Extract the corresponding occurrence of each name.
    printf '%s\n' "$@" | awk -F/ '{ print ++seen[$NF], $0 }' |
        while read -r occurrence object; do
            member=${object##*/}
            (cd "$scratch" && "$cmake_ar" xN "$occurrence" \
                "$archive_path" "$member") &&
                cmp -s "$scratch/$member" "$object" ||
                fail "$archive member $member ($occurrence) does not match its CMake object"
            rm -f -- "$scratch/$member"
        done
)

set -- common/libllama-common.a common/libllama-common-base.a src/libllama.a \
    ggml/src/libggml.a ggml/src/libggml-base.a ggml/src/libggml-cpu.a
if test "$cuda" = yes; then
    set -- "$@" ggml/src/ggml-cuda/libggml-cuda.a
fi
if test "$static_mtmd" = yes; then
    set -- "$@" tools/mtmd/libmtmd.a vendor/hash/libvendor-hash.a
    cmake_ar=$(cache_value CMAKE_AR)
    test -x "$cmake_ar" || fail "missing CMake archiver"
    scratch=$(mktemp -d) || fail "cannot create temporary archive directory"
    trap 'rm -rf -- "$scratch"' EXIT
    trap 'exit 1' HUP INT TERM
    for archive do
        verify_archive "$archive"
    done
elif test "$cuda" = yes; then
    cmake_ar=$(cache_value CMAKE_AR)
    test -x "$cmake_ar" || fail "missing CMake archiver"
    scratch=$(mktemp -d) || fail "cannot create temporary archive directory"
    trap 'rm -rf -- "$scratch"' EXIT
    trap 'exit 1' HUP INT TERM
    for archive do
        verify_archive "$archive"
    done
fi

printf 'profile=%s\nllama.cpp=%s\ncxx=%s\n' \
    "$profile" "$pin" "$("$compiler_path" -dumpfullversion -dumpversion)"
if test "$cuda" = yes; then
    cudart=$(cache_value CUDA_cudart_LIBRARY)
    cublas=$(cache_value CUDA_cublas_LIBRARY)
    cublaslt=$(cache_value CUDA_cublasLt_LIBRARY)
    for library in "$cudart" "$cublas" "$cublaslt"; do
        test -f "$library" || fail "missing CUDA link dependency: ${library:-unset}"
    done
    cuda_libdir=$(dirname "$(realpath -e -- "$cudart")")
    for library in "$cublas" "$cublaslt"; do
        test "$(dirname "$(realpath -e -- "$library")")" = "$cuda_libdir" ||
            fail "CUDA runtime and BLAS libraries must share one resolved library directory"
    done
    printf 'cuda_libdir=%s\n' "$cuda_libdir"
fi
awk '/^(GGML_(NATIVE|SSE42|AVX[^:]*|BMI2|F16C|FMA|AMX[^:]*|OPENMP)|CMAKE_BUILD_TYPE|CMAKE_(C|CXX)_FLAGS|LLAMA_BUILD_MTMD|MTMD_VIDEO)(:|_)/' \
    CMakeCache.txt
if test "$static_mtmd" = yes; then
    for archive do
        target=${archive##*/lib}
        target=${target%.a}
        target_dir="${archive%/*}/CMakeFiles/$target.dir"
        sha256sum -- "$target_dir/flags.make" "$target_dir/link.txt"
    done
fi
sha256sum -- CMakeCache.txt "$@"
