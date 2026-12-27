#!/bin/bash -norc
dnl Configure tclllama against Tcl and a reproducible PIC build of llama.cpp.

AC_INIT([tclllama], [0.1.0])
m4_include([tclconfig/tcl.m4])
TEA_INIT([3.13])
AC_CONFIG_AUX_DIR(tclconfig)

TEA_PATH_TCLCONFIG
TEA_LOAD_TCLCONFIG

AC_PROG_CXX
CC=$CXX

if test "${GCC}" = "yes"; then
    TEA_ADD_CFLAGS([-std=c++11 -O3])
else
    TEA_ADD_CFLAGS([-std=c++11])
fi

AC_ARG_WITH([llama],
    [AS_HELP_STRING([--with-llama=DIR], [llama.cpp source tree])],
    [llama_path="$withval"],
    [AC_MSG_ERROR([Especifique --with-llama=/ruta/a/llama.cpp])])

AC_ARG_WITH([llama-build],
    [AS_HELP_STRING([--with-llama-build=DIR], [llama.cpp static PIC build directory])],
    [llama_build_path="$withval"],
    [llama_build_path="$llama_path/build-1719dbb-static-pic"])

AC_ARG_ENABLE([static-common],
    [AS_HELP_STRING([--enable-static-common],
        [use the pinned llama-common static PIC CPU or CUDA build (Linux ELF, opt-in)])],
    [STATIC_COMMON="$enableval"],
    [STATIC_COMMON=no])
AS_CASE([$STATIC_COMMON], [yes|no], [],
    [AC_MSG_ERROR([--enable-static-common accepts only yes or no])])
AC_ARG_ENABLE([static-mtmd],
    [AS_HELP_STRING([--enable-static-mtmd],
        [link pinned MTMD into the --enable-static-common profile])],
    [STATIC_MTMD="$enableval"],
    [STATIC_MTMD=no])
AS_CASE([$STATIC_MTMD], [yes|no], [],
    [AC_MSG_ERROR([--enable-static-mtmd accepts only yes or no])])
AS_IF([test "$STATIC_MTMD" = yes && test "$STATIC_COMMON" != yes],
    [AC_MSG_ERROR([--enable-static-mtmd requires --enable-static-common])])
AS_IF([test "$STATIC_COMMON" = yes], [
    dnl Make and the conventional archive list use absolute paths without whitespace.
    llama_path=$(cd "$llama_path" && pwd -P) ||
        AC_MSG_ERROR([cannot resolve the llama.cpp source tree])
    llama_build_path=$(cd "$llama_build_path" && pwd -P) ||
        AC_MSG_ERROR([cannot resolve the llama.cpp CMake build tree])
    AC_MSG_CHECKING([the pinned static PIC common build])
    "$SHELL" "$srcdir/scripts/static_common_manifest.sh" \
        "$llama_path" "$llama_build_path" "$CXX" "$STATIC_MTMD" >conftest.static-common ||
        AC_MSG_ERROR([invalid llama.cpp build for --enable-static-common; see BUILDING.md])
    AC_MSG_RESULT([verified])
])

LLAMA_INCLUDES="-I$llama_path/include -I$llama_path/ggml/include -I$llama_path/common -I$llama_path/vendor"
LLAMA_DIR="$llama_path"
LLAMA_ARCHIVES="$llama_build_path/src/libllama.a $llama_build_path/ggml/src/libggml.a $llama_build_path/ggml/src/libggml-cpu.a $llama_build_path/ggml/src/libggml-base.a"
CUDA_LIBS=
if test "$STATIC_COMMON" = yes && grep -Fxq 'profile=static-common-cuda' conftest.static-common; then
    cuda_archive="$llama_build_path/ggml/src/ggml-cuda/libggml-cuda.a"
    cuda_libdir=$(sed -n 's/^cuda_libdir=//p' conftest.static-common)
    if test ! -f "$cuda_archive" || test -z "$cuda_libdir"; then
        AC_MSG_ERROR([static-common CUDA receipt lacks its archive or link directory])
    fi
    LLAMA_ARCHIVES="$LLAMA_ARCHIVES $cuda_archive"
    CUDA_LIBS="-L$cuda_libdir -Wl,-rpath,$cuda_libdir -lcudart -lcublas -lcublasLt -lcuda"
fi
for archive in $LLAMA_ARCHIVES; do
    if test ! -f "$archive"; then
        AC_MSG_ERROR([Falta $archive; se requiere una build estática PIC de llama.cpp])
    fi
done
AC_MSG_NOTICE([llama.cpp source: $llama_path])
AC_MSG_NOTICE([llama.cpp static build: $llama_build_path])

AC_CHECK_LIB([crypto], [EVP_DigestInit], [],
    [AC_MSG_ERROR([OpenSSL libcrypto not found. Instala openssl-devel])])

TEA_PUBLIC_TCL_HEADERS
TEA_ENABLE_THREADS
TEA_ENABLE_SHARED
if test "${SHARED_BUILD}" != "1"; then
    AC_MSG_ERROR([tclllama requiere una build shared para package require])
fi
TEA_CONFIG_CFLAGS
TEA_MAKE_LIB
TEA_PROG_TCLSH
AC_SUBST([CFLAGS_DEFAULT])
AC_SUBST([CFLAGS_WARNING])
AC_SUBST([SHLIB_CFLAGS])

AC_SUBST([LLAMA_INCLUDES])
AC_SUBST([LLAMA_DIR])
AC_SUBST([LLAMA_ARCHIVES])
AC_SUBST([CUDA_LIBS])
AC_SUBST([llama_build_path])
AC_SUBST([STATIC_COMMON])
AC_SUBST([STATIC_MTMD])
AC_SUBST([TCL_INCLUDE_SPEC])
AC_SUBST([TCL_SHLIB_SUFFIX])
AC_SUBST([TCL_LIB_SPEC])
AC_SUBST([TCL_STUB_LIB_SPEC])

AC_CONFIG_FILES([Makefile pkgIndex.tcl tclllama_version.h])
AS_IF([test "$STATIC_COMMON" = yes], [
    mv -f conftest.static-common native-build.txt ||
        AC_MSG_ERROR([could not write the native build manifest])
], [rm -f native-build.txt])
AC_OUTPUT
