#!/usr/bin/env tclsh
# ========================================================================
# gpu_probe.tcl -- Short inference in a selected GPU package
# Project: Tcl-Llama
# Module: Laboratory GPU probe
# License: MIT (repository LICENSE).
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Load the requested package, select the first registered gpu or igpu device and attempt
#    short text generation.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Child CLI. Writes GPU_PROBE markers and device data to stdout and diagnostics to stderr.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, a tclllama 0.1.0 build compatible with the host and runtime, and a caller-verified
#    generative GGUF.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Reads the package and model. The caller captures native output and validates the model
#    digest.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Positional PACKAGE_DIR and MODEL_PATH. Requests 512 context tokens, all available layers
#    for offload, two threads and up to four generated tokens.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh scripts/lab/gpu_probe.tcl PACKAGE_DIR MODEL_PATH
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    P1 validates arguments and checks the loaded module directory. P2 enumerates and selects a
#    device. P3 runs inference and frees the handle. Exits 0 after nonempty inference text, 1
#    for a caught inference error, 2 for usage/package/module errors, or 3 when no GPU is
#    registered. Other Tcl errors may propagate.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    The parent enforces the time bound. Device registration, an offload request and nonempty
#    output do not establish GPU execution.
#
# ========================================================================

# --- P1. Validate the inputs and load the expected module
if {$argc != 2} {puts stderr {usage: gpu_probe.tcl PACKAGE_DIR MODEL_PATH}; exit 2}
lassign $argv packageDir modelPath
lappend auto_path [file normalize $packageDir]
if {[catch {package require tclllama 0.1.0} message]} {
    puts stderr "GPU_PROBE package_error=$message"
    exit 2
}
set loadedModule {}
foreach item [info loaded] {
    lassign $item path init
    if {[string equal -nocase $init Tclllama]} {
        set loadedModule [file normalize $path]
    }
}
if {$loadedModule eq {} || [file dirname $loadedModule] ne [file normalize $packageDir]} {
    puts stderr "GPU_PROBE module_error=loaded_from_unexpected_directory"
    exit 2
}
puts "GPU_PROBE loaded=$loadedModule"
puts "GPU_PROBE backends=[llama::backend_info]"
# --- P2. Enumerate devices and select the first registered GPU
set selected {}
foreach device [llama::devices] {
    puts "GPU_PROBE device=$device"
    if {$selected eq {} && [dict get $device type] in {gpu igpu}} {
        set selected $device
    }
}
if {$selected eq {}} {puts {GPU_PROBE status=no_registered_gpu}; exit 3}
puts "GPU_PROBE selected=$selected model=[file normalize $modelPath]"
# --- P3. Attempt inference, release the handle and return status
set handle {}
set failure 0
try {
    set options \
        [list devices [list [dict get $selected index]] n_gpu_layers -1 n_threads 2 n_threads_batch 2]
    set handle [llama::init $modelPath 512 -options $options]
    set reply [llama::generate $handle Hello -max_tokens 4]
    if {$reply eq {}} {
        error {inference produced no text}
    }
    puts {GPU_PROBE status=inference_completed}
} on error {message} {
    puts stderr "GPU_PROBE inference_error=$message"
    set failure 1
} finally {
    if {$handle ne {}} {
        llama::free $handle
    }
}
exit $failure
