#!/usr/bin/env tclsh
# ========================================================================
# validate_hardware.tcl -- Evidence-gated hardware validation
# Project: Tcl-Llama
# Module: Laboratory hardware validation
# License: MIT (repository LICENSE).
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Classify reported CPU and OS eligibility, inspect PCI evidence, verify an engine build
#    before loading it, and run a small CPU suite set or a bounded GPU attempt.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Standalone CLI. The report summary.tsv uses check, target, status and detail. Exit status
#    describes the requested validation, including incomplete or uncertified profiles.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, Linux procfs/sysfs, GNU timeout and baseline cc for XCR0. CPU validation also uses
#    Git, the clean pinned llama.cpp checkout, Tcllib json, GNU realpath, ar, sha256sum, mktemp, g++, make
#    and the test packages. GPU validation needs a compatible tclllama package with a registered
#    device.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Requires a new output directory for the summary, inspection, helper, logs and any built
#    package. Reads the selected cache, compilation database, verbose logs, archives, objects
#    and model blobs. Archive inspection uses scratch directories that it removes.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Profiles are cpu-baseline, cpu-avx2, cpu-avx512 and gpu. CPU paths use -llama-build and
#    -build-log. CPU source is identified by the CMake cache; -llama-src can require a specific
#    checkout. GPU uses -package-dir. All require -output NEW_DIR. -model-store defaults to
#    ../models/blobs relative to the repository.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh scripts/lab/validate_hardware.tcl -profile cpu-baseline -llama-build BUILD -build-log
#    LOG -output NEW_DIR
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    P1 parses options and creates the report. P2 records host evidence. P3 handles GPU
#    separately. P4 gates CPU eligibility and validates engine provenance. P5 hashes fixtures
#    and builds the binding. P6 confirms the linked and loaded artifact. P7 runs bounded CPU
#    suites and finalizes reporting. Exit 2 indicates invalid options or an existing output
#    path; exit 1 indicates a failed or uncertified run. A CPU pass exits 0.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    The XCR0 helper samples one executing CPU. The CPU flag check uses available processor
#    rows. GPU certification stays not_run even if the child completes inference. Build
#    provenance checks require artifacts and logs from the same build. Reports can contain host
#    and path data.
#
# ========================================================================

source [file join [file dirname [info script]] hardware_helpers.tcl]

# --- P1. Parse the requested profile and open a new report
set repo [file normalize [file join [file dirname [info script]] ../..]]
set opts \
    [dict create -profile {} -llama-build {} -llama-src {} -build-log {} -package-dir {} -output {} -model-store [file join $repo ../models/blobs]]
if {$argc % 2} {puts stderr "Expected option/value pairs"; exit 2}
foreach {key value} $argv {
    if {![dict exists $opts $key]} {puts stderr "Unknown option: $key"; exit 2}
    dict set opts $key $value
}
set profile [dict get $opts -profile]
if {$profile ni {cpu-baseline cpu-avx2 cpu-avx512 gpu} || [dict get $opts -output] eq {} || ($profile eq "gpu" && [dict get $opts -package-dir] eq {}) || ($profile ne "gpu" && [dict get $opts -llama-build] eq {})} {
    puts stderr \
        "Usage: validate_hardware.tcl -profile cpu-baseline|cpu-avx2|cpu-avx512 -llama-build PATH ?-llama-src PATH? -build-log PATH -output NEW_DIR; GPU: -profile gpu -package-dir PATH -output NEW_DIR"
    exit 2
}
set out [file normalize [dict get $opts -output]]
if {[file exists $out]} {puts stderr "Output path already exists: $out"; exit 2}
file mkdir $out
set result [open [file join $out summary.tsv] w]
puts $result "check\ttarget\tstatus\tdetail"
set engine [expr {$profile eq "gpu" ? {} : [file normalize [dict get $opts -llama-build]]}]
set pinned 1719dbb0ee7bdaf56de083079d3613bb670160a5
set success 1
try {
    # --- P2. Collect host inspection, CPU/OS and PCI evidence
    set inspect [file join $repo scripts lab inspect.tcl]
    if {[catch {exec [info nameofexecutable] $inspect -output [file join $out environment.tsv]} message]} {
        error "inspection failed: $message"
    }
    set cpu [::hardwareValidation::readFile /proc/cpuinfo]
    set xcrState unknown
    set avxState unknown
    set helper [file join $out x86_xcr0]
    set helperSource [file join $repo scripts lab x86_xcr0.c]
    if {$::tcl_platform(machine) eq "x86_64" && [auto_execok cc] ne {}} {
        if {![catch {exec timeout 30s cc -O2 -march=x86-64 -mtune=generic $helperSource -o $helper 2>@1} compileOutput] &&
            ![catch {exec timeout 5s $helper 2>@1} probe]} {
            set xcrState [::hardwareValidation::xcr0Decision $probe]
            set avxState [::hardwareValidation::xcr0Decision $probe 0x6]
            ::hardwareValidation::row $result cpu xcr0 \
                [expr {$xcrState eq "unknown" ? "not_run" : "pass"}] $probe
        } else {
            ::hardwareValidation::row $result cpu xcr0 not_run {helper compile or execution failed}
        }
    } else {
        ::hardwareValidation::row $result cpu xcr0 not_run {x86_64 or C compiler unavailable}
    }
    lassign [::hardwareValidation::avx512Decision $cpu $xcrState] avxStatus avxDetail
    ::hardwareValidation::row $result cpu-avx512 eligibility $avxStatus $avxDetail
    lassign [::hardwareValidation::gpuInventory /sys/bus/pci/devices] gpuStatus gpuDetail
    ::hardwareValidation::row $result gpu pci_device $gpuStatus $gpuDetail
    ::hardwareValidation::row $result gpu backend not_run {backend enumeration not performed}
    ::hardwareValidation::row $result gpu offload not_run {no native offload proof performed}
    # --- P3. Run the isolated GPU attempt and report certification separately
    if {$profile eq "gpu"} {
        set hash 74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45
        set model [file normalize [file join [dict get $opts -model-store] sha256-$hash]]
        if {![file isfile $model] || [lindex [exec sha256sum -- $model] 0] ne $hash} {
            error {Llama model missing or SHA-256 mismatch}
        }
        set gpuLog [file join $out gpu-probe.log]
        set probeScript [file join $repo scripts lab gpu_probe.tcl]
        set packageDir [file normalize [dict get $opts -package-dir]]
        set rc \
            [catch {exec timeout --signal=TERM --kill-after=5s 300s env -u TCLLIBPATH [info nameofexecutable] $probeScript $packageDir $model > $gpuLog 2>@1} message]
        set probeOutput [::hardwareValidation::readFile $gpuLog]
        if {[regexp -line {^GPU_PROBE loaded=(.+)$} $probeOutput -> gpuModule] && [file isfile $gpuModule] && [file dirname [file normalize $gpuModule]] eq $packageDir} {
            ::hardwareValidation::row $result gpu loaded_module pass \
                "path=$gpuModule; sha256=[lindex [exec sha256sum -- $gpuModule] 0]"
        } else {
            ::hardwareValidation::row $result gpu loaded_module not_run \
                {module identity unavailable in child output}
        }
        if {[string first {GPU_PROBE status=no_registered_gpu} $probeOutput] >= 0} {
            ::hardwareValidation::row $result gpu registered_backend not_run \
                {no registered GPU in supplied package}
        } elseif {$rc} {
            ::hardwareValidation::row $result gpu inference fail \
                "probe process failed: $message; log=gpu-probe.log"
        } elseif {[regexp -line {^GPU_PROBE status=inference_completed$} $probeOutput]} {
            ::hardwareValidation::row $result gpu inference pass \
                "child completed; model sha256=$hash; log=gpu-probe.log"
        } else {
            ::hardwareValidation::row $result gpu inference fail \
                {probe returned zero without completion marker}
        }
        ::hardwareValidation::row $result gpu certification not_run \
            {native execution evidence unavailable in pinned public API; layer counts alone are insufficient}
        close $result
        exit 1
    }
    # --- P4. Gate CPU eligibility and verify the selected engine build
    if {$profile eq "cpu-avx512" && $avxStatus ne "pass"} {
        ::hardwareValidation::row $result profile_config $profile $avxStatus \
            "AVX-512 profile not executed: $avxDetail"
        close $result
        exit 1
    }
    if {![regexp -line {^flags\s*:\s*(.*)$} $cpu -> flags]} {
        error "CPU flags unavailable"
    }
    if {$::tcl_platform(machine) ne "x86_64"} {
        error "x86_64 required"
    }
    if {$profile in {cpu-avx2 cpu-avx512}} {
        if {$avxState ne "verified"} {
            error "AVX OS extended state is $avxState"
        }
        set flagRows 0
        foreach line [split $cpu "\n"] {
            if {![regexp {^flags\s*:\s*(.*)$} $line -> cpuFlags]} {
                continue
            }
            incr flagRows
            foreach flag {avx avx2 fma f16c bmi2} {
                if {[lsearch -exact [split $cpuFlags] $flag] < 0} {
                    error "a visible CPU lacks $flag"
                }
            }
        }
        set processors [regexp -all -line {^processor[ \t]*:} $cpu]
        if {$processors > 0 && $processors != $flagRows} {
            error {CPU flags missing for one or more visible processors}
        }
    }
    set engine [exec realpath -e -- $engine]
    set cache [::hardwareValidation::readFile [file join $engine CMakeCache.txt]]
    set sourceEntry [regexp -all -inline -line \
        {^CMAKE_HOME_DIRECTORY:INTERNAL=([^\r\n]+)\r?$} $cache]
    if {[llength $sourceEntry] != 2 || [file pathtype [lindex $sourceEntry 1]] ne "absolute"} {
        error {engine cache must identify one absolute CMake source directory}
    }
    set source [exec realpath -e -- [lindex $sourceEntry 1]]
    set requestedSource [dict get $opts -llama-src]
    if {$requestedSource ne {} && [exec realpath -e -- $requestedSource] ne $source} {
        error {engine CMake source does not match requested checkout}
    }
    if {[exec git -C $source rev-parse --show-toplevel] ne $source ||
        [exec git -C $source rev-parse HEAD] ne $pinned ||
        [exec git -C $source status --porcelain] ne {}} {
        error {llama.cpp revision or tree mismatch}
    }
    if {![regexp -line {^CMAKE_POSITION_INDEPENDENT_CODE:(BOOL|UNINITIALIZED)=ON$} $cache]} {
        error {engine is not configured for PIC}
    }
    set cpuOptions {GGML_AVX OFF GGML_AVX2 OFF GGML_FMA OFF GGML_F16C OFF GGML_BMI2 OFF}
    set avx512Option OFF
    if {$profile in {cpu-avx2 cpu-avx512}} {
        set cpuOptions {GGML_AVX ON GGML_AVX2 ON GGML_FMA ON GGML_F16C ON GGML_BMI2 ON}
    }
    if {$profile eq "cpu-avx512"} {
        set avx512Option ON
    }
    foreach {key expected} [concat {BUILD_SHARED_LIBS OFF GGML_NATIVE OFF GGML_BACKEND_DL OFF GGML_CPU_ALL_VARIANTS OFF GGML_CUDA OFF GGML_HIP OFF GGML_VULKAN OFF GGML_AVX512_VBMI OFF GGML_AVX512_VNNI OFF GGML_AVX512_BF16 OFF GGML_AVX_VNNI OFF GGML_SSE42 OFF} [list GGML_AVX512 $avx512Option] $cpuOptions] {
        if {![regexp -line "^${key}:BOOL=${expected}$" $cache]} {
            error "engine cache lacks $key=$expected"
        }
    }
    set compileCommands [::hardwareValidation::readFile [file join $engine compile_commands.json]]
    if {$profile eq "cpu-avx2" && ![regexp -- {-mavx2\M} $compileCommands]} {
        error "AVX2 compiler flag not found"
    }
    if {$profile eq "cpu-baseline" && [regexp -- {-m(avx|fma|f16c|bmi)|-march=native} $compileCommands]} {
        error "baseline contains higher ISA flags"
    }
    # Verify engine provenance before linking or loading any of its code.
    # An unverifiable build may contain instructions the current CPU cannot run.
    if {[dict get $opts -build-log] eq {}} {
        ::hardwareValidation::row $result profile_config $profile not_run \
            {verbose engine build log not supplied; binding not built or loaded}
        error {engine provenance unavailable}
    }
    if {[catch {::hardwareValidation::verifyEngine $engine $profile [dict get $opts -build-log]} evidence]} {
        ::hardwareValidation::row $result profile_config $profile fail \
            "$evidence; binding not built or loaded"
        error {engine provenance verification failed}
    }
    set configLog [file join [file dirname [dict get $opts -build-log]] llama-cmake.log]
    if {[catch {set configText [::hardwareValidation::readFile $configLog]}] ||
        [llength [set revisionEntry [regexp -all -inline -line \
            {^--[ \t]+ggml commit:([^\r\n]*)\r?$} $configText]]] != 2 ||
        ![regexp {^[0-9a-f]{7,40}$} [set revisionToken [string trim [lindex $revisionEntry 1]]]] ||
        [catch {exec git -C $source rev-parse --verify "$revisionToken^{commit}"} \
            configuredRevision] || $configuredRevision ne $pinned} {
        ::hardwareValidation::row $result profile_config $profile fail \
            {configure log missing or does not identify pinned revision; binding not built or loaded}
        error {engine source revision evidence unavailable}
    }
    # --- P5. Hash archives and model fixtures, then build the binding
    set archiveHashes {}
    foreach archive {src/libllama.a ggml/src/libggml.a ggml/src/libggml-cpu.a ggml/src/libggml-base.a} {
        set path [file join $engine $archive]
        if {![file isfile $path]} {
            error "missing static archive: $path"
        }
        set hash [lindex [exec sha256sum -- $path] 0]
        dict set archiveHashes $archive $hash
        ::hardwareValidation::row $result archive $archive pass "sha256=$hash"
    }
    set fixtures {
        llama 74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45
        minilm 797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662
    }
    foreach {name hash} $fixtures {
        set path [file normalize [file join [dict get $opts -model-store] sha256-$hash]]
        if {![file isfile $path]} {
            error "model missing: $name"
        }
        set actual [lindex [exec sha256sum -- $path] 0]
        if {$actual ne $hash} {
            error "model hash mismatch: $name"
        }
        dict set models $name $path
        ::hardwareValidation::row $result model $name pass "sha256=$actual"
    }
    set packageDir [file join $out package]
    set run [file join $repo scripts lab run.tcl]
    set runnerResults [file join $out build.tsv]
    set compiler [auto_execok g++]
    if {$compiler eq {}} {
        error {g++ unavailable}
    }
    set explicitCompiler "$compiler -march=x86-64 -mtune=generic"
    if {[catch {exec timeout --signal=TERM --kill-after=5s 1200s [info nameofexecutable] $run -repo $repo -llama-src $source -llama-build-dir $engine -build-dir $packageDir -cxx $explicitCompiler -scenarios build -results $runnerResults > [file join $out build-driver.log] 2>@1} message]} {
        error "binding build failed: $message"
    }
    # --- P6. Check compile/link evidence and identify the module loaded by a fresh interpreter
    set linkLog [::hardwareValidation::readFile [file join $out build-logs build.log]]
    set compileCount 0
    set bindingObjects {}
    foreach line [split $linkLog "\n"] {
        if {[string first { -c } $line] < 0 || [string first $compiler $line] != 0} {
            continue
        }
        incr compileCount
        if {[string first {-march=x86-64 -mtune=generic} $line] < 0 || [string first {-fPIC} $line] < 0} {
            error {binding compiler command lacks baseline or PIC flags}
        }
        foreach option [regexp -all -inline {\-m[^[:space:]]+} $line] {
            if {$option ni {-march=x86-64 -mtune=generic}} {
                error "disallowed binding ISA flag: $option"
            }
        }
        if {![regexp { -o "?([^" ]+)} $line -> object]} {
            error {binding compiler output is not identifiable}
        }
        if {![file isfile $object] || [dict exists $bindingObjects $object]} {
            error "missing or duplicate binding object: $object"
        }
        dict set bindingObjects $object [lindex [exec sha256sum -- $object] 0]
    }
    if {$compileCount < 1} {
        error {binding compiler commands absent from build log}
    }
    set linkLines {}
    foreach line [split $linkLog "\n"] {
        if {[string first {-shared} $line] >= 0 && [string first [file join $packageDir tclllama.so] $line] >= 0} {
            lappend linkLines $line
        }
    }
    if {[llength $linkLines] != 1} {
        error {link log lacks a unique module link invocation}
    }
    set linkLine [lindex $linkLines 0]
    if {[string first {-march=x86-64 -mtune=generic} $linkLine] < 0} {
        error {module link lacks explicit CPU flags}
    }
    dict for {object hash} $bindingObjects {
        if {[string first $object $linkLine] < 0 || [lindex [exec sha256sum -- $object] 0] ne $hash} {error "binding object absent or changed at link: $object"}
    }
    foreach archive {src/libllama.a ggml/src/libggml.a ggml/src/libggml-cpu.a ggml/src/libggml-base.a} {
        if {[string first [file join $engine $archive] $linkLine] < 0} {
            error "link log lacks selected archive: $archive"
        }
        if {[lindex [exec sha256sum -- [file join $engine $archive]] 0] ne [dict get $archiveHashes $archive]} {
            error "archive changed during link: $archive"
        }
    }
    ::hardwareValidation::row $result build $profile pass \
        "binding built against selected archives; see build.tsv"
    set module [file normalize [file join $packageDir tclllama.so]]
    set moduleHash [lindex [exec sha256sum -- $module] 0]
    ::hardwareValidation::row $result artifact tclllama.so pass "sha256=$moduleHash"
    # Load in a fresh interpreter and compare its actual module path. The
    # expected path comes from the newly built private package, never auto_path
    # inherited from the caller.
    # The emitted child script returns the first loaded Tclllama module path.
    set loadScript {
        lappend auto_path [lindex $argv 0]
        package require tclllama 0.1.0
        foreach item [info loaded] {
            lassign $item path init
            if {[string equal -nocase $init Tclllama]} {puts [file normalize $path]; exit 0}
        }
        puts stderr "tclllama module not present in info loaded"
        exit 1
    }
    set loadPath [file join $out verify-loaded.tcl]
    set channel [open $loadPath w]
    try {
        puts $channel $loadScript
    } finally {
        close $channel
    }
    set actual \
        [string trim [exec timeout 30s env -u TCLLIBPATH [info nameofexecutable] $loadPath $packageDir 2>@1]]
    if {[file normalize $actual] ne $module || [lindex [exec sha256sum -- $module] 0] ne $moduleHash} {
        error "loaded module path or SHA-256 does not match built artifact: $actual"
    }
    ::hardwareValidation::row $result artifact loaded_module pass "path=$actual; sha256=$moduleHash"
    ::hardwareValidation::row $result profile_config $profile pass \
        "$evidence; link and loaded module verified"
    # --- P7. Load the runner helpers, run directed suites and finalize the report
    source [file join [file dirname [file normalize $run]] run_helpers.tcl]
    set ::labRun::repoRoot $repo
    foreach suite {compat.test tokenization.test embeddings.test embeddings_batch.test} {
        set embedding [expr {[string match embeddings* $suite] ? [dict get $models minilm] : {}}]
        set decoder [expr {$embedding eq {} ? [dict get $models llama] : {}}]
        set chat [expr {$suite eq "compat.test"}]
        if {![::labRun::testSuite [file join $repo tests $suite] $packageDir [info nameofexecutable] $decoder $embedding $decoder $chat $out $profile]} {
            set success 0
        }
    }
    foreach entry $::labRun::rows {
        lassign $entry scenario suite status detail
        ::hardwareValidation::row $result suite "$scenario/$suite" $status $detail
    }
} on error {message} {
    ::hardwareValidation::row $result runner $profile fail $message
    set success 0
} finally {
    close $result
}
exit [expr {$success ? 0 : 1}]
