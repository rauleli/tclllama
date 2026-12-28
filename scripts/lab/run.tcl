#!/usr/bin/env tclsh
# ========================================================================
# run.tcl -- Configurable Tcl-Llama laboratory campaign
# Project: Tcl-Llama
# Module: Laboratory orchestration
# License: MIT (repository LICENSE).
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Configure an engine, inspect the host, build packages, run existing tests and invoke
#    benchmarks according to selected scenarios.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    Standalone CLI. Use -help for option names. The result TSV has scenario, target, status and
#    detail columns.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6. Scenarios may require CMake, make, native compilers, a compatible engine build,
#    installed test dependencies and local GGUF files. Tcltest supervision requires GNU timeout
#    and Bash.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Uses local source, builds, package directories and model blobs. Truncates the result TSV,
#    creates its sibling log directory and writes scenario logs. Benchmark diagnostics use a
#    separate stderr file. Inspect produces environment.tsv.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Defaults include ../llama.cpp, ../models/blobs, build/lab-cpu, build/lab-testing and
#    build/lab-results/results.tsv relative to the repository. The ASan scenario uses
#    build/lab-asan. Tcltest limits use -timeout N in canonical decimal seconds, 1 through
#    2147483647, default 1200. See -help for scenario and override options.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    tclsh scripts/lab/run.tcl -scenarios inspect -results build/lab-results/results.tsv
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    P1 parses the campaign and validates the suite limit. P2 resolves repository, build and
#    model paths. P3 initializes reporting and records settings. P4 dispatches scenarios and
#    appends their records. P5 returns the aggregate exit status. Help exits 0, invalid CLI
#    arguments exit 2 and a recorded aggregate failure exits 1. Uncaught Tcl errors may
#    terminate earlier.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use trusted commands, packages and models compatible with the host. Model paths use
#    recorded digests as filenames by default and do not trigger downloads. The per-suite
#    timeout does not bound build or benchmark commands. Inspection applies a five-second limit
#    plus one second for TERM handling to each external diagnostic. Skip and unsupported rows
#    affect aggregation according to the scenario.
#
# ========================================================================

source [file join [file dirname [info script]] run_helpers.tcl]

# Print the supported command-line options. Called for `-help` and parse errors.
##########
# ::usage
#
# Description:
#    Print the supported campaign options and defaults.
#
# Syntax:
#    ::usage
#
# Arguments:
#    None.
#
# Returns:
#    Empty string.
#
# Errors:
#    Stderr write failures propagate.
#
# Side effects:
#    Writes the CLI help to stderr.
proc usage {} {
    puts stderr {Usage: tclsh run.tcl ?options?
  -repo PATH            repository root (default: detected from script)
  -model-store PATH     SHA-256 blob directory
  -build-dir PATH       package build directory
  -test-build-dir PATH  separate TCLLLAMA_TESTING package directory
  -llama-src PATH       pinned llama.cpp checkout
  -llama-build-dir PATH llama.cpp CMake output used by Makefile.local
  -engine-options LIST  extra explicit CMake options (engine-build scenario)
  -package-path LIST    additional Tcl package directories for child processes
  -fixtures DICT        optional role-to-path mapping (see BUILDING.md)
  -static-dir PATH      preinstalled static-common package for chat contract suites
  -static-testing-dir PATH preinstalled instrumented static-common package for residents
  -sanitizer-dir PATH   separate ASan build directory
  -tclsh PATH           Tcl executable (default: current executable)
  -cc PATH              C compiler for the pinned engine CMake build
  -cxx PATH             C++ compiler for make
  -cxxflags FLAGS       compile flags as one make variable value
  -scenarios LIST       inspect,engine-build,build,regression,embeddings,testing,native,sanitizers,benchmark
  -repetitions N        embedding benchmark repetitions (minimum 5)
  -threads N            benchmark threads (default: 2)
  -timeout N            per-suite limit in seconds (default: 1200; 1..2147483647)
  -results PATH         TSV output (default: build/lab-results/results.tsv)
  -model PATH           generative model override
  -qwen-model PATH      second generative model override
  -embedding-model PATH embedding model override (default: MiniLM blob)
  -decoder-model PATH   second encoder override (default: Nomic blob)
  -boundary-fixtures LIST  tokenizer, encoder, decoder and llama-embed GGUF paths
  -input-fixtures LIST     sampling, metadata, template directory, absent-template,
                           unsupported-template and token-piece fixture paths
  -help                 show this message

The runner uses local models and reports unavailable capabilities in its TSV.
Missing required special fixtures produce a configuration failure.}
}

# --- P1. Parse campaign options and validate the suite timeout
set scriptDir [file dirname [file normalize [info script]]]
set repoDefault [file normalize [file join $scriptDir ../..]]
set options [dict create \
    -repo $repoDefault \
    -model-store {} \
    -llama-src {} \
    -llama-build-dir {} \
    -engine-options {} \
    -build-dir {} \
    -test-build-dir {} \
    -package-path {} \
    -fixtures {} \
    -static-dir {} \
    -static-testing-dir {} \
    -sanitizer-dir {} \
    -tclsh [info nameofexecutable] \
    -cc cc \
    -cxx c++ \
    -cxxflags -O2 \
    -scenarios {inspect build regression embeddings testing native sanitizers benchmark} \
    -repetitions 5 \
    -threads 2 \
    -timeout $::labRun::defaultTimeout \
    -results {} \
    -model {} \
    -qwen-model {} \
    -embedding-model {} \
    -boundary-fixtures {} \
    -input-fixtures {} \
    -decoder-model {}]
if {[lsearch -exact $argv -help] >= 0} {usage; exit 0}
if {$argc % 2} {usage; exit 2}
foreach {option value} $argv {
    if {![dict exists $options $option]} {puts stderr "Unknown option: $option"; usage; exit 2}
    dict set options $option $value
}
set suiteTimeout [dict get $options -timeout]
if {![::labRun::validTimeout $suiteTimeout]} {
    puts stderr {Invalid -timeout: expected a decimal integer from 1 to 2147483647 seconds.}
    exit 2
}

# --- P2. Resolve repository, build, output and model paths
dict set options -repo [file normalize [dict get $options -repo]]
set repo [dict get $options -repo]
set ::labRun::repoRoot $repo
cd $repo
if {[dict get $options -results] eq {}} {
    dict set options -results \
        [file normalize [file join $repo build/lab-results/results.tsv]]
} else {
    dict set options -results [file normalize [dict get $options -results]]
}
if {[dict get $options -model-store] eq {}} {
    dict set options -model-store [file normalize [file join $repo ../models/blobs]]
} else {
    dict set options -model-store [file normalize [dict get $options -model-store]]
}
foreach key {-build-dir -test-build-dir} {
    if {[dict get $options $key] eq {}} {
        set suffix [expr {$key eq "-test-build-dir" ? "lab-testing" : "lab-cpu"}]
        dict set options $key [file join $repo build $suffix]
    }
    dict set options $key [file normalize [dict get $options $key]]
}
if {[dict get $options -llama-src] eq {}} {
    dict set options -llama-src [file normalize [file join $repo ../llama.cpp]]
} else {
    dict set options -llama-src [file normalize [dict get $options -llama-src]]
}
if {[dict get $options -llama-build-dir] eq {}} {
    dict set options -llama-build-dir \
        [file join [dict get $options -llama-src] build-1719dbb-static-pic]
} else {
    dict set options -llama-build-dir [file normalize [dict get $options -llama-build-dir]]
}
set model [dict get $options -model]
if {$model eq {}} {
    set model \
        [::labRun::blobPath [dict get $options -model-store] 74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45]
}
set qwenModel [dict get $options -qwen-model]
if {$qwenModel eq {}} {
    set qwenModel \
        [::labRun::blobPath [dict get $options -model-store] 3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6]
}
set embedding [dict get $options -embedding-model]
if {$embedding eq {}} {
    set embedding \
        [::labRun::blobPath [dict get $options -model-store] 797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662]
}
set decoder [dict get $options -decoder-model]
if {$decoder eq {}} {
    set decoder \
        [::labRun::blobPath [dict get $options -model-store] 970aa74c0a90ef7482477cf803618e776e173c007bf957f635f1015bfcfef0e6]
}
# Package dependency paths apply only to children, with the selected package first.
if {[catch {
    foreach path [dict get $options -package-path] {
        set path [file normalize $path]
        if {![file isdirectory $path]} {
            error "package directory does not exist: $path"
        }
        lappend ::labRun::packagePaths $path
    }
    set roles [concat [dict keys $::labRun::fixtureVariables] {
        plan-decoder logprobs-decoder embedding-decoder state-model state-other
        lora-llama lora-qwen
    }]
    set resources [dict create llama $model qwen $qwenModel]
    foreach role $roles {
        dict set resources $role {}
    }
    dict for {role path} [dict get $options -fixtures] {
        if {$role ni $roles} {
            error "unknown fixture role: $role"
        }
        if {$path ne {}} {
            dict set resources $role [file normalize $path]
        }
    }
} message]} {
    puts stderr "Invalid package path or fixture configuration: $message"
    exit 2
}
set tclsh [dict get $options -tclsh]
set staticDir [dict get $options -static-dir]
set staticTestingDir [dict get $options -static-testing-dir]
set embeddingSuites {embeddings.test embeddings_batch.test}
set chatSuites {chat_render.test chat_parser.test generate_plan.test}
set catalogSuites {model_catalog.test catalog_mutations.test catalog_pull.test
    catalog_create.test catalog_blobs.test}
set commonSuites [concat $catalogSuites {
    application.test catalog_integration.test catalog_push.test http_transport.test
    json_codec.test server_pull.test server_pull_progress.test registry.test
    native_state.test fim.test logprobs.test
} $chatSuites]
set generationModels [list [list llama $model] [list qwen $qwenModel]]
set encoderModels [list [list minilm $embedding] [list nomic $decoder]]
# --- P3. Initialize reporting and record effective settings
set packageDir [dict get $options -build-dir]
set resultPath [dict get $options -results]
file mkdir [file dirname $resultPath]
set resultChannel [open $resultPath w]
puts $resultChannel "scenario\ttarget\tstatus\tdetail"
close $resultChannel
set logDir [file join [file dirname $resultPath] [file rootname [file tail $resultPath]]-logs]
file mkdir $logDir
set success 1
set ggufCommand [list make -f Makefile.local "LLAMA_DIR=[dict get $options -llama-src]" \
    "LLAMA_BUILD=[dict get $options -llama-build-dir]" "BUILD_DIR=$packageDir" \
    "CXX=[dict get $options -cxx]" "CXXFLAGS=[dict get $options -cxxflags]" gguf-fixture]
foreach {key value} [list \
    repository {$REPO} \
    model_store {configured model store} \
    build_dir [file tail $packageDir] \
    llama_build_dir [file tail [dict get $options -llama-build-dir]] \
    tclsh [file tail [dict get $options -tclsh]] \
    compiler [file tail [dict get $options -cxx]] \
    compiler_flags [dict get $options -cxxflags] \
    llama_model [file tail $model] \
    qwen_model [file tail $qwenModel] \
    embedding_model [file tail $embedding] \
    secondary_encoder_model [file tail $decoder] \
    threads [dict get $options -threads] \
    suite_timeout_seconds $suiteTimeout \
    repetitions [dict get $options -repetitions] \
    llama_revision 1719dbb0ee7bdaf56de083079d3613bb670160a5] {
    ::labRun::record config $key pass $value
}

foreach role $roles {
    set path [dict get $resources $role]
    switch -- $role {
        catalog {set check isdirectory}
        fim-oracle {set check executable}
        default {set check isfile}
    }
    if {![file $check $path]} {
        ::labRun::record resources $role skip {reason=resource_missing}
        dict set resources $role {}
    } else {
        ::labRun::record resources $role pass [file tail $path]
    }
}

# --- P4. Dispatch requested scenarios and persist their rows
foreach scenario [dict get $options -scenarios] {
    switch -- $scenario {
        engine-build {
            # Configure explicit CPU options and preserve verbose build evidence.
            set engineBuild [dict get $options -llama-build-dir]
            set cmakeCommand [list cmake -S [dict get $options -llama-src] -B $engineBuild \
                -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
                -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=ON \
                -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX_VNNI=OFF \
                -DGGML_AVX2=OFF -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF \
                -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF \
                -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF \
                "-DCMAKE_C_COMPILER=[dict get $options -cc]" \
                "-DCMAKE_CXX_COMPILER=[dict get $options -cxx]"]
            foreach extraOption [dict get $options -engine-options] {
                lappend cmakeCommand $extraOption
            }
            if {[::labRun::command engine-build configure [file join $logDir llama-cmake.log] $cmakeCommand]} {
                # Preserve the actual compiler and archiver invocations for
                # later inspection of the engine build, not just CMake cache.
                set compileCommand [list cmake --build $engineBuild --parallel 2 --verbose]
                if {![::labRun::command engine-build compile [file join $logDir llama-build.log] $compileCommand]} {
                    set success 0
                }
            } else {
                set success 0
            }
        }
        inspect {
            # Collect advertised host and package capabilities.
            set inspectPath [file join $repo scripts lab inspect.tcl]
            set inspectOutput [file join [file dirname $resultPath] environment.tsv]
            if {[catch {exec env "TCLLIBPATH=[linsert $::labRun::packagePaths 0 $packageDir]" \
                $tclsh $inspectPath \
                -package-dir $packageDir -output $inspectOutput 2>@1} message]} {
                ::labRun::record inspect host fail $message
                set success 0
            } else {
                ::labRun::record inspect host pass "report=$inspectOutput"
            }
        }
        build {
            # Build the normal local package.
            set command [list make -f Makefile.local "LLAMA_DIR=[dict get $options -llama-src]" \
                "LLAMA_BUILD=[dict get $options -llama-build-dir]" "BUILD_DIR=$packageDir" \
                "CXX=[dict get $options -cxx]" "CXXFLAGS=[dict get $options -cxxflags]" all]
            if {![::labRun::command build package [file join $logDir build.log] \
                [list {*}$command]]} {set success 0}
        }
        regression {
            # Run SHA-256 once before any GGUF discovery or model-suite dispatch.
            set sha256Module [file join $packageDir sha256[info sharedlibextension]]
            set sha256Driver [file join $packageDir sha256-faults]
            if {![file isfile $sha256Module] || ![file executable $sha256Driver]} {
                ::labRun::record regression sha256_load fail \
                    {reason=artifact_missing expected=sha256 shared module and sha256-faults; use scenario build}
                set success 0
            } elseif {![::labRun::testSuite [file join $repo tests sha256_load.test] \
                $packageDir [dict get $options -tclsh] {} {} {} 0 $logDir regression \
                {} $suiteTimeout [list $sha256Driver] 18]} {
                set success 0
            }

            # Run the model regression and embedding suites.
            if {![file isfile [file join $packageDir tclllama.so]]} {
                ::labRun::record regression package unsupported {build directory has no tclllama.so; use scenario build}
                set success 0
            } else {
                set ggufReady [::labRun::command regression gguf-fixture \
                    [file join $logDir regression-gguf-fixture.log] $ggufCommand]
                if {!$ggufReady} {set success 0}
                set regressionEnv [dict create TCLLLAMA_TEST_LLAMA_SRC [dict get $options -llama-src]]
                if {$ggufReady} {
                    dict set regressionEnv TCLLLAMA_TEST_GGUF_FIXTURE [file join $packageDir gguf-fixture]
                }
                set tests [lsort [glob -nocomplain [file join $repo tests *.test]]]
                foreach testPath $tests {
                    set testName [file tail $testPath]
                    if {$testName ni $commonSuites || $testName eq "registry.test"} {
                        continue
                    }
                    if {![::labRun::campaignSuite $testPath $packageDir $tclsh $resources \
                        $model $embedding {} 1 $logDir regression-common $regressionEnv $suiteTimeout]} {
                        set success 0
                    }
                }
                set registryPath [file join $repo tests registry.test]
                if {"native" ni [dict get $options -scenarios] && [file isfile $registryPath] &&
                    ![::labRun::registrySuites $registryPath $packageDir $tclsh \
                        $logDir regression $suiteTimeout]} {
                    set success 0
                }
                foreach fixture $generationModels {
                    lassign $fixture label fixturePath
                    if {![file isfile $fixturePath]} {
                        ::labRun::record regression $label skip "model blob unavailable: $fixturePath"
                        set success 0
                        continue
                    }
                    set adapter [dict get $resources "lora-$label"]
                    foreach testPath $tests {
                        set testName [file tail $testPath]
                        if {$testName in $commonSuites || $testName in $embeddingSuites ||
                            $testName in {failure_injection.test native_boundary.test
                                input_validation.test sha256_load.test}} {
                            continue
                        }
                        if {!$ggufReady && $testName eq "gguf.test"} {
                            ::labRun::record $label gguf skip {reason=gguf_fixture_build_failed}
                            continue
                        }
                        if {![::labRun::campaignSuite $testPath $packageDir $tclsh $resources \
                            $fixturePath $embedding $adapter 1 $logDir $label \
                            $regressionEnv $suiteTimeout]} {
                            set success 0
                        }
                    }
                }
                if {$staticDir eq {}} {
                    ::labRun::record regression static-chat skip {reason=resource_missing option=-static-dir}
                } elseif {![file isfile [file join $staticDir pkgIndex.tcl]]} {
                    ::labRun::record regression static-chat fail {reason=artifact_missing expected=pkgIndex.tcl}
                    set success 0
                } else {
                    foreach testName $chatSuites {
                        if {![::labRun::campaignSuite [file join $repo tests $testName] $staticDir \
                            $tclsh $resources $model $embedding {} 1 $logDir regression-static \
                            {TCLLLAMA_TEST_CHAT_PROFILE static} $suiteTimeout]} {
                            set success 0
                        }
                    }
                }
                if {"embeddings" ni [dict get $options -scenarios] &&
                    ![::labRun::embeddingSuites $repo $packageDir $tclsh $resources \
                        $encoderModels $logDir regression-embeddings {} $suiteTimeout]} {
                    set success 0
                }
                foreach {suite fixtureOption passes} {
                    native_boundary.test -boundary-fixtures 7
                    input_validation.test -input-fixtures 8
                } {
                    if {![::labRun::specialSuite $repo $suite $packageDir \
                        [dict get $options -tclsh] [dict get $options $fixtureOption] \
                        $logDir regression-special $suiteTimeout $passes]} {set success 0}
                }
            }
        }
        embeddings {
            # Run both encoder families, with the causal decoder exercised once.
            if {![file isfile [file join $packageDir tclllama.so]]} {
                ::labRun::record embeddings package unsupported {build directory has no tclllama.so; use scenario build}
                set success 0
            } elseif {![::labRun::embeddingSuites $repo $packageDir $tclsh $resources \
                $encoderModels $logDir embeddings {} $suiteTimeout]} {
                set success 0
            }
        }
        testing {
            # Build the separate instrumented package before selected tests.
            set testingDir [dict get $options -test-build-dir]
            set testFlags "[dict get $options -cxxflags] -DTCLLLAMA_TESTING"
            set command [list make -f Makefile.local "LLAMA_DIR=[dict get $options -llama-src]" \
                "LLAMA_BUILD=[dict get $options -llama-build-dir]" "BUILD_DIR=$testingDir" \
                "CXX=[dict get $options -cxx]" "CXXFLAGS=$testFlags" all]
            if {![::labRun::command testing build [file join $logDir testing-build.log] $command]} {
                set success 0
            } else {
                foreach fixture [list \
                    [list llama $model] \
                    [list qwen $qwenModel]] {
                    lassign $fixture label fixturePath
                    foreach testName {failure_injection.test shared_model.test embeddings_batch.test} {
                        set testPath [file join $repo tests $testName]
                        if {![file isfile $fixturePath]} {
                            ::labRun::record testing $testName skip "model blob unavailable: $fixturePath"
                            set success 0
                        } elseif {![::labRun::campaignSuite $testPath $testingDir $tclsh \
                            $resources $fixturePath $embedding {} 0 $logDir "testing-$label" \
                            {} $suiteTimeout]} {
                            set success 0
                        }
                    }
                }
                if {$staticTestingDir eq {}} {
                    ::labRun::record testing model_resident skip \
                        {reason=resource_missing option=-static-testing-dir}
                } elseif {![file isfile [file join $staticTestingDir pkgIndex.tcl]]} {
                    ::labRun::record testing model_resident fail {reason=artifact_missing expected=pkgIndex.tcl}
                    set success 0
                } elseif {![::labRun::campaignSuite [file join $repo tests model_resident.test] \
                    $staticTestingDir $tclsh $resources $model $embedding {} 1 $logDir \
                    testing-static {TCLLLAMA_TEST_RESIDENT_FAULT 1} $suiteTimeout]} {
                    set success 0
                }
                if {[file isfile [file join $staticTestingDir pkgIndex.tcl]] &&
                    $staticTestingDir ne {} &&
                    ![::labRun::campaignSuite [file join $repo tests generate_plan.test] \
                        $staticTestingDir $tclsh $resources $model $embedding {} 1 \
                        $logDir testing-static {TCLLLAMA_TEST_CHAT_PROFILE static} $suiteTimeout]} {
                    set success 0
                }
                if {![::labRun::specialSuite $repo input_validation.test $testingDir \
                    [dict get $options -tclsh] [dict get $options -input-fixtures] \
                    $logDir testing-special $suiteTimeout 9]} {set success 0}
            }
        }
        sanitizers {
            # Build the ASan profile and run bounded suites when its runtime is available.
            set sanitizerDir [dict get $options -sanitizer-dir]
            if {$sanitizerDir eq {}} {
                set sanitizerDir [file join $repo build lab-asan]
            }
            set compileFlags {-O1 -g -fno-omit-frame-pointer -fsanitize=address -DTCLLLAMA_TESTING}
            set command [list make -f Makefile.local "LLAMA_DIR=[dict get $options -llama-src]" \
                "LLAMA_BUILD=[dict get $options -llama-build-dir]" "BUILD_DIR=$sanitizerDir" \
                "CXX=[dict get $options -cxx] -fsanitize=address" \
                "CXXFLAGS=$compileFlags" all]
            if {![::labRun::command sanitizers build [file join $logDir asan-build.log] $command]} {
                set success 0
            } else {
                set asanRuntime {}
                if {[catch {set asanRuntime [string trim [exec [dict get $options -cxx] -print-file-name=libasan.so.8]]}]} {
                    set asanRuntime {}
                }
                if {$asanRuntime eq {} || ![file isfile $asanRuntime]} {
                    ::labRun::record sanitizers libasan unsupported $asanRuntime
                } else {
                    set preload "$asanRuntime:[expr {[info exists ::env(LD_PRELOAD)] ? $::env(LD_PRELOAD) : {}}]"
                    set extraEnv [list \
                        LD_PRELOAD [string trimright $preload :] \
                        ASAN_OPTIONS detect_leaks=1:halt_on_error=1:alloc_dealloc_mismatch=1:strict_string_checks=1]
                    foreach fixture [list \
                        [list llama $model] \
                        [list qwen $qwenModel]] {
                        lassign $fixture label fixturePath
                        foreach testName {lifecycle.test failure_injection.test shared_model.test sequence_text.test streaming.test grammar.test prompt_batch.test} {
                            set testPath [file join $repo tests $testName]
                            if {[file isfile $fixturePath]} {
                                if {![::labRun::testSuite $testPath $sanitizerDir \
                                    [dict get $options -tclsh] $fixturePath {} {} 1 $logDir "asan-$label" $extraEnv $suiteTimeout]} {
                                    set success 0
                                }
                            }
                        }
                    }
                    if {![::labRun::embeddingSuites $repo $sanitizerDir $tclsh $resources \
                        $encoderModels $logDir asan $extraEnv $suiteTimeout]} {
                        set success 0
                    }
                }
            }
        }
        native {
            # Run native checks plus packaged GGUF and offline registry suites as available.
            foreach target {sampler-history-test logit-bias-test sampling-strategies-test schema-adapter-test} {
                set command [list make -f Makefile.local "LLAMA_DIR=[dict get $options -llama-src]" \
                    "LLAMA_BUILD=[dict get $options -llama-build-dir]" "BUILD_DIR=$packageDir" $target]
                if {![::labRun::command native $target [file join $logDir "$target.log"] $command]} {set success 0}
            }
            set streamTest [file join $logDir stream-buffer-test]
            if {[catch {exec c++ -std=c++11 [file join $repo tests stream_buffer.cpp] -o $streamTest 2>@1} message]} {
                ::labRun::record native stream_buffer fail $message
                set success 0
            } elseif {![::labRun::command native stream_buffer [file join $logDir stream_buffer.log] [list $streamTest]]} {
                set success 0
            }
            set ggufReady [::labRun::command native gguf-fixture \
                [file join $logDir gguf-fixture.log] $ggufCommand]
            if {!$ggufReady} {set success 0}
            if {[file isfile [file join $packageDir tclllama.so]]} {
                if {$ggufReady} {
                    set testPath [file join $repo tests gguf.test]
                    if {![::labRun::testSuite $testPath $packageDir [dict get $options -tclsh] \
                        {} {} {} 0 $logDir native {} $suiteTimeout]} {set success 0}
                } else {
                    ::labRun::record native gguf skip {reason=gguf_fixture_build_failed}
                }
            }
            if {![::labRun::registrySuites [file join $repo tests registry.test] $packageDir \
                $tclsh $logDir native $suiteTimeout]} {
                set success 0
            }
        }
        benchmark {
            # Capture generative and embedding TSV with separate diagnostics.
            if {![file isfile [file join $packageDir tclllama.so]]} {
                ::labRun::record benchmark package unsupported {build directory has no tclllama.so; use scenario build}
                set success 0
            } else {
                foreach fixture [list \
                    [list llama $model] \
                    [list qwen $qwenModel]] {
                    lassign $fixture label fixturePath
                    set logPath [file join $logDir "benchmark-$label-generation.tsv"]
                    if {![file isfile $fixturePath]} {
                        ::labRun::record benchmark $label skip "model blob unavailable: $fixturePath"
                        set success 0
                    } else {
                        set command [list [dict get $options -tclsh] \
                            [file join $repo scripts lab generation_benchmark.tcl] \
                            $packageDir $fixturePath $label [dict get $options -repetitions] \
                            [dict get $options -threads]]
                        if {![::labRun::command benchmark "$label-generation" $logPath $command 1]} {set success 0}
                    }
                }
                foreach fixture [list \
                    [list all-minilm $embedding {}] \
                    [list nomic $decoder {search_document: }]] {
                    lassign $fixture label fixturePath prefix
                    set logPath [file join $logDir "benchmark-$label.tsv"]
                    if {![file isfile $fixturePath]} {
                        ::labRun::record benchmark $label skip "model blob unavailable: $fixturePath"
                        set success 0
                    } else {
                        set command [list [dict get $options -tclsh] \
                            [file join $repo tests embeddings_benchmark.tcl] \
                            $packageDir $fixturePath $label [dict get $options -repetitions] \
                            $prefix [dict get $options -threads]]
                        if {![::labRun::command benchmark $label $logPath $command 1]} {set success 0}
                    }
                }
            }
        }
        default {
            ::labRun::record options $scenario unsupported {unknown scenario; use -help}
            set success 0
        }
    }
    ::labRun::writeResults $resultPath
    set ::labRun::rows {}
}

# --- P5. Exit with aggregate campaign status
if {!$success} {
    exit 1
}
exit 0
