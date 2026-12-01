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
#    timeout does not bound build, inspection or benchmark commands. Skip and unsupported rows
#    affect aggregation according to the scenario.
#
# ========================================================================

##########
##########
## Namespace: ::labRun
## Description: Collect results and adapt Tcltest suites to the campaign.
## Public API: None. Helpers support the script entry point.
## Internal groups: TSV, child commands, model paths and suite supervision.
## State: rows holds buffered four-field records. repoRoot is a path replacement prefix.
##    defaultTimeout is 1200 seconds. config is declared without an initial value and unused
##    here.
## Dependencies: Tcl core. The test adapter requires GNU timeout and Bash.
## Lifecycle: Initialized before the CLI. Rows are cleared by the caller after each scenario.
## Restrictions: Use in the owning interpreter. Hardware validation evaluates only this
##    namespace prefix.
namespace eval ::labRun {
    variable config
    variable rows {}
    variable repoRoot {}
    variable defaultTimeout 1200

    ##########
    # ::labRun::record
    #
    # Description:
    #    Buffer one campaign row.
    #
    # Syntax:
    #    ::labRun::record scenario target status detail
    #
    # Arguments:
    #    scenario - Scenario label.
    #    target - Test or artifact label.
    #    status - Caller status, conventionally pass, fail, skip or unsupported.
    #    detail - Diagnostic text.
    #
    # Returns:
    #    The updated list of rows.
    #
    # Errors:
    #    TCL_ERROR if the existing rows value is not a valid list.
    #
    # Side effects:
    #    Flattens target and detail, replacing configured repository and home substrings, then
    #        appends a record. This does not sanitize separate logs.
    proc record {scenario target status detail} {
        variable rows
        variable repoRoot
        set replacements [list "\t" { } "\r" { } "\n" { }]
        if {$repoRoot ne {}} {
            lappend replacements $repoRoot {$REPO}
        }
        if {[info exists ::env(HOME)] && $::env(HOME) ne {}} {
            lappend replacements $::env(HOME) {~}
        }
        set cleanTarget [string map $replacements $target]
        set cleanDetail [string map $replacements $detail]
        lappend rows [list $scenario $cleanTarget $status $cleanDetail]
    }

    ##########
    # ::labRun::command
    #
    # Description:
    #    Run a command synchronously and record its result.
    #
    # Syntax:
    #    ::labRun::command scenario target logPath argv ?separateStderr?
    #
    # Arguments:
    #    scenario - Campaign label.
    #    target - Result label.
    #    logPath - Output path.
    #    argv - Trusted Tcl exec word list.
    #    separateStderr - Boolean, default 0 merges stderr with stdout.
    #
    # Returns:
    #    1 for successful exec, 0 for a caught failure.
    #
    # Errors:
    #    Exec failures become fail records. Invalid boolean or a failure recording a row can
    #        propagate.
    #
    # Side effects:
    #    Truncates the destination logs, runs the child without a local timeout and buffers a status
    #        row.
    #
    # Dependencies:
    #    Tcl exec and record.
    #
    # Preconditions:
    #    The log directory exists and is writable.
    proc command {scenario target logPath argv {separateStderr 0}} {
        if {$separateStderr} {
            set redirect [list 2> "${logPath}.stderr"]
        } else {
            set redirect [list 2>@1]
        }
        if {[catch {exec {*}$argv > $logPath {*}$redirect} message]} {
            record $scenario $target fail $message
            return 0
        }
        record $scenario $target pass "log=[file tail $logPath]"
        return 1
    }

    ##########
    # ::labRun::blobPath
    #
    # Description:
    #    Construct the digest-derived blob path.
    #
    # Syntax:
    #    ::labRun::blobPath store digest
    #
    # Arguments:
    #    store - Blob directory.
    #    digest - Bare hash text.
    #
    # Returns:
    #    Filesystem path store/sha256-<digest>.
    #
    # Errors:
    #    None expected for valid arguments.
    #
    # Side effects:
    #    None. Performs no lookup, download or digest validation.
    proc blobPath {store digest} {
        return [file join $store "sha256-$digest"]
    }

    ##########
    # ::labRun::validTimeout
    #
    # Description:
    #    Recognize the supported per-suite time limit.
    #
    # Syntax:
    #    ::labRun::validTimeout seconds
    #
    # Arguments:
    #    seconds - Proposed canonical decimal integer in seconds.
    #
    # Returns:
    #    1 when the value has no leading zero or sign and lies in 1..2147483647, otherwise 0.
    #
    # Errors:
    #    None expected for a Tcl value.
    #
    # Side effects:
    #    None.
    proc validTimeout {seconds} {
        return [expr {[regexp {^[1-9][0-9]{0,9}$} $seconds] && $seconds <= 2147483647}]
    }

    ##########
    # ::labRun::suiteProcessDetail
    #
    # Description:
    #    Classify abnormal exec completion using Tcl status and supervisor diagnostics.
    #
    # Syntax:
    #    ::labRun::suiteProcessDetail errorCode monitorPath
    #
    # Arguments:
    #    errorCode - Tcl exec errorcode list.
    #    monitorPath - Separate GNU timeout diagnostics file.
    #
    # Returns:
    #    Space-separated detail starting with reason=timeout, execution_error or process_exit.
    #        Includes exit or signal when present, timeout_signal for TERM/KILL found in the monitor
    #        and monitor basename for nonempty monitor data.
    #
    # Errors:
    #    Read failures become an unreadable-monitor diagnostic. Malformed errorCode lists can raise
    #        TCL_ERROR.
    #
    # Side effects:
    #    Reads and closes an available monitor for CHILDSTATUS or CHILDKILLED.
    #
    # Dependencies:
    #    GNU timeout verbose signal names and a stream reserved for supervisor diagnostics.
    #
    # Processing flow:
    #    P1. Decode Tcl status and read relevant monitor output.
    #    P2. Record the child exit status or signal.
    #    P3. Choose a reason and render the detail.
    proc suiteProcessDetail {errorCode monitorPath} {
        # --- P1. Decode Tcl status and read relevant monitor output
        lassign $errorCode kind pid value
        set detail {}
        set monitor {}
        if {$kind in {CHILDSTATUS CHILDKILLED} && [file isfile $monitorPath]} {
            if {[catch {
                set input [open $monitorPath r]
                try {
                    set monitor [string trim [read $input]]
                } finally {
                    close $input
                }
            }]} {
                set monitor {supervisor log unreadable}
            }
        }
        # --- P2. Record the child exit status or signal
        if {$kind eq "CHILDSTATUS"} {
            lappend detail "exit=$value"
        } elseif {$kind eq "CHILDKILLED"} {
            lappend detail "signal=$value"
        }
        # The suite cannot write to this stream after the Bash wrapper
        # redirects its stderr. Signal names from GNU timeout are unlocalized.
        # --- P3. Choose a reason and render the detail
        set sent [lindex [regexp -all -inline {\m(?:TERM|KILL)\M} $monitor] end]
        if {$sent ne {}} {
            lappend detail "timeout_signal=SIG$sent"
            set reason timeout
        } elseif {$kind ne "CHILDSTATUS" || $monitor ne {}} {
            set reason execution_error
        } else {
            set reason process_exit
        }
        if {$monitor ne {}} {
            lappend detail "monitor=[file tail $monitorPath]"
        }
        return [join [linsert $detail 0 "reason=$reason"] { }]
    }

    ##########
    # ::labRun::testSuite
    #
    # Description:
    #    Supervise a Tcltest child and classify its output.
    #
    # Syntax:
    #    ::labRun::testSuite testPath packageDir tclsh model embedding decoder chat logDir label
    #        ?extraEnv? ?timeoutSeconds?
    #
    # Arguments:
    #    testPath - Test file.
    #    packageDir - Package search directory and suite argument.
    #    tclsh - Interpreter path.
    #    model - Generative model path or empty.
    #    embedding - Embedding model path or empty.
    #    decoder - Decoder model path or empty.
    #    chat - Suite chat environment value.
    #    logDir - Writable log directory.
    #    label - Scenario and log prefix.
    #    extraEnv - Extra environment name/value pairs, default empty.
    #    timeoutSeconds - Canonical seconds, default empty selects defaultTimeout (1200).
    #
    # Returns:
    #    1 for a successful process with one consistent summary and passing cases. Returns 0 for
    #        fail or all skipped.
    #
    # Errors:
    #    Missing tools, invalid limits, launch errors, signals, timeout, unreadable logs or invalid
    #        results are recorded. A failed valid summary takes priority over an ordinary nonzero
    #        child exit. Unexpected Tcl configuration and reporting errors may propagate.
    #
    # Side effects:
    #    Starts a child through Bash and GNU timeout. Writes a combined suite log and a separate
    #        supervisor monitor. Sets model variables explicitly, including empty values, and
    #        applies extra overrides. Buffers a result row.
    #
    # Dependencies:
    #    GNU timeout, Bash, env, validTimeout, suiteProcessDetail and record.
    #
    # Preconditions:
    #    Supply trusted paths and environment values with a writable output directory.
    #
    # Processing flow:
    #    P1. Prepare logs and child environment.
    #    P2. Validate tools and the effective per-suite limit.
    #    P3. Supervise the child and separate supervisor diagnostics.
    #    P4. Read the suite log and validate its summary.
    #    P5. Classify test failures, process exits and passing or skipped cases.
    proc testSuite {testPath packageDir tclsh model embedding decoder chat logDir label {extraEnv {}} {timeoutSeconds {}}} {
        variable defaultTimeout
        # --- P1. Prepare logs and child environment
        set suite [file rootname [file tail $testPath]]
        set logPath [file join $logDir "$label-$suite.log"]
        set monitorPath "${logPath}.monitor"
        set envCommand [list env "TCLLIBPATH=$packageDir"]
        foreach {key value} [list \
            TCLLLAMA_TEST_MODEL $model \
            TCLLLAMA_TEST_EMBEDDING_MODEL $embedding \
            TCLLLAMA_TEST_DECODER_MODEL $decoder \
            TCLLLAMA_TEST_CHAT $chat] {
            # Set blank values explicitly so inherited model paths cannot leak
            # into scenarios that intentionally omit a decoder or embedding.
            lappend envCommand "$key=$value"
        }
        foreach {key value} $extraEnv {
            lappend envCommand "$key=$value"
        }
        # --- P2. Validate tools and the effective per-suite limit
        set bash [auto_execok bash]
        if {[auto_execok timeout] eq {} || $bash eq {}} {
            record $label $suite fail {reason=execution_error GNU timeout or Bash unavailable}
            return 0
        }
        if {$timeoutSeconds eq {}} {
            set timeoutSeconds $defaultTimeout
        }
        if {![validTimeout $timeoutSeconds]} {
            record $label $suite fail {reason=execution_error invalid suite timeout}
            return 0
        }
        # Replace Bash with the test process, so timeout supervises the actual
        # suite and can escalate to KILL if it ignores TERM.
        # --- P3. Supervise the child and separate supervisor diagnostics
        lappend envCommand timeout --verbose --signal=TERM --kill-after=5s ${timeoutSeconds}s \
            {*}$bash -c {
                shopt -s execfail
                exec -- "$@" 2>&1
                status=$?
                printf '%s\n' suite_exec_failed >&2
                exit "$status"
            } suite "$tclsh" $testPath $packageDir
        set exitStatus 0
        set processFailure {}
        if {[catch {exec {*}$envCommand > $logPath 2> $monitorPath} message options]} {
            set errorCode [dict get $options -errorcode]
            set processFailure [suiteProcessDetail $errorCode $monitorPath]
            if {![string match {reason=process_exit *} $processFailure]} {
                record $label $suite fail "$processFailure; log=[file tail $logPath]"
                return 0
            }
            set exitStatus [lindex $errorCode 2]
        }
        # --- P4. Read the suite log and validate its summary
        if {[catch {
            set input [open $logPath r]
            try {
                set output [read $input]
            } finally {
                close $input
            }
        } message]} {
            record $label $suite fail "reason=execution_error exit=$exitStatus; cannot read log: $message"
            return 0
        }
        set pattern \
            {(?n)^([^\r\n]*)Total[ \t]+([0-9]+)[ \t]+Passed[ \t]+([0-9]+)[ \t]+Skipped[ \t]+([0-9]+)[ \t]+Failed[ \t]+([0-9]+)[ \t]*\r?$}
        set matches [regexp -all -inline $pattern $output]
        set validSummary 0
        if {[llength $matches] == 6} {
            lassign $matches summary prefix total passed skipped failed
            set validSummary [expr {$total == $passed + $skipped + $failed}]
        }
        # --- P5. Classify test failures, process exits and passing or skipped cases
        if {$validSummary && $failed > 0} {
            record $label $suite fail \
                "reason=test_failure exit=$exitStatus; $summary; log=[file tail $logPath]"
            return 0
        }
        if {$processFailure ne {}} {
            record $label $suite fail "$processFailure; log=[file tail $logPath]"
            return 0
        }
        if {!$validSummary} {
            record $label $suite fail \
                "reason=invalid_summary exit=0; missing, ambiguous or inconsistent Tcltest summary; log=[file tail $logPath]"
            return 0
        }
        if {$passed == 0} {
            record $label $suite skip "exit=0; $summary; no cases passed; log=[file tail $logPath]"
            return 0
        }
        record $label $suite pass "exit=0; log=[file tail $logPath]; $summary"
        return 1
    }

    ##########
    # ::labRun::writeResults
    #
    # Description:
    #    Append buffered rows to the campaign TSV.
    #
    # Syntax:
    #    ::labRun::writeResults path
    #
    # Arguments:
    #    path - Existing results path or a path that can be created.
    #
    # Returns:
    #    Empty string.
    #
    # Errors:
    #    Open, write and close errors propagate. A close failure may replace an earlier error.
    #
    # Side effects:
    #    Appends rows without a header or buffer reset. Closes the channel in finally.
    proc writeResults {path} {
        variable rows
        set channel [open $path a]
        try {
            foreach row $rows {puts $channel [join $row "\t"]}
        } finally {
            close $channel
        }
    }
}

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
  -decoder-model PATH   decoder embedding model override (default: Qwen blob)
  -help                 show this message

The runner does not download models or infer hardware support from another
feature. Missing models/builds are reported as skip or unsupported.}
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
    decoder_embedding_model [file tail $decoder] \
    threads [dict get $options -threads] \
    suite_timeout_seconds $suiteTimeout \
    repetitions [dict get $options -repetitions] \
    llama_revision 1719dbb0ee7bdaf56de083079d3613bb670160a5] {
    ::labRun::record config $key pass $value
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
            if {[catch {exec [dict get $options -tclsh] $inspectPath \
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
            # Run the model regression and embedding suites.
            if {![file isfile [file join $packageDir tclllama.so]]} {
                ::labRun::record regression package unsupported {build directory has no tclllama.so; use scenario build}
                set success 0
            } else {
                foreach fixture [list [list llama $model] [list qwen $qwenModel]] {
                    lassign $fixture label fixturePath
                    if {![file isfile $fixturePath]} {
                        ::labRun::record regression $label skip "model blob unavailable: $fixturePath"
                        set success 0
                        continue
                    }
                    foreach testPath [lsort [glob -nocomplain [file join $repo tests *.test]]] {
                        if {![::labRun::testSuite $testPath $packageDir \
                            [dict get $options -tclsh] $fixturePath $embedding $fixturePath 1 \
                            $logDir $label {} $suiteTimeout]} {set success 0}
                    }
                }
                foreach fixture [list [list minilm $embedding] [list nomic $decoder]] {
                    lassign $fixture label fixturePath
                    if {![file isfile $fixturePath]} {
                        ::labRun::record regression $label skip "model blob unavailable: $fixturePath"
                        set success 0
                        continue
                    }
                    foreach testName {embeddings.test embeddings_batch.test} {
                        set testPath [file join $repo tests $testName]
                        if {![::labRun::testSuite $testPath $packageDir \
                            [dict get $options -tclsh] {} $fixturePath {} 0 \
                            $logDir $label {} $suiteTimeout]} {set success 0}
                    }
                }
            }
        }
        embeddings {
            # Run only the encoder and decoder embedding suites.
            if {![file isfile [file join $packageDir tclllama.so]]} {
                ::labRun::record embeddings package unsupported {build directory has no tclllama.so; use scenario build}
                set success 0
            } else {
                foreach fixture [list \
                    [list minilm $embedding] \
                    [list nomic $decoder]] {
                    lassign $fixture label fixturePath
                    if {![file isfile $fixturePath]} {
                        ::labRun::record embeddings $label skip "model blob unavailable: [file tail $fixturePath]"
                    } else {
                        foreach testName {embeddings.test embeddings_batch.test} {
                            set testPath [file join $repo tests $testName]
                            if {![::labRun::testSuite $testPath $packageDir \
                                [dict get $options -tclsh] {} $fixturePath {} 0 \
                                $logDir $label {} $suiteTimeout]} {set success 0}
                        }
                    }
                }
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
                        } elseif {![::labRun::testSuite $testPath $testingDir \
                            [dict get $options -tclsh] $fixturePath $embedding $fixturePath 0 \
                            $logDir "testing-$label" {} $suiteTimeout]} {
                            set success 0
                        }
                    }
                }
            }
        }
        sanitizers {
            # Build the ASan profile and run bounded suites when its runtime is available.
            set sanitizerDir [file join $repo build lab-asan]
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
                        foreach testName {lifecycle.test failure_injection.test shared_model.test sequence_text.test streaming.test grammar.test} {
                            set testPath [file join $repo tests $testName]
                            if {[file isfile $fixturePath]} {
                                if {![::labRun::testSuite $testPath $sanitizerDir \
                                    [dict get $options -tclsh] $fixturePath {} {} 1 $logDir "asan-$label" $extraEnv $suiteTimeout]} {
                                    set success 0
                                }
                            }
                        }
                    }
                    foreach fixture [list \
                        [list minilm $embedding] \
                        [list nomic $decoder]] {
                        lassign $fixture label fixturePath
                        foreach testName {embeddings.test embeddings_batch.test} {
                            set testPath [file join $repo tests $testName]
                            if {[file isfile $fixturePath] && ![::labRun::testSuite $testPath $sanitizerDir \
                                [dict get $options -tclsh] {} $fixturePath {} 0 $logDir "asan-$label" $extraEnv $suiteTimeout]} {
                                set success 0
                            }
                        }
                    }
                }
            }
        }
        native {
            # Run native checks plus packaged GGUF and offline registry suites as available.
            foreach target {sampler-history-test logit-bias-test sampling-strategies-test schema-adapter-test gguf-fixture} {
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
            if {[file isfile [file join $packageDir tclllama.so]]} {
                set testPath [file join $repo tests gguf.test]
                if {![::labRun::testSuite $testPath $packageDir [dict get $options -tclsh] {} {} {} 0 $logDir native {} $suiteTimeout]} {set success 0}
            }
            if {![::labRun::testSuite [file join $repo tests registry.test] $packageDir \
                [dict get $options -tclsh] {} {} {} 0 $logDir native {} $suiteTimeout]} {set success 0}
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
