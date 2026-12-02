# ========================================================================
# run_helpers.tcl -- Laboratory campaign helper library
# Project: Tcl-Llama
# Module: Laboratory orchestration support
# Public API: Internal namespace ::labRun only.
# Dependencies: Tcl 8.6. GNU timeout and Bash are needed only by suiteProcess.
# Lifecycle: Sourcing defines helper procedures and initializes the namespace.
# Restrictions: No campaign is started while this file is sourced.
# ========================================================================
package require Tcl 8.6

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
    #        ?extraEnv? ?timeoutSeconds? ?suiteArgs? ?requiredPasses?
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
    #    suiteArgs - Additional positional arguments after the package directory.
    #    requiredPasses - Minimum passing cases for a required suite, zero by default.
    #
    # Returns:
    #    1 for a successful process with one consistent summary and enough passing cases.
    #        Returns 0 for failure, insufficient required coverage or all skipped.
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
    proc testSuite {testPath packageDir tclsh model embedding decoder chat logDir label
                    {extraEnv {}} {timeoutSeconds {}} {suiteArgs {}} {requiredPasses 0}} {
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
            } suite "$tclsh" $testPath $packageDir {*}$suiteArgs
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
        if {$passed < $requiredPasses} {
            record $label $suite fail \
                "reason=insufficient_coverage passed=$passed required=$requiredPasses; $summary"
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
    # ::labRun::specialSuite
    #
    # Description:
    #    Validate a required fixture list and supervise the selected suite exactly once.
    #
    # Syntax:
    #    ::labRun::specialSuite repo suite packageDir tclsh fixtures logDir label timeout passes
    #
    # Arguments:
    #    repo - Repository root.
    #    suite - native_boundary.test or input_validation.test.
    #    packageDir - Existing package directory.
    #    tclsh - Interpreter executable.
    #    fixtures - Ordered paths for this suite.
    #    logDir - Existing log directory.
    #    label - Production or instrumented result label.
    #    timeout - Per-suite deadline in seconds.
    #    passes - Required minimum number of passing cases.
    #
    # Returns:
    #    Boolean indicating that fixture preparation and required coverage passed.
    #
    # Errors:
    #    Missing or malformed fixture configuration is recorded without launching Tcltest.
    #
    # Side effects:
    #    Records a result and writes child logs only when configuration is complete.
    proc specialSuite {repo suite packageDir tclsh fixtures logDir label timeout passes} {
        switch -- $suite {
            native_boundary.test {set count 4}
            input_validation.test {set count 6}
        }
        set target [file rootname $suite]
        if {[catch {llength $fixtures} size] || $size != $count} {
            record $label $target fail "reason=missing_fixtures expected=$count"
            return 0
        }
        set paths {}
        foreach fixture $fixtures {
            if {$fixture eq {}} {
                record $label $target fail {reason=missing_fixtures empty fixture path}
                return 0
            }
            lappend paths [file normalize $fixture]
        }
        set files $paths
        if {$suite eq "input_validation.test"} {
            set templates [lindex $paths 2]
            set files [lreplace $files 2 2]
            foreach length {255 256 257} {
                lappend files [file join $templates template-$length.gguf]
            }
        }
        foreach path $files {
            if {![file isfile $path] || ![file readable $path]} {
                record $label $target fail "reason=missing_fixtures path=$path"
                return 0
            }
        }
        return [testSuite [file join $repo tests $suite] $packageDir $tclsh {} {} {} 0 \
            $logDir $label {} $timeout $paths $passes]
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

