# ========================================================================
# hardware_helpers.tcl -- Evidence classification and build verification
# Project: Tcl-Llama
# Module: Laboratory validation support
# Public API: Internal namespace ::hardwareValidation only.
# Dependencies: Tcl 8.6. External tools are invoked only by explicit helper calls.
# Lifecycle: Sourcing defines validators and classifiers. It does not run the CLI.
# Restrictions: Fixtures may provide synthetic hardware and build evidence.
# ========================================================================
package require Tcl 8.6

##########
##########
## Namespace: ::hardwareValidation
## Description: Classify evidence and verify the provenance of the supplied static engine.
## Public API: None. Helpers support the script entry point.
## Internal groups: Report I/O, compiler and archive checks, XCR0, CPU profile eligibility and
##    PCI/backend evidence.
## State: No persistent namespace variables. Archive extraction temporarily changes the process
##    working directory.
## Dependencies: Tcl core, Tcllib json, GNU ar, mktemp and sha256sum for engine validation.
## Lifecycle: Definitions precede the CLI boundary and can be evaluated without starting a
##    campaign.
## Restrictions: Inputs are local trusted sources, artifacts and reports. Eligibility and
##    discovery are distinct from executing a workload.
namespace eval ::hardwareValidation {
    ##########
    # ::hardwareValidation::row
    #
    # Description:
    #    Write one report row and flush it.
    #
    # Syntax:
    #    ::hardwareValidation::row channel ?field ...?
    #
    # Arguments:
    #    channel - Writable report channel.
    #    args - Field values in column order.
    #
    # Returns:
    #    Empty string.
    #
    # Errors:
    #    Channel write or flush failures propagate.
    #
    # Side effects:
    #    Replaces tabs and line breaks in all fields, writes one row and flushes.
    proc row {channel args} {
        set fields {}
        foreach value $args {
            lappend fields [string map [list "\t" { } "\n" { } "\r" { }] $value]
        }
        puts $channel [join $fields "\t"]
        flush $channel
    }

    ##########
    # ::hardwareValidation::readFile
    #
    # Description:
    #    Read a complete file as text.
    #
    # Syntax:
    #    ::hardwareValidation::readFile path
    #
    # Arguments:
    #    path - Readable input file.
    #
    # Returns:
    #    File contents, including an empty string for an empty file.
    #
    # Errors:
    #    Open, read and close failures propagate. A close error can replace a read error.
    #
    # Side effects:
    #    Opens input read-only and closes it in finally.
    proc readFile {path} {
        set channel [open $path r]
        try {
            return [read $channel]
        } finally {
            close $channel
        }
    }

    ##########
    # ::hardwareValidation::compilerWords
    #
    # Description:
    #    Normalize unquoted compiler words for command comparison.
    #
    # Syntax:
    #    ::hardwareValidation::compilerWords command
    #
    # Arguments:
    #    command - Whitespace-separated compiler invocation without quotes or backslashes.
    #
    # Returns:
    #    List excluding -MD and the -MT/-MF words with their immediately following words.
    #
    # Errors:
    #    TCL_ERROR when the string contains an apostrophe, double quote or backslash.
    #
    # Side effects:
    #    None. Never evaluates the command.
    proc compilerWords {command} {
        if {[regexp {["'\\]} $command]} {
            error {unsupported quoting in compiler invocation}
        }
        set result {}
        set words [regexp -all -inline {\S+} $command]
        for {set i 0} {$i < [llength $words]} {incr i} {
            set word [lindex $words $i]
            if {$word in {-MT -MF}} {incr i; continue}
            if {$word eq "-MD"} {
                continue
            }
            lappend result $word
        }
        return $result
    }

    ##########
    # ::hardwareValidation::requireArchiveCoverage
    #
    # Description:
    #    Require a match for each object assigned to an archive.
    #
    # Syntax:
    #    ::hardwareValidation::requireArchiveCoverage objects matched target archive
    #
    # Arguments:
    #    objects - Dictionary keyed by compiled output path.
    #    matched - Dictionary keyed by uniquely matched object.
    #    target - Prefix for this archive’s target outputs.
    #    archive - Label for diagnostics.
    #
    # Returns:
    #    Empty string when every object with the target prefix has a match.
    #
    # Errors:
    #    TCL_ERROR for missing coverage or malformed input dictionaries.
    #
    # Side effects:
    #    None.
    proc requireArchiveCoverage {objects matched target archive} {
        dict for {object unused} $objects {
            if {[string first $target $object] == 0 && ![dict exists $matched $object]} {
                error "compiled object missing from archive $archive: $object"
            }
        }
    }

    ##########
    # ::hardwareValidation::verifyEngine
    #
    # Description:
    #    Match compile records and static archive members to provided build evidence.
    #
    # Syntax:
    #    ::hardwareValidation::verifyEngine engine profile buildLog ?source?
    #
    # Arguments:
    #    engine - Normalized CMake build directory.
    #    profile - cpu-baseline, cpu-avx2 or cpu-avx512.
    #    buildLog - Verbose build log for that exact build.
    #    source - Optional canonical checkout restricting compiler inputs to source and build.
    #
    # Returns:
    #    Text with the count of matched compile records and archive members.
    #
    # Errors:
    #    TCL_ERROR for missing or malformed inputs, mismatched commands, flags or hashes, ambiguous
    #        members or incomplete coverage. Tool, filesystem and cleanup errors can propagate.
    #
    # Side effects:
    #    Reads the database and log. Invokes GNU ar and sha256sum, temporarily enters a new
    #        directory for each archive extraction and restores the working directory and removes
    #        scratch data in finally.
    #
    # Dependencies:
    #    Tcllib json, GNU ar with xN, sha256sum, mktemp, compilerWords and requireArchiveCoverage.
    #    GNU realpath is required when validating a source checkout.
    #
    # Preconditions:
    #    Supply canonical engine and optional source paths, same-build archives and objects,
    #        an unquoted compile log and an engine directory
    #        that will remain stable. Calls change the working directory and must be serialized.
    #
    # Processing flow:
    #    P1. Load the compilation database and verbose build log.
    #    P2. Validate input, output, ISA flags and exactly one matching command per object.
    #    P3. Check each archive invocation and match members uniquely by hash.
    #    P4. Report command and archive-member counts.
    proc verifyEngine {engine profile buildLog {source {}}} {
        # --- P1. Load the compilation database and verbose build log
        package require json
        set database [::json::json2dict [readFile [file join $engine compile_commands.json]]]
        set log [readFile $buildLog]
        set objects {}
        # --- P2. Validate input, output, ISA flags and exactly one matching command per object
        foreach item $database {
            if {![dict exists $item output]} {
                error {compilation database lacks output}
            }
            set object [dict get $item output]
            set expected [compilerWords [dict get $item command]]
            set directory [dict get $item directory]
            set outputIndex [lsearch -exact $expected -o]
            set sourceIndex [lsearch -exact $expected -c]
            if {$outputIndex < 0 || $sourceIndex < 0 || $outputIndex + 1 >= [llength $expected] || $sourceIndex + 1 >= [llength $expected]} {
                error "compiler input or output is missing: $object"
            }
            set declaredOutput [file normalize [file join $engine $object]]
            set commandOutput \
                [file normalize [file join $directory [lindex $expected [expr {$outputIndex + 1}]]]]
            set commandSource \
                [file normalize [file join $directory [lindex $expected [expr {$sourceIndex + 1}]]]]
            if {$declaredOutput ne $commandOutput || $commandSource ne [file normalize [dict get $item file]] || [string first "$engine/" $declaredOutput] != 0} {
                error "compiler input/output does not match database: $object"
            }
            if {$source ne {}} {
                set physicalInput [exec realpath -e -- $commandSource]
                if {![file isfile $physicalInput] ||
                    ([string first "$source/" $physicalInput] != 0 &&
                     [string first "$engine/" $physicalInput] != 0)} {
                    error "compiler input is outside the verified source and build: $object"
                }
            }
            if {[lsearch -exact $expected -march=x86-64] < 0 || [lsearch -exact $expected -mtune=generic] < 0 || [lsearch -exact $expected -fPIC] < 0} {
                error "missing baseline flags: $object"
            }
            foreach word $expected {
                if {[string match -m* $word]} {
                    set allowed {-march=x86-64 -mtune=generic}
                    if {$profile in {cpu-avx2 cpu-avx512} && [string match *ggml-cpu.dir/* $object]} {
                        lappend allowed -mavx -mavx2 -mfma -mf16c -mbmi2
                        if {$profile eq "cpu-avx512"} {
                            lappend allowed -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw
                        }
                    }
                    if {$word ni $allowed} {
                        error "disallowed ISA flag $word in $object"
                    }
                }
            }
            if {$profile in {cpu-avx2 cpu-avx512} && [string match *ggml-cpu.dir/* $object]} {
                set requiredFlags {-mavx -mavx2 -mfma -mf16c -mbmi2}
                if {$profile eq "cpu-avx512"} {
                    lappend requiredFlags -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw
                }
                foreach flag $requiredFlags {
                    if {[lsearch -exact $expected $flag] < 0} {
                        error "missing $flag in $object"
                    }
                }
            }
            set prefix "cd $directory && "
            set match 0
            foreach line [split $log "\n"] {
                if {![string match "${prefix}*" $line]} {
                    continue
                }
                if {[catch {compilerWords [string range $line [string length $prefix] end]} actual]} {
                    continue
                }
                if {$actual eq $expected} {
                    incr match
                }
            }
            if {$match != 1} \
                {error "expected one matching executed compiler invocation for $object; found $match"}
            if {[dict exists $objects $object]} {
                error "duplicate compilation database output: $object"
            }
            dict set objects $object 1
        }
        set total 0
        # --- P3. Check each archive invocation and match members uniquely by hash
        foreach {archive target} {
            src/libllama.a src/CMakeFiles/llama.dir/
            ggml/src/libggml.a ggml/src/CMakeFiles/ggml.dir/
            ggml/src/libggml-cpu.a ggml/src/CMakeFiles/ggml-cpu.dir/
            ggml/src/libggml-base.a ggml/src/CMakeFiles/ggml-base.dir/
        } {
            set path [file join $engine $archive]
            set targetName [file tail [string trimright $target /]]
            set linkScript \
                [file join $engine [file dirname $archive] CMakeFiles $targetName link.txt]
            set archiveCommand [lindex [split [readFile $linkScript] "\n"] 0]
            if {$archiveCommand eq {} || [string first $archiveCommand $log] < 0} {
                error "archiver invocation not found in verbose log: $archive"
            }
            set members [split [string trim [exec ar t $path]] "\n"]
            if {![llength $members] || [lindex $members 0] eq {}} {
                error "empty archive: $archive"
            }
            set occurrences {}
            set matchedObjects {}
            foreach member $members {
                dict incr occurrences $member
                set instance [dict get $occurrences $member]
                set matches {}
                dict for {object unused} $objects {
                    if {[string first $target $object] == 0 && [file tail $object] eq $member} {lappend matches $object}
                }
                # GNU ar permits repeated member names; extract the exact Nth
                # instance, then match it to one unused object by content.
                set tempPath [string trim [exec mktemp -d]]
                set oldDir [pwd]
                try {
                    cd $tempPath
                    exec ar xN $instance $path $member
                    set actual [lindex [exec sha256sum -- [file join $tempPath $member]] 0]
                } finally {
                    cd $oldDir
                    file delete -force $tempPath
                }
                set exact {}
                foreach object $matches {
                    if {[dict exists $matchedObjects $object]} {
                        continue
                    }
                    set expected [lindex [exec sha256sum -- [file join $engine $object]] 0]
                    if {$actual eq $expected} {
                        lappend exact $object
                    }
                }
                if {[llength $exact] != 1} {
                    error "archive member has no unique unused matching object: $archive:$member instance $instance"
                }
                dict set matchedObjects [lindex $exact 0] 1
                incr total
            }
            requireArchiveCoverage $objects $matchedObjects $target $archive
        }
        # --- P4. Report command and archive-member counts
        return "[llength $database] executed compile commands and $total archive members verified"
    }

    ##########
    # ::hardwareValidation::xcr0Decision
    #
    # Description:
    #    Classify OS extended state from the helper record.
    #
    # Syntax:
    #    ::hardwareValidation::xcr0Decision probe ?requiredMask?
    #
    # Arguments:
    #    probe - Helper line with xsave and osxsave bits and a hex XCR0 value or unknown.
    #    requiredMask - Required register bits. Default 0xe6 for XMM, YMM and AVX-512 state. CPU AVX
    #        checks use 0x6.
    #
    # Returns:
    #    unknown for missing/malformed evidence, unsupported for disabled features or missing
    #        required bits, verified when all masked bits are set.
    #
    # Errors:
    #    TCL_ERROR if requiredMask is not usable as an integer when tested.
    #
    # Side effects:
    #    None. Does not execute an instruction.
    proc xcr0Decision {probe {requiredMask 0xe6}} {
        if {![regexp {^xsave=(0|1) osxsave=(0|1) xcr0=(unknown|0x[0-9a-fA-F]+)$} [string trim $probe] -> xsave osxsave xcr0]} {
            return unknown
        }
        if {!$xsave || !$osxsave} {
            return unsupported
        }
        if {$xcr0 eq "unknown"} {
            return unknown
        }
        if {($xcr0 & $requiredMask) != $requiredMask} {
            return unsupported
        }
        return verified
    }

    ##########
    # ::hardwareValidation::avx512Decision
    #
    # Description:
    #    Classify eligibility for the pinned AVX-512 profile.
    #
    # Syntax:
    #    ::hardwareValidation::avx512Decision cpuInfo osState
    #
    # Arguments:
    #    cpuInfo - /proc/cpuinfo text.
    #    osState - Result of xcr0Decision using the AVX-512 mask.
    #
    # Returns:
    #    List of status and detail. Each available flags row must advertise F, CD, VL, DQ and BW;
    #        the row count is checked against processor entries when present. Passing also requires
    #        verified OS state.
    #
    # Errors:
    #    None expected for text inputs. Missing evidence yields not_run; negative evidence yields
    #        unsupported.
    #
    # Side effects:
    #    None.
    proc avx512Decision {cpuInfo osState} {
        set required {avx512f avx512cd avx512vl avx512dq avx512bw}
        set cpus 0
        foreach line [split $cpuInfo "\n"] {
            if {![regexp {^flags\s*:\s*(.*)$} $line -> flags]} {
                continue
            }
            incr cpus
            foreach flag $required {
                if {[lsearch -exact [split $flags] $flag] < 0} {
                    return [list unsupported "visible CPU lacks $flag"]
                }
            }
        }
        if {!$cpus} {
            return [list not_run {CPU flags unavailable}]
        }
        set processors [regexp -all -line {^processor[ \t]*:} $cpuInfo]
        if {$processors > 0 && $processors != $cpus} {
            return [list not_run {CPU flags missing for one or more visible processors}]
        }
        if {$osState eq "unsupported"} {
            return [list unsupported {OS does not enable required extended register state}]
        }
        if {$osState ne "verified"} {
            return [list not_run {OS extended register state not independently verified}]
        }
        return [list pass {required CPU flags and OS state verified}]
    }

    ##########
    # ::hardwareValidation::gpuInventory
    #
    # Description:
    #    Find visible PCI display controllers and their reported identities.
    #
    # Syntax:
    #    ::hardwareValidation::gpuInventory root
    #
    # Arguments:
    #    root - PCI sysfs devices directory or equivalent fixture.
    #
    # Returns:
    #    List of status and detail. pass lists class, vendor and driver for observed display
    #        controllers. not_run describes missing or inconclusive inventory.
    #
    # Errors:
    #    Unreadable individual class/vendor/driver fields are skipped or use defaults. Uncaught
    #        filesystem errors can propagate.
    #
    # Side effects:
    #    Reads local sysfs entries and driver symlinks. Does not initialize a backend.
    proc gpuInventory {root} {
        if {![file isdirectory $root] || ![file readable $root]} {
            return [list not_run {PCI inventory unavailable}]
        }
        set found {}
        foreach device [glob -nocomplain -directory $root *] {
            if {[catch {set class [string trim [readFile [file join $device class]]]}]} {
                continue
            }
            if {![string match 0x03* $class]} {
                continue
            }
            set vendor unknown
            catch {set vendor [string trim [readFile [file join $device vendor]]]}
            set driver unbound
            if {[file exists [file join $device driver]]} {
                catch {set driver [file tail [file readlink [file join $device driver]]]}
            }
            lappend found "[file tail $device]:class=$class,vendor=$vendor,driver=$driver"
        }
        if {![llength $found]} \
            {return [list not_run {no PCI display controller observed; other devices may be hidden}]}
        return [list pass [join $found {; }]]
    }

    ##########
    # ::hardwareValidation::gpuOffloadDecision
    #
    # Description:
    #    Classify the available backend, inference and requested layer evidence.
    #
    # Syntax:
    #    ::hardwareValidation::gpuOffloadDecision gpuRegistered inferenceSucceeded nativeLog
    #
    # Arguments:
    #    gpuRegistered - Tcl boolean for a registered GPU.
    #    inferenceSucceeded - Tcl boolean for successful inference.
    #    nativeLog - Captured log text.
    #
    # Returns:
    #    List with status not_run and detail explaining why execution remains unverified.
    #
    # Errors:
    #    TCL_ERROR for invalid boolean inputs when evaluated.
    #
    # Side effects:
    #    None. Evaluated by the decision tests; the CLI writes its own certification row.
    proc gpuOffloadDecision {gpuRegistered inferenceSucceeded nativeLog} {
        if {!$gpuRegistered || !$inferenceSucceeded} {
            return [list not_run {GPU backend or successful inference not established}]
        }
        if {![regexp {offloaded ([0-9]+)/([0-9]+) layers to GPU} $nativeLog -> offloaded total] || $offloaded < 1 || $total < $offloaded} {
            return [list not_run {positive native GPU layer offload evidence missing}]
        }
        return [list not_run "native log reports $offloaded/$total requested layers; GPU execution is not independently proven"]
    }
}

