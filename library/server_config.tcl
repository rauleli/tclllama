# ========================================================================
# server_config.tcl
# Project: Tcl-Llama
# Module: Server configuration
# License: See LICENSE.
# Description: Read and validate declarative service settings before startup.
# Public API: None. Sourced by server.tcl.
# Dependencies: Tcl 8.6.
# Files: Reads at most 8193 bytes from an explicitly selected configuration file.
# Configuration: See SERVER.md for settings, ranges and precedence.
# Lifecycle: Owns a configuration channel only while reading it.
# Restrictions: The file is a Tcl list of scalar pairs and is read as data.
# ========================================================================

##########
##########
## Namespace: ::tclllama::server::config
## Description: Defaults, overrides and command-line configuration.
## Public API: None.
## Internal groups: Key validation and startup argument handling.
## State: Fixed settings schema.
## Dependencies: Tcl list, filesystem and channel commands.
## Lifecycle: Loaded with the server package.
## Restrictions: No configuration is evaluated as Tcl code.
namespace eval ::tclllama::server::config {
    variable SETTINGS {
        port            {11434 0 65535}
        peers           {64 1 4096}
        maxRequests     {100 1 10000}
        headerBytes     {8192 256 65536}
        bodyBytes       {0 0 65536}
        blobBytes       {0 0 67108864}
        blobTransferMs  {120000 1 600000}
        blobIdleMs      {5000 1 60000}
        catalogVerifyMs {30000 1 120000}
        headMs          {900 1 60000}
        bodyMs          {900 1 60000}
        idleMs          {5000 1 60000}
        drainMs         {1000 1 10000}
        shutdownMs      {5000 100 10000}
        workers         {0 0 16}
        threadBudget    {0 0 128}
        executionSlots  {16 1 4096}
        queueCount      {16 0 4096}
        queueBytes      {262144 0 16777216}
        cancelMs        {2000 1 60000}
        releaseMs       {2000 1 60000}
        inferenceMs     {60000 1000 600000}
        textContext     {512 512 32768}
        textDefaultTokens {16 1 4096}
        textMaxTokens   {128 1 4096}
        residentMiB     {2048 1 32768}
        gpuMiB          {0 0 1048576}
        residentCount   {1 1 16}
        catalogRoot     {}
        catalogLayout   registry
        models          {}
        executionProfile {}
        adminRoot       {}
        adminLayout     registry
        adminAliases    {}
        writeRoot       {}
        writeLayout     registry
        writeAliases    {}
        pullSources     {}
        pullBytes       {67108864 1 9223372036854775807}
        pullMs          {60000 1000 86400000}
        pullRequestMs   {15000 100 3600000}
        pullIdleMs      {30000 1 300000}
        pullRetries     {1 0 2}
        pushRoot        {}
        pushLayout      registry
        pushAliases     {}
        pushDestinations {}
        pushBytes       {67108864 1 67108864}
        pushTransmitBytes {67108864 1 67108864}
        pushMs          {60000 1000 120000}
        pushRequestMs   {15000 100 60000}
        pushRetries     {1 0 2}
    }
}

##########
# ::tclllama::server::config::values
#
# Description: Validate one layer of declarative settings before composition.
# Syntax: values pairs
# Arguments: pairs - Unique keys and canonical decimal values.
# Returns: Validated overrides.
# Errors: SERVER CONFIG for malformed, duplicate, unknown or out-of-range entries.
# Side effects: None.
proc ::tclllama::server::config::values {pairs} {
    variable SETTINGS
    if {[catch {llength $pairs} length] || $length % 2} {
        return -code error -errorcode {SERVER CONFIG} "expected setting pairs"
    }
    set result {}
    foreach {key value} $pairs {
        if {![dict exists $SETTINGS $key] || [dict exists $result $key]} {
            return -code error -errorcode {SERVER CONFIG} "unknown or duplicate setting"
        }
        switch -- $key {
            adminRoot - writeRoot - pushRoot - catalogRoot {
                set valid [expr {[string length $value] <= 1024 &&
                    [string first \u0000 $value] < 0}]
            }
            adminLayout - writeLayout - pushLayout - catalogLayout {
                set valid [expr {$value in {registry ollama}}]
            }
            pullSources - pushDestinations {
                set valid [expr {[string bytelength $value] <= 6144}]
            }
            adminAliases - writeAliases - pushAliases {
                set valid [expr {![catch {llength $value} count] && $count <= 32 &&
                    $count % 2 == 0 && [string bytelength $value] <= 4096}]
                if {$valid} {
                    set valid [expr {[dict size $value] == $count / 2}]
                }
            }
            models {
                set valid [expr {![catch {llength $value} count] && $count <= 16 &&
                    [string bytelength $value] <= 4096}]
            }
            executionProfile {
                set valid [expr {![catch {dict size $value}] && [string bytelength $value] <= 4096}]
            }
            pullBytes {
                # Only this quota accepts a canonical positive signed 64-bit count.
                set valid [expr {[regexp {^[1-9][0-9]{0,18}$} $value] &&
                    $value <= [lindex [dict get $SETTINGS pullBytes] 2]}]
            }
            default {
                lassign [lrange [dict get $SETTINGS $key] 1 end] minimum maximum
                set valid [expr {[regexp {^(0|[1-9][0-9]{0,7})$} $value] &&
                    $value >= $minimum && $value <= $maximum}]
            }
        }
        if {!$valid} {
            return -code error -errorcode {SERVER CONFIG} "invalid value for $key"
        }
        dict set result $key $value
    }
    return $result
}

##########
# ::tclllama::server::config::effective
#
# Description: Apply defaults and verify model, administrative and retirement settings.
# Syntax: effective overrides
# Arguments: overrides - One list of setting pairs.
# Returns: Complete configuration dict.
# Errors: SERVER CONFIG for invalid settings or an inconsistent timeout.
# Side effects: None.
proc ::tclllama::server::config::effective {overrides} {
    variable SETTINGS
    set defaults {}
    dict for {key spec} $SETTINGS {
        dict set defaults $key [lindex $spec 0]
    }
    set settings [dict merge $defaults [values $overrides]]
    set context [dict get $settings textContext]
    set maximum [dict get $settings textMaxTokens]
    if {$context % 256 || $maximum >= $context || [dict get $settings textDefaultTokens] > $maximum} {
        throw {SERVER CONFIG} "expected aligned textContext and default <= maximum < context"
    }
    if {[llength [dict get $settings models]]} {
        if {![dict get $settings workers] || [dict get $settings catalogRoot] eq {}} {
            throw {SERVER CONFIG} "models require catalogRoot and workers"
        }
    }
    if {[dict get $settings executionProfile] ne {}} {
        package require -exact tclllama::profile 0.1.0
        if {[catch {::tclllama::profile::check [dict get $settings executionProfile]} profile]} {
            throw {SERVER CONFIG} "invalid executionProfile"
        }
        dict set settings executionProfile $profile
    }
    if {[dict get $settings adminRoot] eq {} && [dict get $settings adminAliases] ne {}} {
        throw {SERVER CONFIG} "adminAliases requires adminRoot"
    }
    if {[dict get $settings writeRoot] eq {} && [dict get $settings writeAliases] ne {}} {
        throw {SERVER CONFIG} "writeAliases requires writeRoot"
    }
    if {[llength [dict get $settings models]] || [dict get $settings adminRoot] ne {} ||
            [dict get $settings writeRoot] ne {} || [dict get $settings pushDestinations] ne {}} {
        if {![dict exists $overrides bodyBytes]} {
            dict set settings bodyBytes 8192
        }
        if {![dict get $settings bodyBytes]} {
            if {[llength [dict get $settings models]]} {
                throw {SERVER CONFIG} "models require a positive bodyBytes"
            }
            throw {SERVER CONFIG} "catalog routes require a positive bodyBytes"
        }
    }
    if {![dict exists $overrides pullIdleMs]} {
        dict set settings pullIdleMs [expr {min([dict get $settings pullIdleMs],
            [dict get $settings pullRequestMs])}]
    }
    if {[dict get $settings pullIdleMs] > [dict get $settings pullRequestMs] ||
        [dict get $settings pullRequestMs] > [dict get $settings pullMs]} {
        throw {SERVER CONFIG} "expected pullIdleMs <= pullRequestMs <= pullMs"
    }
    if {[dict get $settings pullSources] ne {} && [dict get $settings writeRoot] eq {}} {
        throw {SERVER CONFIG} "pull requires writeRoot"
    }
    if {([dict get $settings pushAliases] ne {} || [dict get $settings pushDestinations] ne {}) &&
        [dict get $settings pushRoot] eq {}} {
        throw {SERVER CONFIG} "push requires pushRoot"
    }
    if {[dict get $settings pushDestinations] ne {} &&
        [dict get $settings pushRequestMs] > [dict get $settings pushMs]} {
        throw {SERVER CONFIG} "push requires a request deadline within pushMs"
    }
    if {[dict get $settings blobBytes] && [dict get $settings writeRoot] eq {}} {
        throw {SERVER CONFIG} "blobBytes requires writeRoot"
    }
    if {[dict get $settings drainMs] > [dict get $settings shutdownMs]} {
        return -code error -errorcode {SERVER CONFIG} "drainMs exceeds shutdownMs"
    }
    return $settings
}

##########
# ::tclllama::server::config::readFile
#
# Description: Read a bounded UTF-8 configuration file as scalar pairs.
# Syntax: readFile path
# Arguments: path - Local regular file selected by the operator.
# Returns: Validated overrides.
# Errors: SERVER CONFIG for unreadable, oversized or malformed input.
# Side effects: Opens and closes a read-only channel.
proc ::tclllama::server::config::readFile {path} {
    if {[catch {
        set path [file normalize $path]
        if {![file isfile $path]} {
            error "not a regular file"
        }
        set channel [open $path rb]
        try {
            set bytes [read $channel 8193]
        } finally {
            close $channel
        }
    }]} {
        return -code error -errorcode {SERVER CONFIG} "cannot read configuration file"
    }
    if {[string length $bytes] > 8192} {
        return -code error -errorcode {SERVER CONFIG} "configuration file exceeds 8192 bytes"
    }
    set text [encoding convertfrom utf-8 $bytes]
    if {[encoding convertto utf-8 $text] ne $bytes} {
        return -code error -errorcode {SERVER CONFIG} "configuration file must use UTF-8"
    }
    return [values $text]
}

##########
# ::tclllama::server::config::fromCommandLine
#
# Description: Resolve the launcher settings without opening network resources.
# Syntax: fromCommandLine arguments environment
# Arguments: arguments - CLI words; environment - Dict of startup variables.
# Returns: Complete effective settings.
# Errors: SERVER CONFIG for invalid arguments, files or settings.
# Side effects: May read one configuration file.
# Processing flow: P1. Select the file and collect CLI overrides.
#    P2. Merge validated file, environment and CLI values over defaults.
proc ::tclllama::server::config::fromCommandLine {arguments environment} {
    # --- P1. Select the file and collect CLI overrides
    set path {}
    if {[dict exists $environment TCLLLAMA_SERVER_CONFIG]} {
        set path [dict get $environment TCLLLAMA_SERVER_CONFIG]
    }
    set selected 0
    set overrides {}
    while {[llength $arguments]} {
        switch -- [lindex $arguments 0] {
            --config {
                if {$selected || [llength $arguments] < 2 || [lindex $arguments 1] eq {}} {
                    return -code error -errorcode {SERVER CONFIG} "expected one --config path"
                }
                set path [lindex $arguments 1]
                set selected 1
                set arguments [lrange $arguments 2 end]
            }
            --set {
                if {[llength $arguments] < 3} {
                    return -code error -errorcode {SERVER CONFIG} "expected --set key value"
                }
                lappend overrides {*}[lrange $arguments 1 2]
                set arguments [lrange $arguments 3 end]
            }
            default {
                return -code error -errorcode {SERVER CONFIG} "expected --config or --set"
            }
        }
    }

    # --- P2. Merge validated overrides over defaults
    set fileValues {}
    if {$path ne {}} {
        set fileValues [readFile $path]
    }
    set port {}
    if {[dict exists $environment TCLLLAMA_SERVER_PORT]} {
        set port [values [list port [dict get $environment TCLLLAMA_SERVER_PORT]]]
    }
    return [effective [dict merge $fileValues $port [values $overrides]]]
}
