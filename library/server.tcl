# ========================================================================
# server.tcl
# Project: Tcl-Llama
# Module: Loopback service
# License: See LICENSE.
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Own the application, the transitive HTTP listener, and an optional
#    execution supervisor. Preserve independent release accounting.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    start, info, stop, poll, destroy in ::tclllama::server.
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, the Tcl-Llama application, execution, JSON and Linux HTTP socket
#    module. Thread 2.8 and the native producer are used only with workers.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Loads server_config.tcl, server_inference.tcl and server_catalog.tcl, including the pull and push adapters.
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    See SERVER.md for the bounded scalar settings and defaults.
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    package require tclllama::server; set service [::tclllama::server::start]
#    Run the owning event loop and poll until stop is confirmed.
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Start explicitly. Cancel and observe both release domains before
#    destruction. On escalation, the host supervisor must collect the host.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Linux IPv4 loopback, one owning interpreter and trusted callback prefixes.
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    SERVER.md, APPLICATION.md, HTTP_TRANSPORT.md, EXECUTION.md.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllama::server
## Description: Compose the independently owned service resources.
## Public API: start, info, stop, poll, destroy.
## Internal groups: Startup, fixed routes and release supervision.
## State: Per-instance application, optional executor, deadlines and phase.
## Dependencies: Tcl-Llama application, execution and JSON packages.
## Lifecycle: Package load registers commands; start creates an instance.
## Restrictions: Calls run in the creating interpreter.
namespace eval ::tclllama::server {
    namespace export start info stop poll destroy
    variable instances
    variable serial 0
}

source [file join [file dirname [::info script]] server_config.tcl]
source [file join [file dirname [::info script]] server_inference.tcl]
source [file join [file dirname [::info script]] server_catalog.tcl]


# ---------- Startup and responses ----------

##########
# ::tclllama::server::createExecutor
#
# Description: Start specialized native owners without loading a model.
# Syntax: createExecutor count options ?extraOwners?
# Arguments: count - Native owner count. options - X1 limits.
#    extraOwners - Optional dict of additional trusted owner specifications.
# Returns: New executor command, owned by the caller.
# Errors: Package or owner initialization errors.
# Side effects: Starts joinable Thread owners.
proc ::tclllama::server::createExecutor {count options {extraOwners {}}} {
    set version [package provide tclllama::server]
    package require -exact tclllama::execution::thread $version
    set owners $extraOwners
    if {$count} {
        package require -exact tclllama::execution::native $version
        set spec [::tclllama::execution::native::ownerSpec {inference}]
        for {set index 1} {$index <= $count} {incr index} {
            dict set owners worker$index $spec
        }
    }
    return [::tclllama::execution::thread::create $owners $options]
}

##########
# ::tclllama::server::start
#
# Description: Validate settings, register fixed routes and open a service instance.
# Syntax: start ?settings? ?factoryCmd?
# Arguments: settings - Declarative overrides; factoryCmd - Trusted factory for
#    workers without a model allowlist. With catalog HTTP routes, the factory also
#    receives their trusted worker specifications.
# Returns: Fresh service identity. Use info to discover the actual port.
# Errors: Configuration, unavailable H3 module, bind or factory failure.
# Side effects: Owns the application, listener and any requested executor.
# Processing flow: P1. Validate settings, resolve cold recipes and prepare HTTP. P2. Bind, then
#    provision X1; roll back the application on error. P3. Publish ownership.
proc ::tclllama::server::start {{settings {}} {factoryCmd ::tclllama::server::createExecutor}} {
    variable instances
    variable serial

    # --- P1. Prepare the application with bounded HTTP ingress
    set config [config::effective $settings]
    set service server[incr serial]
    if {![llength [::info commands ::tclllama::http::abortSocket]]} {
        return -code error -errorcode {SERVER H3 UNAVAILABLE} "H3 socket module is required"
    }
    set http [dict filter $config key port peers maxRequests headMs bodyMs idleMs drainMs]
    dict set http header [dict get $config headerBytes]
    dict set http body [dict get $config bodyBytes]
    set serving [expr {[llength [dict get $config models]] > 0}]
    set adminStore [administration::configure $config admin]
    set writeStore [administration::configure $config write]
    set pullSources [pull::configure [dict get $config pullSources]]
    set pushStore {}
    if {[dict get $config pushDestinations] ne {}} {
        set pushStore [administration::configure $config push]
    }
    set pushDestinations [pull::configure [dict get $config pushDestinations] push]
    set catalogOwners [expr {($adminStore ne {}) + ($writeStore ne {} || $pushStore ne {})}]
    set appLimits {}
    set slots [dict get $config executionSlots]
    if {$serving || $catalogOwners} {
        package require -exact tclllama::execution::thread 0.1.0
    }
    if {$catalogOwners} {
        set appLimits [dict remove $administration::RESPONSE_LIMITS depth]
        set bytes [dict get $appLimits responseBytes]
        dict set http responseBody $bytes
        dict set http output [expr {$bytes + 2048}]
        set slots [expr {min(4096, $slots + $catalogOwners - !$serving)}]
    }
    set routing {}
    if {$serving} {
        set routing [inference::configure $config]
        dict set http responseMs [dict get $config inferenceMs]
        dict set http streamMs [dict get $config inferenceMs]
        set textResult [::tclllama::execution::native::resultLimit [dict get $config textMaxTokens]]
        # Bound fixed JSON escaping separately from X1 delta credit and queue capacity.
        set response [expr {6 * $textResult + 2048}]
        dict set http responseBody $response
        dict set http output [expr {$response + 2048}]
        set appLimits [dict create recordBytes $response responseBytes $response values 1552]
        if {[dict get $routing visual]} {
            dict set appLimits requestBytes [expr {max(8192, [dict get $config bodyBytes])}]
        }
    }
    if {$writeStore ne {}} {
        dict set http blobIngress [administration::uploadProfile $service $config]
    }
    set app [::tclllama::application::create [dict create http $http limits $appLimits \
        executionSlots $slots]]

    # --- P2. Bind the listener before allocating worker resources
    set executor {}
    try {
        foreach method {GET HEAD} {
            ::tclllama::application::route $app $method / [list [namespace current]::health $service]
            ::tclllama::application::route $app $method /api/version [namespace current]::version
            ::tclllama::application::route $app $method /api/ps \
                [list [namespace current]::inference::ps $service]
        }
        ::tclllama::application::route $app GET /api/status [list [namespace current]::status $service]
        if {$serving} {
            foreach operation {generate chat embed} {
                inference::route $app $service $operation
            }
        }
        set extraOwners {}
        if {$adminStore ne {}} {
            administration::routes $app $service
            dict set extraOwners administration [administration::owner administration]
        }
        if {$writeStore ne {}} {
            administration::writeRoutes $app $service $config
            if {[dict size $pullSources]} {
                pull::route $app $service $config
            }
        }
        if {$pushStore ne {}} {
            push::route $app $service $config
        }
        if {$writeStore ne {} || $pushStore ne {}} {
            dict set extraOwners mutation [administration::owner mutation]
        }
        ::tclllama::application::start $app
        set workers [dict get $config workers]
        if {$workers || $catalogOwners} {
            set limits [dict filter $config key queueCount queueBytes]
            dict set limits cancelMilliseconds [dict get $config cancelMs]
            dict set limits releaseMilliseconds [dict get $config releaseMs]
            if {$catalogOwners} {
                dict set limits requestBytes 32768
                dict set limits resultBytes 32768
            }
            if {$serving} {
                dict set limits requestBytes [expr {[dict get $routing visual] ? 98304 : 32768}]
                dict set limits resultBytes [expr {max($textResult, $catalogOwners ? 32768 : 16384)}]
                dict set limits resourcePolicy [dict get $routing policy]
                set owners [dict merge [dict get $routing owners] $extraOwners]
                set executor [::tclllama::execution::thread::create $owners $limits]
            } elseif {$catalogOwners} {
                set executor [{*}$factoryCmd $workers $limits $extraOwners]
            } else {
                set executor [{*}$factoryCmd $workers $limits]
            }
        }
    } on error {message options} {
        ::tclllama::application::stop $app
        ::tclllama::application::destroy $app
        return -options $options $message
    }

    # --- P3. Record the instance after successful startup
    set models {}
    if {$serving} {
        set models [dict get $routing models]
    }
    set instances($service) [dict create app $app executor $executor settings $config \
        models $models adminStore $adminStore writeStore $writeStore \
        pullSources $pullSources pushStore $pushStore pushDestinations $pushDestinations \
        jobId 0 state running reason {} deadline 0]
    return $service
}

##########
# ::tclllama::server::health
#
# Description: Return the current readiness as a fixed representation.
# Syntax: health service request
# Arguments: service - Instance identity; request - Application request.
# Returns: Binary 200 or 503 response descriptor.
# Errors: Unknown instance.
# Side effects: None.
# Execution cycle: Called synchronously for a GET or HEAD by the application.
proc ::tclllama::server::health {service request} {
    set state [dict get [info $service] state]
    if {$state eq "running"} {
        return [list binary 200 {Tcl-Llama is running}]
    }
    return [list binary 503 {Tcl-Llama is unavailable}]
}

##########
# ::tclllama::server::version
#
# Description: Report the service package version as typed JSON.
# Syntax: version request
# Arguments: request - Application request.
# Returns: JSON 200 response descriptor.
# Errors: None expected.
# Side effects: None.
# Execution cycle: Called synchronously for a GET or HEAD by the application.
proc ::tclllama::server::version {request} {
    return [list json 200 [list object [dict create         version [list string [package provide tclllama::server]]]]]
}

##########
# ::tclllama::server::status
#
# Description: Expose a bounded, aggregate JSON view of service resources.
# Syntax: status service request
# Arguments: service - Instance identity; request - Application request.
# Returns: JSON 200 or 503 response descriptor.
# Errors: Unknown instance.
# Side effects: None.
# Execution cycle: Called synchronously for a GET by the application.
proc ::tclllama::server::status {service request} {
    set snapshot [info $service]
    set representation {}
    foreach key {state reason address executionState} {
        dict set representation $key [list string [dict get $snapshot $key]]
    }
    foreach key {port occupied accepted requests completed streams correlations owners jobs queued} {
        dict set representation $key [list number [dict get $snapshot $key]]
    }
    set phases {}
    foreach phase {decode validate handle project encode} {
        if {![dict exists $snapshot applicationMetrics $phase]} {
            continue
        }
        set counters {}
        dict for {name value} [dict get $snapshot applicationMetrics $phase] {
            dict set counters $name [list number $value]
        }
        dict set phases $phase [list object $counters]
    }
    dict set representation application_timings [list object $phases]
    set code [expr {[dict get $snapshot state] eq "running" ? 200 : 503}]
    return [list json $code [list object $representation]]
}


# ---------- Resource observation and stop ----------

##########
# ::tclllama::server::info
#
# Description: Read service state and aggregate the separate ownership domains.
# Syntax: info service
# Arguments: service - Live instance identity.
# Returns: State, reason, address, port, resource counters and application metrics.
# Errors: Unknown instance or an unavailable resource snapshot.
# Side effects: None.
# Processing flow: P1. Inspect transport state and unconfirmed closes.
#    P2. Inspect the optional executor and its escalation state.
proc ::tclllama::server::info {service} {
    variable instances
    set instance $instances($service)

    # --- P1. Inspect transport and application ownership
    set app [::tclllama::application::info [dict get $instance app]]
    set transport [dict get $app transport]
    set snapshot [dict filter $transport key address port occupied accepted requests completed]
    dict set snapshot streams [dict get $app active]
    dict set snapshot applicationMetrics [dict get $app metrics]
    dict set snapshot correlations [dict size [dict get $app executions]]
    dict set snapshot state [dict get $instance state]
    dict set snapshot reason [dict get $instance reason]
    dict for {connection peer} [dict get $transport connections] {
        if {[dict get $peer phase] eq "unconfirmed"} {
            dict set snapshot state escalated
            dict set snapshot reason httpUnconfirmed
            break
        }
    }

    # --- P2. Inspect execution ownership independently of HTTP
    set executor [dict get $instance executor]
    set execution {state disabled jobs 0 queueCount 0 owners {}}
    if {$executor ne {}} {
        set execution [$executor info]
        if {[dict get $execution state] eq "escalated" && [dict get $snapshot reason] eq {}} {
            dict set snapshot state escalated
            dict set snapshot reason [dict get $execution escalation reason]
        }
    }
    return [dict merge $snapshot [dict create executionState [dict get $execution state]         jobs [dict get $execution jobs] queued [dict get $execution queueCount]         owners [dict size [dict get $execution owners]]]]
}

##########
# ::tclllama::server::stop
#
# Description: Stop listener admission and request X1 cancellation once.
# Syntax: stop service
# Arguments: service - Live instance identity.
# Returns: Current lifecycle phase.
# Errors: Unknown instance or resource control error.
# Side effects: Retires HTTP deliveries, cancels execution and sets the stop deadline.
proc ::tclllama::server::stop {service} {
    variable instances
    set state [dict get $instances($service) state]
    if {$state ne "running"} {
        return $state
    }
    set executor [dict get $instances($service) executor]
    set window [dict get $instances($service) settings shutdownMs]
    set deadline [expr {[::tclllama::execution::now] + $window}]
    dict set instances($service) state stopping
    dict set instances($service) deadline $deadline
    ::tclllama::application::stop [dict get $instances($service) app]
    if {$executor ne {}} {
        $executor close cancel $deadline
    }
    return stopping
}

##########
# ::tclllama::server::poll
#
# Description: Advance stop and report any resource that requires host collection.
# Syntax: poll service
# Arguments: service - Live instance identity.
# Returns: A current service snapshot.
# Errors: Unknown instance or resource control error.
# Side effects: Can stop admission and latch a failed release.
# Processing flow: P1. Check independent release observations and the deadline.
#    P2. Commit escalation or confirmed stop.
# Execution cycle: The host calls from event turns until stopped or escalated.
proc ::tclllama::server::poll {service} {
    variable instances

    # --- P1. Check independent receipts and the shutdown deadline
    set snapshot [info $service]
    set state [dict get $snapshot state]
    if {$state eq "stopping"} {
        if {[dict get $snapshot occupied] == 0 && [dict get $snapshot correlations] == 0
            && [dict get $snapshot streams] == 0
            && [dict get $snapshot executionState] in {closed disabled}} {
            set state stopped
        } elseif {[::tclllama::execution::now] >= [dict get $instances($service) deadline]} {
            set state escalated
            dict set snapshot reason shutdownTimeout
        }
    }

    # --- P2. Commit the observed lifecycle outcome
    if {$state eq "escalated"} {
        stop $service
        dict set instances($service) reason [dict get $snapshot reason]
    }
    dict set instances($service) state $state
    return [dict replace $snapshot state $state]
}

##########
# ::tclllama::server::destroy
#
# Description: Destroy a service after confirmed stop.
# Syntax: destroy service
# Arguments: service - Stopped instance identity.
# Returns: Empty string.
# Errors: Unknown instance or stop is still unconfirmed.
# Side effects: Forgets application and listener state and destroys the closed executor.
proc ::tclllama::server::destroy {service} {
    variable instances
    if {[dict get $instances($service) state] ne "stopped"} {
        return -code error -errorcode {SERVER ACTIVE} "service stop is unconfirmed"
    }
    set executor [dict get $instances($service) executor]
    if {$executor ne {}} {
        $executor destroy
        dict set instances($service) executor {}
    }
    ::tclllama::application::destroy [dict get $instances($service) app]
    unset instances($service)
    return {}
}
