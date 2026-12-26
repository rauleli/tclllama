# ========================================================================
# application.tcl -- Route requests and deliver typed responses over HTTP
# Project: Tcl-Llama
# Module: HTTP application adapter
# Version: The package version in configure.ac.
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Dispatch exact routes, decode selected JSON bodies, and deliver fixed
#    responses or one serialized NDJSON record at a time through HTTP.
#    An execution descriptor couples X1 consumption to local HTTP drain.
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::tclllama::application::create, route, start, info, stop, destroy and reject.
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, tclllama::http and tclllama::json. Execution descriptors use a
#    caller-owned X1 supervisor in the same interpreter.
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    Loads application_schema.tcl beside this file.
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Per-instance HTTP options, methods, execution slots and application limits.
#    Route limits can only tighten the application limits.
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    package require tclllama::application 0.1.0
#    Create an instance, register trusted handlers, start and service events.
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Each instance starts at most one listener. Request completion or failure
#    revokes producer state. Destroy requires stop and confirmed HTTP and X1 releases.
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Same interpreter and event loop. Callbacks must return without entering
#    a nested event loop. Codec and route validation run synchronously.
# ------------------------------------------------------------------------
# Changelog:
# ------------------------------------------------------------------------
#    See CHANGELOG.md.
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    APPLICATION.md, HTTP_TRANSPORT.md, EXECUTION.md and JSON_CODEC.md.
# ========================================================================

package require Tcl 8.6
package require tclllama::http 0.1.0
package require tclllama::json 0.1.0

##########
##########
## Namespace: ::tclllama::application
## Description: Interpreter-local route, producer and delivery coordination.
## Public API: create, route, start, info, stop, destroy, reject.
## Internal groups: Configuration, request handling, streaming and X1 consumption.
## State: Monotonic application IDs and continuation receipts, and state by instance.
## Dependencies: HTTP, JSON and the internal schema module.
## Lifecycle: Deferred load, explicit stop and destroy.
## Restrictions: Only trusted configuration and callback prefixes.
namespace eval ::tclllama::application {
    namespace export create route start info stop destroy reject
    variable serial 0
    variable continuationSerial 0
    variable apps
    array set apps {}
    variable METHODS {GET HEAD POST PUT DELETE OPTIONS TRACE PATCH}
    variable DEFAULTS {requestBytes 8192 responseBytes 8192 recordBytes 8192 values 512 depth 16}
    variable CODES {
        notFound 404 methodNotAllowed 405 notImplemented 501
        invalidRequest 400 unsupportedMedia 415 quotaExceeded 413 internal 500 unavailable 503
    }
}


# ---------- Instance configuration and lifetime ----------

##########
# ::tclllama::application::limits
#
# Description: Validate overrides against the supplied upper bounds.
# Syntax: ::tclllama::application::limits ceiling pairs
# Arguments: ceiling - Limit names and maxima; pairs - Trusted named limits.
# Returns: Effective limits with omitted values inherited.
# Errors: Unknown or repeated name or invalid integer range.
# Side effects: None.
proc ::tclllama::application::limits {ceiling pairs} {
    set effective [schema::options $ceiling $pairs]
    dict for {key value} $effective {
        if {![regexp {^(?:0|[1-9][0-9]{0,7})$} $value]
            || $value > [dict get $ceiling $key]} {
            error "invalid application limit"
        }
    }
    return $effective
}

##########
# ::tclllama::application::create
#
# Description: Allocate a configuration without opening a listener.
# Syntax: ::tclllama::application::create ?options?
# Arguments: options - HTTP options, implemented methods, execution slots and global limits.
# Returns: A new interpreter-local application ID.
# Errors: Malformed or invalid application options.
# Side effects: Retains the instance configuration until destroy.
# Processing flow: P1. Check configured methods and limits. P2. Check response capacity.
#    P3. Store the validated instance configuration.
proc ::tclllama::application::create {{options {}}} {
    variable apps
    variable serial
    variable METHODS
    variable DEFAULTS
    # --- P1. Check configured methods and limits
    set config [schema::options \
        [dict create http {} methods $METHODS limits {} executionSlots 16] $options]
    set slots [dict get $config executionSlots]
    if {![regexp {^[1-9][0-9]{0,3}$} $slots] || $slots > 4096} {
        error "invalid execution slot limit"
    }
    set configured [dict get $config methods]
    if {[llength [lsort -unique $configured]] != [llength $configured]} {
        error "duplicate implemented method"
    }
    foreach method $configured {
        if {$method ni $METHODS} {
            error "invalid implemented method"
        }
    }
    set ceiling {requestBytes 16777216 responseBytes 16777216 recordBytes 16777216 values 250000 depth 128}
    set effective [limits $ceiling [schema::options $DEFAULTS [dict get $config limits]]]
    # --- P2. Check capacity for controlled application errors
    set http [dict get $config http]
    if {[llength $http] % 2 || [llength $http] != 2 * [dict size $http]
        || [dict exists $http eventCmd]} {
        error "invalid application HTTP options"
    }
    foreach {key minimum} {responseHeader 256 responseFields 2 responseBody 64} {
        if {[dict exists $http $key]} {
            set value [dict get $http $key]
            if {![string is integer -strict $value] || $value < $minimum} {
                error "HTTP configuration cannot accommodate application errors"
            }
        }
    }
    # --- P3. Allocate the validated configuration
    set app app[incr serial]
    set apps($app) [dict replace $config limits $effective listener {} state configured \
        routes {} streams {} executions {} chunk 0 fixed 0 \
        metrics {peakRecordBytes 0 blockedSend 0 blockedFinish 0}]
    return $app
}

##########
# ::tclllama::application::route
#
# Description: Register an exact target or the canonical blob template with a body policy.
# Syntax: ::tclllama::application::route app method target handlerCmd ?options?
# Arguments: app - Configuring instance; method and target - Route key;
#    handlerCmd - Trusted request callback; options - Body, schema, validator,
#        limits, an optional requestValues cap no greater than limits values, and
#        responseMs for a route-specific precommit deadline in milliseconds.
# Returns: Empty string.
# Errors: Invalid options, repeated route, unsupported key or frozen configuration.
# Side effects: Retains the route in the instance only after validation.
# Processing flow: P1. Check identity and key. P2. Compile and retain the route.
proc ::tclllama::application::route {app method target handlerCmd {options {}}} {
    variable apps

    # --- P1. Check route ownership and exact key
    if {[dict get $apps($app) state] ne "configured"
        || $method ni [dict get $apps($app) methods]
        || ($target ne {/api/blobs/{digest}}
            && ![regexp {^/(?:[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*)?$} $target])
        || ![llength $handlerCmd] || [dict exists $apps($app) routes $target $method]} {
        error "invalid, duplicate or frozen route"
    }

    # --- P2. Compile the body policy and tighten instance limits
    set route [schema::options \
        {body none schema {} validateCmd {} limits {} requestValues {} responseMs {}} $options]
    set deadline [dict get $route responseMs]
    # Only the administrative pull route can reserve a day plus the delivery margin.
    set maximumMs [expr {$method eq "POST" && $target eq "/api/pull" ? 86401000 : 121000}]
    if {$deadline ne {} && (![regexp {^[1-9][0-9]{0,7}$} $deadline] || $deadline > $maximumMs)} {
        error "invalid route response deadline"
    }
    set body [dict get $route body]
    set declaration [dict get $route schema]
    if {$body ni {none json binary blob} || ($body ne "json" && $declaration ne {})
        || ($body eq "blob" && $target ne {/api/blobs/{digest}})} {
        error "invalid route body policy"
    }
    llength [dict get $route validateCmd]
    if {$body eq "json"} {
        dict set route schema [schema::compile $declaration]
    }
    dict set route limits [limits [dict get $apps($app) limits] [dict get $route limits]]
    set requestValues [dict get $route requestValues]
    set values [dict get $route limits values]
    if {$requestValues eq {}} {
        set requestValues $values
    }
    if {![regexp {^(0|[1-9][0-9]{0,5})$} $requestValues] || $requestValues > $values} {
        error "invalid request value limit"
    }
    dict set route requestValues $requestValues
    dict set route handlerCmd $handlerCmd
    dict set apps($app) routes $target $method $route
    return {}
}

##########
# ::tclllama::application::start
#
# Description: Start the instance's loopback listener and freeze the routes.
# Syntax: ::tclllama::application::start app
# Arguments: app - Configuring instance.
# Returns: Actual TCP port.
# Errors: Already started or stopped, invalid HTTP options or listener failure.
# Side effects: Opens the single HTTP listener and installs callbacks.
proc ::tclllama::application::start {app} {
    variable apps
    if {[dict get $apps($app) state] ne "configured"} {
        error "application has already started or stopped"
    }
    set http [dict get $apps($app) http]
    # Cap acquisition before routing, while preserving the transport's option checks.
    set bodyCap [dict get $apps($app) limits requestBytes]
    if {[dict exists $http body]} {
        set body [dict get $http body]
        if {![regexp {^(?:0|[1-9][0-9]{0,7})$} $body] || $body > 16777216} {
            error "invalid HTTP body limit"
        }
        set bodyCap [expr {min($bodyCap, $body)}]
    }
    dict set http body $bodyCap
    lappend http eventCmd [list ::tclllama::application::transportEvent $app]
    set listener [::tclllama::http::listen [list ::tclllama::application::dispatch $app] $http]
    set transport [::tclllama::http::info $listener]
    dict set apps($app) listener $listener
    dict set apps($app) state running
    dict set apps($app) chunk [dict get $transport limits chunk]
    dict set apps($app) fixed [dict get $transport limits responseBody]
    return [dict get $transport port]
}

##########
# ::tclllama::application::info
#
# Description: Snapshot application-owned delivery state and transport occupancy.
# Syntax: ::tclllama::application::info app
# Arguments: app - Current instance.
# Returns: State, delivery counters, X1 correlations, limits and HTTP snapshot.
# Errors: Unknown application ID.
# Side effects: Reads transport counters without exposing channels or request data.
proc ::tclllama::application::info {app} {
    variable apps
    set state $apps($app)
    set listener [dict get $state listener]
    set transport {}
    if {$listener ne {}} {
        set transport [::tclllama::http::info $listener]
    }
    set bytes 0
    set timers 0
    set routes 0
    dict for {target methods} [dict get $state routes] {
        incr routes [dict size $methods]
    }
    dict for {id stream} [dict get $state streams] {
        incr bytes [string length [dict get $stream pending]]
        incr timers [expr {[dict get $stream timer] ne {}}]
    }
    set executions {}
    dict for {id receipt} [dict get $state executions] {
        dict set executions $id [dict remove $receipt executor]
    }
    return [dict create state [dict get $state state] routes $routes \
        active [dict size [dict get $state streams]] pendingBytes $bytes timers $timers \
        limits [dict get $state limits] metrics [dict get $state metrics] transport $transport \
        executionSlots [dict get $state executionSlots] executions $executions]
}

##########
# ::tclllama::application::stop
#
# Description: Close admission and ask HTTP to retire current producers.
# Syntax: ::tclllama::application::stop app
# Arguments: app - Current instance.
# Returns: Socket slots still occupied at return.
# Errors: Unknown application ID or transport stop error.
# Side effects: Freezes registration and cancels live production through ended.
proc ::tclllama::application::stop {app} {
    variable apps
    set listener [dict get $apps($app) listener]
    dict set apps($app) state stopped
    if {$listener eq {}} {
        return 0
    }
    return [::tclllama::http::stop $listener]
}

##########
# ::tclllama::application::destroy
#
# Description: Remove instance state after explicit stop and confirmed releases.
# Syntax: ::tclllama::application::destroy app
# Arguments: app - Stopped instance.
# Returns: Empty string.
# Errors: Unknown, running or still occupied instance, or outstanding X1 receipts.
# Side effects: Forgets the stopped listener and releases route prefixes.
proc ::tclllama::application::destroy {app} {
    variable apps
    if {[dict get $apps($app) state] ne "stopped"} {
        error "stop the application before destroying it"
    }
    if {[dict size [dict get $apps($app) executions]]} {
        error "wait for execution releases before destroying the application"
    }
    set listener [dict get $apps($app) listener]
    if {$listener ne {}} {
        ::tclllama::http::forget $listener
    }
    unset apps($app)
    return {}
}


# ---------- Request selection and fixed responses ----------

##########
# ::tclllama::application::reject
#
# Description: Signal a controlled application error from a trusted route callback.
# Syntax: ::tclllama::application::reject code
# Arguments: code - invalidRequest, unsupportedMedia, quotaExceeded or internal.
# Returns: Never returns normally.
# Errors: TCLLLAMA APPLICATION REQUEST followed by the selected code.
# Side effects: None. The diagnostic contains no request data.
proc ::tclllama::application::reject {code} {
    if {$code ni {invalidRequest unsupportedMedia quotaExceeded internal}} {
        error "unknown application rejection"
    }
    throw [list TCLLLAMA APPLICATION REQUEST $code] "application request rejected"
}

##########
# ::tclllama::application::timed
#
# Description: Measure a synchronous application stage.
# Syntax: ::tclllama::application::timed app phase callbackCmd
# Arguments: app - Current application; phase - Internal metric key;
#    callbackCmd - Trusted command invocation.
# Returns: Result of the invocation, including its completion code.
# Errors: Propagates invocation errors.
# Side effects: Records last, maximum and cumulative microseconds and invocation count.
proc ::tclllama::application::timed {app phase callbackCmd} {
    variable apps
    set start [clock clicks -microseconds]
    try {
        {*}$callbackCmd
    } finally {
        set elapsed [expr {max(0, [clock clicks -microseconds] - $start)}]
        if {[::info exists apps($app)]} {
            set metrics [dict get $apps($app) metrics]
            if {![dict exists $metrics $phase]} {
                dict set metrics $phase {count 0 totalUs 0 maxUs 0 lastUs 0}
            }
            set sample [dict get $metrics $phase]
            dict incr sample count
            dict incr sample totalUs $elapsed
            dict set sample lastUs $elapsed
            dict set sample maxUs [expr {max([dict get $sample maxUs], $elapsed)}]
            dict set apps($app) metrics $phase $sample
        }
    }
}

##########
# ::tclllama::application::contentType
#
# Description: Require one media type matching the selected body policy.
# Syntax: ::tclllama::application::contentType headers mode
# Arguments: headers - Ordered HTTP field pairs; mode - json, binary or blob.
# Returns: Empty string.
# Errors: Invalid request for repeated fields, unsupported media for a missing or unmatched type.
# Side effects: None.
proc ::tclllama::application::contentType {headers mode} {
    set types {}
    foreach header $headers {
        lassign $header name value
        if {[string equal -nocase $name "Content-Type"]} {
            lappend types [string tolower $value]
        }
    }
    if {[llength $types] > 1} {
        reject invalidRequest
    }
    set type [lindex $types 0]
    if {$mode in {binary blob}} {
        if {$type ne "application/octet-stream" && !($mode eq "blob" && $type eq "application/json")} {
            reject unsupportedMedia
        }
    } elseif {![regexp {^application/json(?:[ \t]*;[ \t]*charset[ \t]*=[ \t]*(?:utf-8|"utf-8"))?$} $type]} {
        reject unsupportedMedia
    }
    return {}
}

##########
# ::tclllama::application::validate
#
# Description: Check declared typed fields and invoke any domain validator.
# Syntax: ::tclllama::application::validate route request
# Arguments: route - Compiled route; request - Prepared request dictionary.
# Returns: Empty string.
# Errors: Controlled schema rejection or propagated validator completion.
# Side effects: Can invoke a trusted prefix synchronously.
# Execution cycle: Runs once for a successfully prepared request, before the handler.
proc ::tclllama::application::validate {route request} {
    if {[dict get $route body] eq "json"
        && ![schema::check [dict get $route schema] [dict get $request data]]} {
        reject invalidRequest
    }
    set validator [dict get $route validateCmd]
    if {[llength $validator]} {
        {*}$validator $request
    }
    return {}
}

##########
# ::tclllama::application::prepare
#
# Description: Select the body representation and run the request validation boundary.
# Syntax: ::tclllama::application::prepare app route request
# Arguments: app - Current instance; route - Selected route; request - H1A request.
# Returns: Application request with mode and data fields in place of body and listener.
# Errors: Controlled body, media, decode, schema and quota errors.
# Side effects: Records decode and validation timings and can invoke a trusted validator.
# Processing flow: P1. Check size and media. P2. Decode selected JSON. P3. Validate the request.
proc ::tclllama::application::prepare {app route request} {
    # --- P1. Enforce route quotas before any codec operation
    set size [dict get $request length]
    set mode [dict get $route body]
    set limits [dict get $route limits]
    if {$size > [dict get $limits requestBytes]} {
        reject quotaExceeded
    }
    set data [dict get $request body]
    if {$mode eq "none"} {
        if {$size} {
            reject invalidRequest
        }
    } else {
        contentType [dict get $request headers] $mode
    }

    # --- P2. Map document failures at the codec boundary
    if {$mode eq "json"} {
        set codec [dict create inputBytes [dict get $limits requestBytes] \
            values [dict get $route requestValues] depth [dict get $limits depth]]
        if {[catch {timed $app decode [list ::tclllama::json::decode $data $codec]} data options]} {
            set code [dict get $options -errorcode]
            if {[lrange $code 0 1] eq {TCLLLAMA JSON}} {
                switch -- [lindex $code 2] {
                    QUOTA {reject quotaExceeded}
                    UTF8 - SYNTAX - ESCAPE - SURROGATE - DUPLICATE {reject invalidRequest}
                }
            }
            reject internal
        }
    }

    # --- P3. Pass a typed or binary view through the schema boundary
    set ready [dict replace [dict remove $request body listener] mode $mode data $data]
    if {$mode eq "json" || [llength [dict get $route validateCmd]]} {
        timed $app validate [list validate $route $ready]
    }
    return $ready
}

##########
# ::tclllama::application::errorNode
#
# Description: Build the generic JSON error without using incoming text.
# Syntax: ::tclllama::application::errorNode code
# Arguments: code - Internal error enum.
# Returns: Typed object containing one string field named error.
# Errors: Unexpected codec failure.
# Side effects: None.
proc ::tclllama::application::errorNode {code} {
    return [::tclllama::json::make object \
        [list error [::tclllama::json::make string $code]]]
}

##########
# ::tclllama::application::respondError
#
# Description: Send a controlled fixed error in the uncommitted response phase.
# Syntax: ::tclllama::application::respondError listener id code ?headers?
# Arguments: listener and id - HTTP request identity; code - Error enum;
#    headers - Optional additional trusted response fields.
# Returns: Empty string.
# Errors: Falls back to transport abort if the error response cannot be prepared.
# Side effects: Replaces a staged stream, if any, with one fixed response.
proc ::tclllama::application::respondError {listener id code {headers {}}} {
    variable CODES
    if {[catch {
        set bytes [::tclllama::json::encode [errorNode $code] {outputBytes 64}]
        ::tclllama::http::respond $listener $id [dict get $CODES $code] \
            [linsert $headers 0 Content-Type application/json] $bytes
    }]} {
        ::tclllama::http::abort $listener $id
    }
    return {}
}

##########
# ::tclllama::application::dispatch
#
# Description: Select one route, prepare the request, and submit the handler result.
# Syntax: ::tclllama::application::dispatch app request
# Arguments: app - Listener owner; request - Validated HTTP request dictionary.
# Returns: Empty string.
# Errors: Converts request and unexpected callback failures to controlled responses.
# Side effects: Calls trusted code and may install a producer.
# Processing flow: P1. Select method and route key. P2. Prepare and invoke. P3. Deliver.
# Execution cycle: Called synchronously once per request generation in the owning event loop.
proc ::tclllama::application::dispatch {app request} {
    variable apps

    # --- P1. Select the method, route key and allowed methods
    set listener [dict get $request listener]
    set id [dict get $request id]
    set target [dict get $request target]
    set method [dict get $request method]
    if {$method ni [dict get $apps($app) methods]} {
        return [respondError $listener $id notImplemented]
    }
    if {[regexp {^/api/blobs/sha256:[0-9a-f]{64}$} $target]} {
        set target {/api/blobs/{digest}}
    }
    if {![dict exists $apps($app) routes $target]} {
        return [respondError $listener $id notFound]
    }
    set routes [dict get $apps($app) routes $target]
    if {![dict exists $routes $method]} {
        set allow [join [lsort -ascii [dict keys $routes]] ", "]
        return [respondError $listener $id methodNotAllowed [list Allow $allow]]
    }
    set route [dict get $routes $method]

    # --- P2. Apply request policies and call the trusted handler
    if {[catch {
        set ready [prepare $app $route $request]
        set response [timed $app handle [list {*}[dict get $route handlerCmd] $ready]]
    } message options]} {
        set code internal
        if {[dict exists $options -errorcode]} {
            set detail [dict get $options -errorcode]
            if {[lrange $detail 0 2] eq {TCLLLAMA APPLICATION REQUEST}
                && [lindex $detail 3] in {invalidRequest unsupportedMedia quotaExceeded}} {
                set code [lindex $detail 3]
            }
        }
        return [respondError $listener $id $code]
    }

    # --- P3. Consume the response descriptor before returning to the event loop
    if {[dict get $route responseMs] ne {}} {
        ::tclllama::http::responseDeadline $listener $id [dict get $route responseMs]
    }
    if {[catch {
        deliver $app $listener $id [dict get $request connection] [dict get $route limits] $response
    }]} {
        respondError $listener $id internal
    }
    return {}
}

##########
# ::tclllama::application::encode
#
# Description: Serialize a typed value with route tree quotas and a wire byte cap.
# Syntax: ::tclllama::application::encode app limits maxBytes node
# Arguments: app - Current instance; limits - Route limits;
#    maxBytes - Complete encoding limit; node - Typed JSON value.
# Returns: Complete UTF-8 octets.
# Errors: Propagates codec errors to the delivery policy.
# Side effects: Records serialization timing.
proc ::tclllama::application::encode {app limits maxBytes node} {
    set codec [dict create outputBytes $maxBytes values [dict get $limits values] \
        depth [dict get $limits depth]]
    return [timed $app encode [list ::tclllama::json::encode $node $codec]]
}

##########
# ::tclllama::application::deliver
#
# Description: Interpret a trusted response descriptor and submit or stage delivery.
# Syntax: ::tclllama::application::deliver app listener id connection limits response
# Arguments: app, listener and id - Request identity; connection - Physical identity;
#    limits - Route quotas; response - Fixed, stream or execution descriptor.
# Returns: Empty string.
# Errors: Invalid descriptor, body, status or encoding.
# Side effects: May commit a fixed response or stage an NDJSON response.
# Processing flow: P1. Validate descriptor. P2. Select and submit delivery.
proc ::tclllama::application::deliver {app listener id connection limits response} {
    variable apps

    # --- P1. Validate the shape before accessing its payload
    lassign $response kind status payload
    set counts {empty 2 json 3 binary 3 stream 5 execution 4 executionJson 6}
    if {![dict exists $counts $kind] || [llength $response] != [dict get $counts $kind]
        || ![regexp {^[2-5][0-9]{2}$} $status]
        || ($kind ne "empty" && $status in {204 205 304})} {
        error "invalid application response"
    }

    # --- P2. Transfer stream ownership or commit a fixed response
    set cap [expr {min([dict get $apps($app) fixed], [dict get $limits responseBytes])}]
    switch -- $kind {
        stream {
            begin $app $listener $id $status $limits {*}[lrange $response 2 end]
            return {}
        }
        execution - executionJson {
            beginExecution $app $listener $id $connection $status $limits \
                {*}[lrange $response 2 end]
            return {}
        }
        json {
            set body [encode $app $limits $cap $payload]
            set headers {Content-Type application/json}
        }
        binary {
            if {[string length $payload] > $cap} {
                error "binary response exceeds the route limit"
            }
            set body $payload
            set headers {Content-Type application/octet-stream}
        }
        empty {
            set body {}
            set headers {}
        }
    }
    ::tclllama::http::respond $listener $id $status $headers $body
    return {}
}


# ---------- Incremental production and delivery ----------

##########
# ::tclllama::application::begin
#
# Description: Take ownership of a producer and stage its NDJSON response.
# Syntax: ::tclllama::application::begin app listener id status limits nextCmd cleanupCmd terminalError
# Arguments: app, listener and id - Request identity; status - Final HTTP status;
#    limits - Route quotas; nextCmd and cleanupCmd - Trusted nonempty prefixes;
#    terminalError - 1 to allow the generic last error record, or 0 to abort.
# Returns: Empty string.
# Errors: Invalid producer descriptor or unstaged transport response.
# Side effects: Stores the producer and schedules the first turn on acceptance.
proc ::tclllama::application::begin {app listener id status limits nextCmd cleanupCmd terminalError} {
    variable apps
    if {![llength $nextCmd] || ![llength $cleanupCmd] || $terminalError ni {0 1}
        || [string bytelength $nextCmd] > 4096 || [string bytelength $cleanupCmd] > 4096} {
        error "invalid stream producer"
    }
    dict set apps($app) streams $id [dict create nextCmd $nextCmd cleanupCmd $cleanupCmd \
        terminalError $terminalError limits $limits committed 0 finish 0 \
        pending {} offset 0 timer {} continuation {} ack {}]
    if {[::tclllama::http::beginStream $listener $id $status \
        {Content-Type application/x-ndjson}] eq "closed"} {
        retire $app $id closed
    } else {
        schedule $app $listener $id
    }
    return {}
}

##########
# ::tclllama::application::schedule
#
# Description: Defer the next bounded production or delivery turn.
# Syntax: ::tclllama::application::schedule app listener id ?delay?
# Arguments: app, listener and id - Live stream identity. delay - Milliseconds, default 0.
# Returns: Empty string.
# Errors: Invalid stream identity or overlapping scheduling is outside the internal contract.
# Side effects: Saves one timer and its receipt, owned by this stream.
# Execution cycle: Each accepted chunk schedules one successor. Retirement cancels it.
proc ::tclllama::application::schedule {app listener id {delay 0}} {
    variable apps
    variable continuationSerial
    set receipt [incr continuationSerial]
    dict set apps($app) streams $id continuation $receipt
    dict set apps($app) streams $id timer \
        [after $delay [list ::tclllama::application::turn $app $receipt $listener $id]]
    return {}
}

##########
# ::tclllama::application::waitCredit
#
# Description: Wait for HTTP output to drain before retrying or acknowledging a delta.
# Syntax: ::tclllama::application::waitCredit app listener id
# Arguments: app, listener and id - Live stream identity.
# Returns: Empty string.
# Errors: Propagates overlapping or invalid transport registrations.
# Side effects: Saves a one-shot receipt, or retires delivery if HTTP already closed it.
# Execution cycle: HTTP calls turn with listener and id in the owning interpreter.
#    The continuation is consumed before any producer or executor call.
proc ::tclllama::application::waitCredit {app listener id} {
    variable apps
    variable continuationSerial
    set receipt [incr continuationSerial]
    dict set apps($app) streams $id continuation $receipt
    if {[::tclllama::http::onCredit $listener $id \
        [list ::tclllama::application::turn $app $receipt]] eq "closed"} {
        retire $app $id closed
    }
    return {}
}

##########
# ::tclllama::application::queueRecord
#
# Description: Encode a complete JSON node and retain it with its NDJSON delimiter.
# Syntax: ::tclllama::application::queueRecord app id limits node
# Arguments: app and id - Stream with no pending record; limits - Route quotas;
#    node - Typed JSON node.
# Returns: Empty string.
# Errors: Record cap cannot hold a JSON value and LF, or codec error.
# Side effects: Retains one byte array and updates peak record accounting.
proc ::tclllama::application::queueRecord {app id limits node} {
    variable apps
    set cap [dict get $limits recordBytes]
    if {$cap < 2} {
        error "record limit cannot hold a record"
    }
    set bytes [encode $app $limits [expr {$cap - 1}] $node]
    set record [binary format a*c $bytes 10]
    dict set apps($app) streams $id pending $record
    set peak [dict get $apps($app) metrics peakRecordBytes]
    dict set apps($app) metrics peakRecordBytes [expr {max($peak, [string length $record])}]
    return {}
}

##########
# ::tclllama::application::step
#
# Description: Perform one producer pull or one delivery retry in a fair scheduling turn.
# Syntax: ::tclllama::application::step app listener id
# Arguments: app, listener and id - Current stream identity.
# Returns: Empty string.
# Errors: Producer, serialization and transport errors propagate to turn.
# Side effects: May pull a record, offer one chunk or finish, and wait for credit.
# Processing flow: P1. Acknowledge a drained delta or pull a record.
#    P2. Offer a fragment or finish.
#    P3. Advance on acceptance, or retain the offer unchanged while waiting for credit.
proc ::tclllama::application::step {app listener id} {
    variable apps
    set stream [dict get $apps($app) streams $id]

    # --- P1. Acknowledge a drained delta or pull a record
    if {[dict get $stream pending] eq {} && [dict get $stream ack] ne {}} {
        lassign [dict get $stream ack] seq bytes
        dict set apps($app) streams $id ack {}
        creditExecution $app $id $seq $bytes
    }
    if {[dict get $stream pending] eq {} && ![dict get $stream finish]} {
        if {[dict exists $stream events]} {
            if {![llength [dict get $stream events]]} {
                return {}
            }
            set item [nextExecution $app $id]
        } else {
            set item [{*}[dict get $stream nextCmd]]
        }
        if {![::info exists apps($app)] || ![dict exists $apps($app) streams $id]} {
            return {}
        }
        switch -- [lindex $item 0] {
            record {
                if {[llength $item] != 2} {
                    error "invalid stream item"
                }
                queueRecord $app $id [dict get $stream limits] [lindex $item 1]
            }
            skip {
                if {![dict exists $stream events]} {
                    error "invalid skipped response item"
                }
                if {[llength [dict get $apps($app) streams $id events]]} {
                    schedule $app $listener $id
                }
                return {}
            }
            wait {
                if {$item ne "wait" || [dict get $stream committed] ||
                        [dict exists $stream events]} {
                    error "invalid deferred response"
                }
                dict set apps($app) streams $id deferred 1
                return [schedule $app $listener $id 10]
            }
            empty -
            json {
                if {[dict get $stream committed]} {
                    error "invalid fixed response after preparation"
                }
                return [deliver $app $listener $id {} [dict get $stream limits] $item]
            }
            finish {
                if {[llength $item] != 1} {
                    error "invalid stream item"
                }
                dict set apps($app) streams $id finish 1
                dict set apps($app) streams $id nextCmd {}
            }
            default {error "producer did not supply a record or finish"}
        }
    }

    # --- P2. Offer a bounded slice of the same binary record, or the final chunk
    set stream [dict get $apps($app) streams $id]
    set pending [dict get $stream pending]
    set size [string length $pending]
    if {$size} {
        set offset [dict get $stream offset]
        set count [expr {min($size - $offset, [dict get $apps($app) chunk])}]
        binary scan $pending @${offset}a${count} fragment
        set outcome [::tclllama::http::send $listener $id $fragment]
    } else {
        set outcome [::tclllama::http::finish $listener $id]
    }
    if {![::info exists apps($app)] || ![dict exists $apps($app) streams $id]} {
        return {}
    }

    # --- P3. Advance exactly once on acceptance, retain blocked offers unchanged
    switch -- $outcome {
        accepted {
            if {!$size} {
                return {}
            }
            dict set apps($app) streams $id committed 1
            incr offset $count
            if {$offset == $size} {
                set offset 0
                dict set apps($app) streams $id pending {}
            }
            dict set apps($app) streams $id offset $offset
            if {!$offset && [dict get $apps($app) streams $id ack] ne {}} {
                waitCredit $app $listener $id
            } else {
                schedule $app $listener $id
            }
        }
        blocked {
            set metric [expr {$size ? "blockedSend" : "blockedFinish"}]
            set metrics [dict get $apps($app) metrics]
            dict incr metrics $metric
            dict set apps($app) metrics $metrics
            waitCredit $app $listener $id
        }
        closed {retire $app $id closed}
    }
    return {}
}

##########
# ::tclllama::application::turn
#
# Description: Advance one live stream and resolve failures at its commitment boundary.
# Syntax: ::tclllama::application::turn app receipt listener id
# Arguments: app, receipt, listener and id - Timer or credit callback identity.
# Returns: Empty string.
# Errors: Converts failures to a fixed error, a terminal error record or transport abort.
# Side effects: Consumes the current timer receipt before offering output.
# Processing flow: P1. Check identity and step. P2. Resolve an error by commitment state.
# Execution cycle: The current timer or HTTP credit invokes this for its request generation.
#    HTTP removes its one-shot registration before calling this prefix.
proc ::tclllama::application::turn {app receipt listener id} {
    variable apps

    # --- P1. Require the original instance and stream to remain live
    if {![::info exists apps($app)] || [dict get $apps($app) listener] ne $listener
        || ![dict exists $apps($app) streams $id]
        || [dict get $apps($app) streams $id continuation] ne $receipt || $receipt eq {}} {
        return {}
    }
    dict set apps($app) streams $id timer {}
    dict set apps($app) streams $id continuation {}
    if {![catch {step $app $listener $id}] || ![::info exists apps($app)]
        || ![dict exists $apps($app) streams $id]} {
        return {}
    }

    # --- P2. Resolve failure at a complete-record or transport boundary
    set stream [dict get $apps($app) streams $id]
    if {[dict exists $stream events]} {
        retire $app $id deliveryError
        if {[dict get $stream committed]} {
            ::tclllama::http::abort $listener $id
        } else {
            respondError $listener $id internal
        }
    } elseif {![dict get $stream committed]} {
        respondError $listener $id internal
    } elseif {[dict get $stream terminalError] && ![dict get $stream finish]
        && [dict get $stream pending] eq {} && ![catch {
            queueRecord $app $id [dict get $stream limits] [errorNode internal]
        }]} {
        dict set apps($app) streams $id finish 1
        dict set apps($app) streams $id nextCmd {}
        schedule $app $listener $id
    } else {
        ::tclllama::http::abort $listener $id
    }
    return {}
}

##########
# ::tclllama::application::retire
#
# Description: Drop the pending offer and retire a stream exactly once.
# Syntax: ::tclllama::application::retire app id reason
# Arguments: app and id - Stream identity; reason - Transport end reason or closed.
# Returns: Empty string.
# Errors: Cleanup callback failures are contained.
# Side effects: Cancels an application timer, drops data and calls the cleanup prefix.
# Execution cycle: Invoked on ended or an observed closure. The receipt is removed first.
proc ::tclllama::application::retire {app id reason} {
    variable apps
    if {![dict exists $apps($app) streams $id]} {
        return {}
    }
    set stream [dict get $apps($app) streams $id]
    dict unset apps($app) streams $id
    set timer [dict get $stream timer]
    set cleanupCmd [dict get $stream cleanupCmd]
    unset stream
    if {$timer ne {}} {
        after cancel $timer
    }
    catch {{*}$cleanupCmd $reason}
    return {}
}

##########
# ::tclllama::application::transportEvent
#
# Description: Retire the producer on request end, rejected ingress or a deferred timeout.
# Syntax: ::tclllama::application::transportEvent app listener event id detail
# Arguments: app - Listener owner; listener, event, id and detail - HTTP observation.
# Returns: Empty string.
# Errors: Unknown, foreign and irrelevant observations are ignored.
# Side effects: Can retire exactly one producer.
# Execution cycle: Called synchronously on timeout rejection or request revocation.
#    This prefix runs in the transport's owning interpreter and does not reenter its loop.
proc ::tclllama::application::transportEvent {app listener event id detail} {
    variable apps
    if {![::info exists apps($app)] || [dict get $apps($app) listener] ne $listener} {
        return {}
    }
    if {$event eq "ended"} {
        retire $app $id [lindex $detail 0]
    } elseif {$event eq "rejected" && ([dict exists $apps($app) executions $id] ||
        ($detail eq "503" && [dict exists $apps($app) streams $id deferred]))} {
        retire $app $id [expr {$detail eq "503" ? "responseTimeout" : "ingressRejected"}]
    }
    return {}
}

# ---------- Execution admission, delivery and independent release ----------

##########
# ::tclllama::application::beginExecution
#
# Description:
#    Bind a staged response to one admitted X1 request with optional JSON projection.
#
# Syntax:
#    ::tclllama::application::beginExecution app listener id connection status limits executor request ?mode? ?projectCmd?
#
# Arguments:
#    app, listener, id and connection - Application, request and physical identities.
#    status and limits - Selected HTTP status and route quotas.
#    executor - Fully qualified command of the caller-owned X1 supervisor.
#    request - Common execution request, including an ID allocated by the caller.
#    mode - stream (default) or fixed. projectCmd - Optional trusted JSON projection prefix.
#
# Returns:
#    Empty string.
#
# Errors:
#    An invalid descriptor or insufficient record quota propagates to dispatch.
#    Exhausted bridge slots and X1 admission rejections produce a fixed 503.
#
# Side effects:
#    Stages the head for stream mode, submits once and retains a correlated receipt.
#
# Preconditions:
#    The executor belongs to this interpreter and obeys the common X1 contract.
#    Its callbacks are deferred, including those for immediate terminal and release.
#
# Processing flow:
#    P1. Check admission budget and size the one-delta window.
#    P2. Stage the transport and admit work.
#    P3. Save the independent delivery and execution receipts.
proc ::tclllama::application::beginExecution {
    app listener id connection status limits executor request {mode stream} {projectCmd {}}
} {
    variable apps

    # --- P1. Bound correlations and provision data and control separately
    if {[dict size [dict get $apps($app) executions]] >= [dict get $apps($app) executionSlots]} {
        return [respondError $listener $id unavailable]
    }
    if {![string match ::* $executor]} {
        error "execution descriptor requires a fully qualified executor command"
    }
    if {$mode ni {stream fixed} || ($mode eq "fixed" && $projectCmd eq {}) ||
            [string bytelength $projectCmd] > 4096} {
        error "invalid execution projection"
    }
    set settings [dict get [$executor info] limits]
    set window [dict get $settings creditBytes]
    set events [expr {min(1, [dict get $settings creditEvents])}]
    if {[dict exists $request initialEvents]} {
        set events [dict get $request initialEvents]
    }
    if {[dict exists $request initialBytes]} {
        set window [dict get $request initialBytes]
    }
    if {$mode eq "fixed"} {
        set events 0
        set window 0
    }
    if {$events ni {0 1} || ![regexp {^(0|[1-9][0-9]{0,9})$} $window]
        || $window > [dict get $settings creditBytes]} {
        error "invalid execution stream credit window"
    }
    set payloadCap [expr {max([dict get $settings resultBytes],
        $events * min($window, [dict get $settings deltaBytes]))}]
    if {$projectCmd eq {} && ([dict get $limits recordBytes] < 512 + 2 * $payloadCap
        || [dict get $limits values] < 8 || [dict get $limits depth] < 2)} {
        error "route quotas cannot accommodate execution records"
    }

    # --- P2. Stage only streaming responses before submitting
    if {$mode eq "stream" &&
            [::tclllama::http::beginStream $listener $id $status \
                {Content-Type application/x-ndjson}] eq "closed"} {
        return {}
    }
    dict set request initialBytes $window
    dict set request initialEvents $events
    set callbackCmd [list ::tclllama::application::executionEvent $app $listener $id]
    set reply [$executor submit $request $callbackCmd]
    if {[dict get $reply state] eq "rejected"} {
        return [respondError $listener $id unavailable]
    }

    # --- P3. Keep the delivery buffer and release receipt independent
    dict set apps($app) streams $id [dict create cleanupCmd \
        [list ::tclllama::application::detachExecution $app $id] terminalError 0 \
        limits $limits committed 0 finish 0 pending {} offset 0 timer {} continuation {} \
        ack {} events {} mode $mode projectCmd $projectCmd result {}]
    dict set apps($app) executions $id [dict create executor $executor listener $listener \
        connection $connection id [dict get $reply id] epoch [dict get $reply epoch] \
        seq 0 terminal {} delivery active released 0]
    return {}
}

##########
# ::tclllama::application::executionEvent
#
# Description:
#    Reconcile an X1 event with the originating HTTP generation.
#
# Syntax:
#    ::tclllama::application::executionEvent app listener id event
#
# Arguments:
#    app, listener and id - Original application and HTTP request identity.
#    event - Validated event from X1, including version, epoch, id, seq and type.
#
# Returns:
#    Empty string.
#
# Errors:
#    Foreign, duplicate and obsolete events are ignored. A slot overflow signals
#    an inconsistent producer window to the supervisor.
#
# Side effects:
#    Retains up to one delta, one result and one terminal for delivery, or
#    reconciles release without touching a socket. Schedules at most one turn.
#
# Processing flow:
#    P1. Validate composite identity and ordinal. P2. Reconcile independent release.
#    P3. Queue only deliverable events for the live stream.
#
# Execution cycle:
#    Invoked by X1 in the owner interpreter. Does not enter a nested event loop.
#    A detached consumer receives only receipt updates until release.
proc ::tclllama::application::executionEvent {app listener id event} {
    variable apps

    # --- P1. Admit only the next event for the original correlation
    if {![::info exists apps($app)] || ![dict exists $apps($app) executions $id]} {
        return {}
    }
    set receipt [dict get $apps($app) executions $id]
    set seq [dict get $event seq]
    if {$listener ne [dict get $receipt listener] || [dict get $receipt released]
        || [dict get $event version] ne "1" || [dict get $event epoch] ne [dict get $receipt epoch]
        || [dict get $event id] ne [dict get $receipt id]
        || $seq != [dict get $receipt seq] + 1} {
        return {}
    }
    dict set apps($app) executions $id seq $seq
    set type [dict get $event type]

    # --- P2. Reconcile release independently of producer or transport completion
    if {$type eq "released"} {
        if {[dict get $receipt delivery] eq "detached"} {
            dict unset apps($app) executions $id
        } else {
            dict set apps($app) executions $id released 1
        }
        return {}
    }
    if {$type eq "terminal"} {
        dict set apps($app) executions $id terminal [dict get $event outcome]
        set event [dict remove $event diagnostic]
    }

    # --- P3. Keep control slots available even while a delta waits for HTTP
    if {$type ni {delta result terminal} || [dict get $receipt delivery] ne "active"} {
        return {}
    }
    set stream [dict get $apps($app) streams $id]
    if {[llength [dict get $stream events]] >= 3} {
        error "execution stream exceeded its event slots"
    }
    dict lappend stream events $event
    dict set apps($app) streams $id $stream
    if {[dict get $stream continuation] eq {}} {
        schedule $app $listener $id
    }
    return {}
}

##########
# ::tclllama::application::projectExecution
#
# Description: Project a delta or terminal to JSON while preserving original credit.
# Syntax: projectExecution app id event
# Arguments: app and id - Live delivery. event - Next vetted X1 observation.
# Returns: Record, fixed JSON, or an internal skip descriptor.
# Errors: Projector errors propagate to the stream delivery policy.
# Side effects: Holds one raw result, saves delta ACK cost and records projection time.
# Processing flow: P1. Save a result or project a delta. P2. Project a terminal.
proc ::tclllama::application::projectExecution {app id event} {
    variable apps
    set stream [dict get $apps($app) streams $id]
    set projectCmd [dict get $stream projectCmd]
    # --- P1. Buffer the single result or translate a credited delta
    switch -- [dict get $event type] {
        result {
            dict set apps($app) streams $id result [dict get $event data]
            return skip
        }
        delta {
            set data [dict get $event data]
            set item [timed $app project [list {*}$projectCmd $event {}]]
            dict set apps($app) streams $id ack [list [dict get $event seq] [string length $data]]
            return [list record [lindex $item 1]]
        }
    }
    # --- P2. Commit the selected representation at terminal
    lassign [timed $app project \
        [list {*}$projectCmd $event [dict get $stream result]]] status node
    dict set apps($app) streams $id result {}
    if {[dict get $stream mode] eq "fixed" && $node eq {}} {
        return [list empty $status]
    }
    if {[dict get $stream mode] eq "fixed" || ($status != 200 && ![dict get $stream committed])} {
        return [list json $status $node]
    }
    dict set apps($app) streams $id finish 1
    return [list record $node]
}

##########
# ::tclllama::application::nextExecution
#
# Description:
#    Move the oldest deliverable event into one typed NDJSON record.
#
# Syntax:
#    ::tclllama::application::nextExecution app id
#
# Arguments:
#    app and id - Stream with a queued X1 event.
#
# Returns:
#    Typed record, fixed JSON response or internal skip descriptor.
#
# Errors:
#    Codec or projector errors propagate to the stream delivery policy.
#
# Side effects:
#    Removes the event from its slot, retains the delta's cost until drain, or
#    schedules finish after a terminal record.
#
# Processing flow:
#    P1. Remove the event and select its projection. P2. Encode the legacy envelope if selected.
proc ::tclllama::application::nextExecution {app id} {
    variable apps
    set events [dict get $apps($app) streams $id events]
    set event [lindex $events 0]
    dict set apps($app) streams $id events [lrange $events 1 end]

    # --- P1. Use a trusted projection or preserve the binary envelope
    if {[dict get $apps($app) streams $id projectCmd] ne {}} {
        return [projectExecution $app $id $event]
    }
    set type [dict get $event type]
    set seq [dict get $event seq]
    set fields {}
    foreach {key tag} {epoch string id number seq number type string} {
        lappend fields $key [::tclllama::json::make $tag [dict get $event $key]]
    }

    # --- P2. Keep binary values exact and reserve the terminator after terminal
    if {$type eq "terminal"} {
        lappend fields outcome [::tclllama::json::make string [dict get $event outcome]] \
            lastCommitted [::tclllama::json::make number [dict get $event lastCommitted]]
        dict set apps($app) streams $id finish 1
    } else {
        set bytes [dict get $event data]
        lappend fields dataHex [::tclllama::json::make string [binary encode hex $bytes]]
        if {$type eq "delta"} {
            dict set apps($app) streams $id ack [list $seq [string length $bytes]]
        }
    }
    return [list record [::tclllama::json::make object $fields]]
}

##########
# ::tclllama::application::creditExecution
#
# Description: Acknowledge the exact cost of one fully drained delta.
# Syntax: ::tclllama::application::creditExecution app id seq bytes
# Arguments: app and id - Live delivery; seq - X1 ordinal; bytes - Original payload octets.
# Returns: Empty string.
# Errors: An executor command or credit error follows the delivery error policy.
# Side effects: May return one event credit and its byte cost to the original epoch.
# Preconditions: HTTP has observed zero pending output after the final fragment.
proc ::tclllama::application::creditExecution {app id seq bytes} {
    variable apps
    set receipt [dict get $apps($app) executions $id]
    if {[dict get $receipt terminal] eq {} && ![dict get $receipt released]} {
        set executor [dict get $receipt executor]
        if {[dict get [$executor info] epoch] eq [dict get $receipt epoch]} {
            $executor credit [dict get $receipt id] $seq $bytes 1
        }
    }
    return {}
}

##########
# ::tclllama::application::detachExecution
#
# Description:
#    Revoke delivery and request cancellation while retaining any unconfirmed execution.
#
# Syntax:
#    ::tclllama::application::detachExecution app id reason
#
# Arguments:
#    app and id - Original stream correlation. reason - Local delivery retirement reason.
#
# Returns:
#    Empty string.
#
# Errors:
#    A stale or unavailable executor cannot confirm release. Its receipt stays charged.
#
# Side effects:
#    Drops a released receipt, or detaches the consumer and may latch cancellation.
#
# Processing flow:
#    P1. Revoke delivery or remove a confirmed receipt. P2. Cancel a live job in its epoch.
#
# Execution cycle:
#    Called once by retire, after timers and producer data have been discarded.
#    Runs in the transport interpreter without entering another event loop.
proc ::tclllama::application::detachExecution {app id reason} {
    variable apps
    set receipt [dict get $apps($app) executions $id]

    # --- P1. Remove only a confirmed receipt
    if {[dict get $receipt released]} {
        dict unset apps($app) executions $id
        return {}
    }
    dict set apps($app) executions $id delivery detached

    # --- P2. Avoid cancelling a terminal job or a reused executor command
    if {[dict get $receipt terminal] eq {}} {
        set executor [dict get $receipt executor]
        if {![catch {$executor info} state]
            && [dict get $state epoch] eq [dict get $receipt epoch]} {
            $executor cancel [dict get $receipt id] "http-$reason"
        }
    }
    return {}
}

source [file join [file dirname [::info script]] application_schema.tcl]
package provide tclllama::application 0.1.0
