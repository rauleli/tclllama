# ========================================================================
# execution_native.tcl
# Project: Tcl-Llama
# Module: Native execution producer
# License: MIT
# Description: Run bounded inference using only interpreter-owned resources.
# Public API: producerFile, ownerSpec, signalBridge, pack, unpack, run.
# Dependencies: Tcl 8.6 and tclllama 0.1.0. Thread is optional.
# Files: Opens model and projector files selected by the application.
# Usage: Require tclllama::execution::native and call run or configure the
#    Thread owner file with producerFile.
# Lifecycle: Each invocation disposes its work state. A resident invocation
#    borrows its model through an interpreter-local lease.
# Restrictions: Trusted filesystem paths, CPU execution, synchronous callbacks.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllama::execution::native
## Description: Wire codec and interpreter-local inference.
## Public API: producerFile, ownerSpec, signalBridge, pack, unpack, run.
## Internal groups: Validation, callbacks and inference.
## State: Script path and one active callback frame per interpreter.
## Dependencies: Tcl and the native binding.
## Lifecycle: The loader records its directory. Each invocation clears its frame.
## Restrictions: Application-supplied callbacks must not reenter the binding.
namespace eval ::tclllama::execution::native {
    namespace export producerFile ownerSpec signalBridge pack unpack run
    variable file [file normalize [info script]]
    variable frame {}
}


# ---------- Wire codec and request validation ----------

##########
# ::tclllama::execution::native::producerFile
#
# Description: Return the installed script for a trusted Thread owner configuration.
# Syntax: producerFile
# Arguments: None.
# Returns: Absolute path to this package script.
# Errors: None.
# Side effects: None.
proc ::tclllama::execution::native::producerFile {} {
    variable file
    return $file
}

##########
# ::tclllama::execution::native::ownerSpec
#
# Description: Configure an owner with the native producer and CPU abort bridge.
# Syntax: ownerSpec kinds
# Arguments: kinds - Application capabilities routed to this owner.
# Returns: Trusted Thread owner configuration.
# Errors: None.
# Side effects: None. Loading the binding and Thread remains deferred.
proc ::tclllama::execution::native::ownerSpec {kinds} {
    return [dict create kinds $kinds file [producerFile] bridge [namespace current]::signalBridge]
}

##########
# ::tclllama::execution::native::signalBridge
#
# Description: Manage a CPU graph cancellation cell in the submitting interpreter.
# Syntax: signalBridge action correlation
# Arguments: action - create, request or release. correlation - Transport job identity.
# Returns: On release, monotonic microsecond stamps for request, graph observation
#    and graph return, then load observation and load return. Zero means absent.
# Errors: Propagates structured binding errors.
# Side effects: Loads the binding without creating inference resources.
proc ::tclllama::execution::native::signalBridge {action correlation} {
    package require -exact tclllama 0.1.0
    return [llama::execution_signal $action $correlation]
}

##########
# ::tclllama::execution::native::pack
#
# Description: Encode a value as bounded UTF-8 bytes for execution transport.
# Syntax: pack value
# Arguments: value - Tcl dict with unique keys.
# Returns: Byte array.
# Errors: EXECUTION PRODUCER LIMIT for size, EXECUTION NATIVE INPUT for schema.
# Side effects: None.
proc ::tclllama::execution::native::pack {value} {
    if {[string length $value] > 131072} {
        throw {EXECUTION PRODUCER LIMIT} "native envelope exceeds 128 KiB"
    }
    if {[catch {dict size $value} keys] || [llength $value] != 2 * $keys} {
        throw {EXECUTION NATIVE INPUT} "expected a dictionary with unique keys"
    }
    set data [encoding convertto utf-8 $value]
    if {[string length $data] > 131072} {
        throw {EXECUTION PRODUCER LIMIT} "native envelope exceeds 128 KiB"
    }
    return $data
}

##########
# ::tclllama::execution::native::unpack
#
# Description: Decode a unique-key dictionary without evaluating its contents.
# Syntax: unpack data
# Arguments: data - Byte array from pack or an equivalent UTF-8 encoder.
# Returns: Tcl dict.
# Errors: EXECUTION NATIVE INPUT for invalid UTF-8, dictionary or size.
# Side effects: None.
proc ::tclllama::execution::native::unpack {data} {
    if {[string length $data] > 131072 ||
            [catch {encoding convertfrom utf-8 $data} value] ||
            [encoding convertto utf-8 $value] ne $data ||
            [catch {dict size $value} keys] || [llength $value] != 2 * $keys} {
        throw {EXECUTION NATIVE INPUT} "expected a bounded UTF-8 dictionary with unique keys"
    }
    return $value
}

##########
# ::tclllama::execution::native::validate
#
# Description: Normalize a closed request schema and reject options outside its bounds.
# Syntax: validate request
# Arguments: request - Native request dictionary, with a trusted local model path.
# Returns: Validated request with defaults.
# Errors: EXECUTION NATIVE INPUT for invalid fields or values.
# Side effects: None.
proc ::tclllama::execution::native::validate {request} {
    if {[catch {dict size $request} keys] || [llength $request] != 2 * $keys} {
        throw {EXECUTION NATIVE INPUT} "expected a native request with unique keys"
    }
    dict for {key value} $request {
        if {$key ni {operation model text stream maxTokens seed stops stopIds loadMode projector rgb128}} {
            throw {EXECUTION NATIVE INPUT} "unknown native request field"
        }
    }
    set request [dict merge {stream 0 maxTokens 16 seed 7 stops {} stopIds {} loadMode mapped} $request]
    foreach key {operation model text} {
        if {![dict exists $request $key]} {
            throw {EXECUTION NATIVE INPUT} "missing native request field"
        }
    }
    set operation [dict get $request operation]
    set path [dict get $request model]
    set text [dict get $request text]
    set stream [dict get $request stream]
    if {$operation ni {generate chat embed plan vision} ||
        [string length $path] > 1024 || $path eq {} ||
        [string first \u0000 $path] >= 0 ||
        [string length $text] > 8192 || [string first \u0000 $text] >= 0 ||
        [dict get $request loadMode] ni {mapped read} ||
        $stream ni {0 1} || ($stream && $operation ni {generate chat})} {
        throw {EXECUTION NATIVE INPUT} "invalid operation, model, text or stream mode"
    }
    foreach {key minimum maximum} {maxTokens 1 128 seed 0 2147483647} {
        set value [dict get $request $key]
        if {![regexp {^(0|[1-9][0-9]{0,9})$} $value] ||
                $value < $minimum || $value > $maximum} {
            throw {EXECUTION NATIVE INPUT} "native integer outside its accepted range"
        }
    }
    set stops [dict get $request stops]
    if {[llength $stops] > 8 || ($operation ni {plan vision} && $stops ne {})} {
        throw {EXECUTION NATIVE INPUT} "invalid list of stop strings"
    }
    foreach stop $stops {
        if {$stop eq {} || [string length [encoding convertto utf-8 $stop]] > 128 ||
                [string first \u0000 $stop] >= 0} {
            throw {EXECUTION NATIVE INPUT} "invalid stop string"
        }
    }
    set stopIds [dict get $request stopIds]
    if {[llength $stopIds] > 128 || ($operation ni {generate chat} && $stopIds ne {})} {
        throw {EXECUTION NATIVE INPUT} "invalid stop token list"
    }
    foreach token $stopIds {
        if {![regexp {^(0|[1-9][0-9]{0,9})$} $token] || $token > 2147483647} {
            throw {EXECUTION NATIVE INPUT} "invalid stop token"
        }
    }
    if {$operation eq "vision"} {
        if {![dict exists $request projector] || ![dict exists $request rgb128]} {
            throw {EXECUTION NATIVE INPUT} "vision needs a projector and RGB24 pixels"
        }
        set projector [dict get $request projector]
        set rgb [dict get $request rgb128]
        if {$projector eq {} || [string length $projector] > 1024 ||
                [string first \u0000 $projector] >= 0 ||
                [string length $rgb] != 65536 ||
                [catch {binary decode base64 -strict $rgb} pixels] ||
                [binary encode base64 $pixels] ne $rgb} {
            throw {EXECUTION NATIVE INPUT} "invalid projector path or RGB24 encoding"
        }
        dict set request rgb128 $pixels
    } elseif {[dict exists $request rgb128] || [dict exists $request projector]} {
        throw {EXECUTION NATIVE INPUT} "media fields require vision"
    }
    return $request
}


# ---------- Native checkpoints and stream ----------

##########
# ::tclllama::execution::native::phase
#
# Description: Poll the producer and emit advisory transitions while it can proceed.
# Syntax: phase stage
# Arguments: stage - Static native or producer boundary.
# Returns: Boolean continuation decision.
# Errors: Preserves the first callback error in the active frame for run.
# Side effects: Invokes configured callbacks synchronously.
proc ::tclllama::execution::native::phase {stage} {
    variable frame
    set code [catch {
        set checkpointCmd [dict get $frame checkpoint]
        if {$checkpointCmd ne {}} {
            {*}$checkpointCmd
        }
        set emitCmd [dict get $frame emit]
        if {$emitCmd ne {} && $stage ni {loadEnter loadReturn batchReturn generation} &&
            ![dict exists $frame stages $stage]} {
            dict set frame stages $stage 1
            {*}$emitCmd progress [dict create stage $stage]
        }
    } result details]
    if {$code} {
        dict set frame failure [list $result $details]
    }
    return [expr {!$code}]
}

##########
# ::tclllama::execution::native::control
#
# Description: Translate the existing generation hook to the producer checkpoint.
# Syntax: control generated
# Arguments: generated - Native decoded token count.
# Returns: Boolean continuation decision.
# Errors: Recorded by phase.
# Side effects: Polls cancellation once per eligible step.
proc ::tclllama::execution::native::control {generated} {
    return [phase generation]
}

##########
# ::tclllama::execution::native::stream
#
# Description: Publish a complete native UTF-8 fragment under transport credit.
# Syntax: stream text
# Arguments: text - A fragment from the native text buffer.
# Returns: Empty.
# Errors: Propagates cancellation, credit and payload errors.
# Side effects: May block in the trusted transport callback.
proc ::tclllama::execution::native::stream {text} {
    variable frame
    set bytes [encoding convertto utf-8 $text]
    if {[string length $bytes] > 2048} {
        throw {EXECUTION PRODUCER LIMIT} "native UTF-8 fragment exceeds 2048 bytes"
    }
    if {$bytes ne {}} {
        if {![phase beforeDelta]} {
            lassign [dict get $frame failure] message options
            return -options $options $message
        }
        {*}[dict get $frame emit] delta $bytes
    }
    return
}


# ---------- Interpreter-owned native work ----------

##########
# ::tclllama::execution::native::infer
#
# Description: Execute with fresh work handles and optional resident weights.
# Syntax: infer request residentToken checkpointCmd
# Arguments: request - Validated operation. residentToken - Empty or a lease stamp.
#    checkpointCmd - Trusted cancellation prefix.
# Returns: Type-tagged result dictionary.
# Errors: Propagates binding failure and callback cancellation.
# Side effects: Releases work resources before returning a lease.
# Processing flow: Obtain weights, run one operation and release the work resources.
proc ::tclllama::execution::native::infer {request residentToken checkpointCmd} {
    # --- P1. Own disposable weights or borrow interpreter-local resident weights
    set operation [dict get $request operation]
    set text [dict get $request text]
    set maxTokens [dict get $request maxTokens]
    set stops [dict get $request stops]
    set sampling [dict create temperature 0 seed [dict get $request seed]]
    set contextOptions {n_threads 1 n_threads_batch 1 n_batch 128 n_ubatch 32}
    set loadMode [expr {[dict get $request loadMode] eq "mapped" ? 1 : 0}]
    set modelOptions [dict create n_gpu_layers 0 load_mode $loadMode]
    set resident [expr {$residentToken ne {}}]
    if {$resident} {
        set model [::tclllama::resident::acquire $residentToken $checkpointCmd]
    } else {
        set model [llama::model_load [dict get $request model] -options $modelOptions]
    }
    set context {}
    set plan {}
    set image {}
    set projector {}
    try {
        # --- P2. Run the operation with fresh inference state
        if {$operation eq "embed"} {
            dict set contextOptions pooling_type mean
            set began [clock clicks -microseconds]
            set context [llama::embedding_context_create $model 512 -options $contextOptions]
            if {$resident} {
                ::tclllama::resident::contextEvent contextCreates \
                    [expr {[clock clicks -microseconds] - $began}]
            }
            set data [llama::embed $context $text -format f32le]
            set size [string length $data]
            if {$size > 4096} {
                throw {EXECUTION PRODUCER LIMIT} "embedding exceeds 1024 components"
            }
            return [dict create type embedding format f32le count [expr {$size / 4}] \
                data [binary encode base64 $data]]
        }
        set messages [list [dict create role user content $text]]
        if {$operation in {plan vision}} {
            set switches {}
            set options [dict create n_ctx 512 n_batch 128 n_ubatch 32 n_threads 1 \
                max_tokens $maxTokens sampling $sampling stops $stops diagnostics 1]
            if {$operation eq "vision"} {
                set projector [llama::projector_open $model [dict get $request projector] \
                    -options {threads 1}]
                set image [llama::image_create rgb24 128 128 [dict get $request rgb128]]
                set parts [list [dict create type image image $image] \
                    [dict create type text text $text]]
                set messages [list [dict create role user parts $parts]]
                set plan [dict get [llama::chat_render $model $messages] plan]
                set switches [list -projector $projector]
                dict set options n_ctx 2048
                dict set options n_ubatch 128
            } else {
                set template {{% for message in messages %}{{ message.content }}{% endfor %}}
                set plan [dict get [llama::chat_render $model $messages \
                    -options [dict create templateSource $template]] plan]
                dict set options tokenization literal
            }
            set result [llama::generate_plan $plan -options $options \
                -control [namespace current]::control {*}$switches]
            return [dict create type plan result $result]
        }
        set began [clock clicks -microseconds]
        set context [llama::context_create $model 512 -options $contextOptions]
        if {$resident} {
            ::tclllama::resident::contextEvent contextCreates \
                [expr {[clock clicks -microseconds] - $began}]
        }
        set switches [list -max_tokens $maxTokens -details true -options $sampling \
            -control [namespace current]::control -stop_ids [dict get $request stopIds]]
        if {[dict get $request stream]} {
            lappend switches -callback [namespace current]::stream
        }
        if {$operation eq "chat"} {
            set result [llama::chat $context $messages {*}$switches]
        } else {
            set result [llama::generate $context $text {*}$switches]
        }
        return [dict create type text result $result]
    } finally {
        # --- P3. Dispose work and return the lease only after native cleanup
        if {$plan ne {}} {
            $plan close
        }
        if {$image ne {}} {
            $image close
        }
        if {$projector ne {}} {
            $projector close
        }
        if {$context ne {}} {
            llama::context_free $context
            if {$resident} {
                ::tclllama::resident::contextEvent contextFrees
            }
        }
        if {$resident} {
            ::tclllama::resident::release $residentToken
        } else {
            llama::model_free $model
        }
    }
}

##########
# ::tclllama::execution::native::run
#
# Description: Run one bounded operation in the current interpreter.
# Syntax: run request ?checkpointCmd? ?emitCmd? ?correlation?
# Arguments: request - Native dict. checkpointCmd - Trusted no-argument prefix.
#    emitCmd - Trusted prefix receiving progress/delta and its value.
#    correlation - Internal transport identity, empty for direct invocation.
# Returns: Typed Tcl result. Call pack to transport it.
# Errors: Propagates native diagnostics or the checkpoint's Tcl completion options.
# Side effects: Loads the binding on demand and invokes synchronous callbacks.
proc ::tclllama::execution::native::run {request {checkpointCmd {}} {emitCmd {}} {correlation {}}} {
    return [runScoped $request $checkpointCmd $emitCmd $correlation {}]
}

##########
# ::tclllama::execution::native::runScoped
#
# Description: Validate and start one native operation under the cancellation scope.
# Syntax: runScoped request checkpointCmd emitCmd correlation residentToken
# Arguments: request - Native request. Callbacks and correlation follow run.
#    residentToken - Empty for disposable work or a trusted owner-local lease stamp.
# Returns: Bounded typed operation result.
# Errors: Validation, callback and native errors propagate.
# Side effects: Installs and clears the callback frame around the native invocation.
# Processing flow: Bind the request schema, then execute and reconcile native callbacks.
proc ::tclllama::execution::native::runScoped {request checkpointCmd emitCmd correlation residentToken} {
    variable frame
    # --- P1. Validate the request and select its runtime profile
    if {$frame ne {}} {
        throw {EXECUTION NATIVE BUSY} "native work is already active in this interpreter"
    }
    if {$residentToken ne {}} {
        if {[dict exists $request model] || [dict exists $request loadMode] ||
                ![dict exists $request operation] || [dict get $request operation] ni {
                    generate chat embed
                }} {
            throw {EXECUTION NATIVE INPUT} "resident work supports generate, chat and embed"
        }
        # Validation requires a model field. Only the bound recipe opens a path.
        dict set request model resident
    }
    set request [validate $request]
    if {[dict get $request stream] && ![llength $emitCmd]} {
        throw {EXECUTION NATIVE INPUT} "stream mode requires an emit prefix"
    }
    package require -exact tclllama 0.1.0
    # --- P2. Reconcile callback failures before returning and clear the frame
    set frame [dict create checkpoint $checkpointCmd emit $emitCmd stages {}]
    try {
        set invocation [list [namespace current]::infer $request $residentToken $checkpointCmd]
        set signalWords {}
        if {$correlation ne {}} {
            lappend signalWords $correlation
        }
        set result [llama::execution_scope [namespace current]::phase $invocation {*}$signalWords]
        if {[dict exists $frame failure]} {
            lassign [dict get $frame failure] message options
            return -options $options $message
        }
        if {[string length [pack $result]] > 16384} {
            throw {EXECUTION PRODUCER LIMIT} "native result exceeds 16 KiB"
        }
        return $result
    } on error {result details} {
        if {[dict exists $frame failure]} {
            lassign [dict get $frame failure] result details
        }
        return -options $details $result
    } finally {
        set frame {}
    }
}

# The owner sources this file into its producer interpreter. The public loader
# only registers the library in ordinary application interpreters.
if {[llength [info commands ::tclllama::execution::checkpoint]] &&
        [llength [info commands ::tclllama::execution::emit]]} {
    lappend ::auto_path [file dirname [::tclllama::execution::native::producerFile]]

    ##########
    # ::produce
    #
    # Description: Adapt an X1A byte request to a scoped native invocation.
    # Syntax: produce request
    # Arguments: request - Validated common execution request.
    # Returns: Byte-encoded native result.
    # Errors: Propagates cancellation and limits. Reports other errors with
    #    the Tcl error code and a bounded diagnostic message.
    # Side effects: Publishes advisory progress and optional streaming bytes.
    proc ::produce {request} {
        try {
            set native [::tclllama::execution::native::unpack [dict get $request data]]
            set token {}
            if {[llength [info commands ::tclllama::execution::residentLease]]} {
                set token [::tclllama::execution::residentLease]
            }
            return [::tclllama::execution::native::pack \
                [::tclllama::execution::native::runScoped $native \
                    ::tclllama::execution::checkpoint ::tclllama::execution::emit \
                    [::tclllama::execution::correlation] $token]]
        } trap {EXECUTION PRODUCER} {message options} {
            return -options $options $message
        } on error {message options} {
            set diagnostic [dict create code [lrange [dict get $options -errorcode] 0 5] \
                message [string range $message 0 159]]
            throw {EXECUTION PRODUCER NATIVE} $diagnostic
        }
    }
}
