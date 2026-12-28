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
# ::tclllama::execution::native::resultLimit
#
# Description: Size an extended text result within the existing pack ceiling.
# Syntax: resultLimit tokens
# Arguments: tokens - Validated generation ceiling or requested token count.
# Returns: Bytes for the legacy envelope plus 64 bytes per additional token.
# Errors: Invalid integer arithmetic propagates.
# Side effects: None.
proc ::tclllama::execution::native::resultLimit {tokens} {
    return [expr {min(131072, 16384 + 64 * max(0, $tokens - 128))}]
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
# ::tclllama::execution::native::textSampling
#
# Description: Return the scalar sampling controls shared with the HTTP adapter.
# Syntax: textSampling
# Arguments: None.
# Returns: Dict mapping native sampler keys to JSON numeric types and inclusive ranges.
# Errors: None expected.
# Side effects: None.
proc ::tclllama::execution::native::textSampling {} {
    return {min_p {double 0 1} repeat_last_n {int64 0 2048}
        repeat_penalty {double 0.000001 2} presence_penalty {double -2 2}
        frequency_penalty {double -2 2} mirostat {int64 0 2}
        mirostat_tau {double 0 10} mirostat_eta {double 0 1}
        typical_p {double 0 1}}
}

##########
# ::tclllama::execution::native::validateTextControls
#
# Description: Check optional inference controls crossing the worker boundary.
# Syntax: validateTextControls request
# Arguments: request - Normalized native envelope with base fields and defaults.
# Returns: Empty string.
# Errors: EXECUTION NATIVE INPUT for invalid ranges or incompatible controls.
# Side effects: None.
# Processing flow: P1. Validate rendering, thinking and format. P2. Validate sampling.
proc ::tclllama::execution::native::validateTextControls {request} {
    # --- P1. Limit template selection, system text and schema bytes
    foreach key {system template format sampling thinking} {
        if {[dict exists $request $key] &&
                ([dict get $request operation] ni {generate chat} || [dict get $request preload])} {
            throw {EXECUTION NATIVE INPUT} "advanced controls require text inference"
        }
    }
    if {[dict exists $request system]} {
        set system [dict get $request system]
        if {[string length [encoding convertto utf-8 $system]] > 2048 ||
                [string first \u0000 $system] >= 0} {
            throw {EXECUTION NATIVE INPUT} "invalid system text"
        }
    }
    if {[dict exists $request template] &&
            (![regexp {^[a-zA-Z0-9_-]{1,64}$} [dict get $request template]] ||
            [dict get $request template] eq "tts")} {
        throw {EXECUTION NATIVE INPUT} "expected a text template name"
    }
    if {[dict get $request operation] eq "generate" && ![dict get $request render] &&
            ([dict exists $request template] || [dict exists $request system] ||
             [dict exists $request thinking])} {
        throw {EXECUTION NATIVE INPUT} "raw generation excludes render controls"
    }
    if {[dict exists $request thinking] &&
            ([dict get $request thinking] ni {on off auto} || [dict exists $request format] ||
             ([dict exists $request stopIds] && [dict get $request stopIds] ne {}))} {
        throw {EXECUTION NATIVE INPUT} "invalid or incompatible thinking controls"
    }
    if {[dict exists $request toolOptions]} {
        set options [dict get $request toolOptions]
        if {[dict get $request operation] ne "chat" || [dict get $request preload] ||
                ![dict exists $request messages] || [dict exists $request format] ||
                [dict get $request stopIds] ne {} ||
                [llength $options] != 2 * [dict size $options] ||
                [dict size [dict remove $options tools toolChoice parallelTools]]} {
            throw {EXECUTION NATIVE INPUT} "invalid or incompatible tool controls"
        }
    }
    if {[dict exists $request format]} {
        set format [dict get $request format]
        if {$format ne "json" && ([string index $format 0] ne "\{" ||
                [string length [encoding convertto utf-8 $format]] > 4096 ||
                [string first \u0000 $format] >= 0)} {
            throw {EXECUTION NATIVE INPUT} "expected json or a bounded schema object"
        }
    }

    # --- P2. Check closed sampling keys and native Mirostat compatibility
    if {[dict exists $request sampling]} {
        set bounds [textSampling]
        set sampling [dict get $request sampling]
        if {[llength $sampling] != 2 * [dict size $sampling]} {
            throw {EXECUTION NATIVE INPUT} "duplicate sampling option"
        }
        dict for {key value} $sampling {
            if {![dict exists $bounds $key]} {
                throw {EXECUTION NATIVE INPUT} "unknown sampling option"
            }
            lassign [dict get $bounds $key] type low high
            if {($type eq "int64" && ![regexp {^(0|[1-9][0-9]{0,3})$} $value]) ||
                    [catch {expr {double($value) >= $low && double($value) <= $high}} valid] ||
                    !$valid} {
                throw {EXECUTION NATIVE INPUT} "sampling option outside its range"
            }
        }
        if {[dict exists $sampling mirostat] && [dict get $sampling mirostat] &&
                [dict exists $sampling typical_p] && [dict get $sampling typical_p] < 1} {
            throw {EXECUTION NATIVE INPUT} "Mirostat excludes typical_p below one"
        }
    }
    return
}

##########
# ::tclllama::execution::native::validateMedia
#
# Description: Check the media envelope without decoding its strings.
# Syntax: validateMedia request
# Arguments: request - Defaulted inference request with media keyed by message index.
# Returns: Empty string.
# Errors: EXECUTION NATIVE INPUT for an invalid index, quota or unsupported combination.
# Side effects: None. Both the HTTP boundary and the worker may call this check.
proc ::tclllama::execution::native::validateMedia {request} {
    set media [dict get $request media]
    set operation [dict get $request operation]
    if {$operation ni {generate chat} || [dict get $request preload] ||
            ($operation eq "generate" && ![dict get $request render]) ||
            ![dict size $media] || [llength $media] != 2 * [dict size $media]} {
        throw {EXECUTION NATIVE INPUT} "invalid visual operation"
    }
    foreach key {system template format thinking toolOptions sampling} {
        if {[dict exists $request $key]} {
            throw {EXECUTION NATIVE INPUT} "unsupported option for visual inference"
        }
    }
    set messages [list {role user}]
    if {$operation eq "chat"} {
        set messages [dict get $request messages]
    }
    set count 0
    set total 0
    dict for {index images} $media {
        if {![regexp {^(0|[1-9][0-9]?)$} $index] || $index >= [llength $messages] ||
                [dict get [lindex $messages $index] role] ne "user" || ![llength $images]} {
            throw {EXECUTION NATIVE INPUT} "visual media requires a user message"
        }
        foreach image $images {
            incr count
            set length [string length $image]
            incr total $length
            if {$count > 2 || $length < 4 || $length > 32768 || $length % 4 || $total > 49152 ||
                    [regexp {[^A-Za-z0-9+/=]} $image]} {
                throw {EXECUTION NATIVE INPUT} "visual input exceeds the media envelope"
            }
        }
    }
}

##########
# ::tclllama::execution::native::validate
#
# Description: Normalize a closed request schema and reject options outside its bounds.
# Syntax: validate request
# Arguments: request - Native request dictionary, with a trusted local model path.
# Returns: Validated request with defaults.
# Errors: EXECUTION NATIVE INPUT for invalid fields, text capacity or sampling values.
# Side effects: None.
# Processing flow: P1. Check the base envelope. P2. Validate text controls and
#    history and embedding inputs. P3. Validate termination and media inputs.
proc ::tclllama::execution::native::validate {request} {
    # --- P1. Validate and default the base envelope
    if {[catch {dict size $request} keys] || [llength $request] != 2 * $keys} {
        throw {EXECUTION NATIVE INPUT} "expected a native request with unique keys"
    }
    dict for {key value} $request {
        if {$key ni {operation model text stream maxTokens seed stops stopIds loadMode projector rgb128
                messages render temperature topK topP metrics preload texts dimensions truncate
                system template format sampling thinking toolOptions media suffix logprobs topLogprobs textContext fitContext explicitContext}} {
            throw {EXECUTION NATIVE INPUT} "unknown native request field"
        }
    }
    set request [dict merge {stream 0 maxTokens 16 seed 7 stops {} stopIds {} loadMode mapped
        render 0 temperature 0 topK 40 topP 0.95 metrics 0 preload 0 logprobs 0 topLogprobs 0} $request]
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
    # --- P2. Validate optional text controls and the closed message history
    foreach flag {render metrics preload} {
        if {[dict get $request $flag] ni {0 1} ||
                ([dict get $request $flag] && $operation ni {generate chat})} {
            throw {EXECUTION NATIVE INPUT} "invalid text operation flag"
        }
    }
    validateTextControls $request
    if {[dict exists $request messages]} {
        set messages [dict get $request messages]
        if {$operation ne "chat" || $text ne {} || ![llength $messages] ||
                [llength $messages] > 32} {
            throw {EXECUTION NATIVE INPUT} "invalid chat history"
        }
        set advanced [dict exists $request toolOptions]
        set roles {system user assistant}
        if {$advanced} {
            lappend roles tool
        }
        set length 0
        foreach message $messages {
            if {![dict exists $message role] || ![dict exists $message content] ||
                    [dict get $message role] ni $roles ||
                    (!$advanced && [llength $message] != 4)} {
                throw {EXECUTION NATIVE INPUT} "invalid chat message"
            }
            set content [dict get $message content]
            incr length [string length $content]
            if {$length > 8192 || [string first \u0000 $content] >= 0} {
                throw {EXECUTION NATIVE INPUT} "invalid chat content"
            }
        }
    }
    foreach {key minimum maximum} {temperature 0 2 topP 0 1} {
        set value [dict get $request $key]
        if {[catch {expr {double($value) >= $minimum && double($value) <= $maximum}} valid] ||
                !$valid} {
            throw {EXECUTION NATIVE INPUT} "native real outside its accepted range"
        }
    }
    foreach key {fitContext explicitContext} {
        if {[dict exists $request $key] &&
                ($operation ni {generate chat} || [dict get $request $key] ne "1")} {
            throw {EXECUTION NATIVE INPUT} "invalid request context policy"
        }
    }
    if {[dict exists $request explicitContext] && ![dict exists $request textContext]} {
        throw {EXECUTION NATIVE INPUT} "explicit context is missing"
    }
    set ceiling 128
    if {[dict exists $request textContext]} {
        set capacity [dict get $request textContext]
        if {$operation ni {generate chat} ||
                ![regexp {^[1-9][0-9]{2,4}$} $capacity] ||
                $capacity < 512 || $capacity > 32768 || $capacity % 256} {
            throw {EXECUTION NATIVE INPUT} "invalid text context"
        }
        if {[dict exists $request media]} {
            if {$capacity > 2048} {
                throw {EXECUTION NATIVE INPUT} "invalid visual context"
            }
        } else {
            set ceiling [expr {min(4096, $capacity - 1)}]
        }
    } elseif {$operation in {generate chat} && ![dict exists $request media]} {
        dict set request textContext 512
    }
    foreach {key minimum maximum} [list maxTokens 1 $ceiling seed 0 2147483647 topK 1 1000] {
        set value [dict get $request $key]
        if {![regexp {^(0|[1-9][0-9]{0,9})$} $value] ||
                $value < $minimum || $value > $maximum} {
            throw {EXECUTION NATIVE INPUT} "native integer outside its accepted range"
        }
    }
    if {[dict exists $request texts]} {
        if {![dict exists $request dimensions] || ![dict exists $request truncate]} {
            throw {EXECUTION NATIVE INPUT} "missing embedding batch controls"
        }
        set texts [dict get $request texts]
        set dimensions [dict get $request dimensions]
        if {$operation ne "embed" || $text ne {} || [llength $texts] ni {1 2} ||
                ![regexp {^(0|[1-9][0-9]{0,2})$} $dimensions] || $dimensions > 768 ||
                [dict get $request truncate] ni {0 1}} {
            throw {EXECUTION NATIVE INPUT} "invalid embedding batch controls"
        }
        set size 0
        foreach item $texts {
            incr size [string length [encoding convertto utf-8 $item]]
            if {$item eq {} || $size > 4096 || [string first \u0000 $item] >= 0} {
                throw {EXECUTION NATIVE INPUT} "invalid embedding text"
            }
        }
    } elseif {[dict exists $request dimensions] || [dict exists $request truncate]} {
        throw {EXECUTION NATIVE INPUT} "embedding controls require texts"
    }

    # --- P3. Validate termination and media inputs
    set stops [dict get $request stops]
    if {[llength $stops] > 8 || ($operation ni {plan vision generate chat} && $stops ne {})} {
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
    validateObservation $request
    if {[dict exists $request suffix]} {
        set suffix [dict get $request suffix]
        if {$operation ne "generate" || [dict get $request preload] ||
                [dict get $request render] || $stopIds ne {} ||
                [string first \u0000 $suffix] >= 0 ||
                [string length [encoding convertto utf-8 $text]] +
                    [string length [encoding convertto utf-8 $suffix]] > 8192} {
            throw {EXECUTION NATIVE INPUT} "invalid FIM request"
        }
        foreach key {media system template format thinking toolOptions} {
            if {[dict exists $request $key]} {
                throw {EXECUTION NATIVE INPUT} "FIM excludes media and render controls"
            }
        }
    }
    if {[dict exists $request media]} {
        validateMedia $request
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


##########
# ::tclllama::execution::native::validateObservation
#
# Description: Bound ordinary preselection observation before acquiring a model.
# Syntax: validateObservation request
# Arguments: request - Defaulted native envelope with validated maxTokens.
# Returns: Empty.
# Errors: EXECUTION NATIVE INPUT for invalid ranges or unsupported decoder paths.
# Side effects: None.
proc ::tclllama::execution::native::validateObservation {request} {
    set enabled [dict get $request logprobs]
    set top [dict get $request topLogprobs]
    if {$enabled ni {0 1} || ![regexp {^(0|[1-9][0-9]?)$} $top] || $top > 20 ||
            (!$enabled && $top != 0)} {
        throw {EXECUTION NATIVE INPUT} "invalid logprob observation controls"
    }
    if {$enabled} {
        if {[dict get $request operation] ni {generate chat} || [dict get $request preload] ||
                [dict get $request maxTokens] * (1 + $top) > 64} {
            throw {EXECUTION NATIVE INPUT} "unavailable or oversized logprob observation"
        }
        foreach key {suffix media thinking toolOptions} {
            if {[dict exists $request $key]} {
                throw {EXECUTION NATIVE INPUT} "logprob observation requires the ordinary decoder"
            }
        }
    }
    return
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
# Syntax: stream text ?selector?
# Arguments: text - A fragment from the native text buffer.
#    selector - Empty for plain text, 0 for content, 1 for reasoning.
# Returns: Empty.
# Errors: Propagates cancellation, credit and payload errors.
# Side effects: May block in the trusted transport callback.
# Processing flow: P1. Encode and check the fragment. P2. Publish scalar-aligned deltas.
# Execution cycle: Called by native generation or the thinking event callback in the worker.
proc ::tclllama::execution::native::stream {text {selector {}}} {
    variable frame
    # --- P1. Reserve the selector byte within the existing payload cap
    if {$selector eq {} && [dict exists $frame contentSelector]} {
        set selector [dict get $frame contentSelector]
    }
    set bytes [encoding convertto utf-8 $text]
    set length [string length $bytes]
    set capacity [expr {2048 - [string length $selector]}]
    if {$selector eq {} && $length > $capacity} {
        throw {EXECUTION PRODUCER LIMIT} "native UTF-8 fragment exceeds 2048 bytes"
    }
    # --- P2. Publish each UTF-8 segment under its own checkpoint and credit
    for {set start 0} {$start < $length} {set start $end} {
        set end [expr {min($length, $start + $capacity)}]
        if {$end < $length} {
            # Move the boundary back to the lead byte of a split scalar.
            while {[binary scan $bytes @${end}cu octet] && ($octet & 192) == 128} {
                incr end -1
            }
        }
        if {![phase beforeDelta]} {
            lassign [dict get $frame failure] message options
            return -options $options $message
        }
        set part [string range $bytes $start [expr {$end - 1}]]
        {*}[dict get $frame emit] delta [binary format a*a* $selector $part]
    }
    return
}

##########
# ::tclllama::execution::native::thinkingEvent
#
# Description: Convert N3 parser snapshots for text-only Qwen to append-only deltas.
# Syntax: thinkingEvent event
# Arguments: event - Native replace or done event for the current render plan.
# Returns: Empty.
# Errors: A retracted prefix, bad terminal, cancellation or credit failure aborts delivery.
# Side effects: Retains the last delivered prefixes and spends one credit per delta.
# Preconditions: Runs inside runScoped with a stream emitter in the worker interpreter.
# Processing flow: P1. Confirm both prefixes. P2. Deliver reasoning before content.
# Execution cycle: Invoked synchronously by generate_plan, including its final snapshot.
proc ::tclllama::execution::native::thinkingEvent {event} {
    variable frame
    if {[dict get $event event] eq "done"} {
        if {[dict get $event status] eq "cancelled"} {
            return
        }
        thinkingReason $event
    }

    # --- P1. Check both parser projections before delivering either suffix
    set next [dict get $event message]
    set previous [dict get $frame projection]
    foreach key {reasoning content} {
        set prefix [dict get $previous $key]
        if {$prefix ne [string range [dict get $next $key] 0 [expr {[string length $prefix] - 1}]]} {
            throw {EXECUTION PRODUCER NATIVE} "thinking parser revised a delivered prefix"
        }
    }
    if {[dict get $previous content] ne {} &&
            [dict get $previous reasoning] ne [dict get $next reasoning]} {
        throw {EXECUTION PRODUCER NATIVE} "thinking parser placed reasoning after content"
    }

    # --- P2. Preserve parser order without buffering a second pending transport delta
    foreach {key selector} {reasoning 1 content 0} {
        set start [string length [dict get $previous $key]]
        stream [string range [dict get $next $key] $start end] $selector
    }
    dict set frame projection [dict filter $next key reasoning content]
    return
}

##########
# ::tclllama::execution::native::thinkingReason
#
# Description: Map a complete N3 parse or budget truncation to the native text contract.
# Syntax: thinkingReason result
# Arguments: result - Settled generate_plan result or terminal event.
# Returns: Native stop or length reason.
# Errors: EXECUTION PRODUCER NATIVE for unverified framing or other incomplete results.
# Side effects: None.
proc ::tclllama::execution::native::thinkingReason {result} {
    if {[dict get $result status] eq "complete"} {
        return [dict get $result reason]
    }
    if {[dict get $result reason] in {token_limit context_limit requested_stop}} {
        return [dict get $result reason]
    }
    throw {EXECUTION PRODUCER NATIVE} "text plan generation did not complete its framing"
}


# ---------- Interpreter-owned native work ----------

##########
# ::tclllama::execution::native::jsonObjectGrammar
#
# Description: Use the pinned llama.cpp JSON object grammar for format json.
# Syntax: jsonObjectGrammar
# Arguments: None.
# Returns: GBNF for a JSON object with nested JSON values and bounded whitespace runs.
# Errors: None expected.
# Side effects: None.
# Dependencies: llama.cpp grammars/json.gbnf at the engine pin.
proc ::tclllama::execution::native::jsonObjectGrammar {} {
    return {
        root ::= object
        value ::= object | array | string | number | ("true" | "false" | "null") ws
        object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
        array ::= "[" ws (value ("," ws value)*)? "]" ws
        string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
        number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws
        ws ::= | " " | "\n" [ \t]{0,20}
    }
}

##########
# ::tclllama::execution::native::settledToolCalls
#
# Description: Assign conversation-local correlation IDs to strictly parsed calls.
# Syntax: settledToolCalls calls messages
# Arguments: calls - The complete N3 call list. messages - The supplied history.
# Returns: Ordered native records with ID, name and reversible UTF-8 JSON text.
# Errors: EXECUTION PRODUCER NATIVE if argument octets cannot round-trip.
# Side effects: None.
# Processing flow: P1. Reserve all history IDs. P2. Allocate unused IDs and copy arguments.
proc ::tclllama::execution::native::settledToolCalls {calls messages} {
    # --- P1. Reserve IDs even when a caller has selected the same prefix
    set used {}
    foreach message $messages {
        if {[dict exists $message toolCalls]} {
            foreach call [dict get $message toolCalls] {
                dict set used [dict get $call id] 1
            }
        }
    }

    # --- P2. Copy proven argument bytes into the UTF-8 worker envelope
    set settled {}
    set serial 0
    foreach call $calls {
        while {1} {
            set id call_[llength $messages]_[incr serial]
            if {![dict exists $used $id]} {
                break
            }
        }
        set bytes [dict get $call argumentsJson]
        set json [encoding convertfrom utf-8 $bytes]
        if {[encoding convertto utf-8 $json] ne $bytes} {
            throw {EXECUTION PRODUCER NATIVE} "tool arguments are not reversible UTF-8"
        }
        lappend settled [dict create id $id name [dict get $call name] argumentsJson $json]
    }
    return $settled
}

##########
# ::tclllama::execution::native::renderTextPlan
#
# Description: Select a trusted GGUF template and compile the effective text history.
# Syntax: renderTextPlan model messages request
# Arguments: model - Resident or disposable model handle. messages - Effective input history.
#    request - Validated text controls with system, template, thinking or tool options.
# Returns: Owned plan command, or empty for ordinary automatic fallback.
#    The caller must close any returned plan.
# Errors: EXECUTION PRODUCER INPUT for unsupported or invalid rendering controls.
#    Unexpected native failures propagate.
# Side effects: Acquires a transient render plan in the worker interpreter.
# Processing flow: P1. Resolve history and template precedence. P2. Render a plan.
proc ::tclllama::execution::native::renderTextPlan {model messages request} {
    # --- P1. Replace or clear the leading system turn when explicitly supplied
    set template default
    if {[dict exists $request template]} {
        set template [dict get $request template]
    }
    if {[dict exists $request system]} {
        if {[dict get [lindex $messages 0] role] eq "system"} {
            set messages [lrange $messages 1 end]
        }
        set system [dict get $request system]
        if {$system ne {}} {
            set messages [linsert $messages 0 [dict create role system content $system]]
        }
    }

    # --- P2. Bind the native template and its requested parser controls
    set optional [expr {[dict exists $request thinking] &&
        [dict get $request thinking] eq "auto" && ![dict exists $request toolOptions] &&
        ![dict exists $request system] && ![dict exists $request template]}]
    if {![llength [info commands ::llama::chat_render]]} {
        if {$optional} {
            return {}
        }
        throw {EXECUTION PRODUCER INPUT} "text template selection requires static common"
    }
    set renderOptions [dict create template $template]
    if {[dict exists $request toolOptions]} {
        set renderOptions [dict merge $renderOptions [dict get $request toolOptions] {rejectSpecialData 1}]
    }
    if {[dict exists $request thinking]} {
        dict set renderOptions thinking [dict get $request thinking]
    }
    try {
        return [dict get [llama::chat_render $model $messages -options $renderOptions] plan]
    } trap {TCLLLAMA ADVANCED} {message options} {
        if {[lindex [dict get $options -errorcode] end] in {INPUT TEMPLATE UNSUPPORTED LIMIT JSON}} {
            if {$optional} {
                return {}
            }
            throw {EXECUTION PRODUCER INPUT} "invalid text template or history"
        }
        return -options $options $message
    }
}

##########
# ::tclllama::execution::native::resourceOptions
#
# Description: Overlay trusted owner resource options on historical defaults.
# Syntax: resourceOptions resident target defaults ?maxContext? ?explicitContext?
# Arguments: resident - Whether a resident recipe is in use. target - Binding
#    name. defaults - Historical native options. maxContext - Existing ceiling
#    for a binding that takes n_ctx in its options.
# Returns: A native options dictionary in the original order when no options exist.
# Errors: EXECUTION PRODUCER INPUT when a resolved context exceeds the ceiling.
# Side effects: None.
proc ::tclllama::execution::native::resourceOptions {resident target defaults {maxContext {}}
        {explicitContext 0}} {
    if {!$resident} {
        return $defaults
    }
    set resolved [::tclllama::resident::recipeOptions $target]
    if {$explicitContext} {
        dict unset resolved n_ctx
    } elseif {$maxContext ne {} && [dict exists $resolved n_ctx]} {
        set capacity [dict get $resolved n_ctx]
        if {![string is integer -strict $capacity] || $capacity > $maxContext ||
                $capacity <= [dict get $defaults max_tokens]} {
            throw {EXECUTION PRODUCER INPUT} "resolved context exceeds the authorized limits"
        }
    }
    return [dict merge $defaults $resolved]
}

##########
# ::tclllama::execution::native::inferTextPlan
#
# Description: Run one N2 plan through N3 and adapt its result to the text envelope.
# Syntax: inferTextPlan plan request sampling resident loadUs
# Arguments: plan - Borrowed render plan. request and sampling - Validated controls.
#    resident - Boolean indicating a model lease. loadUs - Model acquisition microseconds.
# Returns: Native text result with separate reasoning, settled calls and optional telemetry.
# Errors: Invalid plan and context capacity become producer input errors.
#    Callback, native and framing failures propagate.
# Side effects: Runs a disposable decoder and may publish credited deltas.
# Dependencies: Static common and runScoped's checkpoint and emitter frame.
# Processing flow: P1. Run the plan. P2. Project its settled output and metrics.
proc ::tclllama::execution::native::inferTextPlan {plan request sampling resident loadUs} {
    variable frame
    # --- P1. Execute with the existing text service bounds and checkpoint hooks
    set options [dict create n_ctx [dict get $request textContext] n_batch 128 n_ubatch 32 n_threads 1 diagnostics 1 \
        max_tokens [dict get $request maxTokens] sampling $sampling]
    set options [resourceOptions $resident generate_plan $options [dict get $request textContext] \
        [dict exists $request explicitContext]]
    dict set options stops [dict get $request stops]
    dict set options report_requested_stop 1
    if {[dict exists $request fitContext]} {
        dict set options fit_context 1
    }
    set toolMode [dict exists $request toolOptions]
    if {$toolMode && [dict get [$plan info] capabilities structured] ne "supported"} {
        dict set options tokenization flatSpecial
    }
    set switches {}
    if {[dict get $request stream] && !$toolMode} {
        dict set frame projection {reasoning {} content {}}
        lappend switches -events [namespace current]::thinkingEvent
    }
    try {
        set result [llama::generate_plan $plan -options $options \
            -control [namespace current]::control {*}$switches]
    } trap {TCLLLAMA ADVANCED GENERATE} {message details} {
        if {[lindex [dict get $details -errorcode] end] in {INPUT UNSUPPORTED LIMIT}} {
            throw {EXECUTION PRODUCER INPUT} "invalid text plan or prompt capacity"
        }
        return -options $details $message
    }

    # --- P2. Account for the context retired by N3 and map its native metrics
    set timing [dict get $result diagnostics]
    if {$resident && [dict exists $result prefill n_threads]} {
        ::tclllama::resident::contextEvent contextCreates [dict get $timing context_create_us]
        ::tclllama::resident::contextEvent contextFrees
    }
    if {[dict get $result status] eq "cancelled" && [dict exists $frame failure]} {
        lassign [dict get $frame failure] message details
        return -options $details $message
    }
    set reason [thinkingReason $result]
    set message [dict get $result message]
    set reply [dict create type text result [dict create reason $reason \
        output [dict get $message content] reasoning [dict get $message reasoning]]]
    if {$toolMode && [dict get $result status] eq "complete" &&
            [llength [dict get $message toolCalls]]} {
        dict set reply result toolCalls [settledToolCalls [dict get $message toolCalls]             [dict get $request messages]]
    }
    if {$toolMode && [dict get $request stream]} {
        stream [dict get $message reasoning] 1
        stream [dict get $message content] 0
    }
    if {[dict get $request metrics]} {
        dict set reply loadUs $loadUs
        dict set reply telemetry [dict create n_eval [dict get $result prefill text_tokens] \
            n_gen [dict get $result generated_tokens] \
            t_eval_ms [expr {[dict get $timing prefill_us] / 1000.0}] \
            t_gen_ms [expr {[dict get $timing generation_us] / 1000.0}]]
    }
    return $reply
}

##########
# ::tclllama::execution::native::visualMessages
#
# Description: Decode request media and create ordered N4 user parts.
# Syntax: visualMessages request checkpointCmd imagesName
# Arguments: request - Validated visual request. checkpointCmd - X1 cancellation prefix.
#    imagesName - Caller-owned list collecting live image handles.
# Returns: Ordered native history. Each image array precedes its message text.
# Errors: EXECUTION PRODUCER INPUT for malformed Base64 or invalid image data.
# Side effects: Transfers every created image handle into the caller's cleanup list.
proc ::tclllama::execution::native::visualMessages {request checkpointCmd imagesName} {
    upvar 1 $imagesName images
    set history [list [dict create role user content [dict get $request text]]]
    if {[dict exists $request messages]} {
        set history [dict get $request messages]
    }
    dict for {index encoded} [dict get $request media] {
        set message [lindex $history $index]
        set parts {}
        foreach value $encoded {
            {*}$checkpointCmd
            if {[catch {binary decode base64 -strict $value} bytes] ||
                    [binary encode base64 $bytes] ne $value} {
                throw {EXECUTION PRODUCER INPUT} "expected canonical Base64 image data"
            }
            try {
                set image [llama::image_create encoded $bytes]
            } trap {TCLLLAMA VISION} {messageText details} {
                if {[lindex [dict get $details -errorcode] end] in {INPUT FORMAT LIMIT}} {
                    throw {EXECUTION PRODUCER INPUT} "invalid or oversized image data"
                }
                return -options $details $messageText
            }
            lappend images $image
            lappend parts [dict create type image image $image]
        }
        lappend parts [dict create type text text [dict get $message content]]
        lset history $index [dict create role user parts $parts]
    }
    return $history
}

##########
# ::tclllama::execution::native::inferVisual
#
# Description: Run N4 with a protected disposable projector and an X2 weight lease.
# Syntax: inferVisual request residentToken checkpointCmd
# Arguments: request - Validated visual request. residentToken - Exclusive X2 lease stamp.
#    checkpointCmd - Trusted X1 cancellation prefix.
# Returns: Text result and native evaluation telemetry for the HTTP projector.
# Errors: Rejected media or prompt capacity, unavailable artifacts and native failures propagate.
# Side effects: Opens and releases job-local images, projector and render plan in this worker.
# Processing flow: P1. Decode media and authenticate the projector. P2. Acquire and run N4.
#    P3. Release visual work before emitting settled text under X1 credit.
proc ::tclllama::execution::native::inferVisual {request residentToken checkpointCmd} {
    set recipe [::tclllama::resident::projectorRecipe]
    if {$recipe eq {}} {
        throw {EXECUTION PRODUCER INPUT} "the selected owner has no authorized projector"
    }
    set images {}
    set protection {}
    set model {}
    set projector {}
    set plan {}
    try {
        # --- P1. Decode media and authenticate the projector under its catalog lock
        set messages [visualMessages $request $checkpointCmd images]
        package require -exact tclllama::catalog 0.1.0
        set path [dict get $recipe path]
        set identity [dict get $recipe identity]
        set protection [::tclllama::catalog::protectBlob [dict get $recipe store] [lindex $identity 1]]
        set stamp [::tclllama::resident::fileStamp $path]
        if {[dict get [::tclllama::resident::identify $path] identity] ne $identity} {
            throw {RESIDENT ARTIFACT} "projector bytes no longer match the authorized identity"
        }
        {*}$checkpointCmd

        # --- P2. Borrow the weights and run a fresh ordered N4 plan
        set previousCreates [::tclllama::resident::modelLoadCount]
        set began [clock clicks -microseconds]
        set model [::tclllama::resident::acquire $residentToken $checkpointCmd]
        set loadUs 0
        if {$previousCreates != [::tclllama::resident::modelLoadCount]} {
            set loadUs [expr {[clock clicks -microseconds] - $began}]
        }
        if {[::tclllama::resident::fileStamp $path] ne $stamp} {
            throw {RESIDENT ARTIFACT} "projector file changed before load"
        }
        set projector [llama::projector_open $model $path \
            -options [resourceOptions 1 projector_open {threads 2}]]
        if {[::tclllama::resident::fileStamp $path] ne $stamp} {
            throw {RESIDENT ARTIFACT} "projector file changed during load"
        }
        {*}$checkpointCmd
        set sampling [dict create temperature [dict get $request temperature] \
            seed [dict get $request seed] top_k [dict get $request topK] top_p [dict get $request topP]]
        set options [dict create n_ctx 2048 n_batch 128 n_ubatch 128 n_threads 2 \
            max_tokens [dict get $request maxTokens] sampling $sampling]
        if {[dict exists $request explicitContext]} {
            dict set options n_ctx [dict get $request textContext]
            if {[dict get $options n_ctx] > [dict get [llama::info $model] model n_ctx_train]} {
                throw {EXECUTION PRODUCER INPUT} "visual context exceeds model training capacity"
            }
        }
        set options [resourceOptions 1 generate_plan $options 2048 \
            [dict exists $request explicitContext]]
        dict set options stops [dict get $request stops]
        dict set options report_requested_stop 1
        if {[dict exists $request fitContext]} {
            dict set options fit_context 1
        }
        try {
            set plan [dict get [llama::chat_render $model $messages] plan]
            set result [llama::generate_plan $plan -projector $projector -options $options \
                -control [namespace current]::control]
        } trap {TCLLLAMA ADVANCED} {message details} {
            if {[lindex [dict get $details -errorcode] end] in {INPUT TEMPLATE UNSUPPORTED LIMIT}} {
                throw {EXECUTION PRODUCER INPUT} "invalid visual prompt or context capacity"
            }
            return -options $details $message
        }
        set timing [dict get $result diagnostics]
        if {[dict exists $result prefill n_threads]} {
            ::tclllama::resident::contextEvent contextCreates [dict get $timing context_create_us]
            ::tclllama::resident::contextEvent contextFrees
        }
        {*}$checkpointCmd
        set reason [thinkingReason $result]
        set output [dict get $result message content]
    } finally {
        # --- P3. Retire the native resources before any wait for HTTP credit
        if {$plan ne {}} {
            $plan close
        }
        if {$projector ne {}} {
            $projector close
        }
        if {$model ne {}} {
            ::tclllama::resident::release $residentToken
        }
        if {$protection ne {}} {
            close $protection
        }
        foreach image [lreverse $images] {
            $image close
        }
    }
    if {[dict get $request stream]} {
        stream $output 0
    }
    return [dict create type text result [dict create reason $reason output $output reasoning {}] \
        loadUs $loadUs telemetry [dict create n_eval [dict get $result prefill text_tokens] \
            n_gen [dict get $result generated_tokens] \
            t_eval_ms [expr {([dict get $timing prefill_us] + [dict get $timing encode_us]) / 1000.0}] \
            t_gen_ms [expr {[dict get $timing generation_us] / 1000.0}]]]
}

##########
# ::tclllama::execution::native::inferFim
#
# Description: Run the N5B single-file PSM decoder with a disposable context.
# Syntax: inferFim model request sampling resident loadUs
# Arguments: model - Live owner-local model. request - Validated FIM request.
#    sampling - Ordinary native sampler settings. resident - Whether the model is leased.
#    loadUs - Model acquisition time in microseconds.
# Returns: Text result containing insertion only and native work counters.
# Errors: Incompatible model or prompt becomes EXECUTION PRODUCER INPUT. Invalid
#    insertion UTF-8, native errors and cancellation propagate as producer failures.
# Side effects: Records completed context lifetime and may emit text under X1 credit.
# Dependencies: The N5B binding and the strict JSON UTF-8 validator.
# Processing flow: P1. Decode the independently framed literals. P2. Deliver the insertion.
proc ::tclllama::execution::native::inferFim {model request sampling resident loadUs} {
    package require -exact tclllama::json 0.1.0
    # --- P1. Give the whole frame and the output reserve to N5B
    set capacity [expr {min([dict get $request textContext], [dict get [llama::info $model] model n_ctx_train])}]
    set options [dict create n_ctx $capacity n_batch 128 n_ubatch 32 n_threads 1 \
        max_tokens [dict get $request maxTokens] sampling $sampling]
    set options [resourceOptions $resident fim_generate $options $capacity \
        [dict exists $request explicitContext]]
    dict set options stops [dict get $request stops]
    if {[dict exists $request fitContext]} {
        dict set options fit_context 1
    }
    try {
        set result [llama::fim generate $model [dict get $request text] [dict get $request suffix] \
            -options $options -control [namespace current]::control]
    } trap {TCLLLAMA ADVANCED FIM} {message details} {
        if {[lindex [dict get $details -errorcode] end] in {INPUT UNSUPPORTED LIMIT}} {
            throw {EXECUTION PRODUCER INPUT} "invalid FIM model, literals or context capacity"
        }
        return -options $details $message
    }
    set timing [dict get $result telemetry]
    if {$resident && [dict exists $result prefill n_ctx]} {
        ::tclllama::resident::contextEvent contextCreates [dict get $timing context_create_us]
        ::tclllama::resident::contextEvent contextFrees
    }

    # --- P2. Keep binary pieces intact until the insertion is complete
    set bytes [dict get $result insertion]
    if {[::tclllama::json::utf8Prefix $bytes] != [string length $bytes]} {
        throw {EXECUTION PRODUCER OUTPUT} "FIM insertion is not complete UTF-8"
    }
    set output [encoding convertfrom utf-8 $bytes]
    if {[dict get $request stream]} {
        stream $output 0
    }
    return [dict create type text result [dict create reason [dict get $result reason] output $output \
        reasoning {}] loadUs $loadUs telemetry [dict create n_eval [dict get $result prefill rows] \
            n_gen [dict get $result generated_tokens] \
            t_eval_ms [expr {[dict get $timing prefill_us] / 1000.0}] \
            t_gen_ms [expr {[dict get $timing generation_us] / 1000.0}]]]
}


##########
# ::tclllama::execution::native::infer
#
# Description: Execute with fresh work handles and optional resident weights.
# Syntax: infer request residentToken checkpointCmd
# Arguments: request - Validated operation. residentToken - Empty or a lease stamp.
#    checkpointCmd - Trusted cancellation prefix.
# Returns: Type-tagged result, with optional timing and context telemetry.
# Errors: Propagates binding failure and callback cancellation.
# Side effects: Releases work resources before returning a lease.
# Processing flow: P1. Select sampling and acquire weights. P2. Preload or
#    run one operation with a fresh context and an optional transient render plan.
#    P3. Release work resources.
proc ::tclllama::execution::native::infer {request residentToken checkpointCmd} {
    # --- P1. Own disposable weights or borrow interpreter-local resident weights
    set operation [dict get $request operation]
    set text [dict get $request text]
    set maxTokens [dict get $request maxTokens]
    set stops [dict get $request stops]
    set sampling [dict create temperature [dict get $request temperature] \
        seed [dict get $request seed]]
    if {$operation in {generate chat}} {
        dict set sampling top_k [dict get $request topK]
        dict set sampling top_p [dict get $request topP]
    }
    if {[dict exists $request sampling]} {
        set sampling [dict merge $sampling [dict get $request sampling]]
    }
    if {[dict exists $request format]} {
        set format [dict get $request format]
        if {$format eq "json"} {
            dict set sampling grammar [jsonObjectGrammar]
        } else {
            dict set sampling json_schema $format
        }
    }
    set contextOptions {n_threads 1 n_threads_batch 1 n_batch 128 n_ubatch 32}
    set loadMode [expr {[dict get $request loadMode] eq "mapped" ? 1 : 0}]
    set modelOptions [dict create n_gpu_layers 0 load_mode $loadMode]
    set resident [expr {$residentToken ne {}}]
    set began [clock clicks -microseconds]
    set trackLoad [expr {$resident && ([dict get $request metrics] || [dict get $request preload] ||
                    [dict exists $request texts])}]
    if {$trackLoad} {
        set previousCreates [::tclllama::resident::modelLoadCount]
    }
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
        set loadUs [expr {[clock clicks -microseconds] - $began}]
        if {$trackLoad && $previousCreates == [::tclllama::resident::modelLoadCount]} {
            set loadUs 0
        }
        if {[dict get $request preload]} {
            return [dict create type preload loadUs $loadUs]
        }
        if {[dict exists $request textContext]} {
            set capacity [dict get $request textContext]
            if {($capacity > 512 || [dict exists $request explicitContext]) && $capacity > [dict get [llama::info $model] model n_ctx_train]} {
                throw {EXECUTION PRODUCER INPUT} "text context exceeds model training capacity"
            }
        }
        if {[dict exists $request suffix]} {
            return [inferFim $model $request $sampling $resident $loadUs]
        }
        if {$operation eq "embed"} {
            if {[dict exists $request texts]} {
                dict set contextOptions n_seq_max 2
                dict set contextOptions n_batch 256
                dict set contextOptions n_ubatch 256
            } else {
                dict set contextOptions pooling_type mean
            }
            set began [clock clicks -microseconds]
            set embeddingOptions [resourceOptions $resident embedding_context_create $contextOptions]
            set context [llama::embedding_context_create $model 512 -options $embeddingOptions]
            set contextUs [expr {[clock clicks -microseconds] - $began}]
            if {$resident} {
                ::tclllama::resident::contextEvent contextCreates $contextUs
            }
            if {[dict exists $request texts]} {
                return [embedBatch $request $context $loadUs $contextUs]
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
        if {[dict exists $request messages]} {
            set messages [dict get $request messages]
        }
        set framed [expr {[dict exists $request thinking] || [dict exists $request toolOptions]}]
        set override [expr {[dict exists $request system] || [dict exists $request template]}]
        if {$framed || $override} {
            set plan [renderTextPlan $model $messages $request]
        }
        if {$plan ne {}} {
            if {[dict exists $request toolOptions] || ([dict exists $request thinking] &&
                    ([dict get $request thinking] ne "auto" ||
                     [dict get [$plan info] capabilities thinking] eq "supported"))} {
                return [inferTextPlan $plan $request $sampling $resident $loadUs]
            }
            if {!$override} {
                $plan close
                set plan {}
            }
        }
        if {$plan ne {}} {
            try {
                set ids [dict get [$plan tokenize -policy structured] tokenIds]
            } trap {TCLLLAMA ADVANCED} {message details} {
                if {[lindex [dict get $details -errorcode] end] in {INPUT TEMPLATE UNSUPPORTED LIMIT}} {
                    throw {EXECUTION PRODUCER INPUT} "invalid text template or history"
                }
                return -options $details $message
            }
            if {![llength $ids] || (![dict exists $request fitContext] &&
                    [llength $ids] > $capacity - $maxTokens)} {
                throw {EXECUTION PRODUCER INPUT} "rendered prompt exceeds text context capacity"
            }
            $plan close
            set plan {}
        }
        if {$framed} {
            variable frame
            dict set frame contentSelector 0
        }
        set began [clock clicks -microseconds]
        set context [llama::context_create $model $capacity \
            -options [resourceOptions $resident context_create $contextOptions]]
        if {$resident} {
            ::tclllama::resident::contextEvent contextCreates \
                [expr {[clock clicks -microseconds] - $began}]
        }
        set switches [list -max_tokens $maxTokens -details true -options $sampling \
            -control [namespace current]::control -stop_ids [dict get $request stopIds]]
        if {[dict exists $request fitContext]} {
            lappend switches -fit_context true
        }
        if {$stops ne {}} {
            lappend switches -stops $stops
        }
        if {[dict get $request logprobs]} {
            lappend switches -logprobs true -top_logprobs [dict get $request topLogprobs]
        }
        if {[dict get $request stream]} {
            lappend switches -callback [namespace current]::stream
        }
        if {$override} {
            set result [llama::generate $context {} -prompt_ids $ids {*}$switches]
        } elseif {$operation eq "chat" || [dict get $request render]} {
            set result [llama::chat $context $messages {*}$switches]
        } else {
            set result [llama::generate $context $text {*}$switches]
        }
        set reply [dict create type text result $result]
        if {[dict get $request metrics]} {
            dict set reply loadUs $loadUs
            dict set reply telemetry [dict get [llama::info $context] telemetry]
        }
        return $reply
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
# ::tclllama::execution::native::embedBatch
#
# Description: Evaluate the bounded service batch with model pooling and L2 normalization.
# Syntax: embedBatch request context loadUs contextUs
# Arguments: request - Validated embedding batch. context - Fresh embedding handle.
#    loadUs and contextUs - Owner acquisition and context creation in microseconds.
# Returns: Typed result with ordered Float32LE bytes in one base64 field and native metrics.
# Errors: TCLLLAMA EMBEDDING DIMENSIONS for unavailable widths. Binding errors propagate.
# Side effects: Temporarily uses native context memory during evaluation.
# Dependencies: Tcl-Llama binding with batch embedding support.
# Processing flow: P1. Check the model width. P2. Evaluate and pack ordered vectors.
proc ::tclllama::execution::native::embedBatch {request context loadUs contextUs} {
    # --- P1. Check the actual output width before native evaluation
    set modelInfo [dict get [llama::info $context] model]
    set width [dict get $modelInfo n_embd_out]
    set dimensions [dict get $request dimensions]
    if {$width < 1 || $width > 768} {
        throw {TCLLLAMA EMBEDDING DIMENSIONS} "unsupported embedding dimensions"
    }
    if {$dimensions != 0 && $dimensions != $width} {
        if {$width != 768 || $dimensions ni {64 128 256 512} ||
                ![dict exists $modelInfo name] ||
                [dict get $modelInfo name] ne "nomic-embed-text-v1.5" ||
                [dict get $modelInfo architecture] ne "nomic-bert"} {
            throw {TCLLLAMA EMBEDDING DIMENSIONS} "unsupported embedding dimensions"
        }
        set width $dimensions
    }

    # --- P2. Evaluate once and preserve the binary vector representation
    set details [llama::embed_batch $context [dict get $request texts] -format f32le \
        -details 1 -normalize l2 -dimensions $width -max_input_tokens 128 \
        -truncate [dict get $request truncate]]
    set vectors [dict get $details output]
    set data [binary format [string repeat a* [llength $vectors]] {*}$vectors]
    return [dict create type embeddingBatch format f32le count [llength $vectors] \
        width $width data [binary encode base64 $data] loadUs $loadUs contextUs $contextUs \
        telemetry [dict get $details telemetry]]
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
    if {$residentToken eq {} &&
            ([dict get $request preload] || [dict exists $request media])} {
        throw {EXECUTION NATIVE INPUT} "preload and HTTP visual inference require resident weights"
    }
    if {[dict get $request stream] && ![llength $emitCmd]} {
        throw {EXECUTION NATIVE INPUT} "stream mode requires an emit prefix"
    }
    package require -exact tclllama 0.1.0
    # --- P2. Reconcile callback failures before returning and clear the frame
    set frame [dict create checkpoint $checkpointCmd emit $emitCmd stages {}]
    try {
        set operation [expr {[dict exists $request media] ? "inferVisual" : "infer"}]
        set invocation [list [namespace current]::$operation $request $residentToken $checkpointCmd]
        set signalWords {}
        if {$correlation ne {}} {
            lappend signalWords $correlation
        }
        set result [llama::execution_scope [namespace current]::phase $invocation {*}$signalWords]
        if {[dict exists $frame failure]} {
            lassign [dict get $frame failure] message options
            return -options $options $message
        }
        set limit [expr {[dict exists $request textContext] && [dict exists $request maxTokens]
            ? [resultLimit [dict get $request maxTokens]] : 16384}]
        if {[string length [pack $result]] > $limit} {
            throw {EXECUTION PRODUCER LIMIT} "native result exceeds its byte budget"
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
    # Errors: Propagates cancellation and limits. Classifies embedding capacity
    #    and dimension errors and unsupported schemas as producer input failures.
    #    Reports other native failures with a Tcl code and bounded diagnostic.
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
        } trap {TCLLLAMA EMBEDDING} {message options} {
            throw {EXECUTION PRODUCER INPUT} "invalid embedding input"
        } trap {TCLLLAMA GENERATION BUDGET} {message options} {
            throw {EXECUTION PRODUCER INPUT} "prompt and output exceed text context"
        } trap {TCLLLAMA GENERATION SCHEMA} {message options} {
            throw {EXECUTION PRODUCER INPUT} "unsupported JSON Schema"
        } trap {EXECUTION PRODUCER} {message options} {
            return -options $options $message
        } on error {message options} {
            set diagnostic [dict create code [lrange [dict get $options -errorcode] 0 5] \
                message [string range $message 0 159]]
            throw {EXECUTION PRODUCER NATIVE} $diagnostic
        }
    }
}
