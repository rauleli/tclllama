# ========================================================================
# server_inference.tcl
# Project: Tcl-Llama
# Module: Local inference routes
# License: See LICENSE.
# Description: Bind authorized catalog recipes and project X1 events to HTTP JSON.
# Public API: None. Sourced by server.tcl.
# Dependencies: Tcl 8.6, application, catalog, resident and native execution packages.
# Files: Reads catalog manifests, descriptors and extended text metadata during startup.
# Configuration: See SERVER.md for model authorization and resource settings.
# Lifecycle: The server owns the fixed routing table; X1 and X2 own work and weights.
# Restrictions: Linux CPU, loopback, closed text and visual profiles.
# ========================================================================

##########
##########
## Namespace: ::tclllama::server::inference
## Description: Adapt the generate, chat, embed and ps contracts to application and X1/X2.
## Public API: None.
## Internal groups: Cold configuration, typed inputs and response projection.
## State: Uses the parent namespace's per-service registry.
## Dependencies: Catalog normalization and resolution, application and X1/X2.
## Lifecycle: Routes are configured before listen and share the parent lifecycle.
## Restrictions: Request callbacks use copied data in the listener interpreter.
namespace eval ::tclllama::server::inference {}

##########
# ::tclllama::server::inference::configure
#
# Description: Resolve explicitly authorized names into cold digest-backed owners.
# Syntax: configure settings
# Arguments: settings - Validated server configuration with a nonempty model list.
# Returns: Dict of public selectors, Thread owner specs and X2 policy settings.
# Errors: SERVER CONFIG for an unsupported recipe or owner count; catalog errors propagate.
# Side effects: Reads local manifests, bounded configuration data and optional GGUF metadata.
# Processing flow: P1. Open the configured store. P2. Resolve and deduplicate recipes.
#    P3. Return limits for the single local executor.
proc ::tclllama::server::inference::configure {settings} {
    # --- P1. Select one operator-provided local store
    package require -exact tclllama::catalog 0.1.0
    package require -exact tclllama::resident 0.1.0
    package require -exact tclllama::execution::native 0.1.0
    package require -exact tclllama::profile 0.1.0
    set store [::tclllama::catalog::openStore [dict get $settings catalogRoot] {} \
        [dict get $settings catalogLayout]]
    set models {}
    set owners {}
    set profiles {}
    set byPair {}
    set visualOwners 0
    set profile {privateBytes 67108864 contextBytes 16777216 kvBytes 16777216
        scratchBytes 33554432 acquireBytes 33554432 threads 1 deviceBytes 0}
    set executionProfile [dict merge {n_gpu_layers 0 n_threads 1 n_threads_batch 1
        n_batch 128 n_ubatch 32} [dict get $settings executionProfile]]
    if {[catch {::tclllama::profile::check $executionProfile} executionProfile]} {
        throw {SERVER CONFIG} "invalid execution profile"
    }
    set loadOptions [::tclllama::profile::resolve $executionProfile model_load]
    set gpuLayers [dict get $loadOptions n_gpu_layers]
    if {![string is entier -strict $gpuLayers] || $gpuLayers < -1} {
        throw {SERVER CONFIG} "n_gpu_layers must be -1 or a nonnegative integer"
    }
    set selectedDevices {}
    set deviceMemory {}
    if {$gpuLayers != 0} {
        if {![dict exists $loadOptions devices] || [llength [dict get $loadOptions devices]] != 1 ||
                [dict get $settings gpuMiB] < 1} {
            throw {SERVER CONFIG} "GPU execution requires one device and a positive gpuMiB budget"
        }
        package require -exact tclllama 0.1.0
        set inventory [llama::devices]
        set selectedDevices [dict get $loadOptions devices]
        set selected [lindex $selectedDevices 0]
        if {![string is entier -strict $selected] || $selected < 0} {
            throw {SERVER CONFIG} "GPU device must be a nonnegative process-local index"
        }
        set found 0
        foreach device $inventory {
            if {[dict get $device index] == $selected && [dict get $device type] eq "gpu"} {
                set found 1
                dict set deviceMemory total [dict get $device memory_total]
                dict set deviceMemory free [dict get $device memory_free]
            }
        }
        if {!$found || 1048576 * [dict get $settings gpuMiB] > [dict get $deviceMemory free]} {
            throw {SERVER CONFIG} "selected GPU is unavailable or its authorized budget exceeds free VRAM"
        }
    } elseif {[dict exists $loadOptions devices] || [dict get $settings gpuMiB]} {
        throw {SERVER CONFIG} "CPU execution cannot reserve a GPU device or VRAM"
    }
    set resolvedOptions [dict create]
    foreach target {model_load context_create embedding_context_create generate_plan fim_generate projector_open} {
        dict set resolvedOptions $target [::tclllama::profile::resolve $executionProfile $target]
    }
    # X1 sizes the encoder batch and its sequences together for each operation.
    dict set resolvedOptions embedding_context_create [dict remove \
        [dict get $resolvedOptions embedding_context_create] n_batch n_ubatch n_seq_max]
    foreach key {n_threads n_threads_batch projector_threads} {
        if {[dict exists $executionProfile $key] &&
                (![string is entier -strict [dict get $executionProfile $key]] ||
                [dict get $executionProfile $key] < 1)} {
            throw {SERVER CONFIG} "$key must be a positive integer"
        }
    }

    # --- P2. Resolve descriptors without reading or probing model weights
    foreach name [dict get $settings models] {
        set normalized [::tclllama::catalog::normalize $name]
        set canonical [dict get $normalized canonical]
        if {$canonical eq {} || [dict exists $models $canonical]} {
            throw {SERVER CONFIG} "expected distinct named model selectors"
        }
        set record [::tclllama::catalog::inspect $store $name]
        set weights {}
        set projectors {}
        foreach component [dict get $record components] {
            switch -- [dict get $component role] {
                weights {lappend weights $component}
                projector {lappend projectors $component}
                config - template - license - parameters - system - messages {}
                default {throw {SERVER CONFIG} "unsupported resident model component"}
            }
        }
        if {[dict get $record status] ne "valid" || [llength $weights] != 1} {
            throw {SERVER CONFIG} "expected one valid authorized weight component"
        }
        set weight [lindex $weights 0]
        set digest [dict get $weight digest]
        set size [dict get $weight size]
        set recipe [::tclllama::resident::catalogRecipe $store $digest $size mapped $resolvedOptions]
        set projectorDigest {}
        set contextLength [dict get $settings textContext]
        set estimate $profile
        set activeThreads [dict get $executionProfile n_threads]
        set batchThreads $activeThreads
        if {[dict exists $executionProfile n_threads_batch]} {
            set batchThreads [dict get $executionProfile n_threads_batch]
        }
        dict set estimate threads [expr {max($activeThreads, $batchThreads)}]
        if {[llength $projectors]} {
            if {[llength $projectors] != 1} {
                throw {SERVER CONFIG} "expected exactly one authorized projector"
            }
            set descriptor [lindex $projectors 0]
            set projectorDigest [dict get $descriptor digest]
            dict set recipe projector [visualRecipe $store $digest $descriptor]
            set contextLength 2048
            # Charge the disposable projector, codec heap and MTMD work under the active lease.
            dict set estimate scratchBytes [expr {384 * 1048576 + [dict get $descriptor size]}]
            dict set estimate contextBytes 33554432
            dict set estimate kvBytes 33554432
        }
        set pair [list $digest $projectorDigest]
        if {![dict exists $byPair $pair]} {
            set owner resident[expr {[dict size $owners] + 1}]
            dict set byPair $pair $owner
            dict set owners $owner [::tclllama::resident::ownerSpec $recipe $owner]
            if {$projectorDigest ne {}} {
                set projectorThreads 2
                if {[dict exists $executionProfile projector_threads]} {
                    set projectorThreads [dict get $executionProfile projector_threads]
                }
                dict set estimate threads [expr {max($activeThreads, $batchThreads) + $projectorThreads}]
                incr visualOwners
            }
            if {[dict get $settings textContext] > 512} {
                set estimate [textEstimate $recipe $estimate [dict get $settings textContext]]
            }
            if {$gpuLayers != 0} {
                set layerCount [modelLayerCount $recipe]
                set fraction [expr {$gpuLayers < 0 ? 1.0 : min(1.0, double($gpuLayers) / $layerCount)}]
                set weights [expr {wide(ceil($size * $fraction))}]
                set kv [dict get $estimate kvBytes]
                if {[dict exists $resolvedOptions context_create offload_kqv] &&
                        ![dict get $resolvedOptions context_create offload_kqv]} {
                    set kv 0
                }
                dict set estimate deviceBytes [expr {$weights + $kv + 1073741824}]
            }
            dict set profiles $owner $estimate
        }
        set identity [dict get $record identity]
        set manifest [dict get $identity manifestDigest]
        set shortName [::tclllama::catalog::displayName $normalized]
        dict set models $canonical [dict create owner [dict get $byPair $pair] \
            name $shortName digest $manifest size $size visual [expr {$projectorDigest ne {}}] \
            contextLength $contextLength estimatedVram [dict get $profiles [dict get $byPair $pair] deviceBytes]]
    }

    # --- P3. Apply X2 admission estimates to these owners
    set workers [dict get $settings workers]
    if {[dict size $owners] > $workers} {
        throw {SERVER CONFIG} "workers is smaller than the authorized recipe set"
    }
    set threadLimit [dict get $settings threadBudget]
    if {!$threadLimit} {
        set threadLimit [expr {$workers + $visualOwners}]
    }
    set limits [dict create memoryBytes [expr {1048576 * [dict get $settings residentMiB]}] \
        deviceBytes [expr {1048576 * [dict get $settings gpuMiB]}] \
        marginBytes 33554432 threads $threadLimit residents [dict get $settings residentCount] acquisitions 1]
    set policy [dict create profiles $profiles limits $limits ttl 300000]
    return [dict create models $models owners $owners policy $policy visual [expr {$visualOwners > 0}]]
}

##########
# ::tclllama::server::inference::modelLayerCount
#
# Description: Read the layer count needed to estimate delegated model weights.
# Syntax: modelLayerCount recipe
# Arguments: recipe - Verified local catalog recipe.
# Returns: Positive transformer layer count from GGUF metadata.
# Errors: SERVER CONFIG when architecture metadata is unavailable or invalid.
# Side effects: Opens and closes a metadata-only GGUF handle.
proc ::tclllama::server::inference::modelLayerCount {recipe} {
    set handle {}
    try {
        set handle [llama::gguf_open [dict get $recipe path]]
        set fields [::tclllama::catalog::administrativeGgufFields $handle]
        set arch [dict get $fields general.architecture value]
        set count [dict get $fields $arch.block_count value]
        if {![string is integer -strict $count] || $count < 1} {
            error "invalid GGUF block count"
        }
        return $count
    } on error {message options} {
        throw {SERVER CONFIG} "GPU delegation requires a valid GGUF layer count"
    } finally {
        if {$handle ne {}} {
            llama::gguf_close $handle
        }
    }
}

##########
# ::tclllama::server::inference::textEstimate
#
# Description: Admit an extended CPU context against the GGUF and the X2 ledger.
# Syntax: textEstimate recipe estimate length
# Arguments: recipe - Authorized weight path. estimate - Existing charges for this owner.
#    length - Requested aligned text positions above the historical floor.
# Returns: Per-owner maxima for disposable text and any other authorized operation.
# Errors: SERVER CONFIG for missing, inconsistent or insufficient model declarations.
# Side effects: Reads local GGUF metadata without mapping tensor data.
# Processing flow: P1. Check capacity and attention geometry. P2. Charge both F16 caches.
proc ::tclllama::server::inference::textEstimate {recipe estimate length} {
    package require -exact tclllama 0.1.0
    # --- P1. Inspect the declared training bound and scalar attention dimensions
    set handle {}
    try {
        set handle [llama::gguf_open [dict get $recipe path]]
        set fields [::tclllama::catalog::administrativeGgufFields $handle]
        set arch [dict get $fields general.architecture value]
        foreach key {context_length embedding_length block_count attention.head_count attention.head_count_kv} {
            set value [dict get $fields $arch.$key value]
            if {![string is integer -strict $value] || $value <= 0} {
                error "invalid attention geometry"
            }
            set shape($key) $value
        }
        if {$length > $shape(context_length) || $shape(embedding_length) % $shape(attention.head_count)} {
            error "unsupported context"
        }
        set width 0
        foreach kind {key value} {
            set field $arch.attention.${kind}_length
            set size [expr {$shape(embedding_length) / $shape(attention.head_count)}]
            if {![catch {llama::gguf $handle get $field} entry]} {
                set size [dict get $entry value]
            }
            if {![string is integer -strict $size] || $size <= 0} {
                error "invalid attention width"
            }
            incr width $size
        }
    } on error {message options} {
        throw {SERVER CONFIG} "extended text context requires compatible GGUF attention metadata"
    } finally {
        if {$handle ne {}} {
            llama::gguf_close $handle
        }
    }

    # --- P2. Allow two bytes per K/V element and retain the larger profile charges
    set cache [expr {2 * $length * $shape(block_count) * $shape(attention.head_count_kv) * $width}]
    dict set estimate textContextCosts [list $length [expr {$cache / $length}] \
        [dict get $estimate kvBytes] [dict get $estimate contextBytes]]
    dict set estimate kvBytes [expr {max([dict get $estimate kvBytes], $cache)}]
    set metadata [expr {16777216 + 4096 * ($length - 512)}]
    dict set estimate contextBytes [expr {max([dict get $estimate contextBytes], $metadata)}]
    return $estimate
}

##########
# ::tclllama::server::inference::visualRecipe
#
# Description: Resolve the single N4-qualified weight and projector pairing.
# Syntax: visualRecipe store weightDigest descriptor
# Arguments: store - Local catalog. weightDigest - Selected weight SHA-256.
#    descriptor - Projector layer from the same authorized manifest.
# Returns: Cold catalog recipe for the projector.
# Errors: SERVER CONFIG for an unsupported pair or unavailable MTMD binding.
# Side effects: Checks the installed binding and resolves the local blob path.
proc ::tclllama::server::inference::visualRecipe {store weightDigest descriptor} {
    set digest [dict get $descriptor digest]
    if {$weightDigest ne "sha256:2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65" ||
            $digest ne "sha256:7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd"} {
        throw {SERVER CONFIG} "model and projector are outside the qualified visual profile"
    }
    package require -exact tclllama 0.1.0
    if {![llength [info commands ::llama::image_create]]} {
        throw {SERVER CONFIG} "an authorized visual pair requires the MTMD binding"
    }
    return [::tclllama::resident::catalogRecipe $store $digest [dict get $descriptor size]]
}

##########
# ::tclllama::server::inference::route
#
# Description: Register one inference request schema before listen.
# Syntax: route app service operation
# Arguments: app and service - Owning identities. operation - generate, chat or embed.
# Returns: Application route registration result.
# Errors: Application registration errors propagate.
# Side effects: Registers one POST route within the application's request quotas.
proc ::tclllama::server::inference::route {app service operation} {
    if {$operation eq "embed"} {
        set fields {model {type string required 1} truncate {type boolean}
            dimensions {type number}}
        return [::tclllama::application::route $app POST /api/embed \
            [list [namespace current]::request $service $operation] \
            [dict create body json schema [dict create fields $fields unknown allow] \
                limits {requestBytes 4096 responseBytes 49152 values 1552 depth 3} \
                requestValues 16]]
    }
    set fields {model {type string required 1} stream {type boolean} options {type object}
        think {type boolean} logprobs {type boolean} top_logprobs {type number}}
    if {$operation eq "generate"} {
        dict set fields prompt {type string}
        dict set fields suffix {type string}
        dict set fields raw {type boolean}
        dict set fields images {type array}
    } else {
        dict set fields messages {type array}
        dict set fields tools {type array}
        dict set fields tool_choice {type string}
        dict set fields parallel_tool_calls {type boolean}
    }
    return [::tclllama::application::route $app POST /api/$operation \
        [list [namespace current]::request $service $operation] \
        [dict create body json schema [dict create fields $fields unknown allow] \
            limits {values 512}]]
}

##########
# ::tclllama::server::inference::duration
#
# Description: Convert an HTTP keep_alive number or duration into the X2 lifetime.
# Syntax: duration node
# Arguments: node - Numeric seconds or a string with signed integer and ms, s, m or h.
# Returns: Milliseconds rounded up, or forever for a negative duration.
# Errors: Invalid type, syntax, conversion or range raises a Tcl error.
# Side effects: None.
proc ::tclllama::server::inference::duration {node} {
    lassign $node type value
    switch -- $type {
        number {
            set seconds [::tclllama::json::toNumber $node double]
            if {$seconds < 0} {
                return forever
            }
            if {$seconds > 2147483.647} {
                error "keep_alive is too large"
            }
            return [expr {wide(ceil($seconds * 1000))}]
        }
        string {
            if {![regexp {^(-?)(0|[1-9][0-9]{0,9})(ms|s|m|h)?$} $value -> sign count unit] ||
                    ($unit eq {} && $value ne "0")} {
                error "invalid keep_alive duration"
            }
            if {$sign ne {} && $count > 0} {
                return forever
            }
            set millis [expr {$count * [dict get {{} 1 ms 1 s 1000 m 60000 h 3600000} $unit]}]
            if {$millis > 2147483647} {
                error "keep_alive is too large"
            }
            return $millis
        }
        default {error "invalid keep_alive type"}
    }
}

##########
# ::tclllama::server::inference::toolObject
#
# Description: Serialize a typed JSON object for the native render contract.
# Syntax: toolObject node
# Arguments: node - JSON codec node for arguments or a parameter schema.
# Returns: UTF-8 JSON as Tcl text, preserving JSON value types.
# Errors: A nonobject or an object over 8192 encoded bytes raises a Tcl error.
# Side effects: None.
proc ::tclllama::server::inference::toolObject {node} {
    ::tclllama::json::payload $node object
    return [encoding convertfrom utf-8 [::tclllama::json::encode $node {outputBytes 8192}]]
}

##########
# ::tclllama::server::inference::imageArray
#
# Description: Extract ordered Base64 strings from an HTTP JSON array.
# Syntax: imageArray node
# Arguments: node - Typed JSON array.
# Returns: List of encoded strings. An empty array represents no images.
# Errors: A type mismatch raises a Tcl error.
# Side effects: None. The listener does not decode Base64 or inspect image bytes.
proc ::tclllama::server::inference::imageArray {node} {
    return [lmap image [::tclllama::json::payload $node array] {
        ::tclllama::json::payload $image string
    }]
}

##########
# ::tclllama::server::inference::chatInput
#
# Description: Translate typed HTTP chat fields to N2 catalogue and history values.
# Syntax: chatInput values
# Arguments: values - Typed request fields from the JSON codec.
# Returns: Native chat fields, empty for a residence-only request.
# Errors: Invalid wire shape, field types, result name or optional call index raises a Tcl error.
# Side effects: None.
# Processing flow: P1. Read declarations and controls. P2. Map roles and structured history.
proc ::tclllama::server::inference::chatInput {values} {
    # --- P1. Translate the catalogue without flattening nested JSON
    set toolOptions {}
    set tools {}
    if {[dict exists $values tools]} {
        foreach node [::tclllama::json::payload [dict get $values tools] array] {
            set declaration [::tclllama::json::payload $node object]
            if {[dict size $declaration] != 2 ||
                    [::tclllama::json::payload [dict get $declaration type] string] ne "function"} {
                error "expected a function declaration"
            }
            set fields [::tclllama::json::payload [dict get $declaration function] object]
            if {[dict size [dict remove $fields name description parameters]]} {
                error "unknown function declaration field"
            }
            set name [::tclllama::json::payload [dict get $fields name] string]
            set description {}
            if {[dict exists $fields description]} {
                set description [::tclllama::json::payload [dict get $fields description] string]
            }
            lappend tools [dict create name $name description $description \
                parametersJson [toolObject [dict get $fields parameters]]]
        }
        if {[llength $tools]} {
            dict set toolOptions tools $tools
        }
    }
    foreach {wire native type} {
        tool_choice toolChoice string
        parallel_tool_calls parallelTools boolean
    } {
        if {[dict exists $values $wire]} {
            if {![llength $tools]} {
                error "tool controls require nonempty declarations"
            }
            dict set toolOptions $native [::tclllama::json::payload [dict get $values $wire] $type]
        }
    }

    # --- P2. Project history into the ordered N2 correlation contract
    set messages {}
    set media {}
    set toolHistory 0
    set callNames {}
    if {[dict exists $values messages]} {
        foreach node [::tclllama::json::payload [dict get $values messages] array] {
            set fields [::tclllama::json::payload $node object]
            set role [::tclllama::json::payload [dict get $fields role] string]
            set content [::tclllama::json::payload [dict get $fields content] string]
            set message [dict create role $role content $content]
            set allowed {role content}
            if {$role eq "user"} {
                lappend allowed images
                if {[dict exists $fields images]} {
                    set images [imageArray [dict get $fields images]]
                    if {[llength $images]} {
                        dict set media [llength $messages] $images
                    }
                }
            } elseif {$role eq "assistant"} {
                lappend allowed thinking tool_calls
                if {[dict exists $fields thinking]} {
                    dict set message reasoning [::tclllama::json::payload [dict get $fields thinking] string]
                    set toolHistory 1
                }
                if {[dict exists $fields tool_calls]} {
                    set calls {}
                    foreach callNode [::tclllama::json::payload [dict get $fields tool_calls] array] {
                        set call [::tclllama::json::payload $callNode object]
                        set fn [::tclllama::json::payload [dict get $call function] object]
                        if {[dict size $call] != 2 || [dict size [dict remove $fn name arguments index]]} {
                            error "unknown tool call field"
                        }
                        if {[dict exists $fn index] &&
                                [::tclllama::json::toNumber [dict get $fn index] int64] != [llength $calls]} {
                            error "tool call index does not match history order"
                        }
                        set id [::tclllama::json::payload [dict get $call id] string]
                        set name [::tclllama::json::payload [dict get $fn name] string]
                        lappend calls [dict create id $id name $name \
                            argumentsJson [toolObject [dict get $fn arguments]]]
                        dict set callNames $id $name
                    }
                    dict set message toolCalls $calls
                    set toolHistory 1
                }
            } elseif {$role eq "tool"} {
                lappend allowed tool_call_id tool_name
                set id [::tclllama::json::payload [dict get $fields tool_call_id] string]
                if {[dict exists $fields tool_name] &&
                        (![dict exists $callNames $id] ||
                         [::tclllama::json::payload [dict get $fields tool_name] string] ne [dict get $callNames $id])} {
                    error "tool result name does not match its call"
                }
                dict set message toolCallId $id
                set toolHistory 1
            }
            if {[dict size [dict remove $fields {*}$allowed]]} {
                error "unknown field for chat message role"
            }
            lappend messages $message
        }
    }
    set native {}
    if {[llength $messages]} {
        dict set native messages $messages
    }
    if {[dict size $media]} {
        dict set native media $media
    }
    if {$toolHistory || [dict size $toolOptions]} {
        dict set native toolOptions $toolOptions
    }
    return $native
}

##########
# ::tclllama::server::inference::input
#
# Description: Validate nested JSON data and map options to the native inference contract.
# Syntax: input operation values settings
# Arguments: operation - generate or chat. values - Typed fields of the root object.
#    settings - Effective operator controls kept separate from the JSON fields.
# Returns: Dict of native work, mode and TTL. Empty input selects the load control.
# Errors: Invalid nested structure or option raises a Tcl error.
# Side effects: None.
# Processing flow: P1. Select delivery and lifetime. P2. Validate options.
#    P3. Bind text, rendering, observation and format or select preload/unload.
proc ::tclllama::server::inference::input {operation values settings} {
    # --- P1. Read delivery and residence controls
    set allowed {model stream options keep_alive system template format think logprobs top_logprobs}
    if {$operation eq "generate"} {
        lappend allowed prompt raw images suffix
    } else {
        lappend allowed messages tools tool_choice parallel_tool_calls
    }
    if {[dict size [dict remove $values {*}$allowed]]} {
        error "unknown text request field"
    }
    set stream 1
    set ttl 300000
    set native [dict create operation $operation text {} metrics 1]
    if {[dict exists $values stream]} {
        set stream [expr {[lindex [dict get $values stream] 1] eq "true"}]
    }
    if {[dict exists $values keep_alive]} {
        set ttl [duration [dict get $values keep_alive]]
    }

    # --- P2. Map only validated native sampling controls
    set options [dict create seed {seed int64 0 2147483647} temperature {temperature double 0 2} \
        top_k {topK int64 1 1000} top_p {topP double 0 1}]
    if {[dict exists $values options]} {
        dict for {key node} [lindex [dict get $values options] 1] {
            if {$key eq "num_predict"} {
                dict set native maxTokens [::tclllama::json::toNumber $node int64]
                continue
            }
            if {$key eq "num_ctx"} {
                dict set native textContext [::tclllama::json::toNumber $node int64]
                continue
            }
            if {$key eq "stop"} {
                if {[lindex $node 0] eq "string"} {
                    dict set native stops [list [lindex $node 1]]
                } else {
                    set stops {}
                    foreach item [::tclllama::json::payload $node array] {
                        lappend stops [::tclllama::json::payload $item string]
                    }
                    dict set native stops $stops
                }
                continue
            }
            if {[dict exists $options $key]} {
                lassign [dict get $options $key] nativeKey type low high
            } else {
                set nativeKey sampling
                lassign [dict get [::tclllama::execution::native::textSampling] $key] type low high
            }
            set value [::tclllama::json::toNumber $node $type]
            if {$value < $low || $value > $high} {
                error "option outside range"
            }
            if {$nativeKey eq "sampling"} {
                dict set native sampling $key $value
            } else {
                dict set native $nativeKey $value
            }
        }
    }

    # --- P3. Bind text, history, rendering, observation and format
    if {$operation eq "generate"} {
        set raw [expr {[dict exists $values raw] && [lindex [dict get $values raw] 1] eq "true"}]
        dict set native render [expr {!$raw}]
        if {[dict exists $values prompt]} {
            dict set native text [lindex [dict get $values prompt] 1]
        }
        if {[dict exists $values suffix]} {
            if {$raw} {
                error "FIM excludes raw generation"
            }
            dict set native suffix [::tclllama::json::payload [dict get $values suffix] string]
            dict set native render 0
        }
        if {[dict exists $values images]} {
            set images [imageArray [dict get $values images]]
            if {[llength $images]} {
                dict set native media [dict create 0 $images]
            }
        }
        set empty [expr {[dict get $native text] eq {} && ![dict exists $native suffix]}]
    } else {
        set native [dict merge $native [chatInput $values]]
        set empty [expr {![dict exists $native messages]}]
    }
    set empty [expr {$empty && ![dict exists $native media]}]
    if {$empty} {
        set stream 0
        dict set native preload 1
    }
    if {[dict exists $values think]} {
        set enabled [::tclllama::json::payload [dict get $values think] boolean]
        dict set native thinking [expr {$enabled eq "true" ? "on" : "off"}]
    }
    if {[dict exists $values logprobs]} {
        set enabled [::tclllama::json::payload [dict get $values logprobs] boolean]
        dict set native logprobs [expr {$enabled eq "true"}]
    }
    if {[dict exists $values top_logprobs]} {
        dict set native topLogprobs \
            [::tclllama::json::toNumber [dict get $values top_logprobs] int64]
    }
    foreach key {system template} {
        if {[dict exists $values $key]} {
            dict set native $key [::tclllama::json::payload [dict get $values $key] string]
        }
    }
    if {[dict exists $values format]} {
        set node [dict get $values format]
        lassign $node type value
        if {$type eq "object"} {
            set schema [::tclllama::json::encode $node {outputBytes 4096}]
            dict set native format [encoding convertfrom utf-8 $schema]
        } elseif {$type eq "string" && $value eq "json"} {
            dict set native format json
        } elseif {$type ne "string" || $value ne {}} {
            error "expected json, a schema object or an empty format"
        }
    }
    if {![dict exists $native media]} {
        set ceiling [dict get $settings textContext]
        if {![dict exists $native textContext]} {
            dict set native textContext $ceiling
        } elseif {[dict get $native textContext] > $ceiling} {
            error "requested context exceeds textContext"
        } else {
            dict set native explicitContext 1
        }
        set maximum [dict get $settings textMaxTokens]
        if {![dict exists $native maxTokens]} {
            dict set native maxTokens [dict get $settings textDefaultTokens]
        } elseif {[dict get $native maxTokens] in {-1 -2}} {
            dict set native fitContext 1
            dict set native maxTokens [expr {min($maximum, [dict get $native textContext] - 1)}]
        } elseif {[dict get $native maxTokens] > $maximum} {
            error "requested generation exceeds the authorized text budget"
        }
    } else {
        if {[dict exists $native textContext]} {
            if {[dict get $native textContext] > min(2048, [dict get $settings textContext])} {
                error "requested context exceeds the authorized visual context"
            }
            dict set native explicitContext 1
        }
        if {[dict exists $native maxTokens] && [dict get $native maxTokens] in {-1 -2}} {
            dict set native fitContext 1
            dict set native maxTokens 128
        }
    }
    # Reserve selector framing before dispatch. Only the owner can inspect the plan.
    if {!$empty && ($operation eq "chat" || [dict get $native render]) &&
            ![dict exists $native thinking] && ![dict exists $native media] &&
            ![dict exists $native format] && ![dict exists $native toolOptions] &&
            (![dict exists $native logprobs] || ![dict get $native logprobs])} {
        dict set native thinking auto
    }
    dict set native stream $stream
    ::tclllama::execution::native::validate [dict merge $native {model resident}]
    return [dict create native $native ttl $ttl mode [expr {$stream ? "stream" : "fixed"}] \
        unload [expr {$empty && $ttl eq "0"}]]
}

##########
# ::tclllama::server::inference::embeddingInput
#
# Description: Convert the closed HTTP embedding request to one bounded X1 job.
# Syntax: embeddingInput values
# Arguments: values - Typed JSON fields, including one text or up to two texts.
# Returns: Native job fields, TTL in milliseconds or forever, and fixed delivery mode.
# Errors: Missing or invalid fields raise a Tcl error for HTTP 400.
# Side effects: None.
# Dependencies: The JSON codec and the X1 native request validator.
# Processing flow: P1. Read text in input order. P2. Validate controls and size.
proc ::tclllama::server::inference::embeddingInput {values} {
    # --- P1. Keep singular and batch requests in the same ordered representation
    if {[dict size [dict remove $values model input truncate dimensions keep_alive]]} {
        error "unknown embedding request field"
    }
    set node [dict get $values input]
    if {[lindex $node 0] eq "string"} {
        set texts [list [lindex $node 1]]
    } else {
        set texts {}
        foreach item [::tclllama::json::payload $node array] {
            lappend texts [::tclllama::json::payload $item string]
        }
    }

    # --- P2. Map typed controls to the bounded native schema
    set truncate 1
    set dimensions 0
    set ttl 300000
    if {[dict exists $values truncate]} {
        set truncate [expr {[lindex [dict get $values truncate] 1] eq "true"}]
    }
    if {[dict exists $values dimensions]} {
        set dimensions [::tclllama::json::toNumber [dict get $values dimensions] int64]
    }
    if {[dict exists $values keep_alive]} {
        set ttl [duration [dict get $values keep_alive]]
    }
    set native [dict create operation embed text {} texts $texts \
        truncate $truncate dimensions $dimensions]
    ::tclllama::execution::native::validate [dict merge $native {model resident}]
    return [dict create native $native ttl $ttl mode fixed unload 0]
}

##########
# ::tclllama::server::inference::request
#
# Description: Authorize one typed local text request and select its deferred response.
# Syntax: request service operation request
# Arguments: service - Server instance. operation - generate, chat or embed.
#    request - Application request with typed JSON data.
# Returns: JSON error, staged unload producer or mapped X1 descriptor.
# Errors: Invalid inputs become 400, missing model 404 and unavailable service 503.
# Side effects: Allocates a job ID or starts an X2 unload after validation.
# Processing flow: P1. Authorize input and select a recipe. P2. Schedule unload or X1 work.
# Execution cycle: Called once synchronously per admitted POST from the application.
proc ::tclllama::server::inference::request {service operation request} {
    upvar #0 ::tclllama::server::instances($service) instance
    # --- P1. Restrict selection to the immutable startup allowlist
    set began [clock clicks -microseconds]
    set values [lindex [dict get $request data] 1]
    set name [lindex [dict get $values model] 1]
    if {$operation eq "embed"} {
        set validateCmd [list embeddingInput $values]
    } else {
        set validateCmd [list input $operation $values [dict get $instance settings]]
    }
    if {$name eq {} || [string length $name] > 512 ||
            [catch {::tclllama::catalog::normalize $name} normalized] ||
            [catch {{*}$validateCmd} settings]} {
        return [list json 400 [::tclllama::application::errorNode invalidRequest]]
    }
    set canonical [dict get $normalized canonical]
    if {![dict exists $instance models $canonical] ||
            ([dict get $normalized manifestDigest] ne {} &&
             [dict get $normalized manifestDigest] ne [dict get $instance models $canonical digest])} {
        return [list json 404 [::tclllama::application::errorNode notFound]]
    }

    set visual [dict exists $settings native media]
    if {!$visual && [dict get $request length] > 8192} {
        return [list json 413 [::tclllama::application::errorNode quotaExceeded]]
    }
    if {$visual && ![dict get $instance models $canonical visual]} {
        return [list json 400 [::tclllama::application::errorNode invalidRequest]]
    }

    # --- P2. Defer resident control or execution to the existing owners
    set executor [dict get $instance executor]
    set owner [dict get $instance models $canonical owner]
    if {[dict get $settings unload]} {
        return [unload $executor $owner $operation $name]
    }
    dict incr instance jobId
    set job [dict create id [dict get $instance jobId] kind $owner residentTtl [dict get $settings ttl] \
        runTimeout [dict get $instance settings inferenceMs] \
        data [::tclllama::execution::native::pack [dict get $settings native]]]
    if {!$visual && [dict exists $settings native explicitContext] &&
            ![dict exists $settings native preload]} {
        dict set job workContext [dict get $settings native textContext]
    }
    set mode [dict get $settings mode]
    return [list executionJson 200 $executor $job $mode \
        [list [namespace current]::project $operation $name $mode $began \
            [dict exists $settings native format] [expr {$visual || [dict exists $settings native thinking] ||
                [dict exists $settings native toolOptions] || [dict exists $settings native suffix]}]]]
}

##########
# ::tclllama::server::inference::timeString
#
# Description: Format a wire timestamp in UTC.
# Syntax: timeString seconds
# Arguments: seconds - Unix epoch seconds.
# Returns: RFC 3339 timestamp to second precision.
# Errors: Clock formatting errors propagate.
# Side effects: None.
proc ::tclllama::server::inference::timeString {seconds} {
    return [clock format $seconds -gmt 1 -format {%Y-%m-%dT%H:%M:%SZ}]
}

##########
# ::tclllama::server::inference::response
#
# Description: Build the text or assistant representation with optional reasoning.
# Syntax: response operation name text ?reason? ?thinking?
# Arguments: operation - generate or chat. name - Requested model name.
#    text - Response text. reason - Empty for a delta, or terminal done_reason.
#    thinking - Reasoning text, omitted from the wire when empty.
# Returns: Dict of typed JSON fields.
# Errors: Timestamp formatting errors propagate.
# Side effects: None.
proc ::tclllama::server::inference::response {operation name text {reason {}} {thinking {}}} {
    set done [expr {$reason eq {} ? "false" : "true"}]
    set fields [dict create model [list string $name] done [list boolean $done] \
        created_at [list string [timeString [clock seconds]]]]
    if {$operation eq "chat"} {
        set message [dict create role {string assistant} content [list string $text]]
        if {$thinking ne {}} {
            dict set message thinking [list string $thinking]
        }
        dict set fields message [list object $message]
    } else {
        dict set fields response [list string $text]
        if {$thinking ne {}} {
            dict set fields thinking [list string $thinking]
        }
    }
    if {$reason ne {}} {
        dict set fields done_reason [list string $reason]
    }
    return $fields
}

##########
# ::tclllama::server::inference::toolCalls
#
# Description: Encode a settled native call batch as the HTTP assistant field.
# Syntax: toolCalls calls
# Arguments: calls - Ordered calls with server-assigned IDs and validated JSON argument text.
# Returns: A typed JSON array with object arguments.
# Errors: An invalid JSON argument or a codec quota failure raises a Tcl error.
# Side effects: None.
proc ::tclllama::server::inference::toolCalls {calls} {
    set nodes {}
    foreach call $calls {
        set bytes [encoding convertto utf-8 [dict get $call argumentsJson]]
        set arguments [::tclllama::json::decode $bytes {inputBytes 8192 values 512 depth 11}]
        ::tclllama::json::payload $arguments object
        set function [dict create name [list string [dict get $call name]] \
            index [list number [llength $nodes]] arguments $arguments]
        lappend nodes [list object [dict create id [list string [dict get $call id]] \
            function [list object $function]]]
    }
    return [list array $nodes]
}

##########
# ::tclllama::server::inference::logprobToken
#
# Description: Preserve a native token identity and its bytes in a JSON object.
# Syntax: logprobToken token
# Arguments: token - Native N5C token dictionary.
# Returns: Typed JSON fields. The display string is empty for a partial UTF-8 piece.
# Errors: Invalid native dictionary propagates a Tcl error.
# Side effects: None.
proc ::tclllama::server::inference::logprobToken {token} {
    set bytes [dict get $token bytes]
    set text {}
    if {[::tclllama::json::utf8Prefix $bytes] == [string length $bytes]} {
        set text [encoding convertfrom utf-8 $bytes]
    }
    binary scan $bytes cu* octets
    return [dict create token_id [list number [dict get $token id]] token [list string $text] \
        logprob [list number [dict get $token logprob]] \
        bytes [list array [lmap octet $octets {list number $octet}]]]
}

##########
# ::tclllama::server::inference::logprobRecords
#
# Description: Project native samples in selection order with their ranked candidates.
# Syntax: logprobRecords records
# Arguments: records - Bounded N5C observation list returned by the worker.
# Returns: Typed JSON array with sample index, stage, decoded flag and optional stop reason.
# Errors: Invalid native records propagate a Tcl error.
# Side effects: None.
proc ::tclllama::server::inference::logprobRecords {records} {
    set items {}
    foreach record $records {
        set fields [logprobToken [dict get $record token]]
        dict set fields index [list number [dict get $record index]]
        dict set fields stage [list string [dict get $record stage]]
        dict set fields decoded [list boolean [expr {[dict get $record decoded] ? "true" : "false"}]]
        if {[dict exists $record reason]} {
            dict set fields reason [list string [dict get $record reason]]
        }
        dict set fields top_logprobs [list array [lmap token [dict get $record alternatives] {
            list object [logprobToken $token]
        }]]
        lappend items [list object $fields]
    }
    return [list array $items]
}


##########
# ::tclllama::server::inference::project
#
# Description: Map native UTF-8 deltas and settled execution results to API objects.
# Syntax: project operation name mode began restricted separated event data
# Arguments: operation and name - Response identity. mode - fixed or stream.
#    began - Monotonic microsecond timestamp. restricted - Whether format is active.
#    separated - Whether deltas have a one-byte content or reasoning selector.
#    event - Delta or terminal. data - Bounded X1 result.
# Returns: List with HTTP status and a typed JSON object. Invalid complete
#    structured output becomes an internal error. Calls and logprobs are terminal fields.
# Errors: Invalid producer results propagate to application error handling.
# Side effects: None.
# Processing flow: P1. Map a delta or failure. P2. Decode the result and attach observed metrics.
# Execution cycle: Runs in a bounded H3B delivery turn in the listener interpreter.
proc ::tclllama::server::inference::project {operation name mode began restricted separated event data} {
    # --- P1. Translate exactly one delta or an execution failure
    if {[dict get $event type] eq "delta"} {
        set bytes [dict get $event data]
        set thinking {}
        if {$separated} {
            set selector [string index $bytes 0]
            set text [encoding convertfrom utf-8 [string range $bytes 1 end]]
            if {$selector eq "1"} {
                set thinking $text
                set text {}
            } elseif {$selector ne "0"} {
                error "invalid native text delta selector"
            }
        } else {
            set text [encoding convertfrom utf-8 $bytes]
        }
        return [list 200 [list object [response $operation $name $text {} $thinking]]]
    }
    if {[dict get $event outcome] ne "ok"} {
        switch -- [dict get $event reason] {
            rejectedInput {
                return [list 400 [::tclllama::application::errorNode invalidRequest]]
            }
            artifactUnavailable - queueDeadline - runDeadline {
                return [list 503 [::tclllama::application::errorNode unavailable]]
            }
            default {
                return [list 500 [::tclllama::application::errorNode internal]]
            }
        }
    }

    # --- P2. Project the result and native telemetry, keeping a single terminal
    set result [::tclllama::execution::native::unpack $data]
    if {$operation eq "embed"} {
        return [list 200 [embeddingResponse $name $began $result]]
    }
    set text {}
    set thinking {}
    if {[dict get $result type] eq "preload"} {
        set reason load
    } else {
        set details [dict get $result result]
        set reason [expr {[dict get $details reason] in {token_limit context_limit} ? "length" : "stop"}]
        set output [dict get $details output]
        if {$restricted && $reason eq "stop" &&
                [catch {::tclllama::json::decode [encoding convertto utf-8 $output] \
                    {inputBytes 131072 values 8192 depth 64}}]} {
            return [list 500 [::tclllama::application::errorNode internal]]
        }
        if {$mode eq "fixed"} {
            set text $output
            if {$separated && [dict exists $details reasoning]} {
                set thinking [dict get $details reasoning]
            }
        }
    }
    set fields [response $operation $name $text $reason $thinking]
    if {[dict exists $result result toolCalls]} {
        if {[catch {toolCalls [dict get $result result toolCalls]} calls]} {
            return [list 500 [::tclllama::application::errorNode internal]]
        }
        lassign [dict get $fields message] type message
        dict set message tool_calls $calls
        dict set fields message [list $type $message]
    }
    if {[dict exists $result result logprobs]} {
        dict set fields logprobs [logprobRecords [dict get $result result logprobs]]
    }
    dict set fields total_duration [list number [expr {1000 * ([clock clicks -microseconds] - $began)}]]
    dict set fields load_duration [list number [expr {1000 * [dict get $result loadUs]}]]
    if {[dict exists $result telemetry]} {
        set telemetry [dict get $result telemetry]
        foreach {field key} {prompt_eval_count n_eval eval_count n_gen} {
            dict set fields $field [list number [dict get $telemetry $key]]
        }
        foreach {field key} {prompt_eval_duration t_eval_ms eval_duration t_gen_ms} {
            dict set fields $field [list number [expr {round(1000000 * [dict get $telemetry $key])}]]
        }
    }
    set node [list object $fields]
    if {[dict exists $fields logprobs]} {
        set cap [expr {$mode eq "stream" ? 8191 : 8192}]
        try {
            ::tclllama::json::encode $node [dict create outputBytes $cap values 512 depth 16]
        } trap {TCLLLAMA JSON QUOTA} {message details} {
            return [list 413 [::tclllama::application::errorNode quotaExceeded]]
        }
    }
    if {[dict exists $result result toolCalls] &&
            [catch {::tclllama::json::encode $node {values 512 depth 16}}]} {
        # Report a bounded terminal error if the combined batch exceeds the route quotas.
        return [list 500 [::tclllama::application::errorNode internal]]
    }
    return [list 200 $node]
}

##########
# ::tclllama::server::inference::embeddingResponse
#
# Description: Project bounded binary floats into one typed JSON response.
# Syntax: embeddingResponse name began result
# Arguments: name - Requested model. began - Handler start in monotonic microseconds.
#    result - X1 Float32LE envelope with shape and native telemetry.
# Returns: Typed JSON object with ordered vectors, token count and nanosecond durations.
# Errors: Invalid result schema or malformed binary envelope raises a Tcl error.
# Side effects: None.
# Dependencies: The native execution result schema and JSON codec node representation.
# Processing flow: P1. Check the envelope. P2. Widen floats and attach metrics.
proc ::tclllama::server::inference::embeddingResponse {name began result} {
    # --- P1. Bound the binary envelope before scanning components
    set count [dict get $result count]
    set width [dict get $result width]
    if {[dict get $result type] ne "embeddingBatch" || [dict get $result format] ne "f32le" ||
            $count ni {1 2} || ![string is integer -strict $width] || $width < 1 || $width > 768} {
        error "invalid embedding result shape"
    }
    set data [binary decode base64 -strict [dict get $result data]]
    if {[string length $data] != 4 * $count * $width} {
        error "invalid embedding result length"
    }

    # --- P2. Widen Float32 exactly and let the codec spell and validate each number
    binary scan $data r* components
    set vectors {}
    for {set i 0} {$i < $count} {incr i} {
        set row [lrange $components [expr {$i * $width}] [expr {($i + 1) * $width - 1}]]
        set nodes [lmap value $row {list number $value}]
        lappend vectors [list array $nodes]
    }
    set telemetry [dict get $result telemetry]
    set fields [dict create model [list string $name] embeddings [list array $vectors] \
        prompt_eval_count [list number [dict get $telemetry input_tokens]] \
        load_duration [list number [expr {1000 * [dict get $result loadUs]}]] \
        context_duration [list number [expr {1000 * [dict get $result contextUs]}]] \
        prepare_duration [list number [expr {1000 * [dict get $telemetry prepare_us]}]] \
        embedding_duration [list number [expr {1000 * [dict get $telemetry embedding_us]}]] \
        total_duration [list number [expr {1000 * ([clock clicks -microseconds] - $began)}]]]
    return [list object $fields]
}

##########
# ::tclllama::server::inference::unload
#
# Description: Request an idle X2 unload and stage its confirmation.
# Syntax: unload executor owner operation name
# Arguments: executor and owner - X2 identities. operation and name - Wire response identity.
# Returns: Fixed error or a stream descriptor that defers a fixed JSON response.
# Errors: Busy or missing owners return 503.
# Side effects: Asks X2 to start release; waiting owns no model, job or lease.
proc ::tclllama::server::inference::unload {executor owner operation name} {
    if {[catch {$executor ownerControl $owner unload} status]} {
        return [list json 503 [::tclllama::application::errorNode unavailable]]
    }
    set nextCmd [list [namespace current]::unloadResponse $executor $owner \
        [dict get $status object] $operation $name]
    return [list stream 200 $nextCmd [namespace current]::detachUnload 0]
}

##########
# ::tclllama::server::inference::unloadResponse
#
# Description: Wait for the X2 ledger to retire the selected model object.
# Syntax: unloadResponse executor owner object operation name
# Arguments: executor and owner - X2 identities. object - Pre-unload ordinal or empty.
#    operation and name - Wire response identity.
# Returns: A wait marker, JSON unavailability or successful unload acknowledgement.
# Errors: Unexpected executor errors propagate to the application.
# Side effects: None.
# Execution cycle: Runs in successive H3B turns until proof or transport retirement.
proc ::tclllama::server::inference::unloadResponse {executor owner object operation name} {
    set resources [$executor resources]
    if {[dict get $resources uncertain]} {
        return [list json 503 [::tclllama::application::errorNode unavailable]]
    }
    if {$object ne {} && [dict exists $resources residents $owner object] &&
            [dict get $resources residents $owner object] eq $object} {
        return wait
    }
    return [list json 200 [list object [response $operation $name {} unload]]]
}

##########
# ::tclllama::server::inference::detachUnload
#
# Description: End HTTP observation of an X2 unload.
# Syntax: detachUnload reason
# Arguments: reason - H3B retirement reason.
# Returns: Empty string.
# Errors: None expected.
# Side effects: None. The initiated unload remains owned by X2.
# Execution cycle: Called once by the application after it revokes the response.
proc ::tclllama::server::inference::detachUnload {reason} {
    return {}
}

##########
# ::tclllama::server::inference::ps
#
# Description: Read authorized resident objects from the X2 ledger's copied state.
# Syntax: ps service request
# Arguments: service - Server instance. request - Application GET or HEAD request.
# Returns: Fixed JSON models array or 503 when the execution generation is uncertain.
# Errors: Unexpected executor errors propagate to the application.
# Side effects: None.
# Execution cycle: Called synchronously by the application, including for HEAD.
proc ::tclllama::server::inference::ps {service request} {
    upvar #0 ::tclllama::server::instances($service) instance
    set rows {}
    set emitted {}
    if {[dict size [dict get $instance models]]} {
        set resources [[dict get $instance executor] resources]
        if {[dict get $resources uncertain]} {
            return [list json 503 [::tclllama::application::errorNode unavailable]]
        }
        set stamp [::tclllama::execution::now]
        set seconds [clock seconds]
        dict for {canonical model} [dict get $instance models] {
            set owner [dict get $model owner]
            if {$owner in $emitted || ![dict exists $resources residents $owner] ||
                    [dict get $resources residents $owner object] eq {}} {
                continue
            }
            lappend emitted $owner
            set expires [dict get $resources residents $owner expiresAt]
            set expiry 9999-12-31T23:59:59Z
            if {$expires ne {}} {
                set expiry [timeString [expr {$seconds + (max(0, $expires - $stamp) + 999) / 1000}]]
            }
            set name [list string [dict get $model name]]
            set vram [dict get $model estimatedVram]
            set row [dict create name $name model $name digest [list string [dict get $model digest]] \
                size [list number [dict get $model size]] size_vram [list number $vram] \
                context_length [list number [dict get $model contextLength]] \
                expires_at [list string $expiry] \
                details [list object [dict create format {string gguf} \
                    vram_estimated [list boolean [expr {$vram > 0 ? "true" : "false"}]] \
                    vram_measured {boolean false}]]]
            lappend rows [list object $row]
        }
    }
    return [list json 200 [list object [dict create models [list array $rows]]]]
}
