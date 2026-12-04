#!/usr/bin/env tclsh
# ========================================================================
# vision.tcl
# Project: Tcl-Llama
# Module: Native visual generation example
# License: MIT (repository LICENSE).
# Description: Generate one response about a local PNG or JPEG on CPU.
# Public API: Command-line example. Writes the assistant's visible response.
# Dependencies: Tcl 8.6 and Tcl-Llama built with static common and MTMD.
# Files: Reads the trusted model and projector GGUFs and a local image.
# Usage: tclsh examples/vision.tcl model.gguf projector.gguf image.png ?question?
# Lifecycle: Close plan, image, projector and model when the call ends.
# Restrictions: Use a compatible SmolVLM model and Idefics3 projector.
# ========================================================================

package require Tcl 8.6
package require -exact tclllama 0.1.0

if {$argc ni {3 4}} {
    puts stderr {Usage: tclsh examples/vision.tcl model.gguf projector.gguf image.png ?question?}
    exit 2
}
if {![llength [info commands ::llama::projector_open]]} {
    puts stderr {This example requires the advanced MTMD profile.}
    exit 2
}
lassign $argv modelPath projectorPath imagePath question
if {$argc == 3} {
    set question {What is the main color in this image? Answer in one word.}
}
set model {}
set projector {}
set image {}
set plan {}
try {
    set channel [open [file normalize $imagePath] rb]
    try {
        set bytes [read $channel 4194305]
    } finally {
        close $channel
    }
    set image [llama::image_create encoded $bytes]
    unset bytes
    set model [llama::model_load $modelPath -options {n_gpu_layers 0}]
    set projector [llama::projector_open $model $projectorPath]
    set parts [list [dict create type image image $image] [dict create type text text $question]]
    set plan [dict get [llama::chat_render $model [list [dict create role user parts $parts]]] plan]
    $image close
    set image {}
    set result [llama::generate_plan $plan -projector $projector -options {
        n_ctx 2048 n_batch 128 n_threads 2 max_tokens 12 sampling {temperature 0}
    }]
    puts [dict get $result message content]
} finally {
    foreach handle [list $plan $projector $image] {
        if {$handle ne {}} {
            $handle close
        }
    }
    if {$model ne {}} {
        llama::model_free $model
    }
}
