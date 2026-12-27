# ========================================================================
# model_resident.tcl
# Project: Tcl-Llama
# Module: Immutable model recipes and interpreter-local resident slots
# License: See LICENSE.
# Description: Identify a single weight artifact and retain its model across jobs.
# Public API: identify, catalogRecipe, kind and ownerSpec in ::tclllama::resident.
# Dependencies: Tcl 8.6, the registry SHA-256 provider, the native producer and the optional catalog.
# Files: Reads trusted local GGUF files, including digest-addressed catalog weights.
# Usage: See EXECUTION.md for Thread setup and lifecycle receipts.
# Lifecycle: A worker slot loads on first acquisition and retains weights until unload.
# Restrictions: One weight lease per interpreter. Linux CPU. Projectors are job-local.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllama::resident
## Description: Define load identities and own weights within the persistent producer.
## Public API: identify, catalogRecipe, kind, ownerSpec.
## Internal groups: Identity verification and worker lifecycle.
## State: One private model handle, immutable configuration, lease and counters.
## Dependencies: Hash provider, native binding and producer callbacks.
## Lifecycle: Identity operations are stateless. Worker state lasts until Thread shutdown.
## Restrictions: Handles stay in the worker interpreter. Only copied status leaves it.
namespace eval ::tclllama::resident {
    namespace export identify catalogRecipe kind ownerSpec
    variable directory [file dirname [file normalize [info script]]]
    variable profile linux-cpu-gguf-v1
    variable model {}
    variable configuration {}
    variable report {}
    variable state {state unloaded lease {} lastLease {} object {} modelCreates 0
        modelFrees 0 contextCreates 0 contextFrees 0 loadUs 0 verifyUs 0
        availableUs 0 contextUs 0 unloadUs 0}
}

if {[namespace which ::tclllamaRegistryHash::hashFile] eq {}} {
    source [file join $::tclllama::resident::directory registry_sha256.tcl]
}

# ---------- Identity and affinity ----------

##########
# ::tclllama::resident::identify
#
# Description: Verify the bytes at a trusted path and construct its effective recipe.
# Syntax: identify path ?descriptor? ?loadMode? ?options?
# Arguments: path - Local GGUF path. descriptor - Optional catalog weight descriptor
#    with path, role, digest and size. loadMode - mapped (default) or read.
#    options - Ordered native option dictionaries keyed by binding target.
# Returns: Dict with local path and a canonical identity independent of that path.
# Errors: RESIDENT ARTIFACT for mismatches. Filesystem and provider errors propagate.
# Side effects: Reads the weights and checks file metadata around hashing.
# Processing flow: Validate input, hash the file, then compare the catalog claim.
proc ::tclllama::resident::identify {path {descriptor {}} {loadMode mapped} {options {}}} {
    # --- P1. Validate input
    if {$loadMode ni {mapped read} || $path eq {} || [string first \u0000 $path] >= 0} {
        throw {RESIDENT ARTIFACT} "invalid artifact path or load mode"
    }
    set path [file normalize $path]
    set before [fileStamp $path]
    if {[dict get $before size] <= 0} {
        throw {RESIDENT ARTIFACT} "expected a nonempty regular weight file"
    }

    # --- P2. Verify bytes and reject observed replacement
    set provider [::tclllamaRegistryHash::provider]
    set digest sha256:[::tclllamaRegistryHash::hashFile $path $provider]
    if {[fileStamp $path] ne $before} {
        throw {RESIDENT ARTIFACT} "weight file changed during verification"
    }

    # --- P3. Compare the descriptor and build the path-independent key
    set size [dict get $before size]
    if {$descriptor ne {}} {
        if {[dict get $descriptor role] ne "weights" ||
                [dict get $descriptor digest] ne $digest ||
                [dict get $descriptor size] ne $size ||
                [file normalize [dict get $descriptor path]] ne $path} {
            throw {RESIDENT ARTIFACT} "catalog descriptor does not match the verified weights"
        }
    }
    return [artifactRecipe $path $digest $size $loadMode $options]
}

##########
# ::tclllama::resident::catalogRecipe
#
# Description: Bind an authorized immutable blob identity to an optional resident slot.
# Syntax: ::tclllama::resident::catalogRecipe store digest size ?loadMode? ?options?
# Arguments: store - Value returned by openStore. digest - Canonical blob SHA-256.
#    size - Positive expected bytes. loadMode - mapped (default) or read.
#    options - Ordered native option dictionaries keyed by binding target.
# Returns: Recipe for ownerSpec. Startup is cold, even when the blob exists.
# Errors: Invalid selectors, size, mode or catalog package errors.
# Side effects: Loads the catalog package on demand. Does not inspect or hash weights.
# Preconditions: The caller authorizes the exact digest and size. Resolve tags separately.
# Example: set recipe [::tclllama::resident::catalogRecipe $store $digest $size]
proc ::tclllama::resident::catalogRecipe {store digest size {loadMode mapped} {options {}}} {
    package require -exact tclllama::catalog 0.1.0
    set size [::tclllama::catalog::blobByteCount $size 0]
    if {$size == 0 || $loadMode ni {mapped read}} {
        throw {RESIDENT ARTIFACT} "invalid catalog weight size or load mode"
    }
    set component [::tclllama::catalog::blobComponent $store $digest $size]
    set artifact [artifactRecipe [dict get $component path] $digest $size $loadMode $options]
    return [dict set artifact store $store]
}

##########
# ::tclllama::resident::artifactRecipe
#
# Description: Assemble a load identity from ordered, resolved binding options.
# Syntax: ::tclllama::resident::artifactRecipe path digest size loadMode ?options?
# Arguments: path - Absolute blob path. digest - SHA-256. size - Weight bytes.
#    loadMode - Legacy default mapped or read. options - Dict by binding target.
# Returns: Dict with path, path-independent identity and any resolved options.
# Errors: RESIDENT ARTIFACT for malformed routing or unsupported resident load mode.
# Side effects: None.
proc ::tclllama::resident::artifactRecipe {path digest size loadMode {options {}}} {
    variable profile
    if {[catch {dict size $options} fields] || [llength $options] != 2 * $fields} {
        throw {RESIDENT ARTIFACT} "expected unique binding targets"
    }
    dict for {target values} $options {
        if {$target ni {model_load context_create embedding_context_create generate_plan
                fim_generate projector_open} || [catch {dict size $values} keys] ||
                [llength $values] != 2 * $keys} {
            throw {RESIDENT ARTIFACT} "invalid resolved binding options"
        }
        if {$target in {generate_plan fim_generate}} {
            foreach key {max_tokens sampling stops diagnostics tokenization} {
                if {[dict exists $values $key]} {
                    throw {RESIDENT ARTIFACT} "operation controls are outside the resolved recipe"
                }
            }
        }
    }
    set mapped [expr {$loadMode eq "mapped" ? 1 : 0}]
    set legacy [dict create n_gpu_layers 0 load_mode $mapped]
    set load $legacy
    if {[dict exists $options model_load]} {
        set load [dict merge $load [dict get $options model_load]]
    }
    set mode [dict get $load load_mode]
    if {$mode ni {0 1}} {
        throw {RESIDENT ARTIFACT} "resident load mode must be read or mapped"
    }
    # The producer supplies E1-ordered load keys. Preserve that order after
    # the two historic defaults. Tensor checking affects acquisition only.
    set identityOptions [dict remove $load check_tensors]
    set tag [expr {$identityOptions eq [list n_gpu_layers 0 load_mode $mode]
        ? $profile : "linux-gguf-v2"}]
    set artifact [dict create path $path identity [list $tag $digest $size $identityOptions]]
    if {$fields} {
        # Materialize load defaults at the recipe boundary, even if the
        # caller supplied only context options or a partial load dictionary.
        dict set options model_load $load
        dict set artifact options $options
    }
    return $artifact
}

##########
# ::tclllama::resident::recipeOptions
#
# Description: Read resolved native options from the immutable worker recipe.
# Syntax: recipeOptions target
# Arguments: target - Name of the native binding receiving the options.
# Returns: Options for target, or the empty dict for historical recipes.
# Errors: None.
# Side effects: None.
proc ::tclllama::resident::recipeOptions {target} {
    variable configuration
    if {[dict exists $configuration options $target]} {
        return [dict get $configuration options $target]
    }
    return {}
}

##########
# ::tclllama::resident::fileStamp
#
# Description: Observe the metadata used to detect ordinary file replacement.
# Syntax: fileStamp path
# Arguments: path - Trusted model path.
# Returns: Metadata dict for a regular file.
# Errors: RESIDENT ARTIFACT or filesystem error.
# Side effects: Reads file metadata.
proc ::tclllama::resident::fileStamp {path} {
    file stat $path stat
    if {$stat(type) ne "file"} {
        throw {RESIDENT ARTIFACT} "expected a regular weight file"
    }
    return [dict create dev $stat(dev) ino $stat(ino) size $stat(size) \
        mtime $stat(mtime) ctime $stat(ctime)]
}

##########
# ::tclllama::resident::kind
#
# Description: Derive the supervisor capability for an immutable recipe.
# Syntax: kind artifact
# Arguments: artifact - Output of identify or catalogRecipe.
# Returns: A 64-character hexadecimal request kind.
# Errors: Provider and dict errors propagate.
# Side effects: Hashes the encoded canonical identity.
proc ::tclllama::resident::kind {artifact} {
    set identity [encoding convertto utf-8 [dict get $artifact identity]]
    return [::tclllamaRegistryHash::hashBytes $identity [::tclllamaRegistryHash::provider]]
}

##########
# ::tclllama::resident::ownerSpec
#
# Description: Bind a Thread owner to one immutable recipe.
# Syntax: ownerSpec artifact ?capability?
# Arguments: artifact - Output of identify or catalogRecipe. capability - Optional distinct kind for
#    selecting a particular replica. The default derives from the identity.
# Returns: A trusted Thread owner specification.
# Errors: Invalid Tcl values or package load errors propagate.
# Side effects: Loads the native producer script package on demand.
proc ::tclllama::resident::ownerSpec {artifact {capability {}}} {
    package require -exact tclllama::execution::native 0.1.0
    if {$capability eq {}} {
        set capability [kind $artifact]
    }
    return [dict merge [::tclllama::execution::native::ownerSpec [list $capability]] \
        [dict create resident $artifact]]
}

# ---------- Interpreter-local ownership ----------

##########
# ::tclllama::resident::configure
#
# Description: Bind the private worker to its immutable artifact and status sink.
# Syntax: configure artifact reportCmd
# Arguments: artifact - Verified recipe. reportCmd - Trusted synchronous owner alias.
# Returns: Empty string.
# Errors: Report errors propagate during startup.
# Side effects: Initializes the worker without loading weights.
proc ::tclllama::resident::configure {artifact reportCmd} {
    variable configuration $artifact
    variable report $reportCmd
    publish
}

##########
# ::tclllama::resident::projectorRecipe
#
# Description: Return the optional projector bound to this weight owner.
# Syntax: projectorRecipe
# Arguments: None.
# Returns: Trusted cold catalog recipe or an empty value for text-only owners.
# Errors: None.
# Side effects: None.
proc ::tclllama::resident::projectorRecipe {} {
    variable configuration
    if {[dict exists $configuration projector]} {
        return [dict get $configuration projector]
    }
    return {}
}

##########
# ::tclllama::resident::publish
#
# Description: Copy lifecycle metadata to the worker owner's latest-value slot.
# Syntax: publish
# Arguments: None.
# Returns: Empty string.
# Errors: Report errors propagate.
# Side effects: Publishes state, identity and counters. The model handle stays local.
proc ::tclllama::resident::publish {} {
    variable configuration
    variable report
    variable state
    {*}$report [dict merge $state [dict create identity [dict get $configuration identity]]]
    return
}

##########
# ::tclllama::resident::load
#
# Description: Verify a cold artifact and load a single-file model under native scope.
# Syntax: load checkpointCmd
# Arguments: checkpointCmd - Trusted no-argument cancellation prefix.
# Returns: Empty string after the model is installed in this interpreter.
# Errors: Propagates verification, checkpoint and native errors.
# Side effects: Opens GGUF metadata, installs model weights and updates counters.
# Preconditions: A catalog recipe holds protection in the transport before dispatch.
# Processing flow: Reverify identity, reject split weights, then install the model.
proc ::tclllama::resident::load {checkpointCmd} {
    variable configuration
    variable model
    variable state

    # --- P1. Verify the exact cold-load recipe
    set began [clock clicks -microseconds]
    set path [dict get $configuration path]
    set stamp [fileStamp $path]
    if {[dict exists $configuration mappingStamp] &&
            $stamp ne [dict get $configuration mappingStamp]} {
        throw {RESIDENT ARTIFACT} "mapped sharing requires the original verified file"
    }
    set identity [dict get $configuration identity]
    set loadIdentity [lindex $identity 3]
    set mode [expr {[dict get $loadIdentity load_mode] == 1 ? "mapped" : "read"}]
    set resolved {}
    if {[dict exists $configuration options]} {
        set resolved [dict get $configuration options]
    }
    set verified [identify $path {} $mode $resolved]
    if {[dict get $verified identity] ne $identity} {
        throw {RESIDENT ARTIFACT} "weight bytes no longer match the configured identity"
    }
    {*}$checkpointCmd
    dict set state verifyUs [expr {[clock clicks -microseconds] - $began}]

    # --- P2. Reject GGUF files that would open additional shards
    set metadata [llama::gguf_open $path]
    try {
        if {![catch {llama::gguf $metadata get split.count} message metadataOptions]} {
            throw {RESIDENT ARTIFACT} "split GGUF is outside the resident profile"
        }
        if {$message ne "GGUF key not found: split.count"} {
            return -options $metadataOptions $message
        }
    } finally {
        if {[catch {llama::gguf_close $metadata} message closeOptions]} {
            dict set state state uncertain
            publish
            return -options $closeOptions $message
        }
    }
    {*}$checkpointCmd
    if {[fileStamp $path] ne $stamp} {
        throw {RESIDENT ARTIFACT} "weight file changed before load"
    }

    # --- P3. Install the model, retaining ownership even if cleanup fails
    set loading [clock clicks -microseconds]
    set load $loadIdentity
    if {[dict exists $verified options model_load]} {
        set load [dict get $verified options model_load]
    }
    set model [llama::model_load $path -options $load]
    dict incr state modelCreates
    dict set state object [dict get $state modelCreates]
    dict set state loadUs [expr {[clock clicks -microseconds] - $loading}]
    try {
        {*}$checkpointCmd
        if {[fileStamp $path] ne $stamp} {
            throw {RESIDENT ARTIFACT} "weight file changed during load"
        }
    } on error {message options} {
        freeModel
        return -options $options $message
    }
    dict set state availableUs [expr {[clock clicks -microseconds] - $began}]
}

##########
# ::tclllama::resident::acquire
#
# Description: Acquire exclusive use of the configured weights for one stamped job.
# Syntax: acquire token checkpointCmd
# Arguments: token - Owner, generation, epoch and job identity. checkpointCmd - Latch.
# Returns: Private native model handle in this interpreter.
# Errors: Cancellation, verification, native errors or RESIDENT BUSY.
# Side effects: Marks acquiring, optionally loads, then marks the lease active.
# Processing flow: Observe cancellation, acquire the model, and publish the lease.
proc ::tclllama::resident::acquire {token checkpointCmd} {
    variable model
    variable state

    # --- P1. Reserve only after checking cancellation
    {*}$checkpointCmd
    if {[dict get $state lease] ne {}} {
        throw {RESIDENT BUSY} "resident already has a lease"
    }
    dict set state lease $token
    dict set state state acquiring
    publish

    # --- P2. Load or reuse, proving rollback of a failed acquisition
    set cold [expr {$model eq {}}]
    try {
        if {$cold} {
            load $checkpointCmd
        } else {
            {*}$checkpointCmd
        }
    } on error {message options} {
        if {[dict get $state state] ne "uncertain" && (!$cold || $model eq {})} {
            release $token
        }
        return -options $options $message
    }

    # --- P3. Publish availability for this lease
    dict set state state active
    publish
    return $model
}

##########
# ::tclllama::resident::modelLoadCount
#
# Description: Count model objects created in this interpreter's resident slot.
# Syntax: modelLoadCount
# Arguments: None.
# Returns: Integer creation count, including a load subsequently rolled back.
# Errors: None expected.
# Side effects: None.
proc ::tclllama::resident::modelLoadCount {} {
    variable state
    return [dict get $state modelCreates]
}

##########
# ::tclllama::resident::contextEvent
#
# Description: Record successful native operations on request-local contexts.
# Syntax: contextEvent counter ?elapsed?
# Arguments: counter - contextCreates or contextFrees. elapsed - Creation microseconds.
# Returns: Empty string.
# Errors: Report errors propagate.
# Side effects: Updates the copied counters while the lease is active.
proc ::tclllama::resident::contextEvent {counter {elapsed 0}} {
    variable state
    dict incr state $counter
    if {$counter eq "contextCreates"} {
        dict set state contextUs $elapsed
    }
    publish
}

##########
# ::tclllama::resident::release
#
# Description: End a matching lease after the native work has unwound.
# Syntax: release token
# Arguments: token - Complete acquisition stamp.
# Returns: 1 for this release, 0 for a stale or repeated token.
# Errors: RESIDENT BUSY if any context remains outstanding.
# Side effects: Clears the active lease and records its release.
proc ::tclllama::resident::release {token} {
    variable model
    variable state
    if {$token eq {} || [dict get $state lease] ne $token} {
        return 0
    }
    if {[dict get $state state] eq "uncertain" ||
            [dict get $state contextCreates] != [dict get $state contextFrees]} {
        throw {RESIDENT BUSY} "request cleanup is still outstanding"
    }
    dict set state lastLease $token
    dict set state lease {}
    dict set state state [expr {$model eq {} ? "unloaded" : "idle"}]
    publish
    return 1
}

##########
# ::tclllama::resident::freeModel
#
# Description: Free the owner-local model and record the completed native call.
# Syntax: freeModel
# Arguments: None.
# Returns: Empty string.
# Errors: Native model release errors leave the model and counters outstanding.
# Side effects: Clears the handle only after release succeeds.
proc ::tclllama::resident::freeModel {} {
    variable model
    variable state
    if {$model ne {}} {
        set began [clock clicks -microseconds]
        if {[catch {llama::model_free $model} message options]} {
            dict set state state uncertain
            publish
            return -options $options $message
        }
        set model {}
        dict incr state modelFrees
        dict set state object {}
        dict set state unloadUs [expr {[clock clicks -microseconds] - $began}]
    }
    return
}

##########
# ::tclllama::resident::unload
#
# Description: Explicitly unload the idle resident and return its resulting state.
# Syntax: unload
# Arguments: None.
# Returns: Private worker snapshot with balanced counters when unloaded.
# Errors: RESIDENT BUSY during a lease. Native errors propagate.
# Side effects: Releases weights even though the worker stays open.
proc ::tclllama::resident::unload {} {
    variable state
    if {[dict get $state lease] ne {}} {
        throw {RESIDENT BUSY} "cannot unload an outstanding lease"
    }
    freeModel
    dict set state state unloaded
    publish
    return $state
}

##########
# ::tclllama::resident::settled
#
# Description: Check whether work cleanup is proven before the Thread receipt.
# Syntax: settled
# Arguments: None.
# Returns: Boolean.
# Errors: None expected.
# Side effects: None.
proc ::tclllama::resident::settled {} {
    variable state
    expr {[dict get $state lease] eq {} && [dict get $state state] ne "uncertain" &&
        [dict get $state contextCreates] == [dict get $state contextFrees]}
}
