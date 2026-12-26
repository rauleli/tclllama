# ========================================================================
# profile.tcl
# Project: Tcl-Llama
# Module: Execution profiles
# Description: Project flat resource dictionaries and apply explicit resource ceilings.
# Public API: check, resolve, identity, limit and targets in ::tclllama::profile.
# Dependencies: Tcl 8.6 core.
# Files: None.
# Usage: package require tclllama::profile; ::tclllama::profile::targets
# Lifecycle: The package index supplies the version. Calls retain no profiles or handles.
# Restrictions: Native commands own option ranges, device selection and effective settings.
# ========================================================================

package require Tcl 8.6

##########
##########
## Namespace: ::tclllama::profile
## Description: Value operations on execution profiles.
## Public API: check, resolve, identity, limit, targets.
## Internal groups: Option schema and ordered resource constraints.
## State: None.
## Dependencies: Tcl 8.6 core.
## Lifecycle: Load once per interpreter through the package index.
## Restrictions: No native queries or allocation of inference resources.
namespace eval ::tclllama::profile {
    namespace export check resolve identity limit targets
}


# ---------- Option ownership ----------

##########
# ::tclllama::profile::targets
#
# Description: Enumerate the supported option dictionaries in stable order.
# Syntax: ::tclllama::profile::targets
# Arguments: None.
# Returns: Six exact target names.
# Errors: None.
# Side effects: None.
proc ::tclllama::profile::targets {} {
    return [list model_load context_create embedding_context_create generate_plan fim_generate \
        projector_open]
}

##########
# ::tclllama::profile::schema
#
# Description: Define canonical order, destinations, resident identity, native name and budget.
# Syntax: ::tclllama::profile::schema
# Arguments: None.
# Returns: Rows keyed by profile option. Missing trailing fields mean no rename or ceiling.
# Errors: None.
# Side effects: None.
proc ::tclllama::profile::schema {} {
    lassign [targets] model context embedding plan fim projector
    set contexts [list $context $embedding]
    set generation [list $plan $fim]
    set shared [concat $contexts $generation]

    # Model options precede context options to retain the historical CPU recipe.
    return [dict create \
        n_gpu_layers       [list $model 1 {} layers] \
        load_mode          [list $model 1] \
        main_gpu           [list $model 1] \
        split_mode         [list $model 1] \
        devices            [list $model 1] \
        tensor_split       [list $model 1] \
        kv_overrides       [list $model 1] \
        lazy_mode          [list $model 1] \
        use_extra_bufts    [list $model 1] \
        no_host            [list $model 1] \
        load_mtp           [list $model 1] \
        check_tensors      [list $model 0] \
        n_ctx              [list $generation 0 {} count] \
        n_batch            [list $shared 0 {} count] \
        n_ubatch           [list $shared 0 {} count] \
        n_threads          [list $shared 0 {} count] \
        n_threads_batch    [list $shared 0 {} count] \
        n_seq_max          [list $contexts 0 {} count] \
        sequence_sampling  [list $context 0] \
        offload_kqv        [list $contexts 0] \
        flash_attn         [list $contexts 0] \
        flash_attn_type    [list $contexts 0] \
        type_k             [list $contexts 0] \
        type_v             [list $contexts 0] \
        no_perf            [list $contexts 0] \
        op_offload         [list $contexts 0] \
        swa_full           [list $contexts 0] \
        kv_unified         [list $contexts 0] \
        n_outputs_max      [list $contexts 0] \
        n_outputs_max_per_seq [list $contexts 0] \
        rope_scaling_type  [list $contexts 0] \
        rope_freq_base     [list $contexts 0] \
        rope_freq_scale    [list $contexts 0] \
        yarn_ext_factor    [list $contexts 0] \
        yarn_attn_factor   [list $contexts 0] \
        yarn_beta_fast     [list $contexts 0] \
        yarn_beta_slow     [list $contexts 0] \
        yarn_orig_ctx      [list $contexts 0] \
        projector_threads  [list $projector 0 threads count]]
}

##########
# ::tclllama::profile::check
#
# Description: Check the dictionary and its vocabulary, leaving native values opaque.
# Syntax: ::tclllama::profile::check profile
# Arguments: profile - Flat option dictionary.
# Returns: A new dictionary in schema order.
# Errors: TCLLLAMA PROFILE FORM or KEY key.
# Side effects: None.
proc ::tclllama::profile::check {profile} {
    if {[catch {dict size $profile}]} {
        throw {TCLLLAMA PROFILE FORM} "expected a profile dictionary"
    }
    set rules [schema]
    dict for {key value} $profile {
        if {![dict exists $rules $key]} {
            throw [list TCLLLAMA PROFILE KEY $key] "unknown profile key \"$key\""
        }
    }
    set result {}
    foreach key [dict keys $rules] {
        if {[dict exists $profile $key]} {
            dict set result $key [dict get $profile $key]
        }
    }
    return $result
}

##########
# ::tclllama::profile::resolve
#
# Description: Project resource options for one binding, excluding positional arguments.
# Syntax: ::tclllama::profile::resolve profile target
# Arguments: profile - Resource dictionary. target - Exact name from targets.
# Returns: A native options dictionary, without operation-specific arguments.
# Errors: TCLLLAMA PROFILE TARGET target or check errors.
# Side effects: None.
proc ::tclllama::profile::resolve {profile target} {
    if {$target ni [targets]} {
        throw [list TCLLLAMA PROFILE TARGET $target] "unknown profile target \"$target\""
    }
    set rules [schema]
    set result {}
    dict for {key value} [check $profile] {
        lassign [dict get $rules $key] destinations identifies alias
        if {$target in $destinations} {
            if {$alias ne {}} {
                set key $alias
            }
            dict set result $key $value
        }
    }
    return $result
}

##########
# ::tclllama::profile::identity
#
# Description: Select load options that distinguish resident weights in canonical order.
# Syntax: ::tclllama::profile::identity profile
# Arguments: profile - Resource dictionary with explicit load settings.
# Returns: The model option component of a resident identity.
# Errors: Propagates check errors.
# Side effects: None.
proc ::tclllama::profile::identity {profile} {
    set rules [schema]
    set result {}
    dict for {key value} [check $profile] {
        if {[lindex [dict get $rules $key] 1]} {
            dict set result $key $value
        }
    }
    return $result
}


# ---------- Resource ceilings ----------

##########
# ::tclllama::profile::bound
#
# Description: Order explicit resource counts, treating automatic layer offload as unbounded.
# Syntax: ::tclllama::profile::bound key kind value maximum mode
# Arguments: key - Option name. kind - count or layers. value - Request or inherited count.
#    maximum - Finite ceiling. mode - reject or clamp.
# Returns: Unchanged count or its explicit replacement.
# Errors: TCLLLAMA PROFILE VALUE, CEILING or LIMIT followed by the offending key.
# Side effects: None.
proc ::tclllama::profile::bound {key kind value maximum mode} {
    set minimum [expr {$kind eq "layers" ? 0 : 1}]
    if {![string is entier -strict $maximum] || $maximum < $minimum} {
        throw [list TCLLLAMA PROFILE CEILING $key] "invalid ceiling for $key"
    }
    if {![string is entier -strict $value]} {
        throw [list TCLLLAMA PROFILE VALUE $key] "expected an integer for $key"
    }
    set automatic [expr {$kind eq "layers" && $value == -1}]
    if {$value < $minimum && !$automatic} {
        throw [list TCLLLAMA PROFILE VALUE $key] "invalid request for $key"
    }
    if {!$automatic && $value <= $maximum} {
        return $value
    }
    if {$mode eq "reject"} {
        throw [list TCLLLAMA PROFILE LIMIT $key] "$key exceeds its ceiling"
    }
    return $maximum
}

##########
# ::tclllama::profile::limit
#
# Description:
#    Bound an explicit request without changing either input or inferring engine defaults.
#
# Syntax:
#    ::tclllama::profile::limit requested ceiling ?mode?
#
# Arguments:
#    requested - Flat resource dictionary. ceiling - Partial dictionary of ordered caps.
#    mode - reject (default) or clamp.
#
# Returns:
#    A canonical profile with dependent counts bounded by the resulting batch.
#
# Errors:
#    TCLLLAMA PROFILE MODE for an unknown mode, CEILING key for unsupported policy,
#    or structured errors from check and bound.
#
# Side effects:
#    None.
#
# Processing flow:
#    P1. Check both dictionaries and the full policy, including unused ceilings.
#    P2. Bound explicit values and the thread count inherited by plan and FIM.
#    P3. Preserve the native batch inequalities after any reductions.
#
# Example:
#    ::tclllama::profile::limit {n_batch 128 n_ubatch 64} {n_batch 32} clamp
proc ::tclllama::profile::limit {requested ceiling {mode reject}} {
    # --- P1. Check policy even when the request omits a capped key
    if {$mode ni {reject clamp}} {
        throw {TCLLLAMA PROFILE MODE} "mode must be reject or clamp"
    }
    set result [check $requested]
    set caps [check $ceiling]
    set rules [schema]
    dict for {key maximum} $caps {
        set kind [lindex [dict get $rules $key] 3]
        if {$kind eq {}} {
            throw [list TCLLLAMA PROFILE CEILING $key] "no ordered ceiling for $key"
        }
        bound $key $kind $maximum $maximum reject
    }

    # --- P2. Account for implicit batch threads only when policy constrains them
    dict for {key maximum} $caps {
        set kind [lindex [dict get $rules $key] 3]
        if {[dict exists $result $key]} {
            dict set result $key [bound $key $kind [dict get $result $key] $maximum $mode]
        } elseif {$key eq "n_threads_batch" && [dict exists $result n_threads]} {
            set inherited [dict get $result n_threads]
            set effective [bound $key $kind $inherited $maximum $mode]
            if {$effective != $inherited} {
                dict set result $key $effective
            }
        }
    }

    # --- P3. Zero outputs means the final batch, not an independently ordered value
    if {[dict exists $result n_batch]} {
        set batch [dict get $result n_batch]
        if {[dict exists $result n_ubatch]} {
            set micro [dict get $result n_ubatch]
            dict set result n_ubatch [bound n_ubatch count $micro $batch $mode]
        }
        set outputLimit $batch
        if {[dict exists $result n_outputs_max]} {
            set outputs [dict get $result n_outputs_max]
            if {![string is entier -strict $outputs] || $outputs != 0} {
                set outputLimit [bound n_outputs_max count $outputs $batch $mode]
                dict set result n_outputs_max $outputLimit
            }
        }
        if {[dict exists $result n_seq_max]} {
            set sequences [dict get $result n_seq_max]
            set reduced [bound n_seq_max count $sequences $outputLimit $mode]
            dict set result n_seq_max $reduced
        }
    }
    if {[dict exists $result sequence_sampling] && [dict exists $result n_seq_max] &&
            [dict get $requested n_seq_max] ne [dict get $result n_seq_max] &&
            [dict get $result n_seq_max] == 1 &&
            [string is true -strict [dict get $result sequence_sampling]]} {
        throw {TCLLLAMA PROFILE LIMIT n_seq_max} "sequence sampling requires multiple sequences"
    }
    return [check $result]
}
