# ========================================================================
# application_schema.tcl
# Project: Tcl-Llama
# Module: Application request schemas
# Description: Compile trusted shallow schema declarations and check typed trees.
# Public API: None. Internal to tclllama::application.
# Dependencies: Tcl 8.6 and tclllama::json.
# Lifecycle: Loaded with the application package, with no per-request state.
# Restrictions: Nested domain checks belong to the route's validator.
# References: APPLICATION.md.
# ========================================================================

package require Tcl 8.6
package require tclllama::json 0.1.0

##########
##########
## Namespace: ::tclllama::application::schema
## Description: Check schemas and typed JSON without HTTP or producer state.
## Public API: None.
## Internal groups: Declaration and value validation.
## State: Supported JSON tags.
## Dependencies: Tcl 8.6 and tclllama::json.
## Lifecycle: Initialized with the application package.
## Restrictions: Field declarations apply only to an object root.
namespace eval ::tclllama::application::schema {
    namespace export
    variable TYPES {object array string number boolean null}
}


# ---------- Declaration ----------

##########
# ::tclllama::application::schema::options
#
# Description: Apply unique, recognized option pairs to an existing dictionary.
# Syntax: ::tclllama::application::schema::options defaults pairs
# Arguments: defaults - Recognized keys and defaults; pairs - Trusted overrides.
# Returns: Merged dictionary.
# Errors: Malformed list, odd pair count, unknown key or duplicate option.
# Side effects: None.
proc ::tclllama::application::schema::options {defaults pairs} {
    if {[llength $pairs] % 2} {
        error "expected option pairs"
    }
    set seen {}
    foreach {key value} $pairs {
        if {![dict exists $defaults $key] || [dict exists $seen $key]} {
            error "unknown or duplicate option"
        }
        dict set seen $key 1
        dict set defaults $key $value
    }
    return $defaults
}

##########
# ::tclllama::application::schema::field
#
# Description: Compile a field declaration, converting numeric endpoints once.
# Syntax: ::tclllama::application::schema::field pairs
# Arguments: pairs - Trusted field options.
# Returns: Effective declaration with any numeric bounds converted.
# Errors: Invalid options, tag, flag, conversion, bound or inverted range.
# Side effects: None.
# Processing flow: P1. Check tag and flags. P2. Convert and order numeric bounds.
proc ::tclllama::application::schema::field {pairs} {
    variable TYPES

    # --- P1. Check declaration form
    set spec [options {type {} required 0 nullable 0 number {} min {} max {}} $pairs]
    set type [dict get $spec type]
    if {$type ni $TYPES || [dict get $spec required] ni {0 1}
        || [dict get $spec nullable] ni {0 1}} {
        error "invalid field declaration"
    }
    set mode [dict get $spec number]
    set min [dict get $spec min]
    set max [dict get $spec max]

    # --- P2. Convert inclusive numeric endpoints
    if {$mode eq {} && ($min ne {} || $max ne {})} {
        error "numeric bounds require a conversion mode"
    }
    if {$mode ne {}} {
        if {$type ne "number" || $mode ni {int64 double}} {
            error "invalid field conversion"
        }
        foreach endpoint {min max} {
            set bound [dict get $spec $endpoint]
            if {$bound ne {}} {
                dict set spec $endpoint [::tclllama::json::toNumber \
                    [::tclllama::json::make number $bound] $mode]
            }
        }
        if {$min ne {} && $max ne {} && [dict get $spec min] > [dict get $spec max]} {
            error "inverted numeric range"
        }
    }
    return $spec
}

##########
# ::tclllama::application::schema::compile
#
# Description: Validate root and object policies and compile each named field.
# Syntax: ::tclllama::application::schema::compile pairs
# Arguments: pairs - Trusted root, fields and unknown options.
# Returns: Effective schema with a dictionary of compiled fields.
# Errors: Invalid root or policy, malformed or duplicate field, or invalid declaration.
# Side effects: None.
proc ::tclllama::application::schema::compile {pairs} {
    variable TYPES
    set spec [options {root object fields {} unknown reject} $pairs]
    set root [dict get $spec root]
    set declarations [dict get $spec fields]
    if {$root ni $TYPES || [dict get $spec unknown] ni {reject allow}
        || ($root ne "object" && $declarations ne {}) || [llength $declarations] % 2} {
        error "invalid request schema"
    }
    set fields {}
    foreach {name declaration} $declarations {
        if {[dict exists $fields $name]} {
            error "duplicate field declaration"
        }
        dict set fields $name [field $declaration]
    }
    return [dict replace $spec fields $fields]
}


# ---------- Typed validation ----------

##########
# ::tclllama::application::schema::check
#
# Description: Check root, known member types, nullability, ranges and required members.
# Syntax: ::tclllama::application::schema::check spec node
# Arguments: spec - Compiled schema; node - Decoded JSON value.
# Returns: 1 when valid, 0 for a schema mismatch.
# Errors: An invalid compiled schema or decoded-node contract violation can propagate.
# Side effects: None.
# Processing flow: P1. Check root. P2. Check present members. P3. Check required members.
proc ::tclllama::application::schema::check {spec node} {
    # --- P1. Check the root before accessing its payload
    set root [dict get $spec root]
    if {[::tclllama::json::type $node] ne $root} {
        return 0
    }
    if {$root ne "object"} {
        return 1
    }

    # --- P2. Validate present object members
    set fields [dict get $spec fields]
    set seen {}
    foreach {name value} [::tclllama::json::payload $node object] {
        if {![dict exists $fields $name]} {
            if {[dict get $spec unknown] eq "reject"} {
                return 0
            }
            continue
        }
        dict set seen $name 1
        set field [dict get $fields $name]
        set tag [::tclllama::json::type $value]
        if {$tag eq "null" && [dict get $field nullable]} {
            continue
        }
        if {$tag ne [dict get $field type]} {
            return 0
        }
        set mode [dict get $field number]
        if {$mode ne {}} {
            if {[catch {::tclllama::json::toNumber $value $mode} number]} {
                return 0
            }
            set min [dict get $field min]
            set max [dict get $field max]
            if {($min ne {} && $number < $min) || ($max ne {} && $number > $max)} {
                return 0
            }
        }
    }

    # --- P3. Check presence separately from nullability
    dict for {name field} $fields {
        if {[dict get $field required] && ![dict exists $seen $name]} {
            return 0
        }
    }
    return 1
}
