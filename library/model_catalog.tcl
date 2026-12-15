# ========================================================================
# model_catalog.tcl
# Project: Tcl-Llama
# Module: Local model catalog
# License: MIT (repository LICENSE).
# Description: Resolve local identity, verify stored descriptors and inspect declarations.
# Public API: ::tclllama::catalog::openStore, normalize, listModels, inspect.
#    copyModel, deleteModel, referenceCounts, recover, pullModel, importGGUF, createModel,
#    inspectBlob and receiveBlob.
# Dependencies: Tcl 8.6, registry_sha256.tcl, registry_transaction.tcl and rl_json
#    0.15.7 or later in the
#    0.x series. GGUF inspection uses tclllama 0.1.0 on demand.
# Files: Reads named manifests and digest-addressed blobs under a caller-supplied root.
# Configuration: Explicit root, optional alias dictionary and manifest layout.
# Usage: See MODEL_CATALOG.md for an independent tclsh example.
# Lifecycle: Store configurations and returned records are Tcl dictionary values.
#    Channels and GGUF handles close before the call returns.
# Restrictions: Use a trusted, case-sensitive local filesystem. Inspections are
#    lock-free and must be coordinated externally when a stable view is required.
#    No HTTP, Thread or model execution.
# ========================================================================

package require Tcl 8.6
package require rl_json 0.15.7
source [file join [file dirname [info script]] registry_sha256.tcl]
source [file join [file dirname [info script]] registry_transaction.tcl]

##########
##########
## Namespace: ::tclllama::catalog
## Description: Read-only, interpreter-local catalog operations.
## Public API: openStore, normalize, listModels, inspect.
## Internal groups: Paths, manifests, JSON data, verification and GGUF declarations.
## State: Size and media-type constants. The caller owns each store configuration.
## Dependencies: Tcl core, rl_json, registry hashing and optional native GGUF reader.
## Lifecycle: No store handles to close. Each call manages its own input resources.
## Restrictions: Use only store configurations returned by openStore.
namespace eval ::tclllama::catalog {
    namespace export openStore normalize listModels inspect

    variable DEFAULT_HOST registry.ollama.ai
    variable MANIFEST_LIMIT 4194304
    variable CONFIG_LIMIT 4194304
    variable MANIFEST_MEDIA application/vnd.docker.distribution.manifest.v2+json
    variable CONFIG_MEDIA application/vnd.docker.container.image.v1+json
    variable LAYER_ROLES [dict create         application/vnd.ollama.image.model weights         application/vnd.ollama.image.template template         application/vnd.ollama.image.prompt template         application/vnd.ollama.image.system system         application/vnd.ollama.image.params parameters         application/vnd.ollama.image.license license         application/vnd.ollama.image.projector projector         application/vnd.ollama.image.adapter adapter         application/vnd.ollama.image.messages messages         application/vnd.ollama.image.draft draft]
}

# ---------- Identity and paths ----------

##########
# ::tclllama::catalog::normalize
#
# Description: Expand the local name defaults and separate an optional manifest digest.
# Syntax: ::tclllama::catalog::normalize reference
# Arguments:
#    reference - ASCII name, owner/name or host/owner/name with optional :tag,
#        optionally pinned with @sha256:<64 lowercase hex digits>. A bare
#        sha256 digest or @sha256 digest also requests immutable lookup.
# Returns: Dictionary with host, namespace, name, tag, canonical and manifestDigest.
#    Name fields are empty for digest-only references.
# Errors: TCLLLAMA CATALOG REFERENCE for invalid or ambiguous syntax.
# Side effects: None.
# Processing flow:
#    P1. Split and validate the optional digest.
#    P2. Parse and validate the named fields and assemble the canonical name.
# Example: ::tclllama::catalog::normalize team/model:stable
proc ::tclllama::catalog::normalize {reference} {
    variable DEFAULT_HOST

    # --- P1. Split and validate the optional manifest digest
    set name $reference
    set manifestDigest {}
    if {[string first @ $reference] >= 0} {
        if {![regexp {^([^@]*)@(sha256:[0-9a-f]{64})$} $reference -> name manifestDigest]} {
            throw {TCLLLAMA CATALOG REFERENCE} "invalid pinned model reference"
        }
    } elseif {[regexp {^sha256:[0-9a-f]{64}$} $reference]} {
        set name {}
        set manifestDigest $reference
    } elseif {[string match sha256:* $reference]} {
        throw {TCLLLAMA CATALOG REFERENCE} "invalid manifest digest"
    }
    if {$name eq {} && $manifestDigest ne {}} {
        return [dict create host {} namespace {} name {} tag {} canonical {} \
            manifestDigest $manifestDigest]
    }

    # --- P2. Parse and validate local names with the established defaults
    set host $DEFAULT_HOST
    set owner library
    set parts [split $name /]
    switch -exact -- [llength $parts] {
        1 {
            lassign $parts tail
        }
        2 {
            lassign $parts owner tail
        }
        3 {
            lassign $parts host owner tail
        }
        default {
            throw {TCLLLAMA CATALOG REFERENCE} "invalid model reference"
        }
    }
    if {![regexp {^[A-Za-z0-9_][A-Za-z0-9._-]{0,252}(:[0-9]{1,5})?$} $host] ||
        ![regexp {^[A-Za-z0-9_][A-Za-z0-9._-]{0,79}$} $owner] ||
        ![regexp {^([A-Za-z0-9_][A-Za-z0-9._-]{0,79})(:([A-Za-z0-9_][A-Za-z0-9._-]{0,79}))?$} \
            $tail -> model tagSuffix tag]} {
        throw {TCLLLAMA CATALOG REFERENCE} "invalid model reference"
    }
    if {$tagSuffix eq {}} {
        set tag latest
    }
    return [dict create host $host namespace $owner name $model tag $tag \
        canonical "$host/$owner/$model:$tag" manifestDigest $manifestDigest]
}

##########
# ::tclllama::catalog::displayName
#
# Description: Format the short display name of a normalized named identity.
# Syntax: displayName identity
# Arguments: identity - Named reference returned by normalize or catalog resolution.
# Returns: Name and tag, with namespace and host when needed.
# Errors: Missing identity fields raise a dict error.
# Side effects: None.
proc ::tclllama::catalog::displayName {identity} {
    variable DEFAULT_HOST
    if {[dict get $identity host] ne $DEFAULT_HOST} {
        return [dict get $identity canonical]
    }
    set name "[dict get $identity name]:[dict get $identity tag]"
    if {[dict get $identity namespace] ne "library"} {
        set name "[dict get $identity namespace]/$name"
    }
    return $name
}

##########
# ::tclllama::catalog::openStore
#
# Description: Capture a store root and normalize caller-provided aliases.
# Syntax: ::tclllama::catalog::openStore root ?aliases? ?layout? ?policy?
# Arguments:
#    root - Nonempty absolute or current-directory-relative filesystem path.
#    aliases - Dictionary of alias name to target reference. Default empty.
#    layout - registry (default, owner/name/tag) or ollama (host/owner/name/tag).
#    policy - default for local callers or administrative for capped size-only reads.
# Returns: Store dictionary with absolute root, normalized aliases, layout and any read limits.
# Errors: TCLLLAMA CATALOG STORE, PATH, ALIAS, REFERENCE or LIMIT. POSIX errors may propagate.
# Side effects: Checks filesystem nodes without creating the root.
# Processing flow:
#    P1. Validate the layout and capture a lexical, checked absolute root.
#    P2. Normalize aliases and their targets. Resolution checks chains on use.
# Example: set store [::tclllama::catalog::openStore ./models {small team/model:q4}]
proc ::tclllama::catalog::openStore {root {aliases {}} {layout registry} {policy default}} {
    if {$policy ni {default administrative}} {
        throw {TCLLLAMA CATALOG STORE} "invalid catalog read policy"
    }
    # --- P1. Capture and check the root without following filesystem links
    if {$layout ni {registry ollama} || $root eq {} || [string first \x00 $root] >= 0 ||
        [string match ~* $root] || [file pathtype $root] eq {volumerelative}} {
        throw {TCLLLAMA CATALOG STORE} "invalid store root or layout"
    }
    set root [::tclllamaStoreTxn::absoluteRoot $root]

    # --- P2. Normalize alias keys and targets once
    if {[catch {dict size $aliases}]} {
        throw {TCLLLAMA CATALOG ALIAS} "aliases must be a dictionary"
    }
    set store [dict create root $root layout $layout aliases {}]
    if {$policy eq {administrative}} {
        if {[dict size $aliases] > 16} {
            throw {TCLLLAMA CATALOG LIMIT} "too many catalog aliases"
        }
        dict set store limits {entries 256 rows 64 manifest 131072 config 65536 layers 32 gguf 2}
    }
    dict for {alias target} $aliases {
        set key [normalize $alias]
        set normalized [normalize $target]
        set canonical [dict get $key canonical]
        if {$canonical eq {} || [dict get $key manifestDigest] ne {} ||
            [dict exists $store aliases $canonical]} {
            throw {TCLLLAMA CATALOG ALIAS} "invalid or duplicate alias: $alias"
        }
        if {[pathStat [manifestPath $store $key] file] ne {}} {
            throw {TCLLLAMA CATALOG ALIAS} "alias collides with a named manifest: $canonical"
        }
        if {[dict get $normalized canonical] ne {}} {
            manifestPath $store $normalized
        }
        dict set store aliases $canonical $normalized
    }
    return $store
}

##########
# ::tclllama::catalog::pathStat
#
# Description: Check a catalog path with the shared store path reader.
# Syntax: ::tclllama::catalog::pathStat path kind
# Arguments: path - Absolute lexical path. kind - file or directory.
# Returns: Size and mtime dictionary or an empty value for absence.
# Errors: TCLLLAMA CATALOG PATH or a filesystem error.
# Side effects: Performs lstat along the path.
proc ::tclllama::catalog::pathStat {path kind} {
    return [::tclllamaStoreTxn::pathStat $path $kind]
}

##########
# ::tclllama::catalog::manifestPath
#
# Description: Join validated name fields under the configured manifest tree.
# Syntax: ::tclllama::catalog::manifestPath store identity
# Arguments: store - Store dictionary. identity - Normalized named identity.
# Returns: Absolute lexical manifest path.
# Errors: TCLLLAMA CATALOG REFERENCE for a foreign host in registry layout.
# Side effects: None.
proc ::tclllama::catalog::manifestPath {store identity} {
    variable DEFAULT_HOST
    set parts [list [dict get $store root] manifests]
    set host [dict get $identity host]
    if {[dict get $store layout] eq {ollama}} {
        lappend parts $host
    } elseif {$host ne $DEFAULT_HOST} {
        throw {TCLLLAMA CATALOG REFERENCE} "registry layout cannot resolve host $host"
    }
    foreach key {namespace name tag} {
        lappend parts [dict get $identity $key]
    }
    return [file join {*}$parts]
}

##########
# ::tclllama::catalog::walkNames
#
# Description: Enumerate named manifest candidates at the configured depth.
# Syntax: ::tclllama::catalog::walkNames directory depth parts remainingName
# Arguments:
#    directory - Checked absolute directory. depth - Number of remaining levels.
#    parts - Relative components. remainingName - Caller entry budget variable.
#    A negative budget allows the default uncapped traversal.
# Returns: List of component lists. Linked directories are excluded.
# Errors: POSIX or unexpected filesystem errors propagate.
# Side effects: Lists directories and checks candidate nodes.
proc ::tclllama::catalog::walkNames {directory depth parts remainingName} {
    upvar 1 $remainingName remaining
    set children [glob -nocomplain -directory $directory -- *]
    if {$remaining >= 0} {
        if {[llength $children] > $remaining} {
            throw {TCLLLAMA CATALOG LIMIT} "catalog directory entry quota exceeded"
        }
        incr remaining -[llength $children]
    }
    set names {}
    foreach child $children {
        set next [linsert $parts end [file tail $child]]
        if {$depth == 1} {
            lappend names $next
        } elseif {[file type $child] eq {directory}} {
            lappend names {*}[walkNames $child [expr {$depth - 1}] $next remaining]
        }
    }
    return $names
}

##########
# ::tclllama::catalog::names
#
# Description: Discover addressable manifest candidates in sorted canonical order.
# Syntax: ::tclllama::catalog::names store
# Arguments: store - Store dictionary.
# Returns: List of normalized identities, empty if no manifest directory exists.
# Errors: TCLLLAMA CATALOG PATH or filesystem errors from the manifest tree.
# Side effects: Lists configured local directories.
proc ::tclllama::catalog::names {store} {
    set directory [file join [dict get $store root] manifests]
    if {[pathStat $directory directory] eq {}} {
        return {}
    }
    set depth [expr {[dict get $store layout] eq {ollama} ? 4 : 3}]
    set named {}
    set entryBudget -1
    if {[dict exists $store limits]} {
        set entryBudget [dict get $store limits entries]
    }
    foreach parts [walkNames $directory $depth {} entryBudget] {
        set prefix [join [lrange $parts 0 end-1] /]
        set tag [lindex $parts end]
        if {![catch {normalize "$prefix:$tag"} identity] &&
            [manifestPath $store $identity] eq [file join $directory {*}$parts]} {
            dict set named [dict get $identity canonical] $identity
        }
    }
    if {[dict exists $store limits] && [dict size $named] > [dict get $store limits rows]} {
        throw {TCLLLAMA CATALOG LIMIT} "catalog row quota exceeded"
    }
    set result {}
    foreach name [lsort -ascii [dict keys $named]] {
        lappend result [dict get $named $name]
    }
    return $result
}

# ---------- Typed manifest and blob readers ----------

##########
# ::tclllama::catalog::readBytes
#
# Description: Read a bounded binary input and close its channel on every result.
# Syntax: ::tclllama::catalog::readBytes path limit
# Arguments: path - Checked file path. limit - Nonnegative maximum byte count.
# Returns: Tcl byte array.
# Errors: TCLLLAMA CATALOG LIMIT or channel error. Close failure takes precedence.
# Side effects: Opens, reads and closes the file.
proc ::tclllama::catalog::readBytes {path limit} {
    set channel [open $path rb]
    try {
        set bytes [read $channel [expr {$limit + 1}]]
        if {[string length $bytes] > $limit} {
            throw {TCLLLAMA CATALOG LIMIT} "catalog input exceeds $limit bytes"
        }
        return $bytes
    } finally {
        close $channel
    }
}

##########
# ::tclllama::catalog::utf8
#
# Description: Decode stored text and reject input that cannot round-trip as UTF-8.
# Syntax: ::tclllama::catalog::utf8 bytes
# Arguments: bytes - Tcl byte array.
# Returns: Tcl string.
# Errors: TCLLLAMA CATALOG ENCODING for non-round-tripping bytes.
# Side effects: None.
proc ::tclllama::catalog::utf8 {bytes} {
    set text [encoding convertfrom utf-8 $bytes]
    if {[encoding convertto utf-8 $text] ne $bytes} {
        throw {TCLLLAMA CATALOG ENCODING} "invalid UTF-8 input"
    }
    return $text
}

##########
# ::tclllama::catalog::jsonField
#
# Description: Require a JSON field of the specified type before converting it.
# Syntax: ::tclllama::catalog::jsonField json key type
# Arguments: json - JSON object. key - Member name. type - Expected rl_json type.
# Returns: Extracted JSON value, retaining its JSON kind.
# Errors: TCLLLAMA CATALOG FORMAT for an absent or wrong-type member.
# Side effects: None.
# Dependencies: rl_json.
proc ::tclllama::catalog::jsonField {json key type} {
    if {![::rl_json::json exists $json $key] || [::rl_json::json type $json $key] ne $type} {
        throw {TCLLLAMA CATALOG FORMAT} "expected $type field $key"
    }
    return [::rl_json::json extract $json $key]
}

##########
# ::tclllama::catalog::typedValue
#
# Description: Copy a JSON value into recursively type-tagged Tcl dictionaries.
# Syntax: ::tclllama::catalog::typedValue json ?depth?
# Arguments: json - JSON value. depth - Current nesting depth, default zero.
# Returns: Dictionary with type and value. Objects hold dictionaries, arrays hold lists,
#    numbers keep exact decimal lexemes, booleans are 0/1 and null has empty value.
# Errors: TCLLLAMA CATALOG LIMIT beyond 64 levels, or rl_json parsing errors.
# Side effects: None.
# Dependencies: rl_json.
proc ::tclllama::catalog::typedValue {json {depth 0}} {
    if {$depth > 64} {
        throw {TCLLLAMA CATALOG LIMIT} "configuration exceeds 64 levels"
    }
    set type [::rl_json::json type $json]
    set value {}
    switch -exact -- $type {
        object {
            foreach key [::rl_json::json keys $json] {
                set entry [::rl_json::json extract $json $key]
                dict set value $key [typedValue $entry [expr {$depth + 1}]]
            }
        }
        array {
            set count [::rl_json::json length $json]
            for {set i 0} {$i < $count} {incr i} {
                set entry [::rl_json::json extract $json $i]
                lappend value [typedValue $entry [expr {$depth + 1}]]
            }
        }
        default {
            set value [::rl_json::json get $json]
        }
    }
    return [dict create type $type value $value]
}

##########
# ::tclllama::catalog::descriptor
#
# Description: Validate a stored descriptor and resolve its role and blob path.
# Syntax: ::tclllama::catalog::descriptor store json position
# Arguments: store - Store dictionary. json - Descriptor object.
#    position - config for the top-level descriptor or a zero-based layer index.
# Returns: Descriptor dictionary with position, role, mediaType, digest, size,
#    path and any declared name or from values.
# Errors: TCLLLAMA CATALOG FORMAT for wrong types, digest syntax or byte count.
# Side effects: None.
# Dependencies: rl_json.
proc ::tclllama::catalog::descriptor {store json position} {
    variable CONFIG_MEDIA
    variable LAYER_ROLES

    set digest [::rl_json::json get [jsonField $json digest string]]
    set size [::rl_json::json get [jsonField $json size number]]
    if {![regexp {^sha256:[0-9a-f]{64}$} $digest] ||
        ![regexp {^(0|[1-9][0-9]{0,18})$} $size] || $size > 9223372036854775807} {
        throw {TCLLLAMA CATALOG FORMAT} "invalid descriptor digest or size at $position"
    }

    set media $CONFIG_MEDIA
    if {$position ne {config} || {mediaType} in [::rl_json::json keys $json]} {
        set media [::rl_json::json get [jsonField $json mediaType string]]
    }
    set role unknown
    if {$position eq {config}} {
        if {$media in [list $CONFIG_MEDIA application/vnd.oci.image.config.v1+json]} {
            set role config
        }
    } elseif {[dict exists $LAYER_ROLES $media]} {
        set role [dict get $LAYER_ROLES $media]
    }
    set path [file join [dict get $store root] blobs [::tclllamaRegistryHash::blobFilename $digest]]
    set component [dict create position $position role $role mediaType $media digest $digest \
        size $size path $path]
    foreach key {name from} {
        if {$key in [::rl_json::json keys $json]} {
            dict set component $key [::rl_json::json get [jsonField $json $key string]]
        }
    }
    return $component
}

##########
# ::tclllama::catalog::decodeManifest
#
# Description: Decode a supported flat manifest while preserving descriptor order.
# Syntax: ::tclllama::catalog::decodeManifest store bytes
# Arguments: store - Store dictionary. bytes - Raw manifest bytes.
# Returns: Dictionary with schemaVersion, mediaType, descriptors and any runner/format declarations.
# Errors: TCLLLAMA CATALOG UNSUPPORTED for other manifest envelopes. FORMAT,
#    ENCODING or rl_json errors for malformed input.
# Side effects: None.
# Dependencies: rl_json.
# Processing flow:
#    P1. Identify the manifest envelope and schema.
#    P2. Validate the optional config and required layer array.
#    P3. Copy validated declarations and local recipe provenance.
proc ::tclllama::catalog::decodeManifest {store bytes} {
    variable MANIFEST_MEDIA

    # --- P1. Recognize flat schema-2 manifests
    set json [utf8 $bytes]
    if {![::rl_json::json valid -extensions {} $json] ||
        [::rl_json::json type $json] ne {object}} {
        throw {TCLLLAMA CATALOG FORMAT} "manifest must be a JSON object"
    }
    set schema [::rl_json::json get [jsonField $json schemaVersion number]]
    if {![regexp {^(0|[1-9][0-9]*)$} $schema]} {
        throw {TCLLLAMA CATALOG FORMAT} "invalid manifest schemaVersion"
    }
    set media {}
    if {{mediaType} in [::rl_json::json keys $json]} {
        set media [::rl_json::json get [jsonField $json mediaType string]]
    }
    if {$schema ne {2} ||
        $media ni [list {} $MANIFEST_MEDIA application/vnd.oci.image.manifest.v1+json]} {
        throw {TCLLLAMA CATALOG UNSUPPORTED} "unsupported manifest schema or media type"
    }
    if {{manifests} in [::rl_json::json keys $json] || {digest} in [::rl_json::json keys $json]} {
        throw {TCLLLAMA CATALOG UNSUPPORTED} "manifest references require another storage layout"
    }

    # --- P2. Decode the descriptors in manifest order
    set descriptors {}
    if {{config} in [::rl_json::json keys $json]} {
        lappend descriptors [descriptor $store [jsonField $json config object] config]
    }
    set layers [jsonField $json layers array]
    set count [::rl_json::json length $layers]
    if {[dict exists $store limits] && $count > [dict get $store limits layers]} {
        throw {TCLLLAMA CATALOG LIMIT} "catalog layer quota exceeded"
    }
    for {set i 0} {$i < $count} {incr i} {
        set layer [::rl_json::json extract $layers $i]
        if {[::rl_json::json type $layer] ne {object}} {
            throw {TCLLLAMA CATALOG FORMAT} "layer $i must be an object"
        }
        lappend descriptors [descriptor $store $layer $i]
    }
    # --- P3. Copy declarations and validate local recipe provenance
    set manifest [dict create schemaVersion $schema mediaType $media descriptors $descriptors]
    foreach key {runner format} {
        if {$key in [::rl_json::json keys $json]} {
            dict set manifest $key [::rl_json::json get [jsonField $json $key string]]
        }
    }
    if {{recipe} in [::rl_json::json keys $json]} {
        set recipe [jsonField $json recipe object]
        set parent [::rl_json::json get [jsonField $recipe parentManifest string]]
        set inherited [::rl_json::json get [jsonField $recipe inheritedLayers number]]
        if {[lsort [::rl_json::json keys $recipe]] ne {inheritedLayers parentManifest} ||
            ![regexp {^sha256:[0-9a-f]{64}$} $parent] ||
            ![regexp {^(0|[1-9][0-9]{0,9})$} $inherited] || $inherited > $count} {
            throw {TCLLLAMA CATALOG FORMAT} "invalid local recipe provenance"
        }
        dict set manifest recipe [dict create parentManifest $parent inheritedLayers $inherited]
    }
    return $manifest
}

##########
# ::tclllama::catalog::checkBlob
#
# Description: Check one descriptor to the selected verification level.
# Syntax: ::tclllama::catalog::checkBlob component check provider digestCacheVarName ?reportType?
# Arguments: component - Resolved descriptor. check - existence, size or digest.
#    provider - SHA-256 flag or empty for lazy selection. digestCacheVarName - Call-local cache.
#    reportType - Return invalid_type for an unsafe path when true (default false).
# Returns: Descriptor with actualSize when present, and a verification status.
#    Status is present, size, digest, missing, size_mismatch, digest_mismatch, invalid_type or unreadable.
# Errors: None expected for a validated descriptor and call state.
# Side effects: Stats the blob, hashes it only in digest mode and updates the call-local cache.
# Processing flow:
#    P1. Check path and optionally size.
#    P2. Compute or reuse the full digest only when requested.
proc ::tclllama::catalog::checkBlob {component check provider digestCacheVarName {reportType 0}} {
    upvar 1 $digestCacheVarName digestCache
    set path [dict get $component path]

    # --- P1. Check the path and declared size according to policy
    if {[catch {pathStat $path file} stat options]} {
        set status unreadable
        if {$reportType && [dict get $options -errorcode] eq {TCLLLAMA CATALOG PATH}} {
            set status invalid_type
        }
        dict set component diagnostic $stat
        dict set component verification $status
    } elseif {$stat eq {}} {
        dict set component verification missing
    } else {
        set actualSize [dict get $stat size]
        dict set component actualSize $actualSize
        if {$check eq {existence}} {
            dict set component verification present
        } elseif {[dict get $component size] ne {} && $actualSize != [dict get $component size]} {
            dict set component verification size_mismatch
        } else {
            dict set component verification size
        }
    }

    # --- P2. Hash only size-verified blobs, once per path in this call
    if {$check eq {digest} && [dict get $component verification] eq {size}} {
        if {![dict exists $digestCache $path]} {
            if {[catch {
                if {$provider eq {}} {
                    set provider [::tclllamaRegistryHash::provider]
                }
                ::tclllamaRegistryHash::hashFile $path $provider
            } hash]} {
                dict set component diagnostic $hash
                dict set component verification unreadable
                return $component
            }
            dict set digestCache $path "sha256:$hash"
        }
        set actual [dict get $digestCache $path]
        dict set component actualDigest $actual
        dict set component verification \
            [expr {$actual eq [dict get $component digest] ? {digest} : {digest_mismatch}}]
    }
    return $component
}

##########
# ::tclllama::catalog::readConfig
#
# Description: Read a bounded configuration component, retaining its provenance.
# Syntax: ::tclllama::catalog::readConfig component provider ?limit?
# Arguments: component - Checked descriptor. provider - SHA-256 provider flag.
#    limit - Optional byte limit, empty for the catalog default.
# Returns: Type/value dictionary with sourceDigest and position.
# Errors: TCLLLAMA CATALOG FORMAT, LIMIT, ENCODING or INTEGRITY, or an input error.
# Side effects: Reads a configuration blob and closes it.
# Dependencies: rl_json for JSON configuration, parameters and messages.
proc ::tclllama::catalog::readConfig {component provider {limit {}}} {
    variable CONFIG_LIMIT
    if {$limit eq {}} {
        set limit $CONFIG_LIMIT
    }
    set role [dict get $component role]
    set bytes [readBytes [dict get $component path] $limit]
    if {[string length $bytes] != [dict get $component size] ||
        ([dict get $component verification] eq {digest} &&
        "sha256:[::tclllamaRegistryHash::hashBytes $bytes $provider]" ne
        [dict get $component digest])} {
        throw {TCLLLAMA CATALOG INTEGRITY} "configuration bytes changed or size is invalid"
    }
    set text [utf8 $bytes]
    if {$role in {config parameters messages}} {
        set expected [expr {$role eq {messages} ? {array} : {object}}]
        if {![::rl_json::json valid -extensions {} $text] ||
            [::rl_json::json type $text] ne $expected} {
            throw {TCLLLAMA CATALOG FORMAT} "$role must contain a JSON $expected"
        }
        set record [typedValue $text]
    } else {
        set record [dict create type string value $text]
    }
    dict set record sourceDigest [dict get $component digest]
    dict set record position [dict get $component position]
    return $record
}

##########
# ::tclllama::catalog::configuration
#
# Description: Derive the request configuration from ordered stored components.
# Syntax: ::tclllama::catalog::configuration components provider ?limit?
# Arguments: components - Checked descriptors. provider - SHA-256 provider flag.
#    limit - Optional byte cap per configuration blob.
# Returns: Dictionary with from, requested, effective, declaredCapabilities and diagnostics.
#    A failed or absent selected component remains unresolved.
# Errors: None expected for valid call state.
# Side effects: Reads supported configuration blobs only.
# Processing flow:
#    P1. Collect ordered weight digests and compose configuration with provenance.
#    P2. Extract explicit manifest-config capability declarations when present.
proc ::tclllama::catalog::configuration {components provider {limit {}}} {
    set from {}
    set requested {}
    set capabilities {}
    set diagnostics {}

    # --- P1. Compose explicit configuration records in layer order
    foreach component $components {
        set role [dict get $component role]
        set digest [dict get $component digest]
        set verification [dict get $component verification]
        if {$role eq {weights}} {
            lappend from $digest
        } elseif {$role in {adapter projector draft}} {
            dict lappend requested $role $digest
        } elseif {$role in {config template system parameters messages license}} {
            set value [dict create type unresolved sourceDigest $digest \
                position [dict get $component position]]
            if {$verification in {present size digest}} {
                if {[catch {readConfig $component $provider $limit} content options]} {
                    set code [dict get $options -errorcode]
                    if {$limit ne {} && $code eq {TCLLLAMA CATALOG LIMIT}} {
                        return -options $options $content
                    }
                    set status [expr {$code eq {TCLLLAMA CATALOG LIMIT} ?
                        {unsupported} : {corrupt}}]
                    lappend diagnostics [dict create status $status role $role digest $digest \
                        code $code message $content]
                } else {
                    set value $content
                }
            }
            if {$role eq {license}} {
                dict lappend requested license $value
            } elseif {$role eq {parameters} && [dict get $value type] eq {object}} {
                if {[dict exists $requested parameters type] &&
                    [dict get $requested parameters type] eq {object}} {
                    set parameters [dict get $requested parameters value]
                } else {
                    set parameters {}
                }
                dict for {key setting} [dict get $value value] {
                    dict set setting sourceDigest $digest
                    dict set setting position [dict get $component position]
                    dict set parameters $key $setting
                }
                dict set value value $parameters
                dict set requested parameters $value
            } else {
                dict set requested $role $value
            }
        }
    }

    # --- P2. Return explicit claims separately from anything measured by the binding
    if {[dict exists $requested config value capabilities]} {
        set capabilities [dict get $requested config value capabilities]
        dict set capabilities sourceDigest [dict get $requested config sourceDigest]
    }
    return [dict create from $from requested $requested effective [dict create status deferred] \
        declaredCapabilities $capabilities diagnostics $diagnostics]
}

##########
# ::tclllama::catalog::ggufDeclarations
#
# Description: Copy metadata summaries from readable weight and projector files.
# Syntax: ::tclllama::catalog::ggufDeclarations components ?limit?
# Arguments: components - Checked descriptors. limit - Optional maximum number of GGUF
#    components. When set, read bounded prefixes and select fixed metadata fields.
# Returns: Dict with status and entries. Each entry identifies digest and role and records
#    a copied GGUF summary, bounded type-tagged fields or a reader diagnostic.
# Errors: Binding load failures propagate. Per-file reader errors are stored in entries.
# Side effects: May load tclllama. Opens and closes temporary GGUF handles.
# Dependencies: tclllama 0.1.0 with N5A GGUF commands.
# Processing flow:
#    P1. Load the file reader and select eligible components.
#    P2. Copy metadata within the lifetime of each GGUF handle.
proc ::tclllama::catalog::ggufDeclarations {components {limit {}}} {
    # --- P1. Load only the file reader, then select readable GGUF candidates
    package require tclllama 0.1.0
    set entries {}
    foreach component $components {
        set role [dict get $component role]
        if {$role ni {weights projector} ||
            [dict get $component verification] ni {present size digest}} {
            continue
        }
        if {$limit ne {} && [llength $entries] == $limit} {
            throw {TCLLLAMA CATALOG LIMIT} "GGUF component quota exceeded"
        }
        set entry [dict create digest [dict get $component digest] role $role]

        # --- P2. Copy typed declarations and close before proceeding to the next blob
        if {[catch {
            if {$limit eq {}} {
                set handle [::llama::gguf_open [dict get $component path]]
            } else {
                set path [dict get $component path]
                set channel [open $path rb]
                try {
                    set prefix [read $channel 8388608]
                } finally {
                    close $channel
                }
                try {
                    set handle [::llama::gguf_open -prefix $prefix]
                } on error {diagnostic details} {
                    if {[dict get $component actualSize] > [string length $prefix]} {
                        throw {TCLLLAMA CATALOG LIMIT} "GGUF could not be read within prefix quota"
                    }
                    return -options $details $diagnostic
                }
            }
            try {
                set info [::llama::gguf $handle info]
                if {$limit eq {}} {
                    set fields {}
                    foreach key [::llama::gguf $handle keys -limit 10000] {
                        set value [::llama::gguf $handle get $key]
                        if {[dict get $value type] eq {array}} {
                            set value [dict remove $value values offset]
                        }
                        dict set fields $key $value
                    }
                } else {
                    set fields [administrativeGgufFields $handle]
                }
                dict set entry keysTruncated [expr {[dict get $info key_count] > [dict size $fields]}]
                dict set entry info $info
                dict set entry fields $fields
            } finally {
                ::llama::gguf_close $handle
            }
        } message options]} {
            if {[dict get $options -errorcode] eq {TCLLLAMA CATALOG LIMIT}} {
                return -options $options $message
            }
            dict set entry status unreadable
            dict set entry code [dict get $options -errorcode]
            dict set entry message $message
        } else {
            dict set entry status read
        }
        lappend entries $entry
    }
    return [dict create status checked entries $entries]
}

##########
# ::tclllama::catalog::administrativeGgufFields
#
# Description: Select typed GGUF declarations suitable for the HTTP projection.
# Syntax: administrativeGgufFields handle
# Arguments: handle - Open native GGUF metadata handle.
# Returns: Fixed-key fields with scalar values or array type and count.
# Errors: Missing fields are omitted. Native handle errors propagate on open or info.
# Side effects: Reads metadata copied by the native parser.
proc ::tclllama::catalog::administrativeGgufFields {handle} {
    set keys {general.architecture general.file_type general.quantization_version
        tokenizer.ggml.tokens tokenizer.ggml.bos_token_id tokenizer.ggml.eos_token_id}
    if {![catch {::llama::gguf $handle get general.architecture} field] &&
            [dict get $field type] eq "string" &&
            [regexp {^[a-z][a-z0-9_-]{0,30}$} [dict get $field value]]} {
        set architecture [dict get $field value]
        foreach suffix {context_length embedding_length block_count attention.head_count
                attention.head_count_kv feed_forward_length} {
            lappend keys $architecture.$suffix
        }
    }
    set result {}
    foreach key $keys {
        if {![catch {::llama::gguf $handle get $key -limit 0} field]} {
            dict set result $key [dict remove $field values offset]
        } elseif {![catch {::llama::gguf $handle get $key} field] &&
                ([dict get $field type] ni {array string} ||
                 ($key eq "general.architecture" &&
                  [regexp {^[a-z][a-z0-9_-]{0,30}$} [dict get $field value]]))} {
            dict set result $key $field
        }
    }
    return $result
}

# ---------- Reference resolution and catalog records ----------

##########
# ::tclllama::catalog::resolve
#
# Description: Resolve aliases to a terminal name or an immutable manifest digest.
# Syntax: ::tclllama::catalog::resolve store identity
# Arguments: store - Store dictionary. identity - Normalized requested identity.
# Returns: Dictionary with identity and aliasChain of canonical keys followed.
# Errors: TCLLLAMA CATALOG ALIAS for a cycle, name collision or conflicting pins.
#    TCLLLAMA CATALOG PATH or filesystem errors for unsafe alias locations.
# Side effects: Checks whether an alias would shadow a manifest.
proc ::tclllama::catalog::resolve {store identity} {
    set chain {}
    set pin [dict get $identity manifestDigest]
    set key [dict get $identity canonical]
    while {[dict exists $store aliases $key]} {
        if {$key in $chain || [pathStat [manifestPath $store $identity] file] ne {}} {
            throw {TCLLLAMA CATALOG ALIAS} "alias cycle or manifest collision at $key"
        }
        lappend chain $key
        set identity [dict get $store aliases $key]
        set targetPin [dict get $identity manifestDigest]
        if {$targetPin ne {}} {
            if {$pin ne {} && $pin ne $targetPin} {
                throw {TCLLLAMA CATALOG ALIAS} "conflicting manifest digest pins at $key"
            }
            set pin $targetPin
        }
        set key [dict get $identity canonical]
    }
    dict set identity manifestDigest $pin
    return [dict create identity $identity aliasChain $chain]
}

##########
# ::tclllama::catalog::manifestSnapshot
#
# Description: Read a named manifest and hash exactly the bytes returned.
# Syntax: ::tclllama::catalog::manifestSnapshot store identity provider ?cacheName?
# Arguments: store - Store dictionary. identity - Normalized name. provider - SHA-256 flag.
#    cacheName - Optional caller variable for administrative manifest snapshots.
# Returns: Dictionary with path, bytes, digest, size and mtime.
# Errors: TCLLLAMA CATALOG NOT_FOUND, PATH, LIMIT, or a provider or channel error.
# Side effects: Reads the manifest file without creating a store.
proc ::tclllama::catalog::manifestSnapshot {store identity provider {cacheName {}}} {
    variable MANIFEST_LIMIT
    set path [manifestPath $store $identity]
    set bounded [dict exists $store limits]
    if {$bounded && $cacheName ne {}} {
        upvar 1 $cacheName snapshots
        if {[dict exists $snapshots manifests $path]} {
            return [dict get $snapshots manifests $path]
        }
    }
    set stat [pathStat $path file]
    if {$stat eq {}} {
        throw {TCLLLAMA CATALOG NOT_FOUND} "no manifest for [dict get $identity canonical]"
    }
    set limit $MANIFEST_LIMIT
    if {$bounded} {
        set limit [dict get $store limits manifest]
        if {[info exists snapshots] &&
                [dict size [dict get $snapshots manifests]] >= [dict get $store limits rows]} {
            throw {TCLLLAMA CATALOG LIMIT} "catalog manifest read quota exceeded"
        }
    }
    set bytes [readBytes $path $limit]
    set snapshot [dict create path $path bytes $bytes size [string length $bytes] \
        mtime [dict get $stat mtime] \
        digest "sha256:[::tclllamaRegistryHash::hashBytes $bytes $provider]"]
    if {[info exists snapshots]} {
        dict set snapshots manifests $path $snapshot
    }
    return $snapshot
}

##########
# ::tclllama::catalog::findDigest
#
# Description: Find the unique named manifest with the given digest.
# Syntax: ::tclllama::catalog::findDigest store digest provider cacheName
# Arguments: store - Store dictionary. digest - Canonical manifest digest.
#    provider - SHA-256 provider flag. cacheName - Call-local cache variable.
# Returns: Two-element list of identity and manifest snapshot.
# Errors: TCLLLAMA CATALOG NOT_FOUND or AMBIGUOUS. Unexpected reads propagate.
# Side effects: Reads bounded manifest bytes, with no blob reads.
proc ::tclllama::catalog::findDigest {store digest provider cacheName} {
    upvar 1 $cacheName queryCache
    set match {}
    if {[dict exists $queryCache names]} {
        set candidates [dict get $queryCache names]
    } else {
        set candidates [names $store]
        if {[dict exists $store limits]} {
            dict set queryCache names $candidates
        }
    }
    foreach identity $candidates {
        try {
            set snapshot [manifestSnapshot $store $identity $provider queryCache]
        } trap {TCLLLAMA CATALOG PATH} {} {
            continue
        }
        if {[dict get $snapshot digest] eq $digest} {
            if {$match ne {}} {
                throw {TCLLLAMA CATALOG AMBIGUOUS} "digest is attached to multiple named manifests"
            }
            set match [list $identity $snapshot]
        }
    }
    if {$match eq {}} {
        throw {TCLLLAMA CATALOG NOT_FOUND} "no named manifest for $digest"
    }
    return $match
}

##########
# ::tclllama::catalog::record
#
# Description: Build an inspection record from a resolved manifest snapshot.
# Syntax: ::tclllama::catalog::record identity snapshot store check provider cacheVarName detail gguf
# Arguments: identity - Resolved identity. snapshot - Checked raw manifest and digest.
#    store - Store dictionary. check - Verification level. provider - SHA-256 flag.
#    cacheVarName - Call-local digest cache variable. detail - Read config blobs when true.
#    gguf - Boolean requesting optional metadata parsing.
# Returns: Record dictionary described in MODEL_CATALOG.md.
# Errors: Binding load errors propagate.
# Side effects: Verifies blobs, optionally reads declarations and updates the call-local cache.
# Processing flow:
#    P1. Decode the manifest and classify an unsupported or corrupt envelope.
#    P2. Verify components and determine the storage status.
#    P3. Enrich the result with requested configuration and optional GGUF declarations.
proc ::tclllama::catalog::record {identity snapshot store check provider cacheVarName detail gguf} {
    upvar 1 $cacheVarName cache

    # --- P1. Decode only the bytes covered by the manifest digest
    set digest [dict get $snapshot digest]
    dict set identity manifestDigest $digest
    set result [dict create identity $identity manifest [dict remove $snapshot bytes] \
        verification $check components {} weights {} diagnostics {} status valid]
    if {[catch {decodeManifest $store [dict get $snapshot bytes]} decoded options]} {
        set code [dict get $options -errorcode]
        if {$code eq {TCLLLAMA CATALOG LIMIT} && [dict exists $store limits]} {
            return -options $options $decoded
        }
        set status [expr {$code eq {TCLLLAMA CATALOG UNSUPPORTED} ? {unsupported} : {corrupt}}]
        dict set result status $status
        dict lappend result diagnostics [dict create code $code message $decoded status $status]
        return $result
    }
    dict set result manifest [dict merge [dict get $result manifest] \
        [dict remove $decoded descriptors]]

    # --- P2. Verify each descriptor and keep separate ordered weight identities
    set flags {}
    set weights {}
    set components {}
    foreach component [dict get $decoded descriptors] {
        set component [checkBlob $component $check $provider cache]
        lappend components $component
        set role [dict get $component role]
        if {$role eq {weights}} {
            lappend weights [dict get $component digest]
        } elseif {$role eq {unknown}} {
            dict set flags unsupported 1
        }
        switch -exact -- [dict get $component verification] {
            missing {
                dict set flags incomplete 1
            }
            size_mismatch -
            digest_mismatch -
            unreadable {
                dict set flags corrupt 1
            }
        }
    }
    if {$weights eq {} && ![dict exists $flags unsupported]} {
        dict set flags incomplete 1
        dict lappend result diagnostics [dict create status incomplete code \
            {TCLLLAMA CATALOG WEIGHTS} message "manifest has no weight descriptors"]
    }
    dict set result components $components
    dict set result weights $weights

    # --- P3. Add stored declarations and keep runtime outcomes explicitly deferred
    if {$detail} {
        set configLimit {}
        set ggufLimit {}
        if {[dict exists $store limits]} {
            set configLimit [dict get $store limits config]
            set ggufLimit [dict get $store limits gguf]
        }
        set config [configuration $components $provider $configLimit]
        foreach diagnostic [dict get $config diagnostics] {
            dict set flags [dict get $diagnostic status] 1
            dict lappend result diagnostics $diagnostic
        }
        dict set result configuration [dict remove $config diagnostics declaredCapabilities]
        dict set result declaredCapabilities [dict get $config declaredCapabilities]
        dict set result binding [dict create ggufReader not_requested \
            inferenceCompatibility unknown projectorCompatibility unknown]
        dict set result gguf [dict create status not_requested]
        if {$gguf} {
            dict set result gguf [ggufDeclarations $components $ggufLimit]
            dict set result binding ggufReader available
            dict set result binding version [package provide tclllama]
        }
    }
    foreach status {corrupt incomplete unsupported} {
        if {[dict exists $flags $status]} {
            dict set result status $status
            break
        }
    }
    return $result
}

##########
# ::tclllama::catalog::readRecord
#
# Description: Generate a record for a requested identity, resolving aliases and pins.
# Syntax: ::tclllama::catalog::readRecord store requested check provider cacheVarName detail gguf
# Arguments: store - Store dictionary. requested - Normalized reference.
#    check - Verification level. provider - SHA-256 flag. cacheVarName - Digest cache variable.
#    detail - Boolean for config reads. gguf - Boolean for GGUF inspection.
# Returns: Record dictionary with requested name or digest and alias chain.
# Errors: Resolution and check errors propagate, including TCLLLAMA CATALOG DIGEST
#    when the bytes of a named manifest do not match the caller's pin.
# Side effects: Reads the requested record and updates the call-local digest cache.
proc ::tclllama::catalog::readRecord {store requested check provider cacheVarName detail gguf} {
    upvar 1 $cacheVarName cache
    set resolved [resolve $store $requested]
    set identity [dict get $resolved identity]
    set pin [dict get $identity manifestDigest]
    if {[dict get $identity canonical] eq {}} {
        lassign [findDigest $store $pin $provider cache] identity snapshot
    } else {
        set snapshot [manifestSnapshot $store $identity $provider cache]
        if {$pin ne {} && $pin ne [dict get $snapshot digest]} {
            throw {TCLLLAMA CATALOG DIGEST} "named manifest does not match its digest pin"
        }
    }
    set result [record $identity $snapshot $store $check $provider cache $detail $gguf]
    dict set result requested $requested
    dict set result aliasChain [dict get $resolved aliasChain]
    return $result
}

##########
# ::tclllama::catalog::listModels
#
# Description: List named records and configured aliases in canonical name order.
# Syntax: ::tclllama::catalog::listModels store ?check?
# Arguments: store - Value returned by openStore. check - existence, size (default) or digest.
# Returns: List of record dictionaries with no configuration or GGUF expansion.
# Errors: TCLLLAMA CATALOG CHECK for an invalid level, or store/provider access errors.
#    Individual manifest and alias access errors are represented in the row. The administrative
#    policy raises LIMIT for the whole query when an inspection quota is exceeded.
# Side effects: Reads named manifests and verifies blobs according to check.
# Example: set models [::tclllama::catalog::listModels $store]
proc ::tclllama::catalog::listModels {store {check size}} {
    if {$check ni {existence size digest}} {
        throw {TCLLLAMA CATALOG CHECK} "expected existence, size or digest"
    }
    if {[dict exists $store limits] && $check eq {digest}} {
        throw {TCLLLAMA CATALOG CHECK} "administrative reads do not hash model blobs"
    }
    set rows {}
    set candidates [names $store]
    foreach identity $candidates {
        dict set rows [dict get $identity canonical] $identity
    }
    foreach alias [dict keys [dict get $store aliases]] {
        dict set rows $alias [normalize $alias]
    }
    if {[dict exists $store limits] && [dict size $rows] > [dict get $store limits rows]} {
        throw {TCLLLAMA CATALOG LIMIT} "catalog row quota exceeded"
    }
    set provider [::tclllamaRegistryHash::provider]
    set cache {}
    if {[dict exists $store limits]} {
        set cache [dict create manifests {} names $candidates]
    }
    set result {}
    foreach name [lsort -ascii [dict keys $rows]] {
        set identity [dict get $rows $name]
        if {[catch {readRecord $store $identity $check $provider cache 0 0} row options]} {
            set code [dict get $options -errorcode]
            switch -exact -- $code {
                {TCLLLAMA CATALOG NOT_FOUND} {
                    set status incomplete
                }
                {TCLLLAMA CATALOG LIMIT} {
                    if {[dict exists $store limits]} {
                        return -options $options $row
                    }
                    set status unsupported
                }
                default {
                    set status corrupt
                }
            }
            set row [dict create requested $identity status $status verification $check \
                diagnostics [list [dict create code $code message $row status $status]]]
        }
        lappend result $row
    }
    return $result
}

##########
# ::tclllama::catalog::inspect
#
# Description: Inspect stored configuration and optionally GGUF metadata for one reference.
# Syntax: ::tclllama::catalog::inspect store reference ?check? ?gguf?
# Arguments: store - Value returned by openStore. reference - Name, alias or manifest digest.
#    check - existence, size (default) or digest. Administrative stores disallow digest.
#    gguf - Boolean, default false.
# Returns: Record dictionary described in MODEL_CATALOG.md.
# Errors: TCLLLAMA CATALOG CHECK, reference/lookup errors, SHA-256 provider or binding load errors.
# Side effects: Reads local files, optionally loads the binding and closes all GGUF handles.
# Example: set record [::tclllama::catalog::inspect $store team/model:stable size 1]
proc ::tclllama::catalog::inspect {store reference {check size} {gguf 0}} {
    if {$check ni {existence size digest} || ![string is boolean -strict $gguf]} {
        throw {TCLLLAMA CATALOG CHECK} "expected a verification level and optional GGUF boolean"
    }
    if {[dict exists $store limits] && $check eq {digest}} {
        throw {TCLLLAMA CATALOG CHECK} "administrative reads do not hash model blobs"
    }
    set requested [normalize $reference]
    set provider [::tclllamaRegistryHash::provider]
    set cache {}
    if {[dict exists $store limits]} {
        dict set cache manifests {}
    }
    return [readRecord $store $requested $check $provider cache 1 $gguf]
}

source [file join [file dirname [info script]] catalog_mutations.tcl]
source [file join [file dirname [info script]] catalog_blobs.tcl]
source [file join [file dirname [info script]] registry_tls.tcl]
source [file join [file dirname [info script]] registry_client.tcl]
source [file join [file dirname [info script]] catalog_pull.tcl]
source [file join [file dirname [info script]] catalog_push.tcl]
source [file join [file dirname [info script]] catalog_modelfile.tcl]
source [file join [file dirname [info script]] catalog_create.tcl]
