# ========================================================================
# catalog_fixtures.tcl
# Project: Tcl-Llama
# Module: Shared synthetic catalog fixtures
# License: MIT (repository LICENSE).
# Description: Materialize short fixture blobs and flat manifests for Tcltest.
# Dependencies: Tcl 8.6, Tcllib json::write and the loaded model catalog.
# Files: The caller supplies isolated test paths and owns their cleanup.
# Lifecycle: Source into a dedicated test interpreter.
# ========================================================================

##########
# ::writeCatalogFixture
#
# Description: Write synthetic bytes to a path owned by this test process.
# Syntax: ::writeCatalogFixture path bytes
# Arguments: path - Fixture path. bytes - Binary payload.
# Returns: Empty string.
# Errors: Filesystem or channel errors.
# Side effects: Creates missing parents and replaces the fixture file.
proc ::writeCatalogFixture {path bytes} {
    file mkdir [file dirname $path]
    set channel [open $path wb]
    try {
        puts -nonewline $channel $bytes
    } finally {
        close $channel
    }
}

##########
# ::catalogLayer
#
# Description: Describe synthetic bytes and optionally write the corresponding blob.
# Syntax: ::catalogLayer root role bytes ?persist?
# Arguments: root - Fixture store. role - Media type suffix. bytes - Binary payload.
#    persist - True by default. False leaves the descriptor without a blob.
# Returns: JSON descriptor object.
# Errors: Digest provider, filesystem or channel errors.
# Side effects: May write a fixture blob.
proc ::catalogLayer {root role bytes {persist 1}} {
    set provider [::tclllamaRegistryHash::provider]
    set digest [::tclllamaRegistryHash::hashBytes $bytes $provider]
    if {$persist} {
        writeCatalogFixture [file join $root blobs sha256-$digest] $bytes
    }
    set media "application/vnd.ollama.image.$role"
    if {$role eq {config}} {
        set media application/vnd.docker.container.image.v1+json
    }
    return [::json::write object mediaType [::json::write string $media] \
        digest [::json::write string sha256:$digest] size [string length $bytes]]
}

##########
# ::catalogManifest
#
# Description: Publish a fixture manifest with explicit name and ordered layer descriptors.
# Syntax: ::catalogManifest root relative layers ?config?
# Arguments: root - Fixture store. relative - Name path under manifests.
#    layers - List of JSON descriptors. config - Optional JSON descriptor.
# Returns: Exact manifest JSON text written to disk.
# Errors: Filesystem or channel errors.
# Side effects: Writes a fixture manifest.
proc ::catalogManifest {root relative layers {config {}}} {
    set media [::json::write string application/vnd.docker.distribution.manifest.v2+json]
    set fields [list schemaVersion 2 mediaType $media layers [::json::write array {*}$layers]]
    if {$config ne {}} {
        lappend fields config $config
    }
    set bytes [::json::write object {*}$fields]
    writeCatalogFixture [file join $root manifests $relative] $bytes
    return $bytes
}

##########
# ::syntheticGGUF
#
# Description: Encode a GGUF v3 fixture with one F32 tensor and optional split declaration.
# Syntax: ::syntheticGGUF value ?split?
# Arguments: value - Byte filler. split - Optional uint16 split count.
# Returns: Complete fixture bytes, including a payload larger than one import-copy chunk.
# Errors: Tcl binary-format errors for invalid fixture arguments.
# Side effects: None.
proc ::syntheticGGUF {value {split {}}} {
    set elements 20000
    set metadata {}
    if {$split ne {}} {
        set metadata [binary format wa*is 11 split.count 2 $split]
    }
    set header [binary format a4iww GGUF 3 1 [expr {$split ne {}}]]
    append header $metadata [binary format wa*iwiw 1 x 1 $elements 0 0]
    set padding [expr {(-[string length $header]) % 32}]
    return $header[string repeat \x00 $padding][string repeat $value [expr {$elements * 4}]]
}
