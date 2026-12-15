# ========================================================================
# catalog_create.tcl
# Project: Tcl-Llama
# Module: Local GGUF import and derived model creation
# License: MIT (repository LICENSE).
# Description: Install verified blobs and publish a local manifest from a recipe.
# Public API: ::tclllama::catalog::importGGUF and ::tclllama::catalog::createModel.
# Dependencies: Catalog reader and writer, rl_json and optional N5A GGUF inspection.
# Files: Reads a caller-authorized source and writes to the selected local store.
#    An interrupted writer can leave a reserved stage or manifest journal.
# Lifecycle: Each operation owns its lock and channels until completion.
# Restrictions: Trusted local filesystem. Only import opens an external file.
#    Configuration is stored as data. Model loading and execution are separate.
# ========================================================================

##########
##########
## Namespace: ::tclllama::catalog
## Description: Local creation operations for the catalog defined in model_catalog.tcl.
## Public API: importGGUF, createModel.
## Internal groups: Source validation, file staging and recipe publication.
## State: None.
## Dependencies: Catalog manifest, configuration, hashing and writer primitives.
## Lifecycle: Each writer closes the lock channel; recover handles interrupted publication.
## Restrictions: Caller authorizes all sources and the selected destination store.
namespace eval ::tclllama::catalog {
    namespace export importGGUF createModel
}

# ---------- Source validation and staging ----------

##########
# ::tclllama::catalog::recipeOptions
#
# Description: Validate options for derivation or file ingestion.
# Syntax: ::tclllama::catalog::recipeOptions options
# Arguments: options - Dict with optional -file, -blob, -size, -digest, -replace and -control.
# Returns: Complete option dict with absent expectations set to empty.
# Errors: TCLLLAMA CATALOG OPTION for an invalid option dictionary or value.
# Side effects: None.
proc ::tclllama::catalog::recipeOptions {options} {
    if {[catch {dict size $options}]} {
        throw {TCLLLAMA CATALOG OPTION} "creation options must be a dictionary"
    }
    set defaults [dict create -file {} -blob {} -size {} -digest {} -replace 0 -control {}]
    dict for {key value} $options {
        if {![dict exists $defaults $key]} {
            throw {TCLLLAMA CATALOG OPTION} "unknown creation option"
        }
    }
    set options [dict merge $defaults $options]
    set digest [dict get $options -digest]
    set size [dict get $options -size]
    if {[catch {llength [dict get $options -control]}] ||
        ![string is boolean -strict [dict get $options -replace]] ||
        ($digest ne {} && ![regexp {^sha256:[0-9a-f]{64}$} $digest]) ||
        ($size ne {} && (![regexp {^(0|[1-9][0-9]{0,18})$} $size] ||
            $size > 9223372036854775807))} {
        throw {TCLLLAMA CATALOG OPTION} "invalid replacement flag, size or digest expectation"
    }
    if {[dict get $options -file] ne {} && [dict get $options -blob] ne {}} {
        throw {TCLLLAMA CATALOG OPTION} "file and blob source selectors are mutually exclusive"
    }
    if {[dict get $options -file] eq {} && ($size ne {} || $digest ne {})} {
        throw {TCLLLAMA CATALOG OPTION} "size and digest expectations require an authorized file"
    }
    return $options
}

##########
# ::tclllama::catalog::importPath
#
# Description: Capture a lexical path for an explicitly authorized input file.
# Syntax: ::tclllama::catalog::importPath root source
# Arguments: root - Absolute destination store root. source - Authorized file path.
# Returns: Absolute lexical source path.
# Errors: TCLLLAMA CATALOG PATH or NOT_FOUND, or a filesystem error.
# Side effects: Stats existing path nodes.
# Preconditions: Caller authorizes source. Its directory chain is trusted.
proc ::tclllama::catalog::importPath {root source} {
    if {$source eq {} || [regexp {^[~|]|[\x00\n\r*?\[\]]|://} $source] ||
        [file pathtype $source] eq {volumerelative} || {..} in [file split $source]} {
        throw {TCLLLAMA CATALOG PATH} "expected an explicit local file path"
    }
    set parts [file split [file join [pwd] $source]]
    set parts [lsearch -all -inline -not -exact $parts .]
    set path [file join {*}$parts]
    set rootParts [file split $root]
    if {[lrange $parts 0 [expr {[llength $rootParts] - 1}]] eq $rootParts} {
        throw {TCLLLAMA CATALOG PATH} "import source must be outside the destination store"
    }
    if {[pathStat $path file] eq {}} {
        throw {TCLLLAMA CATALOG NOT_FOUND} "import source does not exist"
    }
    return $path
}

##########
# ::tclllama::catalog::importFingerprint
#
# Description: Snapshot observable source identity and change indicators.
# Syntax: ::tclllama::catalog::importFingerprint path
# Arguments: path - Authorized absolute regular file path.
# Returns: List of device, inode, size, modification time and change time.
# Errors: TCLLLAMA CATALOG PATH or filesystem errors.
# Side effects: Reads filesystem metadata.
proc ::tclllama::catalog::importFingerprint {path} {
    pathStat $path file
    file lstat $path info
    if {$info(type) ne {file}} {
        throw {TCLLLAMA CATALOG PATH} "import source must be a regular file"
    }
    return [list $info(dev) $info(ino) $info(size) $info(mtime) $info(ctime)]
}

##########
# ::tclllama::catalog::stageGGUF
#
# Description:
#    Copy a stable source snapshot and independently hash its original bytes.
#
# Syntax:
#    ::tclllama::catalog::stageGGUF source stage options provider
#
# Arguments:
#    source - Authorized absolute file. stage - Reserved absent absolute path.
#    options - Validated creation settings. provider - SHA-256 selector.
#
# Returns:
#    List of expected SHA-256 digest and byte count for the closed stage.
#
# Errors:
#    TCLLLAMA CATALOG SOURCE_CHANGED or INTEGRITY. Channel and provider errors
#    propagate; a close error takes precedence during cleanup.
#
# Side effects:
#    Leaves a binary stage for the caller to verify and retire.
#
# Preconditions:
#    The caller owns the store lock and is responsible for stage cleanup.
#
# Processing flow:
#    P1. Snapshot the path and compare any supplied size.
#    P2. Copy in binary mode, limiting the copy to the initial length plus one byte.
#    P3. Compare path state and verify the source digest expectation.
proc ::tclllama::catalog::stageGGUF {source stage options provider} {
    # --- P1. Capture observable identity and size
    set before [importFingerprint $source]
    set size [lindex $before 2]
    set expected [dict get $options -size]
    if {$expected ne {} && $size != $expected} {
        throw {TCLLLAMA CATALOG INTEGRITY} "source size differs from the expected size"
    }

    # --- P2. Copy a bounded binary snapshot
    set input [open $source rb]
    try {
        set output [open $stage {WRONLY CREAT EXCL} 0600]
        try {
            fconfigure $output -translation binary
            set copied [fcopy $input $output -size [expr {min($size + 1, 65536)}]]
            ::tclllamaStoreTxn::checkpoint import_copy
            if {$copied <= $size && ![eof $input]} {
                incr copied [fcopy $input $output -size [expr {$size - $copied + 1}]]
            }
        } finally {
            close $output
        }
    } finally {
        close $input
    }

    # --- P3. Compare source state and selected digest
    if {$copied != $size || [importFingerprint $source] ne $before} {
        throw {TCLLLAMA CATALOG SOURCE_CHANGED} "source changed during the binary copy"
    }
    set digest "sha256:[::tclllamaRegistryHash::hashFile $source $provider]"
    if {[importFingerprint $source] ne $before} {
        throw {TCLLLAMA CATALOG SOURCE_CHANGED} "source changed during verification"
    }
    set expected [dict get $options -digest]
    if {$expected ne {} && $digest ne $expected} {
        throw {TCLLLAMA CATALOG INTEGRITY} "source digest differs from the expected digest"
    }
    return [list $digest $size]
}

##########
# ::tclllama::catalog::validateImportGGUF
#
# Description:
#    Check the single-file GGUF header and the declared tensor byte ranges.
#
# Syntax:
#    ::tclllama::catalog::validateImportGGUF path size ?prefixBytes?
#
# Arguments:
#    path - Verified path. size - Expected byte length. prefixBytes - Optional
#        limit in bytes for the N5A buffer reader, up to 8388608.
#
# Returns:
#    Empty string on structural acceptance.
#
# Errors:
#    TCLLLAMA CATALOG GGUF for malformed or truncated data and UNSUPPORTED for
#    a split or explicitly non-model file. Binding and channel errors may propagate.
#
# Side effects:
#    Loads the binding on demand; opens and closes an N5A inspection handle and,
#    in prefix mode, a bounded input channel.
#
# Processing flow:
#    P1. Open the header with N5A.
#    P2. Check the profile and header bounds.
#    P3. Page tensor descriptors and reject incomplete ranges.
proc ::tclllama::catalog::validateImportGGUF {path size {prefixBytes {}}} {
    # --- P1. Open metadata without loading weights
    package require tclllama 0.1.0
    set input [list $path]
    if {$prefixBytes ne {}} {
        set channel [open $path rb]
        try {
            set input [list -prefix [read $channel $prefixBytes]]
        } finally {
            close $channel
        }
    }
    if {[catch {::llama::gguf_open {*}$input} handle]} {
        throw {TCLLLAMA CATALOG GGUF} "cannot read GGUF header: $handle"
    }
    try {
        # --- P2. Check the single-file profile
        set info [::llama::gguf $handle info]
        set count [dict get $info tensor_count]
        set start [dict get $info data_offset]
        if {$count < 1 || $start < 0 || $start >= $size} {
            throw {TCLLLAMA CATALOG GGUF} "GGUF must contain a nonempty tensor payload"
        }
        set keyCount [dict get $info key_count]
        set required [dict create general.type model split.count 1 split.no 0]
        for {set offset 0} {$offset < $keyCount} {incr offset 256} {
            foreach key [::llama::gguf $handle keys -offset $offset -limit 256] {
                if {![dict exists $required $key]} {
                    continue
                }
                set field [::llama::gguf $handle get $key]
                if {![dict exists $field value] ||
                    [dict get $field value] ne [dict get $required $key]} {
                    throw {TCLLLAMA CATALOG UNSUPPORTED} "expected a single-file GGUF model"
                }
            }
        }

        # --- P3. Check every declared range against the closed file size
        for {set offset 0} {$offset < $count} {incr offset 256} {
            foreach tensor [::llama::gguf $handle tensors -offset $offset -limit 256] {
                set relative [dict get $tensor offset]
                set length [dict get $tensor bytes]
                if {$relative < 0 || $length <= 0 || $start + $relative + $length > $size} {
                    throw {TCLLLAMA CATALOG GGUF} "GGUF tensor payload is incomplete"
                }
            }
        }
    } finally {
        ::llama::gguf_close $handle
    }
    return {}
}

# ---------- Blob installation and manifest publication ----------

##########
# ::tclllama::catalog::recipeDescriptor
#
# Description: Encode a layer descriptor using the catalog's existing envelope.
# Syntax: ::tclllama::catalog::recipeDescriptor role digest size
# Arguments: role - Ollama media-type suffix. digest - SHA-256 identity. size - Bytes.
# Returns: JSON object accepted by the catalog layer decoder.
# Errors: rl_json construction errors propagate.
# Side effects: None.
proc ::tclllama::catalog::recipeDescriptor {role digest size} {
    return [::rl_json::json new object mediaType [list string application/vnd.ollama.image.$role] \
        digest [list string $digest] size [list number $size]]
}

##########
# ::tclllama::catalog::installRecipeBlob
#
# Description:
#    Verify a candidate and install it, or reuse a byte-verified existing blob.
#
# Syntax:
#    ::tclllama::catalog::installRecipeBlob component stage provider binaryStage bytes
#
# Arguments:
#    component - Catalog descriptor. stage - Reserved path. provider - SHA selector.
#    binaryStage - Boolean indicating an already-closed staged file.
#    bytes - Small payload when binaryStage is false, otherwise empty.
#
# Returns:
#    Boolean indicating whether an existing blob was reused.
#
# Errors:
#    TCLLLAMA CATALOG INTEGRITY or SOURCE_CHANGED; I/O errors propagate.
#
# Side effects:
#    Installs a complete blob by rename or retires a redundant stage.
#
# Preconditions:
#    Caller owns the store lock and cleans up the reserved path on failure.
#
# Processing flow:
#    P1. Verify the binary snapshot and check the content-addressed destination.
#    P2. Write and verify an absent small payload, then commit the stage.
proc ::tclllama::catalog::installRecipeBlob {component stage provider binaryStage bytes} {
    # --- P1. Verify the snapshot and the existing blob, if any
    if {$binaryStage &&
        [checkStagedBlob $component $stage $provider] ne {digest}} {
        throw {TCLLLAMA CATALOG SOURCE_CHANGED} "source and closed binary snapshot differ"
    }
    set cache {}
    set checked [checkBlob $component digest $provider cache]
    switch -exact -- [dict get $checked verification] {
        digest {
            if {$binaryStage} {
                file delete -- $stage
            }
            return 1
        }
        missing {}
        default {
            throw {TCLLLAMA CATALOG INTEGRITY} "existing blob failed verification and was preserved"
        }
    }

    # --- P2. Stage small bytes as needed, then publish the verified blob
    if {!$binaryStage} {
        ::tclllamaStoreTxn::writeStage $stage $bytes import_config_write
        if {[checkStagedBlob $component $stage $provider] ne {digest}} {
            throw {TCLLLAMA CATALOG INTEGRITY} "configuration stage failed verification"
        }
    }
    ::tclllamaStoreTxn::checkpoint before_import_blob
    ::tclllamaStoreTxn::commitBlobStage $stage [dict get $component path]
    ::tclllamaStoreTxn::checkpoint after_import_blob
    return 0
}

##########
# ::tclllama::catalog::publishRecipe
#
# Description:
#    Compose a manifest without rewriting inherited layers, then commit it.
#
# Syntax:
#    ::tclllama::catalog::publishRecipe store target source layers options stage provider
#
# Arguments:
#    store - Catalog store. target - Destination manifest path. source - Model reference
#        when deriving, an authorized blob digest, or the checked absolute input path.
#    layers - New configuration layer pairs. options - Validated creation settings.
#    stage - Reserved per-store stage path. provider - SHA-256 selector.
#
# Returns:
#    Dict with status published or unchanged, path, digest, and weightsReused.
#
# Errors:
#    Catalog reference, collision, format, integrity or I/O errors propagate.
#
# Side effects:
#    Reads and installs blobs, then publishes the manifest with the L1B journal.
#
# Preconditions:
#    Caller owns the writer lock and retires the transient stage after use.
#
# Processing flow:
#    P1. Compose the inherited model, resolve a verified blob or stage a GGUF snapshot.
#    P2. Encode, bound and validate the new manifest before publication.
#    P3. Check collision policy, install blobs and commit the manifest.
proc ::tclllama::catalog::publishRecipe {store target source layers options stage provider} {
    variable MANIFEST_LIMIT
    variable MANIFEST_MEDIA
    set root [dict get $store root]
    set fromFile [expr {[dict get $options -file] ne {}}]
    set fromBlob [expr {[dict get $options -blob] ne {}}]
    set pending {}
    set weightsReused 1

    # --- P1. Verify inheritance or check a single GGUF source
    if {$fromFile || $fromBlob} {
        if {$fromFile} {
            file mkdir [file dirname $stage]
            lassign [stageGGUF $source $stage $options $provider] digest size
            set path $stage
        } else {
            set digest $source
            set cache {}
            set component [blobComponent $store $digest {}]
            set inspected [checkBlob $component size {} cache]
            set status [dict get $inspected verification]
            if {$status eq {missing}} {
                throw {TCLLLAMA CATALOG NOT_FOUND} "authorized source blob does not exist"
            }
            if {$status ne {size}} {
                throw {TCLLLAMA CATALOG INTEGRITY} "authorized source blob is unreadable"
            }
            set size [dict get $inspected actualSize]
            dict set component size $size
            checkMutationHashBudget $store [list $component]
            set checked [checkBlob $component digest $provider cache]
            if {[dict get $checked verification] ne {digest}} {
                throw {TCLLLAMA CATALOG INTEGRITY} "authorized source blob failed verification"
            }
            set path [dict get $checked path]
        }
        set prefixBytes {}
        if {[dict exists $store limits ggufPrefixBytes]} {
            set prefixBytes [dict get $store limits ggufPrefixBytes]
        }
        validateImportGGUF $path $size $prefixBytes
        set json [::rl_json::json new object schemaVersion {number 2} \
            mediaType [list string $MANIFEST_MEDIA] format {string gguf} layers {array}]
        set layer [recipeDescriptor model $digest $size]
        ::rl_json::json set json layers 0 $layer
        if {$fromFile} {
            lappend pending [list [descriptor $store $layer 0] 1 {}]
        }
        set position 1
    } else {
        set snapshot [sourceSnapshot $store $source $provider]
        set raw [dict get $snapshot bytes]
        set inherited [strictManifest $store $raw]
        checkMutationHashBudget $store [dict get $inherited descriptors]
        verifyManifestBlobs $inherited $provider 1
        foreach component [dict get $inherited descriptors] {
            if {[dict get $component role] in {config parameters messages template system license}} {
                readConfig [dict replace $component verification digest] $provider
            }
        }
        set json [utf8 $raw]
        set position [::rl_json::json length $json layers]
        ::rl_json::json set json recipe [::rl_json::json new object \
            parentManifest [list string [dict get $snapshot digest]] \
            inheritedLayers [list number $position]]
    }

    # --- P2. Build descriptors for the additional configuration layers
    foreach entry $layers {
        lassign $entry role bytes
        set digest "sha256:[::tclllamaRegistryHash::hashBytes $bytes $provider]"
        set layer [recipeDescriptor $role $digest [string length $bytes]]
        ::rl_json::json set json layers $position $layer
        lappend pending [list [descriptor $store $layer $position] 0 $bytes]
        incr position
    }
    set bytes [encoding convertto utf-8 $json]
    if {[string length $bytes] > $MANIFEST_LIMIT} {
        throw {TCLLLAMA CATALOG LIMIT} "created manifest exceeds the byte limit"
    }
    set manifest [strictManifest $store $bytes]

    # --- P3. Enforce collisions before installing new blobs and commit last
    set replace [dict get $options -replace]
    set unchanged 0
    set previous [pathStat $target file]
    if {$previous ne {}} {
        if {[dict get $previous size] == [string length $bytes]} {
            set unchanged [expr {[readBytes $target $MANIFEST_LIMIT] eq $bytes}]
        }
        if {!$unchanged && !$replace} {
            throw {TCLLLAMA CATALOG COLLISION} "creation destination already exists"
        }
    }
    set controlCmd [dict get $options -control]
    if {$controlCmd ne {}} {
        {*}$controlCmd verified {}
    }
    if {[llength $pending]} {
        file mkdir [file dirname $stage]
    }
    foreach entry $pending {
        lassign $entry component binaryStage payload
        set reused [installRecipeBlob $component $stage $provider $binaryStage $payload]
        if {$binaryStage} {
            set weightsReused $reused
        }
    }
    if {$unchanged} {
        set digest "sha256:[::tclllamaRegistryHash::hashBytes $bytes $provider]"
        return [dict create status unchanged path $target digest $digest weightsReused $weightsReused]
    }
    set publication [::tclllamaStoreTxn::publish $root $target $bytes $provider $replace \
        [dict get $manifest descriptors] $controlCmd]
    return [dict merge [dict create status published weightsReused $weightsReused] $publication]
}

##########
# ::tclllama::catalog::createRecipe
#
# Description:
#    Authorize the source and serialize a local model publication.
#
# Syntax:
#    ::tclllama::catalog::createRecipe store destination source layers options
#
# Arguments:
#    store - Value from openStore. destination - Mutable local name and optional tag.
#    source - FROM operand, authorized blob digest or source path. layers - Configuration payloads.
#    options - Validated creation dictionary.
#
# Returns:
#    Publication dictionary with status, path, digest and weightsReused.
#
# Errors:
#    TCLLLAMA CATALOG MODELFILE, REFERENCE, COLLISION, path or publication errors.
#
# Side effects:
#    May create the store, stage blobs and commit a manifest.
#
# Processing flow:
#    P1. Resolve the explicit source and reject immutable or aliased targets.
#    P2. Acquire the writer lock, clear stale staging and publish.
#    P3. Release owned resources on every exit.
proc ::tclllama::catalog::createRecipe {store destination source layers options} {
    # --- P1. Authorize the explicit source and normalize the destination
    set root [dict get $store root]
    set file [dict get $options -file]
    set blob [dict get $options -blob]
    if {$file ne {}} {
        if {$file ne $source} {
            modelfileError SOURCE [dict get $options sourceLine] \
                "FROM does not match the authorized file operand"
        }
        set source [importPath $root $file]
        set create 1
    } else {
        set create 0
        if {$blob ne {}} {
            blobComponent $store $blob {}
            if {$source ne $blob} {
                modelfileError SOURCE [dict get $options sourceLine]                     "FROM does not match the authorized blob digest"
            }
        } else {
            normalize $source
        }
    }
    set identity [normalize $destination]
    set canonical [dict get $identity canonical]
    if {$canonical eq {} || [dict get $identity manifestDigest] ne {}} {
        throw {TCLLLAMA CATALOG REFERENCE} "creation destination must be a mutable named reference"
    }
    if {[dict exists $store aliases $canonical]} {
        throw {TCLLLAMA CATALOG COLLISION} "creation destination collides with an alias"
    }
    set target [manifestPath $store $identity]

    # --- P2. Exclude writers and publish using a reserved stage
    set lock [::tclllamaStoreTxn::acquire $root $create 0]
    try {
        ::tclllamaStoreTxn::discardImportStage $root
        set stage [::tclllamaStoreTxn::importStage $root]
        set provider [::tclllamaRegistryHash::provider]
        try {
            return [publishRecipe $store $target $source $layers $options $stage $provider]
        } finally {
            # --- P3. Retire the transient stage, leaving any intent for recover
            ::tclllamaStoreTxn::discardImportStage $root
        }
    } finally {
        close $lock
    }
}

##########
# ::tclllama::catalog::importGGUF
#
# Description:
#    Import one authorized single-file GGUF under a local name and tag.
#
# Syntax:
#    ::tclllama::catalog::importGGUF store source destination ?options?
#
# Arguments:
#    store - Value from openStore. source - Explicit readable file path outside the store.
#    destination - Mutable name and optional tag. options - Dict with optional -replace
#        (default 0), -size (expected bytes) and -digest (expected canonical SHA-256).
#
# Returns:
#    Dict with status published or unchanged, manifest path and digest, and
#    boolean weightsReused indicating reuse of a verified weight blob.
#
# Errors:
#    TCLLLAMA CATALOG OPTION, PATH, NOT_FOUND, SOURCE_CHANGED, GGUF, UNSUPPORTED,
#    INTEGRITY, COLLISION, REFERENCE, BUSY or PENDING. I/O and binding errors propagate.
#
# Side effects:
#    Reads the source, allocates a store stage and may install blobs and a manifest.
#    Cleanup and lock close errors can supersede an earlier error.
#
# Dependencies:
#    Local catalog writers, SHA-256 and tclllama 0.1.0 with N5A.
#
# Example:
#    ::tclllama::catalog::importGGUF $store /path/to/model.gguf local:base
proc ::tclllama::catalog::importGGUF {store source destination {options {}}} {
    if {[catch {dict exists $options -file} hasFile] || $hasFile ||
            [dict exists $options -blob] || [dict exists $options -control]} {
        throw {TCLLLAMA CATALOG OPTION} "import takes the authorized file as its source argument"
    }
    if {$source eq {}} {
        throw {TCLLLAMA CATALOG PATH} "import requires a nonempty source file path"
    }
    dict set options -file $source
    return [createRecipe $store $destination $source {} [recipeOptions $options]]
}

##########
# ::tclllama::catalog::createModel
#
# Description:
#    Create a local model from a Modelfile recipe and persist its configuration.
#
# Syntax:
#    ::tclllama::catalog::createModel store destination modelfile ?options?
#
# Arguments:
#    store - Value from openStore. destination - Mutable name and optional tag.
#    modelfile - Tcl string containing the supported recipe syntax. options -
#        Dict with -replace (default 0), optional -file (exact authorized FROM
#        operand) or -blob (exact authorized local digest operand). File input also
#        accepts optional -size in bytes and -digest. -control is a trusted
#        prefix for verified, prepare, rename and committed phase notifications.
#
# Returns:
#    Dict with status published or unchanged, manifest path and digest, and
#    boolean weightsReused indicating reuse of verified weight blobs.
#
# Errors:
#    TCLLLAMA CATALOG MODELFILE class line, OPTION, PATH, NOT_FOUND, FORMAT,
#    INTEGRITY, COLLISION and errors from source lookup, locking or publication.
#
# Side effects:
#    Reads verified inherited blobs or an authorized file, and may write new
#    configuration blobs and a named manifest. Retains the old blobs.
#    Cleanup and lock close errors can supersede an earlier error.
#
# Dependencies:
#    Modelfile parser, catalog writers and SHA-256. A file or blob source also needs N5A.
#
# Execution cycle:
#    An optional control prefix runs synchronously with the writer lock held. It
#    must preserve the store and must not reenter a writer for the same root.
#
# Example:
#    ::tclllama::catalog::createModel $store local:derived "FROM local:base\nSYSTEM Be concise"
proc ::tclllama::catalog::createModel {store destination modelfile {options {}}} {
    set options [recipeOptions $options]
    set recipe [parseModelfile $modelfile]
    dict set options sourceLine [dict get $recipe sourceLine]
    return [createRecipe $store $destination [dict get $recipe from] \
        [dict get $recipe layers] $options]
}
