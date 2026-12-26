# ========================================================================
# ollama_registry.tcl -- Ollama registry and local model storage
# Project: Tcl-Llama
# Module: Model management
# Version: 2.1
# License: MIT (repository LICENSE).
#
# ------------------------------------------------------------------------
# Description:
# ------------------------------------------------------------------------
#    Resolve model references, fetch JSON manifests and stream their blobs into a local store.
#    Local queries and deletion operate on stored manifests.
#
# ------------------------------------------------------------------------
# Public API:
# ------------------------------------------------------------------------
#    ::ollama_registry::download_model, list_local_models, get_model_path, show_model_info,
#    delete_model, show_config and silent.
#
# ------------------------------------------------------------------------
# Dependencies:
# ------------------------------------------------------------------------
#    Tcl 8.6, Tcl HTTP, Tcl TLS 1.7.22 and OpenSSL CLI. registry_tls.tcl validates TLS.
#    registry_sha256.tcl selects native SHA-256 2.0 or Tcllib 1.x.
#    Store writers share registry_transaction.tcl and require util-linux flock. Manifest writers
#    and deletion load the catalog and rl_json on demand. Local display
#    require ::json::json2dict from Tcllib json. The native inference binding is optional.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    The store contains manifests/owner/name/tag, shared blobs/sha256-<hex>, and a generated
#    README.md. Bare names use the library owner. The native provider can load from a sibling
#    module or its package index.
#
# ------------------------------------------------------------------------
# Configuration:
# ------------------------------------------------------------------------
#    Set ::ollama_registry::models_dir after sourcing to select the store. The default ./modelos
#    is relative to the current working directory. Registry URLs use registry_scheme (https) and
#    registry_host (registry.ollama.ai). See namespace state and show_config for retries,
#    timeouts, read sizes and diagnostics.
#
# ------------------------------------------------------------------------
# Usage:
# ------------------------------------------------------------------------
#    Source library/ollama_registry.tcl at global scope, then call
#    ::ollama_registry::list_local_models. Pass a local reference to
#    ::ollama_registry::get_model_path to obtain a path for a model loader.
#
# ------------------------------------------------------------------------
# Lifecycle:
# ------------------------------------------------------------------------
#    Sourcing selects the digest provider, checks TLS availability and prints a
#    startup banner. Listing and downloading initialize the store on demand. Downloads run
#    synchronously, atomically publish verified blobs, and publish each manifest after all its
#    referenced blobs are ready.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use a trusted local store and registry. Cooperating writers lock the store. Keep
#    configuration stable during callbacks and coordinate readers requiring a stable view. A failed operation can leave verified, unreferenced
#    blobs from earlier completed layers; it does not publish an incomplete model manifest.
#
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    README.md, Tcl Library: ollama_registry.tcl. Offline coverage: tests/registry.test.
#
# ========================================================================

package require http 2

source [file join [file dirname [info script]] registry_sha256.tcl]
source [file join [file dirname [info script]] registry_transaction.tcl]

source [file join [file dirname [info script]] registry_tls.tcl]
# Fail at source time if TLS is unavailable, including for offline callers.
if {[catch {package require tls 1.7.22}]} {
    puts "❌ Error: El paquete 'tls' no está disponible"
    puts "   Instala tcl-tls:"
    puts "   • Debian/Ubuntu: sudo apt-get install tcl-tls"
    puts "   • Fedora/RHEL: sudo dnf install tcl-tls"
    puts "   • macOS: brew install tcl-tk"
    error "TLS package required for HTTPS"
}


##########
##########
## Namespace: ::ollama_registry
## Description: Manage registry connections, the local store and in-flight transfers.
## Public API: download_model, list_local_models, get_model_path, show_model_info,
##    delete_model, show_config and silent.
## Internal groups: References, storage layout, catalog delegation,
##    JSON manifests, and blob integrity.
## State: Interpreter-local compatibility defaults captured at invocation.
## Dependencies: Tcl core, http, tls, JSON, the selected SHA-256 provider and shared
##    writer locking. Manifest writers load the strict catalog helpers on demand.
## Lifecycle: Initialized at source time. The catalog owns all transfer state.
## Restrictions: Source at global scope in the owning interpreter. Keep per-attempt
##    state private and serialize writes, reads and deletion against a shared store.
namespace eval ollama_registry {
    # registry_host is the URL authority. registry_port is retained but unused.
    # registry_scheme controls the transport. models_dir is resolved at use time.
    # verbose selects diagnostics and built-in progress. catalog_cache is unused.
    # use_fast_sha256 selects the provider and is used for local verification.
    variable registry_host "registry.ollama.ai"
    variable registry_port 443
    variable registry_scheme "https"
    variable models_dir "./modelos"
    variable SCRIPT_DIR [file dirname [file normalize [info script]]]
    variable verbose 1
    variable catalog_cache {}
    variable use_fast_sha256 [::tclllamaRegistryHash::provider]

    # Retry count excludes the initial request. Delays and timeouts are in ms.
    # request_timeout bounds every request. chunk_timeout measures time
    # since the last nonempty read. chunk_blocksize is the handler read size
    # in bytes and is independent of the fixed http geturl blocksize.
    variable max_retries 3
    variable retry_delay 2000
    variable request_timeout 30000

    variable chunk_timeout 30000
    variable chunk_blocksize 65536
}

##########
# ::ollama_registry::ensure_dir
#
# Description:
#    Create a directory and missing parents if the path does not exist.
#
# Syntax:
#    ::ollama_registry::ensure_dir path
#
# Arguments:
#    path - Target directory path.
#
# Returns:
#    Empty string.
#
# Errors:
#    TCL_ERROR from file mkdir on creation failure. An existing path is accepted without a type
#        check.
#
# Side effects:
#    May create directories.
proc ollama_registry::ensure_dir {path} {
    if {![file exists $path]} {
        file mkdir $path
    }
}

##########
# ::ollama_registry::init_storage
#
# Description:
#    Initialize the store layout and write its README on first use.
#
# Syntax:
#    ::ollama_registry::init_storage ?root?
#
# Arguments:
#    root - Captured absolute store root, or the configured default when omitted.
#
# Returns:
#    Empty string.
#
# Errors:
#    Directory and channel errors propagate. A write failure can leave the channel open and the
#        README incomplete.
#
# Side effects:
#    Creates directories and the README as needed. An existing README is left in place.
#
# Dependencies:
#    models_dir, ensure_dir and Tcl file/channel commands.
#
# Preconditions:
#    The configured path must be a writable directory or allow creation.
#
# Processing flow:
#    P1. Ensure the store, manifest, library and blob directories.
#    P2. Write and close the README if absent.
proc ollama_registry::init_storage {{root {}}} {
    if {$root eq {}} {
        set root $::ollama_registry::models_dir
    }
    foreach directory {manifests manifests/library blobs} {
        ::tclllamaStoreTxn::pathStat [file join $root $directory] directory
    }
    ::tclllamaStoreTxn::pathStat [file join $root README.md] file
    set models_dir $root

    # --- P1. Ensure the store, manifest, library and blob directories
    ensure_dir $models_dir
    ensure_dir "$models_dir/manifests"
    ensure_dir "$models_dir/manifests/library"
    ensure_dir "$models_dir/blobs"

    # --- P2. Write and close the README if absent
    set readme_path "$models_dir/README.md"
    if {![file exists $readme_path]} {
        set fd [open $readme_path w]
        puts $fd "# Ollama Registry Local Storage"
        puts $fd ""
        puts $fd "Este directorio almacena modelos descargados desde registry.ollama.ai"
        puts $fd ""
        puts $fd "## Estructura:"
        puts $fd ""
        puts $fd "```"
        puts $fd "modelos/"
        puts $fd "  ├── manifests/library/{modelo}/{tag}  - Manifests JSON"
        puts $fd "  └── blobs/sha256-{digest}             - Blobs de datos"
        puts $fd "```"
        puts $fd ""
        puts $fd "## Tipos de Blobs:"
        puts $fd ""
        puts $fd "- **application/vnd.ollama.image.model** - Archivo GGUF del modelo"
        puts $fd "- **application/vnd.ollama.image.template** - Template de chat"
        puts $fd "- **application/vnd.ollama.image.system** - System prompt"
        puts $fd "- **application/vnd.ollama.image.params** - Parámetros del modelo"
        puts $fd "- **application/vnd.docker.container.image.v1+json** - Config del modelo"
        puts $fd ""
        puts $fd "## Verificación:"
        puts $fd ""
        puts $fd "Todos los blobs son verificados con SHA256 después de la descarga."
        puts $fd ""
        close $fd
    }
}

##########
# ::ollama_registry::resolve_redirect_url
#
# Description:
#    Resolve an HTTP Location value against the URL that produced it.
#
# Syntax:
#    ::ollama_registry::resolve_redirect_url base_url location
#
# Arguments:
#    base_url - Absolute HTTP or HTTPS URL.
#    location - Absolute URL, network-path reference or path reference.
#
# Returns:
#    An absolute URL for the next request.
#
# Errors:
#    TCL_ERROR for malformed base URLs, unsupported schemes or empty locations.
#
# Side effects:
#    None.
#
# Preconditions:
#    Redirects must remain on HTTP or HTTPS. Relative paths use URL segment semantics.
proc ollama_registry::resolve_redirect_url {base_url location} {
    if {$location eq ""} {
        error "Empty redirect Location"
    }
    if {[regexp -nocase {^https?://} $location]} {
        if {[string match -nocase https://* $base_url] && [string match -nocase http://* $location]} {
            error "HTTPS redirect cannot downgrade to HTTP"
        }
        return $location
    }
    if {[regexp {^[A-Za-z][A-Za-z0-9+.-]*:} $location]} {
        error "Unsupported redirect scheme: $location"
    }
    if {[string range $location 0 1] eq "//"} {
        if {![regexp -nocase {^(https?):} $base_url -> scheme]} {
            error "Invalid redirect base URL: $base_url"
        }
        return "${scheme}:$location"
    }
    if {![regexp -nocase {^(https?://[^/?#]+)(/[^?#]*)?(\?[^#]*)?} \
            $base_url -> authority base_path base_query]} {
        error "Invalid redirect base URL: $base_url"
    }
    if {$base_path eq ""} {
        set base_path "/"
    }
    if {[string index $location 0] eq "?"} {
        return "${authority}${base_path}${location}"
    }
    if {[string index $location 0] eq "#"} {
        return "${authority}${base_path}${base_query}${location}"
    }
    set path_part $location
    set suffix ""
    if {[regexp -indices {[?#]} $location delimiter]} {
        set suffix_index [lindex $delimiter 0]
        set path_part [string range $location 0 [expr {$suffix_index - 1}]]
        set suffix [string range $location $suffix_index end]
    }
    if {![string match /* $path_part]} {
        set directory [string range $base_path 0 [string last / $base_path]]
        set path_part "${directory}${path_part}"
    }
    set segments [lrange [split $path_part /] 1 end]
    set resolved {}
    foreach segment $segments {
        switch -- $segment {
            . {}
            .. {set resolved [lrange $resolved 0 end-1]}
            default {lappend resolved $segment}
        }
    }
    if {[lindex $segments end] in {. ..}} {
        lappend resolved {}
    }
    return "${authority}/[join $resolved /]${suffix}"
}

##########
# ::ollama_registry::sha256_file
#
# Description:
#    Compute SHA-256 over the contents of a local file.
#
# Syntax:
#    ::ollama_registry::sha256_file filepath
#
# Arguments:
#    filepath - Input filesystem path.
#
# Returns:
#    Hexadecimal SHA-256 of the file bytes.
#
# Errors:
#    Filesystem, channel or provider errors propagate. The Tcllib path attempts both close and
#        digest finalization, preserving an earlier read or update error.
#
# Side effects:
#    Reads the file through the native provider or a binary channel, using a Tcllib digest in the
#        latter case.
#
# Dependencies:
#    use_fast_sha256 and registry_sha256.tcl.
#
# Preconditions:
#    Supply a readable file.
#
proc ollama_registry::sha256_file {filepath} {
    variable use_fast_sha256
    return [::tclllamaRegistryHash::hashFile $filepath $use_fast_sha256]
}

##########
# ::ollama_registry::verify_blob
#
# Description:
#    Check a file against a SHA-256 digest.
#
# Syntax:
#    ::ollama_registry::verify_blob filepath expected_digest
#
# Arguments:
#    filepath - Input filesystem path.
#    expected_digest - sha256: prefix followed by a nonempty expected hash, compared as written.
#
# Returns:
#    1 for an exact match.
#
# Errors:
#    TCL_ERROR for a malformed digest, a checksum mismatch or a hash operation failure.
#
# Side effects:
#    Reads the file without modification.
#
# Dependencies:
#    sha256_file.
proc ollama_registry::verify_blob {filepath expected_digest} {
    if {![regexp {^sha256:(.+)$} $expected_digest -> expected_hash]} {
        return -code error "Invalid digest format: $expected_digest"
    }

    set actual_hash [sha256_file $filepath]

    if {$actual_hash ne $expected_hash} {
        return -code error "Checksum mismatch: expected $expected_hash, got $actual_hash"
    }

    return 1
}


# ---------- JSON and model references ----------

##########
# ::ollama_registry::parse_json
#
# Description:
#    Decode JSON using the Tcllib JSON parser.
#
# Syntax:
#    ::ollama_registry::parse_json json_str
#
# Arguments:
#    json_str - Input JSON text.
#
# Returns:
#    The Tcl value produced by json2dict.
#
# Errors:
#    TCL_ERROR with an installation hint if Tcllib json is unavailable. Parser errors propagate.
#
# Side effects:
#    May load a Tcllib package into the interpreter.
#
# Dependencies:
#    Tcllib json, which provides ::json::json2dict.
proc ollama_registry::parse_json {json_str} {
    if {[catch {package require json}]} {
        return -code error \
            "JSON package not available. Install tcllib: sudo apt-get install tcllib"
    }

    return [::json::json2dict $json_str]
}

##########
# ::ollama_registry::parse_reference
#
# Description:
#    Split a model reference into its model name and tag.
#
# Syntax:
#    ::ollama_registry::parse_reference reference
#
# Arguments:
#    reference - name or owner/name with optional :tag. Each name component starts with an ASCII
#        alphanumeric. A tag may also start with underscore. Later characters may include period,
#        underscore and hyphen.
#
# Returns:
#    Two-element list of model name and tag. Omitted tags become latest.
#
# Errors:
#    TCL_ERROR with Invalid model reference on a format mismatch.
#
# Side effects:
#    None.
#
# Example:
#    ::ollama_registry::parse_reference owner/model:stable
proc ollama_registry::parse_reference {reference} {
    if {![regexp {^([A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?)(?::([A-Za-z0-9_][A-Za-z0-9._-]*))?$} $reference -> model tag]} {
        error "Invalid model reference"
    }
    if {$tag eq ""} {
        set tag latest
    }
    return [list $model $tag]
}

##########
# ::ollama_registry::repository_path
#
# Description:
#    Map a model name without a tag to its registry and storage repository.
#
# Syntax:
#    ::ollama_registry::repository_path model
#
# Arguments:
#    model - Bare name or owner/name accepted by parse_reference, without any tag.
#
# Returns:
#    library/name for a bare name, otherwise the original owner/name.
#
# Errors:
#    Invalid reference errors propagate. An explicit tag, including :latest, raises TCL_ERROR.
#
# Side effects:
#    None.
#
# Dependencies:
#    parse_reference.
proc ollama_registry::repository_path {model} {
    lassign [parse_reference $model] name tag
    if {$tag ne "latest" || [string first : $model] >= 0} {
        error "Model path must not include a tag"
    }
    if {[string first / $name] < 0} {
        return "library/$name"
    }
    return $name
}


# ---------- Registry manifests ----------

##########
# ::ollama_registry::loadCatalog
#
# Description: Make the shared strict catalog storage helpers available.
# Syntax: ::ollama_registry::loadCatalog
# Arguments: None.
# Returns: Empty string.
# Errors: Catalog dependency or source errors.
# Side effects: May source the companion catalog and its modules into the current interpreter.
proc ::ollama_registry::loadCatalog {} {
    variable SCRIPT_DIR
    if {[namespace which -command ::tclllama::catalog::strictManifest] eq {}} {
        uplevel #0 [list source [file join $SCRIPT_DIR model_catalog.tcl]]
        package provide tclllama::catalog 0.1.0
    }
    return {}
}

##########
# ::ollama_registry::verifiedManifestText
#
# Description: Validate legacy manifest response text with the common strict storage contract.
# Syntax: ::ollama_registry::verifiedManifestText root text
# Arguments: root - Locked absolute registry store. text - Original manifest response text.
# Returns: Two-element list of exact UTF-8 publication bytes and the decoded manifest.
# Errors: Catalog format, limit, dependency or validation errors.
# Side effects: May load the catalog. Does not read or publish blobs.
proc ::ollama_registry::verifiedManifestText {root text} {
    loadCatalog
    set bytes [encoding convertto utf-8 "$text\n"]
    if {[string length $bytes] > $::tclllama::catalog::MANIFEST_LIMIT} {
        throw {TCLLLAMA CATALOG LIMIT} "registry manifest exceeds the catalog input limit"
    }
    set store [::tclllama::catalog::openStore $root]
    return [list $bytes [::tclllama::catalog::strictManifest $store $bytes]]
}

##########
# ::ollama_registry::publish_manifest
#
# Description: Verify and publish a registry manifest under the store lock.
# Syntax: ::ollama_registry::publish_manifest model tag manifest_json
# Arguments: model - Bare or owner-qualified name. tag - Tag. manifest_json - Response text.
# Returns: Final manifest path in the legacy spelling.
# Errors: Reference, lock, journal or filesystem errors propagate.
# Side effects: Atomically replaces the name using the shared journaled publisher.
proc ::ollama_registry::publish_manifest {model tag manifest_json} {
    variable models_dir
    variable use_fast_sha256
    set storePath $models_dir
    set root [::tclllamaStoreTxn::absoluteRoot $storePath]
    set lock [::tclllamaStoreTxn::acquire $root 1 0]
    try {
        lassign [verifiedManifestText $root $manifest_json] bytes decoded
        ::tclllama::catalog::verifyManifestBlobs $decoded $use_fast_sha256 0
        return [publishManifestLocked $root $storePath $model $tag $bytes \
            [dict get $decoded descriptors]]
    } finally {
        close $lock
    }
}

##########
# ::ollama_registry::publishManifestLocked
#
# Description: Publish legacy text with its original trailing newline and path spelling.
# Syntax: ::ollama_registry::publishManifestLocked root storePath model tag bytes components
# Arguments: root - Locked root. storePath - Original configured path. model and tag - Reference fields.
#    bytes - Verified UTF-8 manifest bytes. components - Verified descriptors.
# Returns: Final legacy manifest path.
# Errors: Reference, journal or publication errors.
# Side effects: Publishes bytes using the shared transaction protocol.
# Preconditions: Caller owns the lock and has verified all the referenced blobs.
proc ::ollama_registry::publishManifestLocked {root storePath model tag bytes components} {
    variable use_fast_sha256
    set repository [repository_path $model]
    lassign [parse_reference "$model:$tag"] checkedModel checkedTag
    if {$model ne $checkedModel || $tag ne $checkedTag} {
        error "Invalid model reference"
    }
    foreach part [concat [split $repository /] [list $tag]] {
        if {[string length $part] > 80} {
            throw {TCLLLAMA CATALOG REFERENCE} "manifest name component exceeds 80 characters"
        }
    }
    set target [file join $root manifests $repository $tag]
    ::tclllamaStoreTxn::publish $root $target $bytes $use_fast_sha256 1 $components
    return [file join $storePath manifests $repository $tag]
}


##########
# ::ollama_registry::transferProgress
#
# Description: Project bounded catalog progress onto legacy output or a blob callback.
# Syntax: transferProgress display callback event
# Arguments: display - Verbose flag. callback - Optional prefix. event - Pull event.
# Returns: continue.
# Errors: Callback or output errors propagate to the catalog.
# Side effects: Reports cumulative bytes without exposing an HTTP token.
proc ::ollama_registry::transferProgress {display callback event} {
    if {[dict get $event event] eq {progress}} {
        set total [dict get $event componentBytes]
        set count [dict get $event attemptBytes]
        if {$display} {
            puts -nonewline "\r$count / $total bytes"
            if {$count == $total} {
                puts ""
            }
        } elseif {$callback ne {}} {
            {*}$callback {} {} $total $count
        }
    }
    return continue
}

##########
# ::ollama_registry::acquire
#
# Description: Snapshot compatibility defaults and delegate to the catalog transaction.
# Syntax: acquire root model tag blob callback
# Arguments: root - Selected store. model, tag - Parsed reference. blob - Empty
#    for a model or a digest and size pair. callback - Optional progress prefix.
# Returns: Terminal event.
# Errors: Reference, registry and catalog errors propagate.
# Side effects: The catalog owns the lock, HTTP state and publication.
proc ::ollama_registry::acquire {root model tag blob callback} {
    variable registry_host
    variable registry_scheme
    variable max_retries
    variable retry_delay
    variable request_timeout
    variable chunk_timeout
    variable chunk_blocksize
    variable verbose
    loadCatalog
    set store [::tclllama::catalog::openStore $root]
    set reference "$registry_host/[repository_path $model]:$tag"
    set settings [dict create -scheme $registry_scheme -replace 1 -retries $max_retries \
        -retryDelay $retry_delay -timeout $request_timeout \
        -progress [list ::ollama_registry::transferProgress $verbose $callback]]
    if {![string is integer -strict $chunk_timeout] || $chunk_timeout < 1 ||
        $chunk_timeout > 2147483647 || ![string is integer -strict $chunk_blocksize] ||
        $chunk_blocksize < 1} {
        throw {TCLLLAMA PULL OPTIONS} "invalid registry read limits"
    }
    set legacy [dict create idle [expr {min(30000, $chunk_timeout)}] \
        block [expr {min(65536, $chunk_blocksize)}]]
    if {$blob eq {}} {
        dict set legacy prepare ::ollama_registry::init_storage
    }
    return [::tclllama::catalog::pullOperation $store $reference $settings $legacy $blob]
}

##########
# ::ollama_registry::download_blob
#
# Description: Transfer or verify a blob under the shared store lock.
# Syntax: ::ollama_registry::download_blob model digest expected_size ?progress_callback?
# Arguments: model - Repository name. digest - Canonical SHA-256 digest. expected_size - Byte count.
#    progress_callback - Optional Tcl command prefix.
# Returns: Path in the original configured store spelling.
# Errors: Transfer, validation, lock and pending-recovery errors propagate.
# Side effects: Verifies or publishes a single blob and closes the lock channel.
proc ::ollama_registry::download_blob {model digest expected_size {progress_callback {}}} {
    variable models_dir
    set root $models_dir
    try {
        acquire $root $model latest [list $digest $expected_size] $progress_callback
    } trap {TCLLLAMA PULL INTEGRITY} {message details} {
        return -options $details "Blob size or checksum verification failed: $message"
    }
    return "$root/blobs/[::tclllamaRegistryHash::blobFilename $digest]"
}

##########
# ::ollama_registry::download_model
#
# Description: Hold the shared lock across the legacy blob transfers and manifest publication.
# Syntax: ::ollama_registry::download_model model_name ?arg ...?
# Arguments: model_name - Legacy model reference. args - Extra words accepted and ignored.
# Returns: Two-element legacy model and tag list.
# Errors: Lock, transfer, pending-recovery and publication errors propagate.
# Side effects: Initializes and populates a local store under the shared lock.
proc ::ollama_registry::download_model {model_name args} {
    variable models_dir
    lassign [parse_reference $model_name] model tag
    acquire $models_dir $model $tag {} {}
    return [list $model $tag]
}

##########
# ::ollama_registry::list_local_models
#
# Description:
#    List references inferred from the local manifest filenames.
#
# Syntax:
#    ::ollama_registry::list_local_models
#
# Arguments:
#    None.
#
# Returns:
#    Lexically sorted Tcl list of model:tag or owner/model:tag. Empty for an empty store. The
#        library owner is elided.
#
# Errors:
#    Initialization and filesystem errors can propagate. Invalid path names are skipped.
#
# Side effects:
#    Initializes the store if needed and scans owner/model directories and regular tag files. Does
#        not read the manifests or verify their blobs.
#
# Dependencies:
#    init_storage, reference helpers and Tcl glob.
#
# Processing flow:
#    P1. Initialize the store.
#    P2. Collect valid references from tag filenames.
#    P3. Sort the collected references.
proc ollama_registry::list_local_models {} {
    variable models_dir

    # --- P1. Initialize the store
    init_storage

    # --- P2. Collect valid references from tag filenames
    set root [file join $models_dir manifests]
    set models {}
    foreach namespace_dir [glob -nocomplain -directory $root -type d *] {
        set namespace [file tail $namespace_dir]
        foreach model_dir [glob -nocomplain -directory $namespace_dir -type d *] {
            set name [file tail $model_dir]
            set model [expr {$namespace eq "library" ? $name : "$namespace/$name"}]
            if {[catch {repository_path $model}]} {
                continue
            }
            foreach tag_file [glob -nocomplain -directory $model_dir -type f *] {
                set tag [file tail $tag_file]
                if {![catch {parse_reference "$model:$tag"}]} {
                    lappend models "$model:$tag"
                }
            }
        }
    }

    # --- P3. Sort the collected references
    return [lsort $models]
}

##########
# ::ollama_registry::delete_model
#
# Description: Remove a legacy name with the shared catalog collector.
# Syntax: ::ollama_registry::delete_model model_name
# Arguments: model_name - Legacy bare or owner-qualified name with optional tag.
# Returns: 1 after the name is removed, even if the collector conservatively retained blobs.
# Errors: Legacy missing-model diagnostic, or strict reference, lock, journal and filesystem errors.
# Side effects: Loads the catalog on demand. Journals deletion and reports removed blobs when verbose.
# Dependencies: model_catalog.tcl, rl_json, shared locking and the configured store.
# Preconditions: Coordinate external readers before calling this legacy collector.
#    Use catalog deleteModel with explicit protection for externally active digests.
proc ::ollama_registry::delete_model {model_name} {
    variable verbose
    variable models_dir

    lassign [parse_reference $model_name] model tag
    loadCatalog
    set store [::tclllama::catalog::openStore $models_dir]
    set reference "[repository_path $model]:$tag"
    if {$verbose} {
        puts "🗑️  Eliminando modelo: $model:$tag"
    }
    try {
        set result [::tclllama::catalog::deleteModel $store $reference collect]
    } trap {TCLLLAMA CATALOG NOT_FOUND} {} {
        return -code error "Modelo no encontrado: $model:$tag"
    }
    if {$verbose} {
        if {[dict get $result cleanup] eq {blocked}} {
            puts "⚠️  Limpieza de blobs bloqueada: [dict get $result diagnostic message]"
        }
        puts "✅ Modelo eliminado ([llength [dict get $result removed]] blobs eliminados)"
    }
    return 1
}

##########
# ::ollama_registry::get_model_path
#
# Description:
#    Resolve the first existing local blob identified by a model layer.
#
# Syntax:
#    ::ollama_registry::get_model_path model_name
#
# Arguments:
#    model_name - Bare name or owner/name, optionally followed by :tag (default latest).
#
# Returns:
#    Path using the configured models_dir, which may be relative.
#
# Errors:
#    TCL_ERROR for an invalid reference or missing manifest. I/O, JSON and missing dictionary keys
#        can propagate errors with their original options. TCL_ERROR also if no model layer resolves
#        to an existing path.
#
# Side effects:
#    Reads a manifest and probes blob paths. Existence is checked without hashing or loading GGUF.
#
# Dependencies:
#    Tcl filesystem and channel commands, parse_reference, repository_path and parse_json.
#
# Preconditions:
#    Use manifests from a trusted local store.
#
# Processing flow:
#    P1. Locate and decode the local manifest.
#    P2. Find the first existing blob of the model media type.
#
# Example:
#    ::ollama_registry::get_model_path owner/model:stable
proc ollama_registry::get_model_path {model_name} {
    variable models_dir

    # --- P1. Locate and decode the local manifest
    lassign [parse_reference $model_name] model tag
    set repository [repository_path $model]

    set manifest_file [file join $models_dir manifests $repository $tag]

    if {![file exists $manifest_file]} {
        return -code error "Modelo no encontrado: $model:$tag"
    }

    set fd [open $manifest_file r]
    set manifest_json [read $fd]
    close $fd

    set manifest [parse_json $manifest_json]

    # --- P2. Find the first existing blob of the model media type
    if {[dict exists $manifest layers]} {
        foreach layer [dict get $manifest layers] {
            set media_type [dict get $layer mediaType]

            if {$media_type eq "application/vnd.ollama.image.model"} {
                set digest [dict get $layer digest]
                set blob_filename [::tclllamaRegistryHash::blobFilename $digest]
                set blob_path "$models_dir/blobs/$blob_filename"

                if {[file exists $blob_path]} {
                    return $blob_path
                }
            }
        }
    }

    return -code error "Archivo del modelo no encontrado en los blobs"
}


# ---------- Configuration reporting ----------

##########
# ::ollama_registry::show_config
#
# Description:
#    Print the active registry, store, transfer settings and digest provider flag.
#
# Syntax:
#    ::ollama_registry::show_config
#
# Arguments:
#    None.
#
# Returns:
#    Empty string.
#
# Errors:
#    TCL_ERROR from stdout writes or arithmetic on invalid configuration.
#
# Side effects:
#    Writes configuration to stdout, independent of verbose.
proc ollama_registry::show_config {} {
    variable registry_host
    variable registry_scheme
    variable models_dir
    variable max_retries
    variable retry_delay
    variable request_timeout
    variable chunk_timeout
    variable chunk_blocksize
    variable use_fast_sha256

    puts "⚙️  Configuración Ollama Registry v2.1:"
    puts "   Registry: ${registry_scheme}://${registry_host}"
    puts "   Directorio: ${models_dir}"
    puts "   Max reintentos: ${max_retries}"
    puts "   Delay reintentos: [expr {$retry_delay / 1000}]s"
    puts "   Timeout peticiones: [expr {$request_timeout / 1000}]s"
    puts "   Inactividad máxima: [expr {min($request_timeout, $chunk_timeout, 30000)}] ms"
    puts "   Lectura máxima: [expr {min($chunk_blocksize, 65536)}] bytes"
    puts "   SHA256 rápido: ${use_fast_sha256}"
}


# ---------- Utility commands ----------

##########
# ::ollama_registry::silent
#
# Description:
#    Set the verbosity flag to the logical inverse of the given mode.
#
# Syntax:
#    ::ollama_registry::silent ?mode?
#
# Arguments:
#    mode - Tcl boolean expression operand. Default 1 suppresses verbose output.
#
# Returns:
#    The new verbose value, 0 or 1.
#
# Errors:
#    TCL_ERROR if the operand cannot be interpreted as boolean.
#
# Side effects:
#    Updates the namespace verbose flag. Unconditional output in other commands remains enabled.
proc ollama_registry::silent {{mode 1}} {
    variable verbose
    set verbose [expr {!$mode}]
}

##########
# ::ollama_registry::show_model_info
#
# Description:
#    Print metadata from a stored manifest, including layer summaries and their total size.
#
# Syntax:
#    ::ollama_registry::show_model_info model_name
#
# Arguments:
#    model_name - Bare name or owner/name, optionally followed by :tag (default latest).
#
# Returns:
#    Empty string on successful completion.
#
# Errors:
#    TCL_ERROR for an invalid reference or missing manifest. I/O, JSON and missing dictionary keys
#        can propagate errors with their original options. Numeric conversion and stdout failures
#        can also propagate.
#
# Side effects:
#    Reads the manifest and prints to stdout regardless of verbose. Output can be partial on
#        failure.
#
# Dependencies:
#    Tcl filesystem and channel commands, parse_reference, repository_path and parse_json.
#
# Preconditions:
#    The manifest needs schemaVersion and mediaType and the fields used in any config/layer entries.
#
# Processing flow:
#    P1. Locate and decode the selected manifest.
#    P2. Print schema, media type and optional config information.
#    P3. Summarize layers, truncating displayed digests, and print their total.
proc ollama_registry::show_model_info {model_name} {
    variable models_dir

    # --- P1. Locate and decode the selected manifest
    lassign [parse_reference $model_name] model tag
    set repository [repository_path $model]

    set manifest_file [file join $models_dir manifests $repository $tag]

    if {![file exists $manifest_file]} {
        return -code error "Modelo no encontrado: $model:$tag"
    }

    set fd [open $manifest_file r]
    set manifest_json [read $fd]
    close $fd

    set manifest [parse_json $manifest_json]

    # --- P2. Print schema, media type and optional config information
    puts "📊 Información del modelo: $model:$tag"
    puts ""
    puts "Schema Version: [dict get $manifest schemaVersion]"
    puts "Media Type: [dict get $manifest mediaType]"
    puts ""

    if {[dict exists $manifest config]} {
        set config [dict get $manifest config]
        puts "Config:"
        puts "  Size: [format "%.1f" [expr {[dict get $config size] / 1024.0}]]KB"
        puts "  Digest: [dict get $config digest]"
        puts ""
    }

    # --- P3. Summarize layers, truncating displayed digests, and print their total
    if {[dict exists $manifest layers]} {
        puts "Layers:"
        set total_size 0
        foreach layer [dict get $manifest layers] {
            set layer_size [dict get $layer size]
            set layer_type [dict get $layer mediaType]
            set layer_digest [dict get $layer digest]

            set size_str [format "%.1f" [expr {$layer_size / 1048576.0}]]
            puts "  • $layer_type"
            puts "    Size: ${size_str}MB"
            puts "    Digest: [string range $layer_digest 0 40]..."

            set total_size [expr {$total_size + $layer_size}]
        }

        puts ""
        puts "Total Size: [format "%.2f" [expr {$total_size / 1073741824.0}]]GB"
    }
}


# ---------- Load-time status ----------

if {![info exists registryQuietLoad] || !$registryQuietLoad} {
    puts "✅ ollama_registry.tcl v2.1 cargado"
    puts "   Transporte del catálogo con límites por petición y lectura"
    puts ""
    puts "   Comandos principales:"
    puts "   • ollama_registry::download_model <modelo:tag>"
    puts "   • ollama_registry::list_local_models"
    puts "   • ollama_registry::delete_model <modelo:tag>"
    puts "   • ollama_registry::get_model_path <modelo:tag>"
    puts "   • ollama_registry::show_model_info <modelo:tag>"
    puts "   • ollama_registry::show_config"
    puts ""
}
