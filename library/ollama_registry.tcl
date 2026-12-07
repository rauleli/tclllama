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
#    and deletion load the catalog and rl_json on demand. Legacy manifest transport and display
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
#    Sourcing selects the digest provider, registers verified HTTPS in the interpreter and prints a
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
set ::_sha256_fast [::tclllamaRegistryHash::provider]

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

# Explicit legacy loading retains its interpreter-level HTTPS registration.
::http::register https 443 [list ::tclllamaRegistryTls::secureSocket {}]

##########
##########
## Namespace: ::ollama_registry
## Description: Manage registry connections, the local store and in-flight transfers.
## Public API: download_model, list_local_models, get_model_path, show_model_info,
##    delete_model, show_config and silent.
## Internal groups: References, storage layout, HTTP, download state and handlers,
##    JSON manifests, and blob integrity.
## State: Interpreter-local configuration and a dictionary keyed by attempt ID.
## Dependencies: Tcl core, http, tls, JSON, the selected SHA-256 provider and shared
##    writer locking. Manifest writers load the strict catalog helpers on demand.
## Lifecycle: Initialized at source time. Transfer state is allocated per attempt
##    and retired by the download wrapper. There is no namespace teardown command.
## Restrictions: Source at global scope in the owning interpreter. Keep per-attempt
##    state private and serialize writes, reads and deletion against a shared store.
namespace eval ollama_registry {
    # registry_host is the URL authority. registry_port is retained but unused.
    # registry_scheme controls the transport. models_dir is resolved at use time.
    # verbose selects diagnostics and built-in progress. catalog_cache is unused.
    # use_fast_sha256 selects the provider and is copied into each attempt record.
    variable registry_host "registry.ollama.ai"
    variable registry_port 443
    variable registry_scheme "https"
    variable models_dir "./modelos"
    variable SCRIPT_DIR [file dirname [file normalize [info script]]]
    variable verbose 1
    variable catalog_cache {}
    variable use_fast_sha256 $::_sha256_fast

    # Retry count excludes the initial request. Delays and timeouts are in ms.
    # request_timeout applies to manifest GETs. chunk_timeout measures time
    # since the last nonempty read. chunk_blocksize is the handler read size
    # in bytes and is independent of the fixed http geturl blocksize.
    variable max_retries 3
    variable retry_delay 2000
    variable request_timeout 30000

    variable chunk_timeout 30000
    variable chunk_blocksize 65536

    # state_counter issues increasing IDs within this initialization. Each
    # record holds the destination, channel, digest context, provider flag,
    # byte count and the last displayed percent or whole MiB.
    variable download_states [dict create]
    variable state_counter 0
}


# ---------- Download state ----------

##########
# ::ollama_registry::create_download_state
#
# Description:
#    Allocate an attempt record with empty channel and digest slots and zero bytes.
#
# Syntax:
#    ::ollama_registry::create_download_state output_path
#
# Arguments:
#    output_path - Target filesystem path stored for the attempt.
#
# Returns:
#    A new dl_<counter> identifier.
#
# Errors:
#    None expected with initialized namespace state.
#
# Side effects:
#    Increments state_counter and inserts into download_states. Acquires no channel.
proc ollama_registry::create_download_state {output_path} {
    variable download_states
    variable state_counter
    variable use_fast_sha256

    incr state_counter
    set state_id "dl_$state_counter"

    dict set download_states $state_id [dict create \
        fd "" \
        sha_ctx "" \
        bytes 0 \
        output_path $output_path \
        fast_sha $use_fast_sha256 \
        last_progress -1 \
        pullPolicy {} \
        pullFailure {}]

    return $state_id
}

##########
# ::ollama_registry::get_download_state
#
# Description:
#    Read a field from an active download record.
#
# Syntax:
#    ::ollama_registry::get_download_state state_id key
#
# Arguments:
#    state_id - Attempt identifier.
#    key - Dictionary field name.
#
# Returns:
#    The stored field value.
#
# Errors:
#    TCL_ERROR for an unknown ID or a missing field. Missing fields use Tcl dict errors.
#
# Side effects:
#    None.
proc ollama_registry::get_download_state {state_id key} {
    variable download_states
    if {![dict exists $download_states $state_id]} {
        error "Invalid state_id: $state_id"
    }
    return [dict get $download_states $state_id $key]
}

##########
# ::ollama_registry::set_download_state
#
# Description:
#    Set a field in an active download record.
#
# Syntax:
#    ::ollama_registry::set_download_state state_id key value
#
# Arguments:
#    state_id - Attempt identifier.
#    key - Dictionary field name.
#    value - New Tcl value.
#
# Returns:
#    The updated download_states dictionary.
#
# Errors:
#    TCL_ERROR for an unknown ID.
#
# Side effects:
#    Updates the shared record in this interpreter.
proc ollama_registry::set_download_state {state_id key value} {
    variable download_states
    if {![dict exists $download_states $state_id]} {
        error "Invalid state_id: $state_id"
    }
    dict set download_states $state_id $key $value
}

##########
# ::ollama_registry::cleanup_download_state
#
# Description:
#    Retire a download record, attempting to close its recorded output channel.
#
# Syntax:
#    ::ollama_registry::cleanup_download_state state_id
#
# Arguments:
#    state_id - Active attempt identifier.
#
# Returns:
#    The updated download_states dictionary.
#
# Errors:
#    TCL_ERROR for unknown or incomplete state, channel close failure or digest failure.
#        The record is retired even if cleanup fails.
#
# Side effects:
#    Retires the channel and digest independently, then drops the record. A close error takes
#        precedence over a digest error. HTTP token cleanup and file deletion are separate.
proc ollama_registry::cleanup_download_state {state_id} {
    variable download_states
    set fd [dict get $download_states $state_id fd]
    set close_code 0
    if {$fd ne ""} {
        set close_code [catch {close $fd} close_result close_options]
    }
    set digest_code [catch {finish_download_digest $state_id} digest_result digest_options]
    dict unset download_states $state_id
    if {$close_code != 0} {
        return -options $close_options $close_result
    }
    if {$digest_code != 0} {
        return -options $digest_options $digest_result
    }
    return $download_states
}

##########
# ::ollama_registry::finish_download_digest
#
# Description:
#    Consume the attempt's digest using its original provider.
#
# Syntax:
#    ::ollama_registry::finish_download_digest state_id
#
# Arguments:
#    state_id - Active download attempt.
#
# Returns:
#    Hexadecimal digest, or an empty string when no digest is owned.
#
# Errors:
#    State and provider errors propagate to the caller.
#
# Side effects:
#    Clears the slot before calling the consuming finalizer, so cleanup never retries it.
proc ollama_registry::finish_download_digest {state_id} {
    set context [get_download_state $state_id sha_ctx]
    if {$context eq ""} {
        return {}
    }
    set fast [get_download_state $state_id fast_sha]
    set_download_state $state_id sha_ctx ""
    return [::tclllamaRegistryHash::streamFinal $fast $context]
}

##########
# ::ollama_registry::create_temporary_path
#
# Description:
#    Create and close a unique temporary file in the target directory.
#
# Syntax:
#    ::ollama_registry::create_temporary_path directory prefix
#
# Arguments:
#    directory - Existing directory on the same filesystem as the final path.
#    prefix - Filename prefix for the temporary file.
#
# Returns:
#    The unique path of the created file.
#
# Errors:
#    Filesystem and close errors propagate with their original Tcl options.
#
# Side effects:
#    Creates one empty file. The caller owns and must remove or publish it.
#
# Dependencies:
#    Tcl file tempfile and channel commands.
#
# Preconditions:
#    The directory exists and is writable.
proc ollama_registry::create_temporary_path {directory prefix} {
    set channel [file tempfile path [file join $directory ${prefix}XXXXXX]]
    set code [catch {close $channel} message options]
    if {$code != 0} {
        catch {close $channel}
        catch {file delete $path}
        return -options $options $message
    }
    return $path
}


# ---------- Progress reporting ----------

##########
# ::ollama_registry::progress_callback
#
# Description:
#    Display whole-percent progress for a known length or whole-MiB steps for an unknown length.
#
# Syntax:
#    ::ollama_registry::progress_callback state_id token totalsize currentsize
#
# Arguments:
#    state_id - Active attempt identifier.
#    token - HTTP request token, unused here.
#    totalsize - Expected byte count. A nonpositive value selects unknown-length reporting.
#    currentsize - Cumulative received byte count. Values rejected by string is integer -strict are
#        ignored.
#
# Returns:
#    Empty string on normal completion, including skipped updates.
#
# Errors:
#    TCL_ERROR for invalid numeric totals, missing state or stdout write/flush failure. Errors can
#        reach the HTTP attempt through download_handler.
#
# Side effects:
#    Updates last_progress and writes to stdout when the display advances.
#
# Dependencies:
#    Tcl stdout and the attempt record.
#
# Preconditions:
#    Use within the owning interpreter and leave download state intact.
#
# Processing flow:
#    P1. Report integer percent for a known size or whole MiB otherwise.
#
# Execution cycle:
#    download_handler invokes this directly in the same interpreter after each nonempty read when
#        selected. Output is throttled by progress granularity, not a timer. Calls cease when the
#        handler exits. No callback is scheduled here.
proc ollama_registry::progress_callback {state_id token totalsize currentsize} {
    if {![string is integer -strict $currentsize]} {
        return
    }

    set downloaded_mb [format "%.1f" [expr {$currentsize / 1048576.0}]]

    # --- P1. Report integer percent for a known size or whole MiB otherwise
    if {$totalsize > 0} {
        set progress [expr {($currentsize * 100.0) / $totalsize}]
        set last_progress [get_download_state $state_id last_progress]

        if {int($progress) > $last_progress} {
            set_download_state $state_id last_progress [expr {int($progress)}]
            set total_mb [format "%.1f" [expr {$totalsize / 1048576.0}]]
            puts -nonewline \
                "\r   Progreso: ${downloaded_mb}/${total_mb}MB ([format "%.0f" $progress]%)"
            flush stdout
        }
    } else {
        set last_mb [get_download_state $state_id last_progress]
        set current_mb_int [expr {int($currentsize / 1048576)}]

        if {$current_mb_int > $last_mb} {
            set_download_state $state_id last_progress $current_mb_int
            puts -nonewline "\r   Descargado: ${downloaded_mb} MB (Total desconocido)"
            flush stdout
        }
    }
}


# ---------- Storage layout ----------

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
#    ::ollama_registry::init_storage
#
# Arguments:
#    None.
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
proc ollama_registry::init_storage {} {
    variable models_dir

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


# ---------- HTTP requests and retries ----------

##########
# ::ollama_registry::legacyTransportPolicy
#
# Description: Check the allowed scheme for an anonymous legacy registry request.
# Syntax: ::ollama_registry::legacyTransportPolicy scheme authority headers
# Arguments: scheme, authority - Selected registry. headers - Caller-supplied header pairs.
# Returns: Empty string.
# Errors: TCLLLAMA REGISTRY URL for unsupported transport or HTTP credentials.
# Side effects: None.
proc ::ollama_registry::legacyTransportPolicy {scheme authority headers} {
    if {$scheme eq {https}} {
        return {}
    }
    if {$scheme ne {http} || ![regexp {^127\.0\.0\.1(:[1-9][0-9]{0,4})?$} $authority] ||
        $headers ne {}} {
        throw {TCLLLAMA REGISTRY URL} "legacy HTTP requires anonymous loopback"
    }
    return {}
}

##########
# ::ollama_registry::http_get
#
# Description:
#    Fetch a registry response as text with bounded retries.
#
# Syntax:
#    ::ollama_registry::http_get path ?headers?
#
# Arguments:
#    path - Registry-relative URL path beginning with /.
#    headers - Alternating header names and values appended to the manifest Accept header. Default
#        empty list.
#
# Returns:
#    The body of a response with transport status ok and HTTP status 200.
#
# Errors:
#    After exhausting attempts, propagates the final Tcl result and options. Invalid retry
#        configuration, URL assembly or header iteration can fail outside retry handling.
#
# Side effects:
#    Performs synchronous I/O, cleans each token after every response, and waits retry_delay ms
#        between failures.
#
# Dependencies:
#    http; registry_scheme, registry_host, max_retries, retry_delay and request_timeout.
#
# Preconditions:
#    Configure an available transport and nonnegative retry settings.
#
# Processing flow:
#    P1. Build the URL and request headers.
#    P2. Try the request and retry on failure up to max_retries additional times.
#    P3. Report exhaustion with the last failure.
proc ollama_registry::http_get {path {headers {}}} {
    variable registry_scheme
    variable registry_host
    variable max_retries
    variable retry_delay
    variable request_timeout

    # --- P1. Build the URL and request headers
    legacyTransportPolicy $registry_scheme $registry_host $headers
    set url "${registry_scheme}://${registry_host}${path}"
    set header_list [list "Accept" "application/vnd.docker.distribution.manifest.v2+json"]
    foreach {key value} $headers {
        lappend header_list $key $value
    }

    # --- P2. Try the request and retry on failure up to max_retries additional times
    set last_error ""
    set last_options {}
    for {set attempt 0} {$attempt <= $max_retries} {incr attempt} {
        set token ""
        set status_code [catch {
            set token [::http::geturl $url \
                -timeout $request_timeout \
                -headers $header_list]
            list [::http::status $token] [::http::ncode $token] [::http::data $token]
        } result options]

        set cleanup_code 0
        if {$token ne ""} {
            set cleanup_code [catch {::http::cleanup $token} cleanup_message cleanup_options]
        }

        if {$status_code == 0 && $cleanup_code == 0} {
            lassign $result status ncode data
            if {$status ne "ok"} {
                set status_code [catch {error "HTTP error: $status"} result options]
            } elseif {$ncode != 200} {
                set status_code [catch {error "HTTP $ncode: $data"} result options]
            } else {
                return $data
            }
        } elseif {$status_code == 0} {
            set status_code $cleanup_code
            set result $cleanup_message
            set options $cleanup_options
        }

        if {$status_code == 2} {
            return -options $options $result
        }
        if {$status_code != 0} {
            set last_error $result
            set last_options $options
        }
        if {$attempt < $max_retries} {
            after $retry_delay
        }
    }

    # --- P3. Report exhaustion without replacing the final attempt's options
    return -options $last_options $last_error
}

##########
# ::ollama_registry::http_download_file
#
# Description:
#    Stream a registry resource to a caller-selected path with a fresh state per attempt.
#
# Syntax:
#    ::ollama_registry::http_download_file path output_path ?progress_callback?
#
# Arguments:
#    path - Registry-relative URL path beginning with /.
#    output_path - Writable file destination.
#    progress_callback - Optional Tcl command prefix. Empty by default. Receives state_id, token,
#        total bytes (zero if unavailable), and cumulative received bytes.
#
# Returns:
#    Two-element list containing byte count and hexadecimal SHA-256.
#
# Errors:
#    The final attempt's Tcl result and options propagate after retries. State management or retry
#        setup errors outside the guarded operation may propagate directly.
#
# Side effects:
#    Writes to the caller's private temporary output path. Retires each attempt record and tries to
#        remove the destination on failure. Cleanup errors do not replace an active transfer error.
#        Waits synchronously between retries.
#
# Dependencies:
#    download_file_attempt and the state helpers, registry and retry configuration.
#
# Preconditions:
#    Use a disposable destination owned by this download. Do not change configuration or tear down
#        state from progress.
#
# Processing flow:
#    P1. Assemble the registry URL.
#    P2. Allocate state, attempt transfer and close resources before returning or retrying.
#    P3. Propagate the final failure with its original Tcl options.
proc ollama_registry::http_download_file {path output_path {progress_callback {}}} {
    variable download_states
    variable registry_scheme
    variable registry_host
    variable max_retries
    variable retry_delay

    # --- P1. Assemble the registry URL
    legacyTransportPolicy $registry_scheme $registry_host {}
    set url "${registry_scheme}://${registry_host}${path}"

    # --- P2. Allocate state, attempt transfer and clean up before returning or retrying
    set last_error ""
    set last_options {}
    for {set attempt 0} {$attempt <= $max_retries} {incr attempt} {
        set state_id [create_download_state $output_path]

        set status_code [catch {
            set result [download_file_attempt $url $state_id $progress_callback]
            cleanup_download_state $state_id
            set result
        } result options]

        if {$status_code == 0} {
            return $result
        }

        if {[dict exists $download_states $state_id]} {
            catch {cleanup_download_state $state_id}
        }
        catch {file delete $output_path}

        if {$status_code == 2} {
            return -options $options $result
        }

        set last_error $result
        set last_options $options
        if {$attempt < $max_retries} {
            after $retry_delay
        }
    }

    # --- P3. Raise the last failure after exhaustion
    return -options $last_options $last_error
}

##########
# ::ollama_registry::pullBodyLimit
#
# Description: Validate HTTP framing metadata for a bounded pull response.
# Syntax: ::ollama_registry::pullBodyLimit policy code meta
# Arguments: policy - Dictionary with limit, exact and timeout. code - HTTP status. meta - Header pairs.
# Returns: Pair of allowed read bytes and announced Content-Length, or an empty announced value.
# Errors: TCLLLAMA PULL LENGTH or FRAMING for incompatible response metadata.
# Side effects: None.
proc ::ollama_registry::pullBodyLimit {policy code meta} {
    set limit [dict get $policy limit]
    if {$code != 200} {
        return [list 65536 {}]
    }
    set length {}
    foreach {key value} $meta {
        switch -exact -- [string tolower $key] {
            content-length {
                if {$length ne {} || ![regexp {^(0|[1-9][0-9]{0,18})$} $value]} {
                    throw {TCLLLAMA PULL FRAMING} "invalid or duplicate Content-Length"
                }
                set length $value
            }
            content-encoding {
                if {![string equal -nocase $value identity]} {
                    throw {TCLLLAMA PULL FRAMING} "pull requires identity content encoding"
                }
            }
            content-range -
            transfer-encoding {
                throw {TCLLLAMA PULL FRAMING} "pull requires a complete, unencoded response"
            }
        }
    }
    if {$length ne {} && ($length > $limit || ([dict get $policy exact] && $length != $limit))} {
        throw {TCLLLAMA PULL LENGTH} "response Content-Length does not match the byte policy"
    }
    return [list $limit $length]
}

##########
# ::ollama_registry::pullDownloadHandler
#
# Description: Preserve strict body and callback errors across Tcl HTTP event dispatch.
# Syntax: ::ollama_registry::pullDownloadHandler stateId progressCmd socket token
# Arguments: stateId - Attempt identifier. progressCmd - Progress prefix. socket and token - HTTP input.
# Returns: Number of response bytes consumed.
# Errors: Propagates and records a handler error with its options.
# Side effects: Consumes input and may write the attempt stage.
# Execution cycle: Tcl HTTP invokes this prefix for a pull response body.
proc ::ollama_registry::pullDownloadHandler {stateId progressCmd socket token} {
    try {
        return [download_handler $stateId $progressCmd $socket $token]
    } on error {message options} {
        set_download_state $stateId pullFailure [list $message $options]
        return -options $options $message
    }
}

##########
# ::ollama_registry::pullAttempt
#
# Description: Run one bounded, shared HTTP transfer attempt.
# Syntax: ::ollama_registry::pullAttempt url path policy provider progressCmd
# Arguments: url - Registry resource URL. path - Exclusive stage. policy - Limits and headers.
#    provider - SHA-256 selection. progressCmd - Optional streaming prefix.
# Returns: Pair of byte count and hexadecimal stream digest.
# Errors: Transport, framing, callback or provider errors.
# Side effects: Owns and retires the attempt state. The caller owns the stage.
proc ::ollama_registry::pullAttempt {url path policy provider progressCmd} {
    set stateId [create_download_state $path]
    set_download_state $stateId pullPolicy $policy
    set_download_state $stateId fast_sha $provider
    try {
        set result [download_file_attempt $url $stateId $progressCmd]
    } on error {message options} {
        catch {cleanup_download_state $stateId}
        return -options $options $message
    }
    cleanup_download_state $stateId
    return $result
}

##########
# ::ollama_registry::pullRedirect
#
# Description: Apply the shared redirect resolver and constrain the resulting authority.
# Syntax: ::ollama_registry::pullRedirect url location
# Arguments: url - Current absolute transport URL. location - HTTP Location value.
# Returns: An allowed absolute request URL.
# Errors: TCLLLAMA PULL REDIRECT for an unsafe redirect.
# Side effects: None.
proc ::ollama_registry::pullRedirect {url location} {
    if {[catch {resolve_redirect_url $url $location} next] ||
        ![regexp -nocase {^(https?)://([A-Za-z0-9][A-Za-z0-9.-]*)(:[0-9]{1,5})?(/|\?|$)} \
            $next -> scheme host] ||
        [regexp {[\x00-\x20\x7f\\#]} $next] ||
        ([string equal -nocase $scheme http] &&
            ($host ne {127.0.0.1} || [string match -nocase https://* $url])) ||
        ([string match -nocase http://* $url] &&
        (![string equal -nocase $scheme http] || $host ne {127.0.0.1}))} {
        throw {TCLLLAMA PULL REDIRECT} "unsupported redirect authority or URL"
    }
    return $next
}

##########
# ::ollama_registry::download_file_attempt
#
# Description:
#    Stream one attempt, following the supported HTTP redirects within the request budget.
#
# Syntax:
#    ::ollama_registry::download_file_attempt url state_id progress_callback
#
# Arguments:
#    url - Registry URL.
#    state_id - Active attempt record.
#    progress_callback - Tcl command prefix or empty string, forwarded to download_handler.
#
# Returns:
#    List of bytes written and hexadecimal SHA-256 for a successful HTTP 200 transfer.
#
# Errors:
#    TCL_ERROR for unsupported/non-success HTTP results, a redirect without Location or redirect
#        exhaustion. HTTP, output close and provider errors propagate with their Tcl options.
#
# Side effects:
#    Truncates the private destination for each request, creates a digest context and resets byte
#        count. Closes the output and cleans the HTTP token for every response. Only successful HTTP
#        200 returns a digest. A redirect finalizes and discards its digest before another
#        request. The caller retires any digest still owned after an error.
#
# Dependencies:
#    http, selected SHA-256 provider, download_handler and attempt state.
#    An optional pull policy supplies bounded full-response checks and request settings.
#
# Preconditions:
#    Keep the provider stable and the destination exclusive to this attempt.
#
# Processing flow:
#    P1. Initialize the URL and five-request loop bound.
#    P2. Open and initialize output and digest, then start a request with the body handler.
#    P3. Inspect the response and close output, then finalize on HTTP 200.
#    P4. Follow an eligible Location or report failure.
proc ollama_registry::download_file_attempt {url state_id progress_callback} {
    # --- P1. Initialize the URL and five-request loop bound
    set output_path [get_download_state $state_id output_path]
    set policy [get_download_state $state_id pullPolicy]
    set max_redirects 5
    set redirect_count 0
    set current_url $url

    while {$redirect_count < $max_redirects} {
        # --- P2. Open and initialize output and digest, then start a request with the body handler
        if {$policy eq {}} {
            set fd [open $output_path w]
        } else {
            set fd [open $output_path {WRONLY CREAT TRUNC} 0600]
        }
        set_download_state $state_id fd $fd
        fconfigure $fd -translation binary -buffering full

        set fast [get_download_state $state_id fast_sha]
        set_download_state $state_id sha_ctx [::tclllamaRegistryHash::streamInit $fast]
        set_download_state $state_id bytes 0

        set handler_cmd [list ::ollama_registry::download_handler $state_id $progress_callback]
        set requestFlags {}
        if {$policy ne {}} {
            set handler_cmd [list ::ollama_registry::pullDownloadHandler $state_id $progress_callback]
            set requestFlags [list -timeout [dict get $policy timeout] -keepalive 0 \
                -headers [dict get $policy headers]]
        }

        set token ""
        set request_code [catch {
            set token [::http::geturl $current_url \
                -binary 1 \
                -blocksize 65536 \
                -handler $handler_cmd {*}$requestFlags]
            list [::http::status $token] [::http::ncode $token] [::http::meta $token]
        } response request_options]

        set cleanup_code 0
        if {$token ne ""} {
            set cleanup_code [catch {::http::cleanup $token} cleanup_message cleanup_options]
        }

        set fd [get_download_state $state_id fd]
        set_download_state $state_id fd ""
        set close_code 0
        if {$fd ne ""} {
            set close_code [catch {close $fd} close_message close_options]
        }

        if {$policy ne {}} {
            set failure [get_download_state $state_id pullFailure]
            if {$failure ne {}} {
                lassign $failure message options
                return -options $options $message
            }
            if {$request_code != 0} {
                throw {TCLLLAMA PULL TRANSPORT} "registry request did not complete"
            }
        }
        if {$request_code != 0} {
            return -options $request_options $response
        }
        if {$close_code != 0} {
            return -options $close_options $close_message
        }
        if {$cleanup_code != 0} {
            return -options $cleanup_options $cleanup_message
        }

        lassign $response status ncode meta

        # --- P3. Finalize the digest only after response and output closure
        if {$status eq "ok" && $ncode == 200} {
            set file_size [get_download_state $state_id bytes]
            if {$policy ne {}} {
                lassign [pullBodyLimit $policy $ncode $meta] limit length
                if {($length ne {} && $file_size != $length)
                    || ([dict get $policy exact] && $file_size != $limit)} {
                    throw {TCLLLAMA PULL TRANSPORT} "registry returned a truncated body"
                }
            }
            set hex_hash [finish_download_digest $state_id]
            return [list $file_size $hex_hash]
        }

        # --- P4. Follow an eligible Location or report failure
        if {$status eq "ok" && \
            ($ncode == 301 || $ncode == 302 || $ncode == 303 || $ncode == 307 || $ncode == 308)} {
            set location ""
            dict for {key value} $meta {
                if {[string tolower $key] eq "location"} {
                    set location $value
                    break
                }
            }

            if {$location eq ""} {
                if {$policy ne {}} {
                    throw {TCLLLAMA PULL REDIRECT} "redirect is missing its Location"
                }
                error "Redirect without Location header (code: $ncode)"
            }

            set current_url [pullRedirect $current_url $location]
            finish_download_digest $state_id
            incr redirect_count
            continue
        }

        if {$policy ne {}} {
            if {$status ne {ok}} {
                throw {TCLLLAMA PULL TRANSPORT} "registry response did not complete"
            }
            throw [list TCLLLAMA PULL HTTP $ncode] "registry returned HTTP $ncode"
        }
        error "Download failed: $status (code: $ncode)"
    }

    if {$policy ne {}} {
        throw {TCLLLAMA PULL REDIRECT} "registry redirect limit reached"
    }
    error "Too many redirects (>$max_redirects)"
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


# ---------- Streaming body handler ----------

##########
# ::ollama_registry::download_handler
#
# Description:
#    Consume a response body from the HTTP channel while updating the destination and digest.
#
# Syntax:
#    ::ollama_registry::download_handler state_id progress_callback socket token
#
# Arguments:
#    state_id - Active attempt identifier.
#    progress_callback - Optional Tcl command prefix. The handler appends state_id, token, total
#        bytes (zero if unknown) and cumulative received bytes.
#    socket - Input channel owned by http.
#    token - HTTP token used to read totalsize.
#
# Returns:
#    Bytes consumed by this invocation, returned at EOF.
#
# Errors:
#    TCL_ERROR once the idle interval exceeds chunk_timeout, or on channel, digest, state or
#        callback failure. Callback non-OK completion propagates from the invocation to http.
#
# Side effects:
#    Reconfigures the borrowed socket for binary nonblocking reads, writes binary output and
#        advances digest and byte counters. The handler leaves token and channel disposal to its
#        callers.
#
# Dependencies:
#    http token state, chunk_timeout, chunk_blocksize and the selected digest provider.
#
# Preconditions:
#    The token and attempt record must still be live, with output and digest slots initialized.
#
# Processing flow:
#    P1. Configure nonblocking binary input and start the idle clock.
#    P2. Read until EOF using the configured byte count.
#    P3. Write positive reads, update digest and report progress.
#    P4. Check idle timeout on an empty read and pause before polling again.
#
# Execution cycle:
#    http invokes the handler through -handler during a synchronous geturl in the owning
#        interpreter. The optional progress prefix runs inline after each positive read. Empty reads
#        pause for 100 ms unless timed out. EOF or an error ends the loop. There is no
#        self-rescheduling or separate cancel command. A progress prefix must not mutate the active
#        transfer or its provider.
proc ollama_registry::download_handler {state_id progress_callback socket token} {
    variable chunk_timeout
    variable chunk_blocksize

    # --- P1. Configure nonblocking binary input and start the idle clock
    fconfigure $socket -blocking 0 -buffering full -translation binary

    set last_data_time [clock milliseconds]
    set total_bytes_read 0
    set policy [get_download_state $state_id pullPolicy]
    set discard 0
    set blockSize $chunk_blocksize
    set idleTimeout $chunk_timeout
    if {$policy ne {}} {
        set httpCode [::http::ncode $token]
        set discard [expr {$httpCode != 200}]
        lassign [pullBodyLimit $policy $httpCode [::http::meta $token]] limit length
        set deadline [expr {$last_data_time + [dict get $policy timeout]}]
        set blockSize 65536
        set idleTimeout [expr {min(30000, [dict get $policy timeout])}]
        set readBefore [get_download_state $state_id bytes]
        if {$discard} {
            set readBefore 0
        } elseif {$length ne {}} {
            set limit $length
        }
    }

    # --- P2. Read until EOF using the configured byte count
    while {![eof $socket]} {
        if {$policy ne {} && $length ne {} && $readBefore + $total_bytes_read == $length} {
            break
        }
        if {$policy ne {} && [clock milliseconds] >= $deadline} {
            throw {TCLLLAMA PULL TRANSPORT} "registry body request deadline expired"
        }
        set data [read $socket $blockSize]
        set bytes_read [string length $data]

        if {$bytes_read > 0} {
            # --- P3. Write positive reads, update digest and report progress
            set total_bytes_read [expr {$total_bytes_read + $bytes_read}]
            set last_data_time [clock milliseconds]
            if {$policy ne {} && $readBefore + $total_bytes_read > $limit} {
                throw {TCLLLAMA PULL LENGTH} "registry exceeded the allowed body size"
            }
            if {$discard} {
                continue
            }

            set fd [get_download_state $state_id fd]
            puts -nonewline $fd $data

            set sha_ctx [get_download_state $state_id sha_ctx]
            set fast_sha [get_download_state $state_id fast_sha]
            ::tclllamaRegistryHash::streamUpdate $fast_sha $sha_ctx $data

            set bytes [get_download_state $state_id bytes]
            set bytes [expr {$bytes + $bytes_read}]
            set_download_state $state_id bytes $bytes

            if {$progress_callback ne ""} {
                upvar #0 $token state
                set total 0
                if {[info exists state(totalsize)]} {
                    set total $state(totalsize)
                }
                {*}$progress_callback $state_id $token $total $bytes
            }

        } else {
            # --- P4. Check idle timeout on an empty read and pause before polling again
            set idle_time [expr {[clock milliseconds] - $last_data_time}]
            if {$idle_time > $idleTimeout} {
                if {$policy ne {}} {
                    throw {TCLLLAMA PULL TRANSPORT} "registry response was idle"
                }
                return -code error \
                    "Network timeout: no data received in [expr {$chunk_timeout/1000}] seconds"
            }

            after 100
        }
    }

    return $total_bytes_read
}


# ---------- Blob integrity ----------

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
# ::ollama_registry::fetch_manifest_data
#
# Description:
#    Retrieve and decode a registry manifest without publishing it.
#
# Syntax:
#    ::ollama_registry::fetch_manifest_data model tag
#
# Arguments:
#    model - Bare name or owner/name without a tag.
#    tag - Explicit nonempty registry tag.
#
# Returns:
#    The decoded JSON value. Registry manifests are expected to decode to dictionaries.
#
# Errors:
#    Fetch, JSON and filesystem errors propagate with their Tcl options.
#
# Side effects:
#    Emits the configured download status message. Does not write a manifest file.
#
# Dependencies:
#    repository_path, parse_reference, http_get, parse_json and ensure_dir.
#
# Preconditions:
#    Use a writable store and a registry that serves manifest JSON.
#
# Processing flow:
#    P1. Validate the reference and form the registry path.
#    P2. Fetch response text and decode JSON.
#    P3. Return decoded and original manifest data.
proc ollama_registry::fetch_manifest_data {model tag} {
    variable verbose

    if {$verbose} {
        puts "📥 Descargando manifest: $model:$tag"
    }

    # --- P1. Validate the reference and form the registry path
    set repository [repository_path $model]
    lassign [parse_reference "$model:$tag"] checked_model checked_tag
    set api_path "/v2/$repository/manifests/$tag"
    # --- P2. Fetch response text and decode JSON
    set manifest_json [http_get $api_path]
    set manifest [parse_json $manifest_json]

    # --- P3. Return decoded and original manifest data
    return [list $manifest $manifest_json]
}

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
        source [file join $SCRIPT_DIR model_catalog.tcl]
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
# ::ollama_registry::fetch_manifest
#
# Description:
#    Fetch and decode a manifest without publishing an incomplete model entry.
#
# Syntax:
#    ::ollama_registry::fetch_manifest model tag
#
# Arguments:
#    model - Bare name or owner/name without a tag.
#    tag - Registry tag.
#
# Returns:
#    The decoded manifest dictionary.
#
# Errors:
#    Fetch and JSON errors propagate with their Tcl options.
#
# Side effects:
#    Fetches and decodes the response. Publication is performed by download_model after all
#        referenced blobs are ready.
#
# Dependencies:
#    fetch_manifest_data and verbose.
proc ollama_registry::fetch_manifest {model tag} {
    variable verbose
    lassign [fetch_manifest_data $model $tag] manifest manifest_json
    if {$verbose} {
        puts "✅ Manifest recibido y validado"
    }
    return $manifest
}


# ---------- Registry blobs ----------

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
    set storePath $models_dir
    set root [::tclllamaStoreTxn::absoluteRoot $storePath]
    set lock [::tclllamaStoreTxn::acquire $root 0 0]
    try {
        downloadBlobLocked $root $model $digest $expected_size $progress_callback
        return "$storePath/blobs/[::tclllamaRegistryHash::blobFilename $digest]"
    } finally {
        close $lock
    }
}

##########
# ::ollama_registry::downloadBlobLocked
#
# Description:
#    Resolve a verified cached blob or download and validate a missing blob.
#
# Syntax:
#    ::ollama_registry::downloadBlobLocked root model digest expected_size ?progress_callback?
#
# Arguments:
#    root - Locked absolute store root.
#    model - Bare name or owner/name without a tag.
#    digest - sha256: and exactly 64 lowercase hex digits.
#    expected_size - Nonnegative Tcl integer in bytes.
#    progress_callback - Optional command prefix for a new transfer. Default empty. Used only when
#        verbose is false. Arguments are state_id, token, total bytes (zero if unknown) and
#        cumulative received bytes.
#
# Returns:
#    Filesystem path of the accepted blob.
#
# Errors:
#    TCL_ERROR for invalid input, mismatched size or hash, or a transfer/verification failure.
#        Transfer and filesystem failures preserve their original Tcl options.
#
# Side effects:
#    Leaves existing bytes in place on a cache verification error. A new download writes to a
#        temporary path, verifies size and SHA-256 after closing it, then atomically publishes it.
#        Verbose mode selects the built-in progress reporter over the supplied prefix.
#
# Dependencies:
#    repository_path, verify_blob, http_download_file and the optional progress callback.
#
# Preconditions:
#    Initialize the blobs directory and hold the shared lock for root.
#
# Processing flow:
#    P1. Validate the repository, digest and byte count.
#    P2. Check size and hash before reusing a cached blob.
#    P3. Select the progress prefix and stream a missing blob to a temporary path.
#    P4. Verify the closed file and atomically publish it.
proc ::ollama_registry::downloadBlobLocked {root model digest expected_size {progress_callback {}}} {
    variable verbose

    # --- P1. Validate the repository, digest and byte count
    set repository [repository_path $model]
    if {![regexp {^sha256:[0-9a-f]{64}$} $digest] || ![string is entier -strict $expected_size] || $expected_size < 0} {
        error "Invalid blob digest or size"
    }
    set blob_filename [::tclllamaRegistryHash::blobFilename $digest]
    set blob_path "$root/blobs/$blob_filename"
    ::tclllamaStoreTxn::pathStat $blob_path file

    # --- P2. Check size and hash before reusing a cached blob
    if {[file exists $blob_path]} {
        set actual_size [file size $blob_path]

        if {$actual_size != $expected_size} {
            return -code error \
                "Existing blob size mismatch (preserved): expected $expected_size, got $actual_size"
        }

        if {[catch {verify_blob $blob_path $digest} verifyError verifyOptions]} {
            return -options $verifyOptions \
                "Existing blob checksum verification failed (preserved): $verifyError"
        }

        if {$verbose} {
            puts "✓ Blob ya existe: $blob_filename (tamaño y SHA256 verificados)"
        }
        return $blob_path
    }

    if {$verbose} {
        set size_mb [format "%.1f" [expr {$expected_size / 1048576.0}]]
        puts "📥 Descargando blob: $blob_filename (${size_mb}MB)"
    }

    # --- P3. Select the progress prefix and stream a missing blob
    set api_path "/v2/$repository/blobs/$digest"

    set formatted_callback {}
    if {$verbose} {
        set formatted_callback ::ollama_registry::progress_callback
    } elseif {$progress_callback ne ""} {
        set formatted_callback $progress_callback
    }

    set temporary_path ""
    set code [catch {
        set temporary_path [create_temporary_path [file dirname $blob_path] .blob-]
        set result [http_download_file $api_path $temporary_path $formatted_callback]
        lassign $result downloaded_bytes calculated_hash

        if {$downloaded_bytes != $expected_size} {
            error "Downloaded blob size mismatch: expected $expected_size, got $downloaded_bytes"
        }
        if {[file size $temporary_path] != $expected_size} {
            error "Downloaded blob file size mismatch: expected $expected_size, got [file size $temporary_path]"
        }
        verify_blob $temporary_path $digest
        if {$calculated_hash ne [string range $digest 7 end]} {
            error "Downloaded stream checksum mismatch: expected [string range $digest 7 end], got $calculated_hash"
        }

        ::tclllamaStoreTxn::commitBlobStage $temporary_path $blob_path
        set temporary_path ""
        set blob_path
    } error options]
    if {$code != 0} {
        if {$temporary_path ne ""} {
            catch {file delete $temporary_path}
        }
        if {$verbose} {
            puts ""
            puts "❌ Error descargando blob: $error"
        }
        return -options $options $error
    }

    if {$verbose} {
        puts ""
        puts "🔍 Verificando SHA256..."
        puts "✅ Blob descargado y verificado"
    }

    return $blob_path
}


# ---------- Model operations ----------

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
    set storePath $models_dir
    set root [::tclllamaStoreTxn::absoluteRoot $storePath]
    set lock [::tclllamaStoreTxn::acquire $root 1 0]
    try {
        return [downloadModelLocked $root $storePath $model_name]
    } finally {
        close $lock
    }
}

##########
# ::ollama_registry::downloadModelLocked
#
# Description:
#    Populate the store with a manifest and its config and layer blobs.
#
# Syntax:
#    ::ollama_registry::downloadModelLocked root storePath model_name
#
# Arguments:
#    model_name - Bare name or owner/name, optionally followed by :tag (default latest).
#    root - Locked absolute store root. storePath - Original configured store spelling.
#
# Returns:
#    Two-element list of model and tag, without an added library prefix.
#
# Errors:
#    Fetch, JSON, filesystem and blob failures propagate with Tcl options. Verified blobs from
#        completed earlier layer transfers can remain as harmless shared-cache entries.
#
# Side effects:
#    Initializes storage before validating the reference. Publishes the manifest only after every
#        referenced config and layer blob has been transferred, verified and closed. Writes status
#        output, including blank lines in quiet mode.
#
# Dependencies:
#    init_storage, reference helpers, fetch_manifest_data, publishManifestLocked and downloadBlobLocked.
#
# Preconditions:
#    Hold the shared store lock. Use a writable store and compatible registry.
#
# Processing flow:
#    P1. Initialize the store and interpret the reference.
#    P2. Fetch and decode the manifest without publishing it.
#    P3. Download or reuse the optional config blob.
#    P4. Download or reuse layers in manifest order.
#    P5. Atomically publish the manifest, report completion and return the resolved reference.
#
proc ::ollama_registry::downloadModelLocked {root storePath model_name} {
    variable verbose

    # --- P1. Initialize the store and interpret the reference
    ::tclllamaStoreTxn::pathStat [file join $root manifests library] directory
    ::tclllamaStoreTxn::pathStat [file join $root blobs] directory
    ::tclllamaStoreTxn::pathStat [file join $root README.md] file
    init_storage

    lassign [parse_reference $model_name] model tag
    set repository [repository_path $model]

    if {$verbose} {
        puts "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        puts "🚀 Descargando modelo: $model:$tag"
        puts "   Registry: registry.ollama.ai"
        puts "   Destino: $storePath"
        puts "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        puts ""
    }

    # --- P2. Fetch and decode the manifest without publishing it
    set start_time [clock milliseconds]
    set manifest_json [lindex [fetch_manifest_data $model $tag] 1]
    lassign [verifiedManifestText $root $manifest_json] bytes decoded
    set components [dict get $decoded descriptors]

    puts ""

    # --- P3. Download or reuse the optional config blob
    if {[llength $components] && [dict get [lindex $components 0] role] eq {config}} {
        set config [lindex $components 0]
        set components [lrange $components 1 end]
        if {$verbose} {
            puts "📄 Descargando configuración..."
        }

        downloadBlobLocked $root $model [dict get $config digest] [dict get $config size]
        puts ""
    }

    # --- P4. Download or reuse layers from the validated descriptor sequence
    set total_layers [llength $components]
    set current 1
    foreach layer $components {
        set layer_type [dict get $layer mediaType]
        if {$verbose} {
            puts "📦 Layer $current/$total_layers - $layer_type"
        }
        downloadBlobLocked $root $model [dict get $layer digest] [dict get $layer size]
        puts ""
        incr current
    }

    # --- P5. Atomically publish the manifest, report completion and return the resolved reference
    set manifest_path [publishManifestLocked $root $storePath $model $tag $bytes \
        [dict get $decoded descriptors]]

    if {$verbose} {
        puts "✅ Manifest guardado: $manifest_path"
    }

    set elapsed [expr {([clock milliseconds] - $start_time) / 1000.0}]

    if {$verbose} {
        puts "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        puts "✅ Modelo descargado exitosamente en [format "%.1f" $elapsed]s"
        puts "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        puts ""
    }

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
    puts "   ✅ Timeout por chunk: [expr {$chunk_timeout / 1000}]s (v2.1)"
    puts "   Tamaño chunk: [expr {$chunk_blocksize / 1024}]KB"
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
    puts "   Mejora: Timeout por chunk (30s sin datos), no timeout global"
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
