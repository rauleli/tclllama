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
#    Tcl 8.6, http and tls. SHA-256 uses a loadable sibling sha256.so or Tcllib sha256. Manifest
#    operations require ::json::json2dict from Tcllib json. The utility is loaded independently
#    of the native inference binding.
#
# ------------------------------------------------------------------------
# Files:
# ------------------------------------------------------------------------
#    The store contains manifests/owner/name/tag, shared blobs/sha256-<hex>, and a generated
#    README.md. Bare names use the library owner. The loader probes a sibling sha256.so.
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
#    Sourcing selects the digest provider, registers HTTPS in the interpreter and prints a
#    startup banner. Listing and downloading initialize the store on demand. Downloads run
#    synchronously and update the manifest and blobs independently.
#
# ------------------------------------------------------------------------
# Restrictions:
# ------------------------------------------------------------------------
#    Use a trusted local store and registry. Serialize operations on the same store, keep
#    configuration stable during callbacks, and allow for partial files or manifests if an
#    operation fails. Local path lookup checks file existence.
#
# ------------------------------------------------------------------------
# References:
# ------------------------------------------------------------------------
#    README.md, Tcl Library: ollama_registry.tcl. Offline coverage: tests/registry.test.
#
# ========================================================================

package require http

# Probe the optional native provider before falling back to Tcllib.
# The top-level flag feeds namespace initialization when sourced at global scope.
set _sha256_fast 0
if {[file exists "[file dirname [info script]]/sha256.so"]} {
    if {[catch {load "[file dirname [info script]]/sha256.so" Sha256}]} {
        package require sha256
    } else {
        set _sha256_fast 1
    }
} else {
    package require sha256
}

# Fail at source time if TLS is unavailable, including for offline callers.
if {[catch {package require tls}]} {
    puts "❌ Error: El paquete 'tls' no está disponible"
    puts "   Instala tcl-tls:"
    puts "   • Debian/Ubuntu: sudo apt-get install tcl-tls"
    puts "   • Fedora/RHEL: sudo dnf install tcl-tls"
    puts "   • macOS: brew install tcl-tk"
    error "TLS package required for HTTPS"
}

# Tcl http invokes this TLS socket constructor for each new HTTPS connection.
# The prefix requests automatic server-name selection and forwards socket arguments.
# The http package owns the connection and handles socket creation failures.
::http::register https 443 [list ::tls::socket -autoservername true]

##########
##########
## Namespace: ::ollama_registry
## Description: Manage registry connections, the local store and in-flight transfers.
## Public API: download_model, list_local_models, get_model_path, show_model_info,
##    delete_model, show_config and silent.
## Internal groups: References, storage layout, HTTP, download state and handlers,
##    JSON manifests, and blob integrity.
## State: Interpreter-local configuration and a dictionary keyed by attempt ID.
## Dependencies: Tcl core, http, tls, JSON and the selected SHA-256 provider.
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
        last_progress -1]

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
#    TCL_ERROR from dict get if the ID or channel field is missing. Close errors are suppressed.
#
# Side effects:
#    Attempts channel closure and drops the record. Digest finalization, HTTP token cleanup and file
#        deletion are the responsibility of other stages.
proc ollama_registry::cleanup_download_state {state_id} {
    variable download_states
    set fd [dict get $download_states $state_id fd]
    catch {close $fd}
    dict unset download_states $state_id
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
#    After exhausting attempts, raises TCL_ERROR with the final caught message in a new error.
#        Invalid retry configuration, URL assembly or header iteration may fail outside that retry
#        handling.
#
# Side effects:
#    Performs synchronous I/O, cleans each token after reading its fields, and waits retry_delay ms
#        between failures. An error before cleanup can interrupt token release.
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
    set url "${registry_scheme}://${registry_host}${path}"
    set header_list [list "Accept" "application/vnd.docker.distribution.manifest.v2+json"]
    foreach {key value} $headers {
        lappend header_list $key $value
    }

    # --- P2. Try the request and retry on failure up to max_retries additional times
    set last_error ""
    for {set attempt 0} {$attempt <= $max_retries} {incr attempt} {

        set status_code [catch {
            set token [::http::geturl $url \
                -timeout $request_timeout \
                -headers $header_list]

            set status [::http::status $token]
            set ncode [::http::ncode $token]
            set data [::http::data $token]

            ::http::cleanup $token

            if {$status ne "ok"} {
                error "HTTP error: $status"
            }

            if {$ncode != 200} {
                error "HTTP $ncode: $data"
            }

            set data
        } result]

        if {$status_code == 0 || $status_code == 2} {
            return $result
        } else {
            set last_error $result
            if {$attempt < $max_retries} {
                after $retry_delay
            }
        }
    }

    # --- P3. Report exhaustion with the last failure
    return -code error "Failed after $max_retries retries: $last_error"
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
#    TCL_ERROR after the retry budget is exhausted with the last caught message. State management or
#        retry setup errors outside the guarded operation may propagate directly.
#
# Side effects:
#    Writes to output_path directly. Retires each attempt record and tries to remove the destination
#        on failure. Cleanup suppresses close and file deletion errors. Waits synchronously between
#        retries.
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
#    P2. Allocate state, attempt transfer and clean up before returning or retrying.
#    P3. Raise the last failure after exhaustion.
proc ollama_registry::http_download_file {path output_path {progress_callback {}}} {
    variable registry_scheme
    variable registry_host
    variable max_retries
    variable retry_delay

    # --- P1. Assemble the registry URL
    set url "${registry_scheme}://${registry_host}${path}"

    # --- P2. Allocate state, attempt transfer and clean up before returning or retrying
    set last_error ""
    for {set attempt 0} {$attempt <= $max_retries} {incr attempt} {
        set state_id [create_download_state $output_path]

        set status_code [catch {
            set result [download_file_attempt $url $state_id $progress_callback]
            cleanup_download_state $state_id
            set result
        } result]

        if {$status_code == 0 || $status_code == 2} {
            return $result
        }

        cleanup_download_state $state_id
        catch {file delete $output_path}

        set last_error $result
        if {$attempt < $max_retries} {
            after $retry_delay
        }
    }

    # --- P3. Raise the last failure after exhaustion
    return -code error "Download failed after $max_retries retries: $last_error"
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
#        exhaustion. Channel, provider and http errors can propagate to the retry wrapper.
#
# Side effects:
#    Truncates the destination for each request, creates a digest context and resets byte count. It
#        attempts close after reading response metadata and suppresses close errors. Normal status
#        branches clean the HTTP token. Only successful HTTP 200 finalizes the digest.
#
# Dependencies:
#    http, selected SHA-256 provider, download_handler and attempt state.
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
    variable use_fast_sha256

    # --- P1. Initialize the URL and five-request loop bound
    set output_path [get_download_state $state_id output_path]
    set max_redirects 5
    set redirect_count 0
    set current_url $url

    while {$redirect_count < $max_redirects} {
        # --- P2. Open and initialize output and digest, then start a request with the body handler
        set fd [open $output_path w]
        fconfigure $fd -translation binary -buffering full
        set_download_state $state_id fd $fd

        if {$use_fast_sha256} {
            set_download_state $state_id sha_ctx [sha256::init]
        } else {
            set_download_state $state_id sha_ctx [::sha2::SHA256Init]
        }
        set_download_state $state_id bytes 0

        set handler_cmd [list ::ollama_registry::download_handler $state_id $progress_callback]

        set token [::http::geturl $current_url \
            -binary 1 \
            -blocksize 65536 \
            -handler $handler_cmd]

        # --- P3. Inspect the response and close output, then finalize on HTTP 200
        set status [::http::status $token]
        set ncode [::http::ncode $token]
        set meta [::http::meta $token]

        catch {close [get_download_state $state_id fd]}
        set_download_state $state_id fd ""

        if {$status eq "ok" && $ncode == 200} {
            set sha_ctx [get_download_state $state_id sha_ctx]
            if {$use_fast_sha256} {
                set hex_hash [sha256::final $sha_ctx]
            } else {
                set hash_bytes [::sha2::SHA256Final $sha_ctx]
                set hex_hash [binary encode hex $hash_bytes]
            }
            set file_size [get_download_state $state_id bytes]

            ::http::cleanup $token
            return [list $file_size $hex_hash]
        }

        # --- P4. Follow an eligible Location or report failure
        if {$status eq "ok" && ($ncode == 301 || $ncode == 302 || $ncode == 307 || $ncode == 308)} {
            ::http::cleanup $token

            set location ""
            dict for {key value} $meta {
                if {[string tolower $key] eq "location"} {
                    set location $value
                    break
                }
            }

            if {$location eq ""} {
                error "Redirect without Location header (code: $ncode)"
            }

            set current_url $location
            incr redirect_count
            continue
        }

        ::http::cleanup $token
        error "Download failed: $status (code: $ncode)"
    }

    error "Too many redirects (>$max_redirects)"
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

    # --- P2. Read until EOF using the configured byte count
    while {![eof $socket]} {
        set data [read $socket $chunk_blocksize]
        set bytes_read [string length $data]

        if {$bytes_read > 0} {
            # --- P3. Write positive reads, update digest and report progress
            set total_bytes_read [expr {$total_bytes_read + $bytes_read}]
            set last_data_time [clock milliseconds]

            set fd [get_download_state $state_id fd]
            puts -nonewline $fd $data

            set sha_ctx [get_download_state $state_id sha_ctx]
            set fast_sha [get_download_state $state_id fast_sha]
            if {$fast_sha} {
                sha256::update $sha_ctx $data
            } else {
                ::sha2::SHA256Update $sha_ctx $data
            }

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
            if {$idle_time > $chunk_timeout} {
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
#    Filesystem, channel or provider errors propagate. The Tcllib path closes and finalizes on
#        normal completion and has no exceptional cleanup guard.
#
# Side effects:
#    Reads the file through the native provider or a binary channel, using a Tcllib digest in the
#        latter case.
#
# Dependencies:
#    use_fast_sha256 and the selected SHA-256 provider.
#
# Preconditions:
#    Supply a readable file.
#
# Processing flow:
#    P1. Delegate to the native provider when selected.
#    P2. Open binary input and update the Tcllib digest in 65536-byte reads.
#    P3. Close input and encode the finalized digest as hex.
proc ollama_registry::sha256_file {filepath} {
    variable use_fast_sha256

    # --- P1. Delegate to the native provider when selected
    if {$use_fast_sha256} {
        return [sha256::file $filepath]
    }

    # --- P2. Open binary input and update the Tcllib digest in 65536-byte reads
    set fd [open $filepath r]
    fconfigure $fd -translation binary

    set ctx [::sha2::SHA256Init]

    while {![eof $fd]} {
        set chunk [read $fd 65536]
        ::sha2::SHA256Update $ctx $chunk
    }

    # --- P3. Close input and encode the finalized digest as hex
    close $fd

    set hash [::sha2::SHA256Final $ctx]
    return [binary encode hex $hash]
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
#    TCL_ERROR with an installation hint if neither package loads. Parser errors or a missing
#        ::json::json2dict command propagate.
#
# Side effects:
#    May load a Tcllib package into the interpreter.
#
# Dependencies:
#    Tcllib json. json::write is tried if json fails to load.
proc ollama_registry::parse_json {json_str} {
    if {[catch {package require json}]} {
        if {[catch {package require json::write}]} {
            return -code error \
                "JSON package not available. Install tcllib: sudo apt-get install tcllib"
        }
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
# ::ollama_registry::fetch_manifest
#
# Description:
#    Retrieve, decode and persist a registry manifest.
#
# Syntax:
#    ::ollama_registry::fetch_manifest model tag
#
# Arguments:
#    model - Bare name or owner/name without a tag.
#    tag - Explicit nonempty registry tag.
#
# Returns:
#    The decoded JSON value. Registry manifests are expected to decode to dictionaries.
#
# Errors:
#    Reference, HTTP, JSON and filesystem errors propagate. After opening the manifest a write
#        failure can leave incomplete content or an open channel.
#
# Side effects:
#    Emits status messages in verbose mode. Creates the repository directory and overwrites its tag
#        file with response text and a final newline after JSON decoding.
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
#    P3. Persist the manifest and report its location.
proc ollama_registry::fetch_manifest {model tag} {
    variable verbose
    variable models_dir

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

    # --- P3. Persist the manifest and report its location
    set manifest_dir [file join $models_dir manifests $repository]
    ensure_dir $manifest_dir

    set manifest_file "$manifest_dir/$tag"
    set fd [open $manifest_file w]
    puts $fd $manifest_json
    close $fd

    if {$verbose} {
        puts "✅ Manifest guardado: $manifest_file"
    }

    return $manifest
}


# ---------- Registry blobs ----------

##########
# ::ollama_registry::download_blob
#
# Description:
#    Resolve a verified cached blob or download and validate a missing blob.
#
# Syntax:
#    ::ollama_registry::download_blob model digest expected_size ?progress_callback?
#
# Arguments:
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
#        Caught errors are reported as new messages, without preserving their original options.
#        Other filesystem errors can propagate, including a deletion failure before the mismatch
#        message.
#
# Side effects:
#    Leaves existing bytes in place on a cache verification error. A new download writes the final
#        path directly and deletes it on a size or digest mismatch. Verbose mode selects the
#        built-in progress reporter over the supplied prefix.
#
# Dependencies:
#    repository_path, verify_blob, http_download_file and the optional progress callback.
#
# Preconditions:
#    Initialize the blobs directory and serialize access to the destination.
#
# Processing flow:
#    P1. Validate the repository, digest and byte count.
#    P2. Check size and hash before reusing a cached blob.
#    P3. Select the progress prefix and stream a missing blob.
#    P4. Compare byte count and digest, removing a new invalid file.
proc ollama_registry::download_blob {model digest expected_size {progress_callback {}}} {
    variable verbose
    variable models_dir

    # --- P1. Validate the repository, digest and byte count
    set repository [repository_path $model]
    if {![regexp {^sha256:[0-9a-f]{64}$} $digest] || ![string is entier -strict $expected_size] || $expected_size < 0} {
        error "Invalid blob digest or size"
    }
    set blob_filename [string map {: -} $digest]
    set blob_path "$models_dir/blobs/$blob_filename"

    # --- P2. Check size and hash before reusing a cached blob
    if {[file exists $blob_path]} {
        set actual_size [file size $blob_path]

        if {$actual_size != $expected_size} {
            return -code error \
                "Existing blob size mismatch (preserved): expected $expected_size, got $actual_size"
        }

        if {[catch {verify_blob $blob_path $digest} verifyError]} {
            return -code error \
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

    if {[catch {
        set result [http_download_file $api_path $blob_path $formatted_callback]
        lassign $result downloaded_bytes calculated_hash
    } error]} {
        if {$verbose} {
            puts ""
            puts "❌ Error descargando blob: $error"
        }
        return -code error $error
    }

    if {$verbose} {
        puts ""
        puts "🔍 Verificando SHA256..."
    }

    # --- P4. Compare byte count and digest, removing a new invalid file
    if {![regexp {^sha256:(.+)$} $digest -> expected_hash]} {
        file delete $blob_path
        return -code error "Formato de digest inválido: $digest"
    }

    if {$downloaded_bytes != $expected_size} {
        file delete $blob_path
        return -code error \
            "Downloaded blob size mismatch: expected $expected_size, got $downloaded_bytes"
    }

    if {$calculated_hash ne $expected_hash} {
        file delete $blob_path
        if {$verbose} {
            puts "❌ Checksum mismatch!"
            puts "   Esperado: $expected_hash"
            puts "   Obtenido: $calculated_hash"
        }
        return -code error "Checksum mismatch: esperado $expected_hash, obtenido $calculated_hash"
    }

    if {$verbose} {
        puts "✅ Blob descargado y verificado"
    }

    return $blob_path
}


# ---------- Model operations ----------

##########
# ::ollama_registry::download_model
#
# Description:
#    Populate the store with a manifest and its config and layer blobs.
#
# Syntax:
#    ::ollama_registry::download_model model_name ?arg ...?
#
# Arguments:
#    model_name - Bare name or owner/name, optionally followed by :tag (default latest).
#    args - Additional words accepted and ignored.
#
# Returns:
#    Two-element list of model and tag, without an added library prefix.
#
# Errors:
#    Manifest failures are wrapped in a new TCL_ERROR. Invalid references, initialization failures,
#        missing manifest keys and blob errors can propagate. Completed writes are not rolled back.
#
# Side effects:
#    Initializes storage before validating the reference. Stores the manifest before fetching its
#        blobs. Writes status output, including blank lines in quiet mode.
#
# Dependencies:
#    init_storage, reference helpers, fetch_manifest and download_blob.
#
# Preconditions:
#    Use a writable store and a registry with compatible manifests.
#
# Processing flow:
#    P1. Initialize the store and interpret the reference.
#    P2. Fetch and persist the manifest.
#    P3. Download or reuse the optional config blob.
#    P4. Download or reuse layers in manifest order.
#    P5. Report completion and return the resolved reference.
#
# Example:
#    ::ollama_registry::download_model owner/model:stable
proc ollama_registry::download_model {model_name args} {
    variable verbose
    variable models_dir

    # --- P1. Initialize the store and interpret the reference
    init_storage

    lassign [parse_reference $model_name] model tag
    set repository [repository_path $model]

    if {$verbose} {
        puts "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        puts "🚀 Descargando modelo: $model:$tag"
        puts "   Registry: registry.ollama.ai"
        puts "   Destino: $models_dir"
        puts "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        puts ""
    }

    # --- P2. Fetch and persist the manifest
    set start_time [clock milliseconds]

    if {[catch {
        set manifest [fetch_manifest $model $tag]
    } error]} {
        return -code error "Error obteniendo manifest: $error"
    }

    puts ""

    # --- P3. Download or reuse the optional config blob
    if {[dict exists $manifest config]} {
        set config [dict get $manifest config]
        set config_digest [dict get $config digest]
        set config_size [dict get $config size]

        if {$verbose} {
            puts "📄 Descargando configuración..."
        }

        download_blob $model $config_digest $config_size
        puts ""
    }

    # --- P4. Download or reuse layers in manifest order
    if {[dict exists $manifest layers]} {
        set layers [dict get $manifest layers]
        set total_layers [llength $layers]
        set current 1

        foreach layer $layers {
            set layer_digest [dict get $layer digest]
            set layer_size [dict get $layer size]
            set layer_type [dict get $layer mediaType]

            if {$verbose} {
                puts "📦 Layer $current/$total_layers - $layer_type"
            }

            download_blob $model $layer_digest $layer_size
            puts ""

            incr current
        }
    }

    # --- P5. Report completion and return the resolved reference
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
# Description:
#    Remove a local reference and any of its blobs unreferenced by the remaining listed manifests.
#
# Syntax:
#    ::ollama_registry::delete_model model_name
#
# Arguments:
#    model_name - Bare name or owner/name, optionally followed by :tag (default latest).
#
# Returns:
#    1 after completing the deletion pass.
#
# Errors:
#    TCL_ERROR for an invalid reference or missing manifest. I/O, JSON and missing dictionary keys
#        can propagate errors with their original options. An error during the scan or blob deletion
#        can occur after removing the target manifest.
#
# Side effects:
#    Deletes the manifest, attempts to remove its model directory if the glob is empty, then deletes
#        existing unreferenced blobs. Listing may initialize store metadata. Prints when verbose.
#
# Dependencies:
#    Tcl filesystem and channel commands, parse_reference, repository_path and parse_json. Uses
#        list_local_models for the reference scan.
#
# Preconditions:
#    Use a trusted, consistent store and serialize the whole deletion against other store
#        operations.
#
# Processing flow:
#    P1. Resolve and load the target manifest.
#    P2. Collect its config and layer digests.
#    P3. Delete the reference and prune its model directory if empty.
#    P4. Collect digests from the remaining listed manifests.
#    P5. Remove existing blobs no longer referenced and report completion.
proc ollama_registry::delete_model {model_name} {
    variable verbose
    variable models_dir

    # --- P1. Resolve and load the target manifest
    lassign [parse_reference $model_name] model tag
    set repository [repository_path $model]

    set manifest_file [file join $models_dir manifests $repository $tag]

    if {![file exists $manifest_file]} {
        return -code error "Modelo no encontrado: $model:$tag"
    }

    if {$verbose} {
        puts "🗑️  Eliminando modelo: $model:$tag"
    }

    set fd [open $manifest_file r]
    set manifest_json [read $fd]
    close $fd

    # --- P2. Collect its config and layer digests
    set manifest [parse_json $manifest_json]
    set blobs_to_check {}

    if {[dict exists $manifest config]} {
        lappend blobs_to_check [dict get $manifest config digest]
    }

    if {[dict exists $manifest layers]} {
        foreach layer [dict get $manifest layers] {
            lappend blobs_to_check [dict get $layer digest]
        }
    }

    # --- P3. Delete the reference and prune its model directory if empty
    file delete $manifest_file

    set model_dir [file join $models_dir manifests $repository]
    if {[llength [glob -nocomplain -directory $model_dir *]] == 0} {
        file delete $model_dir
    }

    # --- P4. Collect digests from the remaining listed manifests
    set other_models [list_local_models]
    set used_blobs {}

    foreach other_model $other_models {
        set parts [split $other_model ":"]
        set other_name [lindex $parts 0]
        set other_tag [lindex $parts 1]

        set other_repository [repository_path $other_name]
        set other_manifest_file [file join $models_dir manifests $other_repository $other_tag]

        if {[file exists $other_manifest_file]} {
            set fd [open $other_manifest_file r]
            set other_json [read $fd]
            close $fd

            set other_manifest [parse_json $other_json]

            if {[dict exists $other_manifest config]} {
                lappend used_blobs [dict get $other_manifest config digest]
            }

            if {[dict exists $other_manifest layers]} {
                foreach layer [dict get $other_manifest layers] {
                    lappend used_blobs [dict get $layer digest]
                }
            }
        }
    }

    # --- P5. Remove existing blobs no longer referenced and report completion
    set deleted_count 0
    foreach blob_digest $blobs_to_check {
        if {$blob_digest ni $used_blobs} {
            set blob_filename [string map {: -} $blob_digest]
            set blob_path "$models_dir/blobs/$blob_filename"

            if {[file exists $blob_path]} {
                file delete $blob_path
                incr deleted_count
            }
        }
    }

    if {$verbose} {
        puts "✅ Modelo eliminado ($deleted_count blobs eliminados)"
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
                set blob_filename [string map {: -} $digest]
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
