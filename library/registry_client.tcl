# ========================================================================
# registry_client.tcl
# Project: Tcl-Llama
# Module: Scoped registry transport and Bearer authentication
# License: MIT (repository LICENSE).
# Description: Bind requests and challenges to one explicitly selected registry repository.
# Public API: Internal to catalog pull and push.
# Dependencies: Tcl 8.6, rl_json and registry_wire.tcl.
# Configuration: See MODEL_CATALOG.md for CA and authentication settings.
# Lifecycle: An operation owns its wire interpreter, scope and token cache.
# Restrictions: Only trusted callbacks may provide credentials. Anonymous HTTP is loopback only.
# ========================================================================

##########
##########
## Namespace: ::tclllama::catalog::remote
## Description: Private shared policy and request orchestration.
## Public API: None.
## Internal groups: Authority parsing, HTTP boundary and authentication.
## State: Constants only. Callers own connection and credential state.
## Dependencies: Catalog JSON helpers and the isolated wire interpreter.
## Lifecycle: Loaded with the catalog. Client state lasts for a single pull or push.
## Restrictions: Do not expose raw network or provider failures.
namespace eval ::tclllama::catalog::remote {
    namespace export {}
    variable SCRIPT_DIR [file dirname [file normalize [info script]]]
}

##########
# ::tclllama::catalog::remote::splitUrl
#
# Description: Validate a registry URL and split its checked fields.
# Syntax: ::tclllama::catalog::remote::splitUrl url
# Arguments: url - Absolute registry URL without credentials, fragments or escape sequences.
# Returns: Dictionary with scheme, authority, origin and path.
# Errors: TCLLLAMA REGISTRY URL for a URL outside the supported profile.
# Side effects: None.
proc ::tclllama::catalog::remote::splitUrl {url} {
    set scheme {}
    if {![regexp {^(https?)://([A-Za-z0-9][A-Za-z0-9.-]*)(:([1-9][0-9]{0,4}))?(/[A-Za-z0-9._~/:+-]*)?$} \
        $url -> scheme host suffix port path] ||
        [string length $host] > 253 || [regexp {(^|\.)-|-(\.|$)|\.\.|\.$} $host] ||
        ($port ne {} && $port > 65535) ||
        ($scheme eq {http} && $host ne {127.0.0.1}) ||
        [regexp {(^|/)\.{1,2}(/|$)|//} $path]} {
        throw {TCLLLAMA REGISTRY URL} "unsupported registry URL"
    }
    set authority "[string tolower $host]$suffix"
    return [dict create scheme $scheme authority $authority origin "${scheme}://$authority" path $path]
}

##########
# ::tclllama::catalog::remote::settings
#
# Description: Validate the transport and optional exact Bearer authorization before any network I/O.
# Syntax: ::tclllama::catalog::remote::settings base repository operation options
# Arguments: base - Registry base URL. repository, operation - Required resource and action.
#    options - Catalog options with -cafile, -auth and -timeout.
# Returns: Operation-owned client settings.
# Errors: TCLLLAMA REGISTRY URL, AUTH POLICY or TLS CONFIG.
# Side effects: Checks CA file accessibility.
proc ::tclllama::catalog::remote::settings {base repository operation options} {
    set target [splitUrl $base]
    set scheme [dict get $target scheme]
    set authority [dict get $target authority]
    set caFile [dict get $options -cafile]
    set auth [dict get $options -auth]
    if {$scheme eq {http} && ($auth ne {} || $caFile ne {})} {
        throw {TCLLLAMA REGISTRY AUTH POLICY} "loopback HTTP permits anonymous requests only"
    }
    if {$scheme eq {https} && $operation eq {push} && $auth eq {}} {
        throw {TCLLLAMA REGISTRY AUTH POLICY} "HTTPS push requires explicit repository authorization"
    }
    if {$scheme eq {https}} {
        set caFile [::tclllamaRegistryTls::trustBundle $caFile]
    }

    if {$auth ne {}} {
        if {[catch {
            if {[llength $auth] != 12 ||
                [lsort [dict keys $auth]] ne {operation provider realm registry repository service} ||
                [dict get $auth registry] ne $authority ||
                [dict get $auth repository] ne $repository ||
                [dict get $auth operation] ne $operation ||
                ![regexp {^[A-Za-z0-9._:-]{1,255}$} [dict get $auth service]] ||
                [llength [dict get $auth provider]] == 0} {
                error policy
            }
            set realm [splitUrl [dict get $auth realm]]
            if {[dict get $realm scheme] ne {https} || [dict get $realm path] eq {}} {
                error policy
            }
        }]} {
            throw {TCLLLAMA REGISTRY AUTH POLICY} "authorization does not match the registry operation"
        }
    }
    set checkpointCmd {}
    if {[dict exists $options -checkpoint]} {
        set checkpointCmd [dict get $options -checkpoint]
    }
    return [dict merge $target [dict create repository $repository operation $operation \
        auth $auth caFile $caFile timeout [dict get $options -timeout] token {} expiresAt 0 \
        authRetries 0 checkpointCmd $checkpointCmd]]
}

##########
# ::tclllama::catalog::remote::openClient
#
# Description: Set up private HTTP configuration for an operation.
# Syntax: ::tclllama::catalog::remote::openClient clientName ?peer?
# Arguments: clientName - Caller variable containing checked settings. peer - Optional storage dial binding.
# Returns: Empty string.
# Errors: TCLLLAMA REGISTRY TRANSPORT CONFIG or TLS CONFIG.
# Side effects: Creates an interpreter owned by the caller.
proc ::tclllama::catalog::remote::openClient {clientName {peer {}}} {
    upvar 1 $clientName client
    variable SCRIPT_DIR
    set wire [interp create]
    if {[catch {
        interp eval $wire [list set auto_path $::auto_path]
        interp eval $wire [list source [file join $SCRIPT_DIR registry_wire.tcl]]
        if {[dict exists $client readLimits]} {
            interp eval $wire [list set ::registryWire::readLimits [dict get $client readLimits]]
        }
    }]} {
        interp delete $wire
        throw {TCLLLAMA REGISTRY TRANSPORT CONFIG} "cannot initialize the registry HTTP transport"
    }
    if {[dict get $client scheme] eq {https} && [catch {
        interp eval $wire [list ::registryWire::https [dict get $client caFile] $peer]
    }]} {
        interp delete $wire
        throw {TCLLLAMA REGISTRY TLS CONFIG} "cannot initialize the registry HTTPS transport"
    }
    dict set client wire $wire
    return {}
}

##########
# ::tclllama::catalog::remote::closeClient
#
# Description: Retire the scoped transport and drop the operation's authorization state.
# Syntax: ::tclllama::catalog::remote::closeClient clientName
# Arguments: clientName - Caller variable containing the client, with or without an open wire.
# Returns: Empty string.
# Errors: Interpreter deletion errors propagate after the client variable is unset.
# Side effects: Deletes the owned HTTP interpreter and unsets the caller's client variable.
proc ::tclllama::catalog::remote::closeClient {clientName} {
    upvar 1 $clientName client
    try {
        if {[dict exists $client wire]} {
            interp delete [dict get $client wire]
        }
    } finally {
        unset client
    }
    return {}
}

##########
# ::tclllama::catalog::remote::header
#
# Description: Select a single security or integrity-relevant response header.
# Syntax: ::tclllama::catalog::remote::header response name
# Arguments: response - Wire reply dictionary. name - Case-insensitive header name.
# Returns: Header value or empty.
# Errors: TCLLLAMA REGISTRY FRAMING if duplicated.
# Side effects: None.
proc ::tclllama::catalog::remote::header {response name} {
    set matches {}
    foreach {key value} [dict get $response headers] {
        if {[string equal -nocase $key $name]} {
            lappend matches $value
        }
    }
    if {[llength $matches] > 1} {
        throw {TCLLLAMA REGISTRY FRAMING} "duplicate registry response header"
    }
    return [lindex $matches 0]
}

##########
# ::tclllama::catalog::remote::wireRequest
#
# Description: Run a single request and contain exceptions that might carry credentials.
# Syntax: ::tclllama::catalog::remote::wireRequest wire timeout method url request headers
# Arguments: wire, timeout - Operation HTTP interpreter and deadline. method, url - Request target.
#    request - Body, sink, progress, checkpoint and byte-limit settings.
#    headers - Internal header pairs.
# Returns: Pair of a fixed status symbol and optional response.
# Errors: Internal exceptions are converted to TRANSPORT.
# Side effects: Shares the upload channel when supplied and sets temporary callback aliases.
proc ::tclllama::catalog::remote::wireRequest {wire timeout method url request headers} {
    set channel [dict get $request channel]
    set sinkCmd [dict get $request sink]
    set progressCmd [dict get $request progress]
    set checkpointCmd {}
    if {[dict exists $request checkpointCmd]} {
        set checkpointCmd [dict get $request checkpointCmd]
    }
    if {$checkpointCmd ne {} && [catch {{*}$checkpointCmd}]} {
        return {{PULL CANCELLED}}
    }
    if {[catch {
        if {$channel ne {}} {
            interp share {} $channel $wire
            interp alias $wire ::registryProgress {} {*}$progressCmd
        }
        if {$sinkCmd ne {}} {
            interp alias $wire ::registrySink {} {*}$sinkCmd
        }
        if {$checkpointCmd ne {}} {
            interp alias $wire ::registryCheckpoint {} {*}$checkpointCmd
        }
        try {
            interp eval $wire [list ::registryWire::request $method $url $headers $channel \
                [dict get $request payload] $timeout [dict get $request limit] [expr {$sinkCmd ne {}}]]
        } finally {
            if {$checkpointCmd ne {}} {
                interp alias $wire ::registryCheckpoint {}
            }
            if {$channel ne {}} {
                catch {interp eval $wire [list close $channel]}
                interp alias $wire ::registryProgress {}
            }
            if {$sinkCmd ne {}} {
                interp alias $wire ::registrySink {}
            }
        }
    } result]} {
        return {TRANSPORT}
    }
    return $result
}

##########
# ::tclllama::catalog::remote::challenge
#
# Description: Match a single Bearer challenge to the caller's exact authorization.
# Syntax: ::tclllama::catalog::remote::challenge client response
# Arguments: client - Client dictionary. response - Unauthorized wire response.
# Returns: Safe provider context with registry, repository, operation, realm, service and scope.
# Errors: TCLLLAMA REGISTRY AUTH CHALLENGE or DENIED.
# Side effects: None.
proc ::tclllama::catalog::remote::challenge {client response} {
    set auth [dict get $client auth]
    if {$auth eq {}} {
        throw {TCLLLAMA REGISTRY AUTH DENIED} "registry authentication is required"
    }
    if {[catch {
        set value [header $response WWW-Authenticate]
        if {[string length $value] > 2048 || ![regexp -nocase {^Bearer +(.+)$} $value -> params]} {
            error challenge
        }
        set fields {}
        while {$params ne {}} {
            if {![regexp {^ *(realm|service|scope)="([^"\\[:cntrl:]]+)" *(, *(.+))?$} \
                $params -> key field separator tail] || [dict exists $fields $key]} {
                error challenge
            }
            dict set fields $key $field
            set params $tail
        }
        set repository [dict get $client repository]
        set operation [dict get $client operation]
        set permitted [expr {$operation eq {push} ? {{pull,push} {push,pull}} : {{pull}}}]
        if {[dict get $fields realm] ne [dict get $auth realm] ||
            [dict get $fields service] ne [dict get $auth service] ||
            ![regexp {^repository:([^:]+):([a-z,]+)$} [dict get $fields scope] -> repo actions] ||
            $repo ne $repository || $actions ni $permitted} {
            error challenge
        }
        dict merge [dict remove $auth provider] $fields
    } context]} {
        throw {TCLLLAMA REGISTRY AUTH CHALLENGE} "registry Bearer challenge is outside the authorized scope"
    }
    return $context
}

##########
# ::tclllama::catalog::remote::exchange
#
# Description: Exchange fictitious or caller-owned Basic credentials at the pinned HTTPS issuer.
# Syntax: ::tclllama::catalog::remote::exchange client context credentials started
# Arguments: client - Wire settings. context - Validated challenge. credentials - Provider result.
#    started - Token request epoch in seconds.
# Returns: Pair containing token and expiration, or an empty list on rejection.
# Errors: Raw provider, token response and transport failures are absorbed.
# Side effects: Sends credentials only to the pinned, verified issuer. Rejects all redirects.
proc ::tclllama::catalog::remote::exchange {client context credentials started} {
    if {[catch {
        set username [dict get $credentials username]
        set password [dict get $credentials password]
        if {[string length $username] == 0 || [string length $username] > 1024 ||
            [string length $password] > 4096 || [regexp {[:[:cntrl:]]} $username] ||
            [regexp {[[:cntrl:]]} $password]} {
            error credentials
        }
        set encoded [binary encode base64 [encoding convertto utf-8 "$username:$password"]]
        set wire [dict get $client wire]
        set query [interp eval $wire [list ::http::formatQuery \
            service [dict get $context service] scope [dict get $context scope]]]
        set url "[dict get $context realm]?$query"
        lassign [wireRequest $wire [dict get $client timeout] GET $url \
            [dict create channel {} payload {} progress {} sink {} limit 65536 \
                checkpointCmd [dict get $client checkpointCmd]] \
            [list Authorization "Basic $encoded" Accept application/json]] status response
        if {$status ne {OK} || [dict get $response status] ne {200}} {
            error issuer
        }
        set json [::tclllama::catalog::utf8 [dict get $response body]]
        ::tclllama::catalog::rejectDuplicateKeys $json
        if {[::rl_json::json type $json] ne {object}} {
            error token
        }
        set token {}
        foreach key {token access_token} {
            if {[::rl_json::json exists $json $key]} {
                set candidate [::rl_json::json get [::tclllama::catalog::jsonField $json $key string]]
                if {$token ne {} && $token ne $candidate} {
                    error token
                }
                set token $candidate
            }
        }
        set lifetime 60
        if {[::rl_json::json exists $json expires_in]} {
            set lifetime [::tclllama::catalog::jsonField $json expires_in number]
        }
        if {![regexp {^[1-9][0-9]{0,8}$} $lifetime]} {
            error expiration
        }
        set issued $started
        if {[::rl_json::json exists $json issued_at]} {
            set timestamp [::rl_json::json get \
                [::tclllama::catalog::jsonField $json issued_at string]]
            set format {%Y-%m-%dT%H:%M:%SZ}
            set issued [clock scan $timestamp -gmt 1 -format $format]
            if {[clock format $issued -gmt 1 -format $format] ne $timestamp} {
                error expiration
            }
        }
        list $token [expr {min($issued, $started) + $lifetime}]
    } result]} {
        return {}
    }
    return $result
}

##########
# ::tclllama::catalog::remote::renew
#
# Description: Resolve a validated challenge and install a short-lived operation-local token.
# Syntax: ::tclllama::catalog::remote::renew clientName context
# Arguments: clientName - Caller-owned client variable. context - Validated challenge.
# Returns: Empty string.
# Errors: TCLLLAMA REGISTRY AUTH PROVIDER or DENIED with redacted detail.
# Side effects: Invokes the caller's synchronous provider and may contact the pinned issuer.
proc ::tclllama::catalog::remote::renew {clientName context} {
    upvar 1 $clientName client
    set providerCmd [dict get $client auth provider]
    set started [clock seconds]
    if {[catch {
        set supplied [{*}$providerCmd $context]
        set keys [lsort [dict keys $supplied]]
        if {[llength $supplied] != 4 || $keys ni {{expiresAt token} {password username}}} {
            error provider
        }
    }]} {
        throw {TCLLLAMA REGISTRY AUTH PROVIDER} "registry authorization provider failed"
    }

    if {$keys eq {password username}} {
        lassign [exchange $client $context $supplied $started] token expiresAt
    } else {
        set token [dict get $supplied token]
        set expiresAt [dict get $supplied expiresAt]
    }
    if {![regexp {^[A-Za-z0-9._~+/-]+=*$} $token] || [string length $token] > 8192 ||
        ![regexp {^[1-9][0-9]{0,11}$} $expiresAt] || $expiresAt <= [clock seconds]} {
        throw {TCLLLAMA REGISTRY AUTH DENIED} "registry token is missing, invalid or expired"
    }
    dict set client token $token
    dict set client expiresAt $expiresAt
    return {}
}

##########
# ::tclllama::catalog::remote::request
#
# Description: Send one scoped registry request with at most one Bearer challenge retry.
# Syntax: ::tclllama::catalog::remote::request clientName method suffix ?settings?
# Arguments: clientName - Caller-owned client variable. method - HTTP method.
#    suffix - Validated path and any internally constructed digest query. settings - Request overrides.
# Returns: A wire response dictionary.
# Errors: Fixed TCLLLAMA REGISTRY transport, framing, TLS, auth or callback codes.
# Side effects: May renew the token and replay a definitively rejected request.
proc ::tclllama::catalog::remote::request {clientName method suffix {settings {}}} {
    upvar 1 $clientName client
    set request [dict merge {channel {} payload {} progress {} sink {} limit 65536 headers {}} $settings]
    dict set request checkpointCmd [dict get $client checkpointCmd]
    if {[dict get $client auth] ne {} &&
        ![string match "/v2/[dict get $client repository]/*" $suffix]} {
        throw {TCLLLAMA REGISTRY LOCATION} "request is outside the authorized repository"
    }
    set url "[dict get $client origin]$suffix"
    for {set attempt 0} {$attempt < 2} {incr attempt} {
        set headers [dict get $request headers]
        if {[dict get $client expiresAt] > [clock seconds]} {
            lappend headers Authorization "Bearer [dict get $client token]"
        }
        lassign [wireRequest [dict get $client wire] [dict get $client timeout] \
            $method $url $request $headers] status response
        if {$status ne {OK}} {
            throw [list TCLLLAMA REGISTRY {*}$status] "registry request did not complete"
        }
        switch -exact -- [dict get $response status] {
            401 {
                dict set client token {}
                dict set client expiresAt 0
                if {$attempt == 0} {
                    renew client [challenge $client $response]
                    dict incr client authRetries
                    continue
                }
                throw {TCLLLAMA REGISTRY AUTH DENIED} "registry rejected the scoped token"
            }
            403 {
                throw {TCLLLAMA REGISTRY AUTH DENIED} "registry denied the requested operation"
            }
        }
        return $response
    }
}

##########
# ::tclllama::catalog::remote::sameOriginPath
#
# Description: Resolve an absolute-path or absolute-URL Location within the bound origin.
# Syntax: ::tclllama::catalog::remote::sameOriginPath origin location
# Arguments: origin - Approved scheme and authority. location - Server response header.
# Returns: Checked absolute path without query or fragment.
# Errors: TCLLLAMA REGISTRY LOCATION.
# Side effects: None.
proc ::tclllama::catalog::remote::sameOriginPath {origin location} {
    if {[string match {/*} $location]} {
        set location "$origin$location"
    }
    if {[catch {splitUrl $location} target] ||
        [dict get $target origin] ne $origin || [dict get $target path] eq {}} {
        throw {TCLLLAMA REGISTRY LOCATION} "registry Location is outside the supported origin or path"
    }
    return [dict get $target path]
}

##########
# ::tclllama::catalog::remote::transferOptions
#
# Description: Validate catalog transfer settings and merge operation-specific defaults.
# Syntax: ::tclllama::catalog::remote::transferOptions options defaults category
# Arguments: options, defaults - Dictionaries. category - PULL or PUSH error prefix.
# Returns: Validated merged settings.
# Errors: TCLLLAMA category OPTIONS.
# Side effects: None.
proc ::tclllama::catalog::remote::transferOptions {options defaults category} {
    set code [list TCLLLAMA $category OPTIONS]
    if {[catch {dict size $options} size] || [llength $options] != 2 * $size} {
        throw $code "transfer options must be a dictionary with unique keys"
    }
    foreach key [dict keys $options] {
        if {![dict exists $defaults $key]} {
            throw $code "unknown transfer option"
        }
    }
    set result [dict merge $defaults $options]
    if {[dict get $result -scheme] ni {http https} ||
        ![string is boolean -strict [dict get $result -replace]] ||
        [catch {llength [dict get $result -progress]}]} {
        throw $code "invalid scheme, replacement flag or callback prefix"
    }
    foreach {key min max} {-retries 0 8 -retryDelay 0 60000 -timeout 1 2147483647} {
        set value [dict get $result $key]
        if {![regexp {^(0|[1-9][0-9]{0,9})$} $value] || $value < $min || $value > $max} {
            throw $code "invalid transfer timeout or retry setting"
        }
    }
    return $result
}

##########
# ::tclllama::catalog::remote::transient
#
# Description: Classify response statuses eligible for a restart.
# Syntax: ::tclllama::catalog::remote::transient status
# Arguments: status - Numeric HTTP status.
# Returns: Boolean.
# Errors: None for valid input.
# Side effects: None.
proc ::tclllama::catalog::remote::transient {status} {
    return [expr {$status in {408 429} || ($status >= 500 && $status <= 599)}]
}

# ---------- Bounded registry and storage GETs ----------

##########
# ::tclllama::catalog::remote::pullWireChunk
#
# Description: Write and hash one successful response block and forward bounded progress.
# Syntax: ::tclllama::catalog::remote::pullWireChunk channel provider context callbackCmd limit data bytes
# Arguments: channel - Owned stage. provider, context - Incremental digest selection and handle.
#    callbackCmd - Pull progress prefix. limit - Expected ceiling.
#    data, bytes - Binary chunk and cumulative count.
# Returns: Empty string.
# Errors: Storage or sanitized pull callback failure.
# Side effects: Writes stage bytes and invokes progress.
proc ::tclllama::catalog::remote::pullWireChunk {channel provider context callbackCmd limit data bytes} {
    puts -nonewline $channel $data
    ::tclllamaRegistryHash::streamUpdate $provider $context $data
    if {$callbackCmd ne {} && [string length $data] > 0} {
        {*}$callbackCmd {} {} $limit $bytes
    }
    return {}
}

##########
# ::tclllama::catalog::remote::storagePeers
#
# Description: Compile explicit HTTPS origin bindings without consulting DNS.
# Syntax: ::tclllama::catalog::remote::storagePeers peers registry
# Arguments: peers - Origin to canonical IPv4 dictionary. registry - Selected origin.
# Returns: Exact origin to {TLS host port dial-address} dictionary.
# Errors: Invalid policy, reported as TCLLLAMA PULL OPTIONS by pullModel.
# Side effects: None.
# Restrictions: Loopback is confined to explicit local TLS fixtures on both ends.
proc ::tclllama::catalog::remote::storagePeers {peers registry} {
    set bindings {}
    if {[dict size $peers] > 8 || [llength $peers] != 2 * [dict size $peers]} {
        error policy
    }
    dict for {origin address} $peers {
        set target [splitUrl $origin]
        if {![string match {https://*} $registry] || [dict get $target scheme] ne {https} ||
            [dict get $target origin] ne $origin || $origin eq $registry} {
            error policy
        }
        lassign [split [dict get $target authority] :] host port
        if {$port eq {}} {
            set port 443
        }
        if {$host in {localhost 127.0.0.1}} {
            if {![regexp {^https://(localhost|127\.0\.0\.1):[0-9]+$} $registry] ||
                $address ne {127.0.0.1} || $port < 1024} {
                error policy
            }
        } else {
            if {![regexp {^[a-z0-9.-]+\.[a-z]{2,63}$} $host] ||
                [regexp {(^|\.)[a-z0-9-]{64}} $host] ||
                ![regexp {^(0|[1-9][0-9]{0,2})(\.(0|[1-9][0-9]{0,2})){3}$} $address]} {
                error policy
            }
            lassign [split $address .] a b c d
            if {$a >= 224 || $b > 255 || $c > 255 || $d > 255 ||
                $a in {0 10 127} || ($a == 100 && $b >= 64 && $b <= 127) ||
                ($a == 169 && $b == 254) || ($a == 172 && $b >= 16 && $b <= 31) ||
                ($a == 192 && ($b == 168 || ($b == 0 && $c in {0 2}) || ($b == 88 && $c == 99))) ||
                ($a == 198 && ($b in {18 19} || ($b == 51 && $c == 100))) ||
                ($a == 203 && $b == 0 && $c == 113)} {
                error policy
            }
        }
        dict set bindings $origin [list $host $port $address]
    }
    return $bindings
}

##########
# ::tclllama::catalog::remote::storageHop
#
# Description: Validate an external blob target without decoding its signed request target.
# Syntax: ::tclllama::catalog::remote::storageHop current location bindings
# Arguments: current - Last origin. location - Single Location. bindings - Checked peers.
# Returns: Origin and verbatim path with optional query.
# Errors: Invalid target, mapped to a generic redirect error at the caller.
# Side effects: None.
proc ::tclllama::catalog::remote::storageHop {current location bindings} {
    if {[string index $location 0] eq {/}} {
        set location "$current$location"
    }
    if {[string length $location] > 8192 ||
        ![regexp {^(https://[a-z0-9.:-]+)(/[-A-Za-z0-9._~!$&'()*+,;=:@/%?]*)$} $location -> origin suffix] ||
        ![dict exists $bindings $origin] || [regexp {%(?![a-fA-F0-9]{2})} $suffix]} {
        error redirect
    }
    set path [lindex [split $suffix ?] 0]
    if {[regexp -nocase {(^|/)(\.|%2e){1,2}(/|$)|//|%2f|%5c|%0[ad]} $path]} {
        error redirect
    }
    return [list $origin $suffix]
}

##########
# ::tclllama::catalog::remote::storageGet
#
# Description: Issue one anonymous GET in a fresh pinned wire interpreter.
# Syntax: ::tclllama::catalog::remote::storageGet client origin suffix peer limit sink
# Arguments: client - Registry state. origin, suffix - Checked storage URL parts.
#    peer - TLS identity and fixed endpoint. limit - Descriptor size. sink - Existing stage sink.
# Returns: Wire response dictionary. No registry or issuer headers cross this boundary.
# Errors: Sanitized registry transport, TLS, cancellation or framing errors.
# Side effects: Creates and retires an isolated TLS client, writes through the stage sink.
proc ::tclllama::catalog::remote::storageGet {client origin suffix peer limit sink} {
    set isolated [dict filter $client key scheme caFile readLimits]
    dict set isolated scheme https
    set request [dict create channel {} payload {} progress {} sink $sink limit $limit \
        checkpointCmd [dict get $client checkpointCmd]]
    openClient isolated $peer
    try {
        lassign [wireRequest [dict get $isolated wire] [dict get $client timeout] \
            GET "$origin$suffix" $request {}] status response
        if {$status ne {OK}} {
            throw [list TCLLLAMA REGISTRY {*}$status] "storage request did not complete"
        }
        return $response
    } finally {
        closeClient isolated
    }
}

##########
# ::tclllama::catalog::remote::pullWireAttempt
#
# Description: Stream a bounded response with same-origin redirects and optional isolated storage GETs.
# Syntax: ::tclllama::catalog::remote::pullWireAttempt clientName url path policy provider callbackCmd
# Arguments: clientName - Client variable. url - Scoped URL. path - Owned stage.
#    policy - Framing and redirect limits. provider - SHA selector; callbackCmd - Progress prefix.
# Returns: Byte count and hexadecimal digest.
# Errors: Pull or shared registry errors.
# Side effects: Owns a stage channel and follows redirects within the selected limit.
proc ::tclllama::catalog::remote::pullWireAttempt {clientName url path policy provider callbackCmd} {
    upvar 1 $clientName client
    set origin [dict get $client origin]
    set current $origin
    set visited {}
    set authenticated [expr {[dict get $client auth] ne {}}]
    set suffix [dict get [splitUrl $url] path]
    set limit [dict get $policy limit]
    for {set redirect 0} {$redirect <= [dict get $policy redirects]} {incr redirect} {
        if {[dict exists $visited "$current$suffix"]} {
            throw {TCLLLAMA PULL REDIRECT} "registry redirect cycle"
        }
        dict set visited "$current$suffix" 1
        set channel [open $path {WRONLY CREAT TRUNC} 0600]
        set context {}
        try {
            fconfigure $channel -translation binary
            set context [::tclllamaRegistryHash::streamInit $provider]
            set sinkCmd [list ::tclllama::catalog::remote::pullWireChunk \
                $channel $provider $context $callbackCmd $limit]
            if {$current eq $origin} {
                set response [request client GET $suffix [dict create limit $limit \
                    headers [dict get $policy headers] sink $sinkCmd]]
            } else {
                # A Tcl error stack can contain expanded arguments, including the signed query.
                if {[catch {
                    storageGet $client $current $suffix [dict get $policy peers $current] $limit $sinkCmd
                } response details]} {
                    throw [dict get $details -errorcode] "storage transfer failed"
                }
            }
            set digest [::tclllamaRegistryHash::streamFinal $provider $context]
            set context {}
        } trap {TCLLLAMA REGISTRY TRANSPORT} {} {
            throw {TCLLLAMA PULL TRANSPORT} "registry response did not complete"
        } trap {TCLLLAMA REGISTRY LENGTH} {} {
            throw {TCLLLAMA PULL LENGTH} "registry response exceeded the byte limit"
        } trap {TCLLLAMA REGISTRY FRAMING} {} {
            throw {TCLLLAMA PULL FRAMING} "registry response framing is unsupported"
        } trap {TCLLLAMA REGISTRY PULL} {message details} {
            throw [linsert [lrange [dict get $details -errorcode] 2 end] 0 TCLLLAMA] \
                "pull streaming stopped"
        } finally {
            if {$context ne {}} {
                catch {::tclllamaRegistryHash::streamFinal $provider $context}
            }
            close $channel
        }
        set status [dict get $response status]
        if {$status eq {200}} {
            set count [dict get $response bytes]
            if {[dict get $policy exact] && $count != $limit} {
                throw {TCLLLAMA PULL LENGTH} "registry response size differs from the descriptor"
            }
            return [list $count $digest]
        }
        if {$status ni {301 302 303 307 308}} {
            throw [list TCLLLAMA PULL HTTP $status] "unexpected registry HTTP response"
        }
        if {$redirect == [dict get $policy redirects] ||
            [catch {header $response Location} location]} {
            throw {TCLLLAMA PULL REDIRECT} "invalid or excessive redirect"
        }
        if {$current eq $origin && ![catch {sameOriginPath $origin $location} suffix]} {
            if {$authenticated && ![string match "/v2/[dict get $client repository]/*" $suffix]} {
                throw {TCLLLAMA PULL REDIRECT} "redirect outside the authorized repository"
            }
        } elseif {![dict get $policy exact] || [catch {
            lassign [storageHop $current $location [dict get $policy peers]] current suffix
        }]} {
            throw {TCLLLAMA PULL REDIRECT} "registry redirect is outside the supported origin or path"
        }
    }
    throw {TCLLLAMA PULL REDIRECT} "registry redirect limit reached"
}
