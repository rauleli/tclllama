# Changelog

This file records verified changes to the implementation. It does not imply
that the consolidated public release has been published.

## [Unreleased] — target public version 1.0.0

### Changed

- Normalize the active Tcl development package version to `0.1.0` across TEA,
  the generated package index, shared-library naming, `package provide`,
  scripts, tests and current installation examples. The historical `7.5`
  label remains documented as provenance; `llama::engine_info` continues to
  report the independent llama.cpp engine version. Public `1.0.0` remains
  reserved for the joint tclllama and `tclllama-server` release.
- Callers whose package constraint requires historical version `7.5` must
  change it to the development version `0.1.0`; Tcl correctly treats `0.1.0`
  as older than `7.5`. Historical binary artifacts continue to report their
  original version and are not rewritten.

### Added

- Reuse loopback HTTP/1.1 connections with bounded lookahead and ordered
  responses. Give each request its own response authority and credit.
  Set `maxRequests 1` for the single-request compatibility profile.
  See [HTTP_TRANSPORT.md](HTTP_TRANSPORT.md).

- Accept bounded chunked HTTP/1.1 request bodies on the loopback transport.
  Validate extensions and trailers before handing the complete binary body
  to the existing callback. See [HTTP_TRANSPORT.md](HTTP_TRANSPORT.md).

- Add the opt-in Tcl application package for exact loopback routing, typed
  body validation, fixed responses and credit-driven NDJSON delivery.
  See [APPLICATION.md](APPLICATION.md).

- Add the standalone Tcl 8.6 package `tclllama::json` for bounded,
  type-preserving UTF-8 JSON decoding and encoding. See [JSON_CODEC.md](JSON_CODEC.md).

- Add the optional Tcl 8.6 loopback HTTP/1.1 transport with bounded binary
  requests, fixed and chunked responses, and event-driven output credit.

- Provide an opt-in CPU resident model profile for Thread owners, with
  verified artifact identity, explicit unloading and job-scoped contexts.

- Add opt-in preselection token logprobs to ordinary generation and legacy
  chat, with byte pieces, bounded alternatives, and a per-sample callback.
- Native single-text embeddings through `llama::embedding_context_create` and
  `llama::embed`, using llama.cpp encoder/decoder evaluation and sequence
  pooling, with optional L2 normalization. Generation contexts retain their
  existing pooling and attention restrictions.
- Native multi-text embedding batches through `llama::embed_batch`, mapping
  inputs to independent native sequence IDs in one `llama_encode` or
  `llama_decode` call. `llama::embed` and `llama::embed_batch` can return
  opt-in little-endian Float32 Tcl ByteArrays while retaining numeric lists as
  their default. Capacity checks reject unsupported batches before evaluation.
- Native engine introspection through `llama::engine_info`, built-in chat
  template enumeration through `llama::chat_templates`, and default/named
  model template lookup through `llama::model_template`; existing package
  version reporting and `llama::chat` behavior are unchanged.
- Additional context output/RoPE/YaRN/cache options, requested/effective context
  dictionaries and native model characteristics; unsafe custom YaRN scales
  are rejected to protect shared-model metadata.
- Native sequence-memory rm/cp/keep and restricted add/div operations, with
  protected context replacement, fresh affected sampling and pending-update
  serialization guards on traditional and multi-sequence handles.
- Explicit native device selection, tensor split arrays and typed GGUF load
  overrides with buffers retained by the shared model owner. Omitted
  n_gpu_layers now preserves the native -1 default; use explicit 0 for CPU.
- Native LoRA handles, context-local adapter sets and numeric control vectors,
  with model references and configuration reapplied to replacement contexts.
- Scalar GGUF metadata enumeration, runtime thread controls/synchronization and
  additional native model/context creation flags.
- Read-only typed GGUF file inspection through `llama::gguf_open`, `llama::gguf`
  and `llama::gguf_close`, including bounded scalar and array reads without
  loading inference weights.
- Handle-based model and context operations, argument validation and
  deterministic cleanup paths.
- Context continuation and reset behavior, callback streaming, UTF-8 buffering,
  stop-ID handling and telemetry.
- Initialization options for context batch/thread settings and selected model
  loading parameters.
- Extended model metadata through `llama::info`.
- One temporary in-memory inference snapshot per handle, including context,
  sampler and persistent sampling configuration.
- GBNF-constrained generation and a restricted JSON Schema conversion path using
  llama.cpp's native converter.
- Persistent token-ID logit bias, including explicit token suppression.
- Native Typical, DRY and XTC sampling options with validation of incompatible
  Mirostat combinations.
- Native dynamic temperature, Top-n-sigma and Adaptive-P sampling options.
  Defaults preserve the existing chain. Clone-dependent Adaptive-P operations
  are rejected because the pinned engine clone does not copy its advanced RNG.
- Synchronous multi-sequence prefill through one native `llama_decode` call,
  retaining the final logits independently for each sequence in sampling mode.
- Shared-round generation through `llama::batch_step`: independent sequence
  samplers select one token each, and ordinary tokens are submitted together
  in one native decode call.
- Whole-handle in-memory snapshots for supported multi-sequence decoder
  contexts, including sequence registrations, positions, cloned samplers,
  persistent sampling options, saved logits and terminal flags.
- Whole-prefix sequence forks after independent sampling has begun, cloning
  the sampler state, cached logits and persistent options for the new branch.
- Synchronous text generation for independent sequences through
  `llama::sequence ... generate_text`, with callbacks, UTF-8 reconstruction,
  token stop IDs and the established constrained-text marker policy.
- Explicit `llama::model_load`/`llama::model_free` and
  `llama::context_create`/`llama::context_free` commands, allowing multiple
  independent native contexts to retain one loaded `llama_model`. The legacy
  `llama::init`/`llama::free` path remains available.
- Bindings for llama.cpp's native context and sequence state APIs, including
  binary Tcl byte arrays and native session/sequence files. Compatible
  single-sequence context restores and full per-sequence restores now
  synchronize positions and permit continuation after new input is decoded,
  using fresh samplers rather than claiming exact sampler-state restoration.
- Tcl and native regression suites exercised against Llama 3.2 1B Q8_0 and
  Qwen3 1.7B Q4_K_M on CPU.

### Changed

- The documented API now matches the namespaced `llama::` commands and explicit
  per-interpreter handles.
- Sampling options are documented as persistent per handle, matching the
  current behavior.
- Build, model and compatibility claims are limited to the verified
  llama.cpp baseline and tested CPU configurations.
- The current local build is documented separately from the unverified legacy
  TEA packaging path.

### Fixed

- Updated the binding to llama.cpp revision
  `1719dbb0ee7bdaf56de083079d3613bb670160a5` and resolved compile/runtime
  incompatibilities covered by the adaptation tests.
- Hardened validation and failure recovery for handles, arguments, sampling
  candidates, callbacks, snapshots and constrained generation.
- Corrected the two verified defects in `library/ollama_registry.tcl` related
  to file output and download timer reset.
- Existing local model blobs are now checked against their manifest SHA-256
  before reuse; size or checksum mismatches are reported without deleting the
  existing file. Offline regression coverage exercises blob preservation.
- Registry downloads now stage blobs privately and publish only after successful
  close and digest verification. Model manifests are replaced after every
  referenced blob is ready, preserving the previous model entry on a failed
  update. Transfer retries retain Tcl error options and clean up redirect tokens.

### Documentation

- Added `DECISIONS.md`, `CHARACTERIZATION.md`, `BASELINE.md`, `HISTORY.md` and
  `ROADMAP.md` to separate contracts, evidence, baseline, technical evolution
  and future work.
- Clarified that internal code/package progression `7.5` is not the complete
  library version; the intended public release target is `1.0.0`.
- Reconciled the README and API guide, retaining corrected usage examples and
  marking unsupported platform/backend claims as unverified.

## Historical repository record

The inherited changelog contained a `1.0` entry dated 2024-12-21. That entry
predates the consolidated binding and its broad feature claims are not treated
as evidence for the current implementation. The runtime/package value `7.5`
tracks historical code progression; the target consolidated public version is
`1.0.0`. Runtime/package metadata and release packaging remain to be reconciled
before publication.

- Add call-local `-control` and `-details` to generation/chat and independent
  raw/text sequence generation, preserving legacy return values and callbacks.
  Controlled cancellation keeps decoded state; errors retain reset semantics.
- Add `llama::vocab` read-only queries for native token properties, special IDs,
  vocabulary type/size and model-suppressed tokens.
- Add explicit `-add_special` and `-parse_special` options to tokenization,
  retaining the previous defaults, and an opt-in `llama_detokenize` path that
  returns exact bytes as a Tcl ByteArray while preserving legacy detokenization.
