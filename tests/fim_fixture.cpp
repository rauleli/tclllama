/**
 * ========================================================================
 * @file fim_fixture.cpp
 * @brief Write an untrained StarCoder2 decoder using the pinned vocabulary.
 * Project: Tcl-Llama
 * Module: Binding regression tests
 * License: MIT (repository LICENSE).
 *
 * Description: Exercise FIM execution deterministically with synthetic tensors.
 * Public API: fim-fixture vocabulary.gguf output.gguf ?bos?.
 * Dependencies: Public GGML and GGUF APIs of the pinned llama.cpp revision.
 * Files: Reads a vocabulary-only source and writes one test GGUF.
 * Lifecycle: All native allocations are scoped to the executable.
 * Restrictions: Generated tensors are for functional tests only.
 * ========================================================================
 */

#include <cstdio>
#include <cstring>
#include <memory>

#include "ggml.h"
#include "gguf.h"

/**
 * @brief Add an allocated, zero-filled Float32 tensor.
 * @param[in,out] ggml Owner of newly allocated tensor storage.
 * @param[in,out] file GGUF owner accepting the tensor.
 * @param[in] name Borrowed tensor name.
 * @param[in] width First dimension in elements.
 * @param[in] height Second dimension. Zero creates a one-dimensional tensor.
 */
static void add_tensor(ggml_context *ggml, gguf_context *file, const char *name,
    int64_t width, int64_t height = 0) {
    ggml_tensor *tensor = height ? ggml_new_tensor_2d(ggml, GGML_TYPE_F32, width, height)
        : ggml_new_tensor_1d(ggml, GGML_TYPE_F32, width);
    ggml_set_name(tensor, name);
    std::memset(tensor->data, 0, ggml_nbytes(tensor));
    gguf_add_tensor(file, tensor);
}

/**
 * @brief Create a tiny decoder with real tokenizer metadata and synthetic tensors.
 * @param[in] argc Three words, or four with the optional literal bos.
 * @param[in] argv Borrowed executable name, source, destination and optional flag.
 * @retval 0 The decoder file was written.
 * @retval 1 A native allocation, vocabulary or output check failed.
 * @retval 2 Invalid command-line syntax.
 *
 * @par Processing flow
 * - P1. Copy the pinned vocabulary and set a small decoder layout.
 * - P2. Allocate synthetic tensors and write the self-contained test file.
 */
int main(int argc, char **argv) {
    if ((argc != 3 && argc != 4) || (argc == 4 && std::strcmp(argv[3], "bos") != 0)) {
        std::fputs("usage: fim-fixture vocabulary.gguf output.gguf ?bos?\n", stderr);
        return 2;
    }
    // --- P1. Copy the pinned vocabulary and set a small decoder layout
    std::unique_ptr<gguf_context, decltype(&gguf_free)> source(
        gguf_init_from_file(argv[1], {true, nullptr}), gguf_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    if (!source || !file || gguf_get_n_tensors(source.get()) != 0) {
        return 1;
    }
    const int64_t token_key = gguf_find_key(source.get(), "tokenizer.ggml.tokens");
    if (token_key < 0 || gguf_get_arr_n(source.get(), token_key) != 49152) {
        return 1;
    }
    gguf_set_kv(file.get(), source.get());
    gguf_set_val_str(file.get(), "general.name", "Synthetic StarCoder2 FIM fixture");
    gguf_set_val_u32(file.get(), "general.file_type", 0);
    gguf_set_val_bool(file.get(), "tokenizer.ggml.add_bos_token", argc == 4);
    gguf_set_val_bool(file.get(), "tokenizer.ggml.add_eos_token", false);
    gguf_set_val_u32(file.get(), "starcoder2.context_length", 256);
    gguf_set_val_u32(file.get(), "starcoder2.embedding_length", 32);
    gguf_set_val_u32(file.get(), "starcoder2.block_count", 1);
    gguf_set_val_u32(file.get(), "starcoder2.feed_forward_length", 32);
    gguf_set_val_u32(file.get(), "starcoder2.attention.head_count", 4);
    gguf_set_val_u32(file.get(), "starcoder2.attention.head_count_kv", 4);
    gguf_set_val_u32(file.get(), "starcoder2.attention.sliding_window", 0);
    gguf_set_val_u32(file.get(), "starcoder2.rope.dimension_count", 8);
    gguf_set_val_f32(file.get(), "starcoder2.attention.layer_norm_epsilon", 1.0e-5f);

    // --- P2. Allocate synthetic tensors and write the test file
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ggml(
        ggml_init({8 * 1024 * 1024, nullptr, false}), ggml_free);
    if (!ggml) {
        return 1;
    }
    add_tensor(ggml.get(), file.get(), "token_embd.weight", 32, 49152);
    add_tensor(ggml.get(), file.get(), "output_norm.weight", 32);
    add_tensor(ggml.get(), file.get(), "output_norm.bias", 32);
    add_tensor(ggml.get(), file.get(), "blk.0.attn_norm.weight", 32);
    add_tensor(ggml.get(), file.get(), "blk.0.attn_norm.bias", 32);
    add_tensor(ggml.get(), file.get(), "blk.0.attn_q.weight", 32, 32);
    add_tensor(ggml.get(), file.get(), "blk.0.attn_k.weight", 32, 32);
    add_tensor(ggml.get(), file.get(), "blk.0.attn_v.weight", 32, 32);
    add_tensor(ggml.get(), file.get(), "blk.0.attn_output.weight", 32, 32);
    add_tensor(ggml.get(), file.get(), "blk.0.attn_output.bias", 32);
    add_tensor(ggml.get(), file.get(), "blk.0.ffn_norm.weight", 32);
    add_tensor(ggml.get(), file.get(), "blk.0.ffn_norm.bias", 32);
    add_tensor(ggml.get(), file.get(), "blk.0.ffn_down.weight", 32, 32);
    add_tensor(ggml.get(), file.get(), "blk.0.ffn_up.weight", 32, 32);
    add_tensor(ggml.get(), file.get(), "blk.0.ffn_down.bias", 32);
    add_tensor(ggml.get(), file.get(), "blk.0.ffn_up.bias", 32);
    return gguf_write_to_file(file.get(), argv[2], false) ? 0 : 1;
}
