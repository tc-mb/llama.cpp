#pragma once

#include "llama-arch.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_hparams;
struct llama_model_loader;

// One routed tensor family of one layer (e.g. `blk.7.ffn_gate_exps.weight`).
struct llama_moe_experts_entry {
    int32_t layer = -1;
    std::string tensor_name;

    // Name of the tensor that carries this layer's expert bytes
    // (`blk.N.moe_exps_packed.weight`).
    std::string packed_tensor_name;
    // Offset of this family inside one expert. The absolute file offset is
    // `packed_tensor_offset + offset_in_expert`.
    size_t offset_in_expert = 0;

    std::string path;
    ggml_type type = GGML_TYPE_COUNT;
    size_t offset = 0;
    size_t bytes_per_expert = 0;
    size_t expert_stride = 0;
    int32_t expert_count = 0;
};

// Routed expert weights of a MoE model packed into one carrier per layer.
//
class llama_moe_experts {
public:
    // Standard GGUF files have no layout. With a bank, bind the file regions without loading them.
    static std::unique_ptr<llama_moe_experts> load(
            llama_model_loader & ml, const llama_hparams & hparams, llm_arch arch, int32_t bank_size);

    size_t region_begin() const { return begin; }

    // Streamed weights have logical descriptors only. In-place weights are views of a carrier.
    ggml_tensor * create_logical(llama_model_loader & ml, ggml_context * ctx, const std::string & name,
            const std::initializer_list<int64_t> & ne, bool optional) const;
    static ggml_tensor * create_packed_view(ggml_context * ctx, ggml_tensor * carrier,
            const llama_moe_experts_entry & entry, const std::initializer_list<int64_t> & ne);

    static std::unique_ptr<llama_moe_experts> from_layout(
            const std::string & layout_json, const std::string & path_model);

    // Carrier tensor names, deduplicated and sorted.
    std::vector<std::string> region_names() const;

    const llama_moe_experts_entry * find(const char * tensor_name) const;

    int32_t layer_count() const { return n_layer; }

private:
    llama_moe_experts() = default;

    void check_carrier(const llama_model_loader & ml, const std::string & name) const;
    void check_data(llama_model_loader & ml, const std::vector<std::string> & names) const;

    void bind_region(const std::string & packed_tensor_name,
                     size_t tensor_offset,
                     const std::string & path);

    int32_t n_expert = 0;
    int32_t n_expert_used = 0;
    int32_t n_layer = 0;
    size_t begin = (size_t) -1; // first carrier file offset, for load-time prefetch
    size_t bytes_per_slot = 0;
    std::unordered_map<std::string, llama_moe_experts_entry> entries;
};
