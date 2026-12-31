#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;
struct llama_model_params;
struct llama_moe_experts_entry;

// Resolved once per context, before allocating the banks. Layer widths exclude prefetch slots.
struct llama_moe_slot_config {
    int32_t bank_size        = 0;
    int32_t decode_window    = 0;
    int32_t prefetch_slots   = 0;
    int32_t prefill_resident = 0;
    std::vector<int32_t> layer_windows;

    static llama_moe_slot_config resolve(const llama_model_params & params, int32_t n_layers, int32_t n_expert, int32_t n_used);
    static uint32_t limit_ubatch(const llama_model & model, uint32_t n_ubatch);
};

// LES MoE slot runtime: install packed expert bytes into host-addressable slot tensors.
class llama_moe_slot_runtime {
public:
    struct view {
        ggml_tensor * weight;
        ggml_tensor * scale;
    };

    struct binding {
        const ggml_tensor * weight;
        view prefill;
        view window;
        const llama_moe_experts_entry * entry;
        std::vector<float> scales;
    };

    // The cache owns the tensors and the host slot map. Only the installer updates the map.
    struct window {
        ggml_tensor * slot_map = nullptr;
        std::vector<binding> bindings;
    };

    llama_moe_slot_runtime(const llama_model & model, const llama_moe_slot_config & config, std::vector<window> windows);
    ~llama_moe_slot_runtime();

    llama_moe_slot_runtime(const llama_moe_slot_runtime &) = delete;
    llama_moe_slot_runtime & operator=(const llama_moe_slot_runtime &) = delete;

    // true if the layer has routed experts managed by this runtime
    bool uses_layer(int layer) const;

    // Prefill or decode view used by both the installer and the expert matmul.
    view get_view(const ggml_tensor * w, int layer, bool decode) const;

    // Map expert ids to slot ids and install missing experts before the matmul.
    ggml_tensor * build_slot_ids_tensor(ggml_context * ctx, ggml_tensor * expert_ids, int layer, ggml_tensor * phase, ggml_tensor * pred);

    void process(int layer, const ggml_tensor * expert_ids, ggml_tensor * slot_ids,
                 const ggml_tensor * lookahead_pred, int32_t n_tokens_ub);

    void add_process_ns(int64_t ns);

    int decode_window() const;
    bool decode_uses_bank(int layer) const;
    // Same width used by moe_decode_phase and window_mode.
    int window_max_rows() const;

    int lookahead_prefetch_depth() const;
    // 0 = do not build the prediction subgraph.
    int routing_prediction_width(int64_t rows) const;
    // Leading dense layer: hand the next layer's predicted ids to lookahead prefetch.
    ggml_tensor * build_lookahead_only(ggml_context * ctx, ggml_tensor * pred, int target_layer);

private:
    static void map_custom(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b,
                           int ith, int nth, void * userdata);
    static void map_custom_lookahead(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * c,
                                     int ith, int nth, void * userdata);
    static void map_custom_lookahead_only(ggml_tensor * dst, const ggml_tensor * pred,
                                          int ith, int nth, void * userdata);

    class impl;
    std::unique_ptr<impl> pimpl;
};
