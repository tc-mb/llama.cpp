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

// LES (Lookahead Expert Scheduling) MoE slot runtime.
//
// Streams routed expert weights from the packed expert region of an LES model file into
// host-addressable MoE expert slot tensors. One preadv reads the contiguous gate|up|down
// bytes of an expert directly into the slot tensors, with no staging copy.
class llama_moe_slot_runtime {
public:
    struct binding {
        const ggml_tensor * weight;
        ggml_tensor * prefill;
        ggml_tensor * window;
        const llama_moe_experts_entry * entry;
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

    // The view used by both the slot installer and the expert matmul in this context.
    ggml_tensor * get_experts(const ggml_tensor * w, int layer, bool decode) const;

    // Wrap the expert ids tensor with a CPU custom op that maps expert ids to slot ids and
    // installs the missing experts before the matmul runs.
    ggml_tensor * build_slot_ids_tensor(ggml_context * ctx, ggml_tensor * expert_ids, int layer);

    // Called by the custom op during graph execution. `lookahead_pred` is the next layer's
    // predicted expert ids carried by map_custom2 (nullptr for the plain map_custom op).
    void process(int layer, const ggml_tensor * expert_ids, ggml_tensor * slot_ids,
                 const ggml_tensor * lookahead_pred = nullptr);

    // Accumulate the time spent in process() (inside the custom op).
    void add_process_ns(int64_t ns);

    // Per-layer decode window width (cache slots, 0 = disabled).
    int decode_window() const;
    // During decode, use the shared bank instead of this layer's window.
    bool decode_uses_bank(int layer) const;
    // Largest ubatch token count the decode window serves (1 = single-token decode only).
    // The graph phase (moe_decode_phase) and the runtime window_mode use this same value.
    int window_max_rows() const;

    // Next-layer lookahead prefetch (decode only, requires the decode window).
    bool lookahead_prefetch_enabled() const;
    // 0 = off; 1..16 = predicted experts per layer (same value as the staging depth K).
    int lookahead_prefetch_depth() const;
    // Prediction graph width for a ubatch of `rows` tokens: 0 = do not build the prediction
    // subgraph. rows == 1 returns the lookahead depth (decode); rows > 1 returns
    // n_expert_used when the prefill cross-layer prefetch is active (shared prefill bank
    // and a decode window).
    int routing_prediction_width(int64_t rows) const;
    // The model graph hands the next layer's predicted expert ids here right before the
    // current layer's build_moe_ffn. build_slot_ids_tensor consumes it (map_custom2).
    void set_lookahead_pred(ggml_tensor * pred_ids);
    // For a layer without routed experts (a leading dense layer) whose next layer has them:
    // a CPU op that hands `pred` (the next layer's predicted ids) to lookahead prefetch.
    ggml_tensor * build_lookahead_only(ggml_context * ctx, ggml_tensor * pred, int target_layer);

private:
    static void map_custom(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * userdata);
    static void map_custom_lookahead(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b,
                                     int ith, int nth, void * userdata);
    static void map_custom_lookahead_only(ggml_tensor * dst, const ggml_tensor * pred,
                                          int ith, int nth, void * userdata);

    class impl;
    std::unique_ptr<impl> pimpl;
};
