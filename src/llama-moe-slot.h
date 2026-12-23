#pragma once

#include "ggml.h"

#include <cstdint>
#include <memory>

struct llama_model;

// LES (Lookahead Expert Scheduling) MoE slot runtime.
//
// Streams routed expert weights from the packed expert region of an LES model file into
// host-addressable MoE expert slot tensors. One preadv reads the contiguous gate|up|down
// bytes of an expert directly into the slot tensors, with no staging copy.
class llama_moe_slot_runtime {
public:
    explicit llama_moe_slot_runtime(const llama_model & model);
    ~llama_moe_slot_runtime();

    llama_moe_slot_runtime(const llama_moe_slot_runtime &) = delete;
    llama_moe_slot_runtime & operator=(const llama_moe_slot_runtime &) = delete;

    // true if the layer has routed experts managed by this runtime
    bool uses_layer(int layer) const;

    // Wrap the expert ids tensor with a CPU custom op that maps expert ids to slot ids and
    // installs the missing experts before the matmul runs.
    ggml_tensor * build_slot_ids_tensor(ggml_context * ctx, ggml_tensor * expert_ids, int layer);

    // Called by the custom op during graph execution.
    void process(int layer, const ggml_tensor * expert_ids, ggml_tensor * slot_ids);

    // Accumulate the time spent in process() (inside the custom op).
    void add_process_ns(int64_t ns);

private:
    static void map_custom(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * userdata);

    struct impl;
    std::unique_ptr<impl> pimpl;
};
