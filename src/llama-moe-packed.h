#pragma once

#include "ggml.h"

#include <string>
#include <unordered_map>

struct llama_hparams;
struct llama_model_loader;

struct llama_moe_packed {
    struct projection {
        std::string carrier;
        ggml_type type;
        size_t offset;
        size_t bytes;
        size_t stride;
        int64_t count;
        ggml_tensor * view = nullptr;
    };

    std::unordered_map<std::string, projection> weights;

    void load(llama_model_loader & ml, const llama_hparams & hp);
    ggml_tensor * create(llama_model_loader & ml, ggml_context * ctx, const std::string & name,
            const std::initializer_list<int64_t> & ne);
    void bind();
};

inline bool llama_moe_packed_weight(const ggml_tensor * w) {
    return (w->flags & GGML_TENSOR_FLAG_COMPACT_COPY) != 0;
}

// The file stride includes all projections. Each bank stores just one of them.
inline size_t llama_moe_projection_bytes(const ggml_tensor * w) {
    return llama_moe_packed_weight(w) ? w->nb[1]*w->ne[1] : w->nb[2];
}
