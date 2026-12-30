#include "llama-moe-packed.h"

#include "llama-model-loader.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_set>

static ggml_type packed_type(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const auto type = static_cast<ggml_type>(i);
        const char * s = ggml_type_name(type);
        if (!s) {
            continue;
        }
        std::string candidate(s);
        std::transform(candidate.begin(), candidate.end(), candidate.begin(), [](unsigned char c) { return std::tolower(c); });
        if (name == candidate && ggml_blck_size(type) > 0 && ggml_type_size(type) > 0) {
            return type;
        }
    }
    throw std::runtime_error("unknown packed expert type " + name);
}

void llama_moe_packed::load(llama_model_loader & ml, const llama_hparams & hp) {
    auto * meta = ml.metadata;
    const int key = gguf_find_key(meta, "les.moe.layout");
    if (key < 0) {
        return;
    }
    if (!ml.use_mmap || ml.no_alloc || ml.check_tensors) {
        throw std::runtime_error("packed MoE cache requires mmap, --fit off and no tensor check");
    }
    const int ver = gguf_find_key(meta, "les.moe.version");
    if (ver < 0 || gguf_get_kv_type(meta, ver) != GGUF_TYPE_UINT32 || gguf_get_val_u32(meta, ver) != 1 ||
        gguf_get_kv_type(meta, key) != GGUF_TYPE_STRING) {
        throw std::runtime_error("expected LES packed layout v1");
    }
    const int req = gguf_find_key(meta, "les.moe.requires");
    if (req >= 0) {
        if (gguf_get_kv_type(meta, req) != GGUF_TYPE_ARRAY || gguf_get_arr_type(meta, req) != GGUF_TYPE_STRING) {
            throw std::runtime_error("invalid LES capability list");
        }
        for (size_t i = 0; i < gguf_get_arr_n(meta, req); ++i) {
            if (strcmp(gguf_get_arr_str(meta, req, i), "moe.expert_major_packed_v1") != 0) {
                throw std::runtime_error("unsupported LES layout capability");
            }
        }
    }
    const auto doc = nlohmann::json::parse(gguf_get_val_str(meta, key));
    if (doc.at("layout") != "expert_major_packed" || !doc.at("layers").is_array() || doc.at("layers").empty()) {
        throw std::runtime_error("invalid LES expert layout");
    }
    std::unordered_set<int> seen;
    for (const auto & layer : doc.at("layers")) {
        const int il = layer.at("layer").get<int>();
        if (il < 0 || (uint32_t) il >= hp.n_layer_all || !seen.insert(il).second ||
            layer.at("n_expert") != hp.n_expert || layer.at("n_expert_used") != hp.n_expert_used() ||
            layer.at("groups").size() != 1) {
            throw std::runtime_error("invalid LES layer or expert count");
        }
        const auto & group = layer.at("groups").at(0);
        const std::string prefix = format("blk.%d.", il);
        const std::string name = prefix + "moe_exps_packed.weight";
        const auto * t = ml.require_tensor_meta(name.c_str());
        if (group.at("tensor_name") != name || group.at("expert_begin") != 0 ||
            group.at("expert_count") != hp.n_expert || group.at("expert_stride") != t->ne[0] ||
            t->type != GGML_TYPE_I8 || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != hp.n_expert) {
            throw std::runtime_error("invalid expert carrier " + name);
        }
        const size_t stride = t->ne[0];
        size_t pos = 0;
        for (const auto & part : group.at("tensors")) {
            const std::string family = part.at("tensor_family").get<std::string>();
            const std::string dst = prefix + family + ".weight";
            const size_t bytes = part.at("bytes_per_expert").get<size_t>();
            if ((family != "ffn_gate_exps" && family != "ffn_up_exps" && family != "ffn_down_exps" && family != "ffn_gate_up_exps") ||
                part.at("offset_in_expert") != pos || bytes == 0 || bytes % 32 || bytes > stride-pos ||
                ml.get_weight(dst.c_str()) || !weights.emplace(dst, projection{name, packed_type(part.at("type")), pos, bytes, stride, t->ne[3]}).second) {
                throw std::runtime_error("invalid packed expert projection " + dst);
            }
            pos += bytes;
        }
        if (pos != stride) {
            throw std::runtime_error("incomplete packed expert " + name);
        }
    }
    LLAMA_LOG_INFO("%s: packed MoE source: %zu layers, %zu projections\n", __func__, seen.size(), weights.size());
}

ggml_tensor * llama_moe_packed::create(llama_model_loader & ml, ggml_context * ctx, const std::string & name,
        const std::initializer_list<int64_t> & ne) {
    auto & p = weights.at(name);
    if (p.view || ne.size() != 3 || ne.begin()[2] != p.count || ne.begin()[0] <= 0 || ne.begin()[1] <= 0 ||
        ne.begin()[0] % ggml_blck_size(p.type) || ggml_row_size(p.type, ne.begin()[0]) * ne.begin()[1] != p.bytes) {
        throw std::runtime_error("invalid packed matrix shape for " + name);
    }
    ggml_tensor * carrier = ggml_get_tensor(ctx, p.carrier.c_str());
    if (!carrier) {
        const auto & w = ml.require_weight(p.carrier.c_str());
        carrier = ggml_dup_tensor(ctx, w.tensor);
        ggml_set_name(carrier, p.carrier.c_str());
        if (!ml.lazy.add(p.carrier, carrier, &w)) {
            throw std::runtime_error("cannot map packed expert carrier");
        }
        ++ml.n_created;
    }
    auto * t = ggml_new_tensor_3d(ctx, p.type, ne.begin()[0], ne.begin()[1], p.count);
    ggml_set_name(t, name.c_str());
    t->view_src = carrier;
    t->view_offs = p.offset;
    t->nb[2] = p.stride;
    t->nb[3] = p.stride*p.count;
    t->flags |= GGML_TENSOR_FLAG_COMPACT_COPY;
    p.view = t;
    return t;
}

void llama_moe_packed::bind() {
    for (const auto & entry : weights) {
        auto * t = entry.second.view;
        if (!t || !t->view_src->data || !ggml_backend_buffer_is_host(t->view_src->buffer)) {
            throw std::runtime_error("unmapped packed projection " + entry.first);
        }
        if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("failed to bind packed projection " + entry.first);
        }
    }
}
