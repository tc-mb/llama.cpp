#include "llama-moe-experts.h"

#include "llama-impl.h"
#include "llama-model-loader.h"
#include "llama-moe-cache.h"

#include "gguf.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {

ggml_type parse_type(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char value) {
        return (char) std::tolower(value);
    });

    for (int value = 0; value < GGML_TYPE_COUNT; ++value) {
        const auto type = (ggml_type) value;
        const char * type_name = ggml_type_name(type);
        if (!type_name || ggml_blck_size(type) == 0) {
            continue;
        }
        std::string candidate(type_name);
        std::transform(candidate.begin(), candidate.end(), candidate.begin(), [](unsigned char item) {
            return (char) std::tolower(item);
        });
        if (candidate == name) {
            return type;
        }
    }

    throw std::runtime_error(format("unknown MoE experts quant type '%s'", name.c_str()));
}

constexpr const char * LES_LAYOUT_KIND = "expert_major_packed";
// LES format: each tensor family inside one expert is aligned to 32 bytes.
constexpr size_t      LES_TENSOR_ALIGN = 32;

std::string layer_tensor_name(int32_t layer, const std::string & tensor_family) {
    return format("blk.%d.%s.weight", layer, tensor_family.c_str());
}

// Capability gate for an LES file: refuse one that asks for something this build cannot do.
// Interpreting a newer field with older semantics gives a wrong result, silently.
void les_check_requires(const gguf_context * gctx) {
    const int key_requires = gguf_find_key(gctx, "les.moe.requires");
    if (key_requires < 0) {
        return;
    }
    if (gguf_get_kv_type(gctx, key_requires) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(gctx, key_requires) != GGUF_TYPE_STRING) {
        throw std::runtime_error("les.moe.requires must be a string array");
    }
    static const std::unordered_set<std::string> known = {
        "moe.expert_major_packed_v1",
    };
    std::string missing;
    for (uint32_t i = 0; i < gguf_get_arr_n(gctx, key_requires); ++i) {
        const std::string capability = gguf_get_arr_str(gctx, key_requires, i);
        if (!known.count(capability)) {
            missing += (missing.empty() ? "" : ", ") + capability;
        }
    }
    if (!missing.empty()) {
        throw std::runtime_error(format(
            "model requires expert-layout capabilities this build does not implement: %s",
            missing.c_str()));
    }
}

} // namespace

std::unique_ptr<llama_moe_experts> llama_moe_experts::load(
        llama_model_loader & ml, const llama_hparams & hparams, llm_arch arch, int32_t bank_size) {
    const gguf_context * gctx = ml.metadata;
    const int key = gguf_find_key(gctx, "les.moe.layout");
    if (key < 0) {
        if (bank_size > 0) {
            throw std::runtime_error("moe_slot_bank is non-zero but the model file declares no 'les.moe.layout'");
        }
        return nullptr;
    }
    if (bank_size <= 0 && arch != LLM_ARCH_MINICPM5_MOE && arch != LLM_ARCH_QWEN4EXP && arch != LLM_ARCH_GEMMA4) {
        throw std::runtime_error(
            "an LES expert layout without a slot bank is currently supported only for minicpm5_moe, qwen4exp and gemma4");
    }

    les_check_requires(gctx);
    if (gguf_get_kv_type(gctx, key) != GGUF_TYPE_STRING) {
        throw std::runtime_error("les.moe.layout must be a string");
    }
    const int key_version = gguf_find_key(gctx, "les.moe.version");
    if (key_version >= 0) {
        if (gguf_get_kv_type(gctx, key_version) != GGUF_TYPE_UINT32) {
            throw std::runtime_error("les.moe.version must be a uint32");
        }
        const uint32_t version = gguf_get_val_u32(gctx, key_version);
        if (version != 1) {
            throw std::runtime_error(format("unsupported LES expert layout version %u", version));
        }
    }
    auto layout = from_layout(gguf_get_val_str(gctx, key), ml.files.empty() ? std::string() : ml.files[0]->path());
    // Both modes bound startup prefetch at the first carrier. Only streamed carriers
    // leave the ordinary weight map, once their actual shard and offset are known.
    const auto names = layout->region_names();
    for (const auto & name : names) {
        const auto * region = ml.get_weight(name.c_str());
        if (region) {
            layout->begin = std::min(layout->begin, region->offs);
            layout->check_carrier(ml, name);
        }
        if (bank_size > 0) {
            if (!region) {
                throw std::runtime_error(format(
                    "the expert layout references tensor '%s' but the model has no such tensor", name.c_str()));
            }
            layout->bind_region(name, region->offs, ml.files.at(region->idx)->path());
        }
    }
    layout->check_data(ml, names);
    if (bank_size > 0) {
        for (const auto & name : names) {
            ml.consume_weight(name);
        }
    }
    if (layout->n_expert != (int32_t) hparams.n_expert || layout->n_expert_used != (int32_t) hparams.n_expert_used()) {
        throw std::runtime_error("LES expert layout counts do not match model metadata");
    }
    if (bank_size <= 0) {
        LLAMA_LOG_INFO("load_hparams: LES experts mapped in place: %d layers, %d experts, paged on demand\n",
                layout->n_layer, layout->n_expert);
        return layout;
    }

    if (arch != LLM_ARCH_MINICPM5_MOE && arch != LLM_ARCH_QWEN35MOE && arch != LLM_ARCH_QWEN4EXP && arch != LLM_ARCH_GEMMA4) {
        throw std::runtime_error("moe_slot_bank is currently implemented only for minicpm5_moe, qwen35moe, qwen4exp and gemma4");
    }
    if (bank_size < layout->n_expert_used) {
        throw std::runtime_error("moe_slot_bank must be at least expert_used_count");
    }
    constexpr int32_t slots_per_layer = 32;
    if (bank_size > slots_per_layer * layout->n_layer) {
        throw std::runtime_error("MoE shared slot bank exceeds the bank=32-per-layer RAM budget");
    }
    const size_t bytes_one = layout->bytes_per_slot / layout->n_layer;
    LLAMA_LOG_INFO("load_hparams: MoE experts slot bank: %d slots, %d layers, %.2f MiB resident (bank=32 x layers was %.2f MiB)\n",
            bank_size, layout->n_layer, (bytes_one * (size_t) bank_size) / 1024.0 / 1024.0,
            (layout->bytes_per_slot * slots_per_layer) / 1024.0 / 1024.0);
    return layout;
}

ggml_tensor * llama_moe_experts::create_logical(llama_model_loader & ml, ggml_context * ctx, const std::string & name,
        const std::initializer_list<int64_t> & ne, bool optional) const {
    const auto * entry = find(name.c_str());
    const auto * weight = ml.check_tensor_dims(name, ne, false, false);
    if (!entry) {
        if (!weight && optional) {
            return nullptr;
        }
        throw std::runtime_error(format("missing expert layout for '%s'", name.c_str()));
    }

    ggml_tensor * t = ggml_new_tensor(ctx, entry->type, (int) ne.size(), ne.begin());
    if (t->ne[2] != entry->expert_count || t->nb[2] != entry->bytes_per_expert ||
            (weight && !llama_moe_cache::same_layout(t, weight))) {
        throw std::runtime_error(format("expert layout mismatch for '%s'", name.c_str()));
    }
    if (weight) {
        // The packed region supplies the bytes even if a separate weight is present.
        ml.consume_weight(name);
    }
    return ggml_set_name(t, name.c_str());
}

ggml_tensor * llama_moe_experts::create_packed_view(ggml_context * ctx, ggml_tensor * carrier,
        const llama_moe_experts_entry & entry, const std::initializer_list<int64_t> & ne) {
    if (ggml_nbytes(carrier) != entry.expert_stride * (size_t) entry.expert_count) {
        throw std::runtime_error(format("expert carrier '%s' size does not match its layout", entry.packed_tensor_name.c_str()));
    }
    const auto & name = entry.tensor_name;
    const auto type = entry.type;
    const size_t offset_in_expert = entry.offset_in_expert;
    const size_t expert_stride = entry.expert_stride;
    if (ne.size() != 3) {
        throw std::runtime_error(format("expert view '%s' must be 3-D", name.c_str()));
    }
    const int64_t ne0 = ne.begin()[0], ne1 = ne.begin()[1], ne2 = ne.begin()[2];
    const size_t row = ggml_row_size(type, ne0);
    if (ne2 != carrier->ne[3] || expert_stride != (size_t) carrier->ne[0] ||
            offset_in_expert + row * (size_t) ne1 > expert_stride) {
        throw std::runtime_error(format("expert view '%s' does not fit carrier '%s'", name.c_str(), ggml_get_name(carrier)));
    }

    ggml_tensor * view = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
    ggml_set_name(view, name.c_str());
    view->nb[1]     = row;
    view->nb[2]     = expert_stride;
    view->nb[3]     = expert_stride * (size_t) ne2;
    view->view_src  = carrier;
    view->view_offs = offset_in_expert;
    view->data      = nullptr;
    return view;
}

std::unique_ptr<llama_moe_experts> llama_moe_experts::from_layout(
        const std::string & layout_json, const std::string & path_model) {
    nlohmann::json layout;
    try {
        layout = nlohmann::json::parse(layout_json);
    } catch (const std::exception & e) {
        throw std::runtime_error(format("failed to parse the expert layout: %s", e.what()));
    }

    if (layout.value("layout", std::string()) != LES_LAYOUT_KIND) {
        throw std::runtime_error(format(
            "expert layout '%s' is not '%s'",
            layout.value("layout", std::string()).c_str(), LES_LAYOUT_KIND));
    }
    if (!layout.contains("layers") || !layout.at("layers").is_array() || layout.at("layers").empty()) {
        throw std::runtime_error("expert layout declares no layers");
    }

    auto out = std::unique_ptr<llama_moe_experts>(new llama_moe_experts());

    int32_t n_expert      = -1;
    int32_t n_expert_used = -1;
    std::unordered_set<int32_t> layers;

    std::vector<const nlohmann::json *> layer_items;
    layer_items.reserve(layout.at("layers").size());
    for (const auto & item : layout.at("layers")) {
        layer_items.push_back(&item);
    }
    std::sort(layer_items.begin(), layer_items.end(),
              [](const nlohmann::json * a, const nlohmann::json * b) {
                  return a->at("layer").get<int32_t>() < b->at("layer").get<int32_t>();
              });

    for (const nlohmann::json * item : layer_items) {
        const int32_t layer         = item->at("layer").get<int32_t>();
        const int32_t layer_experts = item->at("n_expert").get<int32_t>();
        const int32_t layer_used    = item->value("n_expert_used", layer_experts);

        if (layer < 0 || layer_experts <= 0 || layer_used <= 0 || layer_used > layer_experts) {
            throw std::runtime_error(format(
                "expert layout: invalid expert counts for layer %d", layer));
        }
        if (!layers.insert(layer).second) {
            throw std::runtime_error(format("expert layout: duplicate layer %d", layer));
        }
        if (n_expert < 0) {
            n_expert      = layer_experts;
            n_expert_used = layer_used;
        } else if (layer_experts != n_expert) {
            throw std::runtime_error(format(
                "expert layout: layer %d has %d experts but layer 0 has %d; "
                "this build requires a uniform expert count across layers",
                layer, layer_experts, n_expert));
        }

        if (!item->contains("groups") || !item->at("groups").is_array() ||
                item->at("groups").empty()) {
            throw std::runtime_error(format("expert layout: layer %d has no groups", layer));
        }
        if (item->at("groups").size() > 1) {
            throw std::runtime_error(format(
                "expert layout: layer %d has %zu groups; this build supports one group per layer",
                layer, item->at("groups").size()));
        }

        const auto & group = item->at("groups").at(0);
        const int32_t     expert_begin  = group.at("expert_begin").get<int32_t>();
        const int32_t     group_count   = group.at("expert_count").get<int32_t>();
        const size_t      expert_stride = group.at("expert_stride").get<size_t>();
        const std::string tensor_name   = group.at("tensor_name").get<std::string>();

        if (tensor_name.empty()) {
            throw std::runtime_error(format("expert layout: layer %d has an empty carrier name", layer));
        }
        if (expert_begin != 0 || group_count <= 0 || group_count != layer_experts) {
            throw std::runtime_error(format(
                "expert layout: layer %d group [%d,+%d) must cover all %d experts",
                layer, expert_begin, group_count, layer_experts));
        }
        if (expert_stride % LES_TENSOR_ALIGN) {
            throw std::runtime_error(format(
                "expert layout: layer %d expert_stride %zu is not a multiple of %zu",
                layer, expert_stride, LES_TENSOR_ALIGN));
        }

        size_t sum = 0;
        for (const auto & tensor : group.at("tensors")) {
            const std::string tensor_family    = tensor.at("tensor_family").get<std::string>();
            const size_t      offset_in_expert = tensor.at("offset_in_expert").get<size_t>();
            const size_t      bytes_per_expert = tensor.at("bytes_per_expert").get<size_t>();
            const ggml_type   type             = parse_type(tensor.at("type").get<std::string>());

            if (tensor.contains("ne")) {
                const auto & ne = tensor.at("ne");
                if (!ne.is_array() || ne.size() != 2) {
                    throw std::runtime_error(format(
                        "expert layout: layer %d tensor '%s' has an invalid ne",
                        layer, tensor_family.c_str()));
                }
                const int64_t ne0 = ne.at(0).get<int64_t>();
                const int64_t ne1 = ne.at(1).get<int64_t>();
                if (ne0 <= 0 || ne1 <= 0 || ne0 % ggml_blck_size(type) != 0 ||
                        ggml_row_size(type, ne0) * (size_t) ne1 != bytes_per_expert) {
                    throw std::runtime_error(format(
                        "expert layout: layer %d tensor '%s' ne does not match bytes_per_expert",
                        layer, tensor_family.c_str()));
                }
            }

            if (offset_in_expert % LES_TENSOR_ALIGN || bytes_per_expert % LES_TENSOR_ALIGN) {
                throw std::runtime_error(format(
                    "expert layout: layer %d tensor '%s' is not %zu-byte aligned",
                    layer, tensor_family.c_str(), LES_TENSOR_ALIGN));
            }
            if (offset_in_expert + bytes_per_expert > expert_stride) {
                throw std::runtime_error(format(
                    "expert layout: layer %d tensor '%s' runs past expert_stride "
                    "(%zu + %zu > %zu)",
                    layer, tensor_family.c_str(), offset_in_expert, bytes_per_expert,
                    expert_stride));
            }

            llama_moe_experts_entry entry;
            entry.layer               = layer;
            entry.tensor_name         = layer_tensor_name(layer, tensor_family);
            entry.packed_tensor_name  = tensor_name;
            entry.offset_in_expert    = offset_in_expert;
            entry.path                = path_model;
            entry.type                = type;
            entry.offset              = offset_in_expert; // rebased by bind_region()
            entry.bytes_per_expert    = bytes_per_expert;
            entry.expert_stride       = expert_stride;
            entry.expert_count        = layer_experts;

            if (!out->entries.emplace(entry.tensor_name, std::move(entry)).second) {
                throw std::runtime_error(format(
                    "expert layout: duplicate tensor '%s'",
                    layer_tensor_name(layer, tensor_family).c_str()));
            }
            sum += bytes_per_expert;
        }
        if (sum != expert_stride) {
            throw std::runtime_error(format(
                "expert layout: layer %d tensors sum to %zu but expert_stride is %zu",
                layer, sum, expert_stride));
        }

        out->bytes_per_slot += expert_stride;
    }

    out->n_expert      = n_expert;
    out->n_expert_used = n_expert_used;
    out->n_layer       = (int32_t) layers.size();

    if (out->entries.empty()) {
        throw std::runtime_error("expert layout declares no expert tensors");
    }
    return out;
}

void llama_moe_experts::bind_region(const std::string & packed_tensor_name,
                                    size_t tensor_offset,
                                    const std::string & path) {
    // The carrier tensor's position in the file is known now; every entry that uses it
    // gets its absolute offset. The families of one layer share one carrier, so the
    // base is the same and only offset_in_expert differs.
    int bound = 0;
    for (auto & kv : entries) {
        auto & entry = kv.second;
        if (entry.packed_tensor_name != packed_tensor_name) {
            continue;
        }
        entry.offset = tensor_offset + entry.offset_in_expert;
        entry.path   = path;
        bound++;
    }
    if (bound == 0) {
        throw std::runtime_error(format(
            "expert layout references tensor '%s' but no entry uses it",
            packed_tensor_name.c_str()));
    }
}

std::vector<std::string> llama_moe_experts::region_names() const {
    std::vector<std::string> names;
    names.reserve(entries.size());
    for (const auto & kv : entries) {
        const auto & name = kv.second.packed_tensor_name;
        if (!name.empty()) {
            names.push_back(name);
        }
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

const llama_moe_experts_entry * llama_moe_experts::find(const char * tensor_name) const {
    const auto found = entries.find(tensor_name);
    return found == entries.end() ? nullptr : &found->second;
}

void llama_moe_experts::check_carrier(const llama_model_loader & ml, const std::string & name) const {
    const auto * region = ml.get_weight(name.c_str());
    if (!region) {
        return;
    }
    if (region->tensor->type != GGML_TYPE_I8) {
        throw std::runtime_error(format("expert carrier '%s' is %s, expected i8", name.c_str(), ggml_type_name(region->tensor->type)));
    }
    size_t expect = 0;
    for (const auto & kv : entries) {
        if (kv.second.packed_tensor_name == name) {
            expect = kv.second.expert_stride * (size_t) kv.second.expert_count;
            break;
        }
    }
    if (ggml_nbytes(region->tensor) != expect) {
        throw std::runtime_error(format("expert carrier '%s' size does not match its layout", name.c_str()));
    }
}

void llama_moe_experts::check_data(llama_model_loader & ml, const std::vector<std::string> & names) const {
    if (!ml.check_tensors || ml.no_alloc || ml.files.empty()) {
        return;
    }
    for (const auto & name : names) {
        const auto * region = ml.get_weight(name.c_str());
        if (!region) {
            continue;
        }
        size_t stride = 0;
        int32_t count = 0;
        for (const auto & kv : entries) {
            if (kv.second.packed_tensor_name == name) {
                stride = kv.second.expert_stride;
                count  = kv.second.expert_count;
                break;
            }
        }
        std::vector<uint8_t> buf(stride);
        for (int32_t expert = 0; expert < count; ++expert) {
            ml.files.at(region->idx)->seek(region->offs + (size_t) expert * stride, SEEK_SET);
            ml.files.at(region->idx)->read_raw(buf.data(), buf.size());
            for (const auto & kv : entries) {
                const auto & entry = kv.second;
                if (entry.packed_tensor_name != name) {
                    continue;
                }
                const uint8_t * slice = buf.data() + entry.offset_in_expert;
                if (!ggml_validate_row_data(entry.type, slice, entry.bytes_per_expert)) {
                    throw std::runtime_error(format("tensor '%s' has invalid data", entry.tensor_name.c_str()));
                }
            }
        }
    }
}
