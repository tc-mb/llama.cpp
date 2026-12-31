// Run two independent sequences on the same LES model. No model content is printed.
#include "llama.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include <random>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using ctx_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

static void require(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

static model_ptr load(const char * path, bool plan) {
    auto p = llama_model_default_params();
    p.n_gpu_layers = 99;
    p.moe_slot_bank = 256;
    p.moe_decode_window = 12;
    p.moe_prefill_resident = 8;
    p.no_alloc = plan;
    if (plan) {
        // Match common_fit_measure: an allocation plan must not map the model.
        p.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    model_ptr model(llama_model_load_from_file(path, p), llama_model_free);
    require(model != nullptr, "model load");
    return model;
}

static ctx_ptr create(llama_model * model) {
    auto p = llama_context_default_params();
    p.n_ctx = 512;
    p.n_batch = p.n_ubatch = 128;
    p.n_threads = p.n_threads_batch = 4;
    ctx_ptr ctx(llama_init_from_model(model, p), llama_free);
    require(ctx && llama_get_model(ctx.get()) == model, "context creation");
    return ctx;
}

static size_t memory(llama_context * ctx, const char * name) {
    llama_memory_breakdown_data total;
    for (const auto & item : llama_get_memory_breakdown(ctx)) {
        total.model   += item.second.model;
        total.context += item.second.context;
        total.compute += item.second.compute;
    }
    printf("name=%s model=%zu context=%zu compute=%zu\n", name, total.model, total.context, total.compute);
    fflush(stdout);
    return total.context;
}

using tokens = std::vector<llama_token>;
static tokens prompt(const llama_vocab * vocab, const char * path) {
    std::ifstream f(path, std::ios::binary);
    std::string text(std::istreambuf_iterator<char>(f), {});
    require(!text.empty(), "missing input");
    tokens result(256);
    int n = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), true, true);
    require(n > 1 && n <= 128, "prompt length");
    result.resize(n);
    return result;
}

struct trace {
    tokens ids;
    std::vector<std::vector<float>> logits;
    double max_delta = 0;
    size_t checked = 0;
};

static void step(llama_context * ctx, int size, tokens & input, trace & ref, int index) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(batch != nullptr, "batch");
    llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
    int last = -1;
    for (llama_token id : input) {
        last = llama_batch_ext_add_token(batch.get(), 0, id);
        require(last >= 0 && llama_batch_ext_set_pos(batch.get(), last, &pos), "token position");
        ++pos;
    }
    require(llama_batch_ext_set_output_logits(batch.get(), last, true), "output");
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode");
    const auto * scores = llama_get_logits_ith(ctx, -1);
    require(scores != nullptr, "no logits");
    llama_token best = std::max_element(scores, scores + size) - scores;
    if (index < 0) {
        ref.ids.push_back(best);
        ref.logits.emplace_back(scores, scores+size);
    } else {
        require(best == ref.ids.at(index), "token differs from standalone run");
        for (int i = 0; i < size; ++i) {
            double delta = std::abs(double(scores[i]) - ref.logits.at(index)[i]);
            require(std::isfinite(delta), "invalid logits");
            ref.max_delta = std::max(delta, ref.max_delta);
        }
        ref.checked += size;
    }
    input.assign(1, best);
}

static trace reference(llama_model * model, int size, tokens input, int count) {
    auto ctx = create(model);
    trace ref;
    for (int i = 0; i < count; ++i) {
        step(ctx.get(), size, input, ref, -1);
    }
    return ref;
}

// A deterministic rank-8 adapter for a routed layer other than layer zero.
// Enabling it only after prefill checks the window independently of the prefill bank.
static void check_adapter(llama_model * model, const char * path, const char * input_path, const trace & base) {
    const char * name = "blk.1.ffn_down_exps.weight";
    ggml_backend_buffer_type_t placement = nullptr;
    const ggml_tensor * w = model->get_tensor_meta(name, placement);
    require(w && !w->buffer && !w->data && w->ne[2] == 256 && placement, "expert descriptor");
    const auto * embedding = model->get_tensor("token_embd.weight");
    require(embedding && model->get_tensor_meta("token_embd.weight", placement) == embedding &&
            placement == ggml_backend_buffer_get_type(embedding->buffer), "regular descriptor");
    require(!model->get_tensor_meta("unknown.weight", placement), "unexpected descriptor");
    {
        ggml_context_ptr ctx(ggml_init({48u<<20, nullptr, false}));
        gguf_context_ptr file(gguf_init_empty());
        gguf_set_val_str(file.get(), "general.type", "adapter");
        char arch[64];
        const int len = llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        require(len > 0 && len < int(sizeof(arch)), "architecture");
        gguf_set_val_str(file.get(), "general.architecture", arch);
        gguf_set_val_str(file.get(), "adapter.type", "lora");
        gguf_set_val_f32(file.get(), "adapter.lora.alpha", 8.f);
        auto * a = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, w->ne[0], 8, w->ne[2]);
        auto * b = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 8, w->ne[1], w->ne[2]);
        ggml_format_name(a, "%s.lora_a", name);
        ggml_format_name(b, "%s.lora_b", name);
        std::minstd_rand rand(123);
        for (auto * t : {a, b}) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                static_cast<float *>(t->data)[i] = (int(rand()%201)-100)*0.0005f;
            }
            gguf_add_tensor(file.get(), t);
        }
        require(gguf_write_to_file(file.get(), path, false), "adapter fixture");
    }
    auto * lora = llama_adapter_lora_init(model, path);
    require(lora != nullptr, "load adapter");
    auto * vocab = llama_model_get_vocab(model);
    int size = llama_vocab_n_tokens(vocab);
    for (int phase : {0, 1}) {
        auto ctx = create(model);
        auto input = prompt(vocab, input_path);
        trace trial;
        if (phase) {
            step(ctx.get(), size, input, trial, -1);
            require(trial.ids.front() == base.ids.front(), "different prompt token");
        }
        float scale = 1.f;
        require(llama_set_adapters_lora(ctx.get(), &lora, 1, &scale) == 0, "activate adapter");
        step(ctx.get(), size, input, trial, -1);
        double change = 0;
        for (int i = 0; i < size; ++i) {
            double d = std::abs(double(trial.logits.back()[i])-base.logits.at(phase)[i]);
            require(std::isfinite(d), "invalid LoRA scores");
            change = std::max(change, d);
        }
        printf("adapter_phase=%s expert_count=256 max_change=%.9g\n", phase ? "decode" : "prefill", change);
        require(change > 0, "adapter had no effect");
    }
    llama_adapter_lora_free(lora);
}

// Run the same adapter with regular logical weights and with LES slots.
static void replay_adapter(char ** args) {
    model_ptr model(nullptr, llama_model_free);
    if (std::string(args[3]) == "plain") {
        auto p = llama_model_default_params();
        p.n_gpu_layers = 99;
        p.load_mode = LLAMA_LOAD_MODE_MMAP;
        model.reset(llama_model_load_from_file(args[1], p));
    } else {
        require(std::string(args[3]) == "les", "replay mode");
        model = load(args[1], false);
    }
    require(model != nullptr, "replay load");
    auto * adapter = llama_adapter_lora_init(model.get(), args[4]);
    require(adapter != nullptr, "replay adapter");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int size = llama_vocab_n_tokens(vocab);
    std::ofstream out(args[5], std::ios::binary);
    for (int enable : {-1, 0, 1}) {
        auto ctx = create(model.get());
        auto input = prompt(vocab, args[2]);
        trace trial;
        for (int i = 0; i < 8; ++i) {
            if (enable == i) {
                float scale = 1.f;
                require(llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale) == 0, "enable adapter");
            }
            step(ctx.get(), size, input, trial, -1);
            const auto & row = trial.logits.back();
            require(std::all_of(row.begin(), row.end(), [](float v) { return std::isfinite(v); }), "invalid scores");
            out.write(reinterpret_cast<const char *>(row.data()), size * sizeof(float));
            printf("enable=%d step=%d token=%d vocab=%d\n", enable, i, trial.ids.back(), size);
        }
    }
    out.close();
    require(out.good(), "save scores");
    llama_adapter_lora_free(adapter);
}

static void check_contexts(char ** args) {
    size_t estimate;
    {
        auto model = load(args[1], true);
        auto ctx = create(model.get());
        estimate = memory(ctx.get(), "plan");
    }
    auto model = load(args[1], false);
    auto * vocab = llama_model_get_vocab(model.get());
    int size = llama_vocab_n_tokens(vocab);
    tokens a = prompt(vocab, args[2]);
    tokens b = prompt(vocab, args[3]);
    require(a != b, "identical inputs");
    printf("prompts=%zu,%zu vocab=%d\n", a.size(), b.size(), size);
    auto ref_a = reference(model.get(), size, a, 24);
    auto ref_b = reference(model.get(), size, b, 16);
    require(!std::equal(ref_b.ids.begin(), ref_b.ids.end(), ref_a.ids.begin()), "identical outputs");

    auto left = create(model.get());
    const size_t bytes = memory(left.get(), "left");
    require(bytes == estimate, "context differs from allocation plan");
    for (int i = 0; i < 4; ++i) {
        step(left.get(), size, a, ref_a, i);
    }
    {
        auto right = create(model.get());
        require(memory(right.get(), "right") == bytes, "different context sizes");
        for (int i = 0; i < 16; ++i) {
            step(right.get(), size, b, ref_b, i);
            step(left.get(), size, a, ref_a, i+4);
        }
    }
    for (int i = 20; i < 24; ++i) {
        step(left.get(), size, a, ref_a, i);
    }
    require(ref_a.checked+ref_b.checked == size_t(size)*40, "missing logits");
    printf("tokens=40 matched=40 checked=%zu max_delta_a=%.9g max_delta_b=%.9g after_free=4\n",
            ref_a.checked+ref_b.checked, ref_a.max_delta, ref_b.max_delta);
    left.reset();
    check_adapter(model.get(), args[4], args[2], ref_a);
}

int main(int argc, char ** argv) {
    if (argc != 5 && argc != 6) {
        return 2;
    }
    llama_backend_init();
    int result = 0;
    try {
        if (argc == 6) {
            replay_adapter(argv);
        } else {
            check_contexts(argv);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "check failed: %s\n", e.what());
        result = 1;
    }
    llama_backend_free();
    return result;
}
